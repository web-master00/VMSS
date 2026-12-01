"""Replace the camera background, then hand the frames to FFmpeg.

The segmentation graph is Google's MediaPipe selfie model (Apache-2.0),
converted to a float32 frozen graph that OpenCV's DNN module can run.
Pixels are RGB in the 0..1 range. The output is a 256x256 mask where
higher values are the person.

Each frame is only a guess, and a black top against a dark chair makes
that guess flip. The mask is closed up, held across time (slow to let go
while the picture is still, quick while the person moves), then snapped
to the real edges of the frame.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

from .effects import CameraEffect, preview_filter

MODEL_PATH = Path(__file__).resolve().parent / "models" / "selfie_segmentation.pb"
_OPENCV_HINT = (
    "Background effects need OpenCV. Install it with: sudo apt install python3-opencv"
)


class SegmentationUnavailable(RuntimeError):
    """The person-segmentation model or OpenCV is not usable."""


class _Segmenter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._net = None
        self._image_key: tuple[str, int, int, int] | None = None
        self._image = None
        self._prev_mask = None
        self._prev_gray = None
        self._prev_time: float | None = None

    def ensure(self) -> None:
        with self._lock:
            self._load()

    def reset(self) -> None:
        with self._lock:
            self._prev_mask = None
            self._prev_gray = None
            self._prev_time = None

    def mask(self, frame):  # noqa: ANN001
        import numpy as np

        with self._lock:
            net = self._load()
            cv2 = _cv2()
            boosted = _boost_contrast(frame)
            blob = cv2.dnn.blobFromImage(boosted, 1.0 / 255.0, (256, 256), swapRB=True)
            net.setInput(blob)
            output = net.forward()
            small = solidify_mask(np.array(output[0, 0], dtype=np.float32))
            now = time.monotonic()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
            if self._prev_time is not None and now - self._prev_time > 1.5:
                self._prev_mask = None
            motion = 0.0
            dt = 1.0 / 30.0
            if (
                self._prev_gray is not None
                and self._prev_gray.shape == gray_small.shape
            ):
                motion = float(
                    np.mean(
                        np.abs(
                            gray_small.astype(np.float32)
                            - self._prev_gray.astype(np.float32)
                        )
                    )
                ) / 255.0
            if self._prev_time is not None:
                dt = now - self._prev_time
            held = hold_mask(small, self._prev_mask, motion, dt)
            self._prev_mask = held
            self._prev_gray = gray_small
            self._prev_time = now
            return snap_mask_edges(held, frame)

    def background_for(self, frame, effect: CameraEffect):  # noqa: ANN001
        cv2 = _cv2()
        height, width = frame.shape[:2]
        if effect.background == "blur":
            sigma = max(14.0, width / 28.0)
            return cv2.GaussianBlur(frame, (0, 0), sigma)
        if effect.background == "color":
            import numpy as np

            canvas = np.empty_like(frame)
            canvas[:] = effect.bgr()
            return canvas
        image = self._cover_image(effect, width, height)
        if image is None:
            raise SegmentationUnavailable("Choose a background image before recording.")
        return image

    def _cover_image(self, effect: CameraEffect, width: int, height: int):  # noqa: ANN201
        path = Path(effect.background_image) if effect.background_image else None
        if path is None or not path.is_file():
            return None
        stamp = path.stat().st_mtime_ns
        key = (str(path), stamp, width, height)
        if key == self._image_key and self._image is not None:
            return self._image
        cv2 = _cv2()
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SegmentationUnavailable(f"Could not read background image: {path}")
        self._image = _cover(image, width, height)
        self._image_key = key
        return self._image

    def _load(self):  # noqa: ANN202
        if self._net is not None:
            return self._net
        cv2 = _cv2()
        if not MODEL_PATH.is_file():
            raise SegmentationUnavailable(
                "Person segmentation model is missing "
                f"({MODEL_PATH.name}). Reinstall VMSS from the repository."
            )
        net = cv2.dnn.readNet(str(MODEL_PATH))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._net = net
        return net


_SEGMENTER = _Segmenter()


def ensure_segmenter() -> None:
    _SEGMENTER.ensure()


def reset_segmenter() -> None:
    _SEGMENTER.reset()


def _boost_contrast(frame):  # noqa: ANN001, ANN202
    """Give the model a little more separation between close shades.

    The recorded frame is left alone. Only the tensor the network sees is boosted.
    """
    import numpy as np

    lifted = frame.astype(np.float32)
    lifted = (lifted - 128.0) * 1.12 + 128.0
    return np.clip(lifted, 0, 255).astype(np.uint8)


def solidify_mask(mask):  # noqa: ANN001, ANN202
    """Fill holes in dark clothing, then grow the person by a pixel or two."""
    import numpy as np

    cv2 = _cv2()
    values = np.clip(mask, 0.0, 1.0).astype(np.float32)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    grow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(values, cv2.MORPH_CLOSE, close_kernel)
    grown = cv2.dilate(closed, grow_kernel, iterations=1)
    return np.clip(grown, 0.0, 1.0).astype(np.float32)


def _time_constants(motion: float) -> tuple[float, float]:
    """Return appear and disappear time constants in seconds.

    A still picture lets go of the person slowly, so a shoulder that the
    model drops for part of a second stays put. Real movement lets go quickly,
    so the outline does not trail behind.
    """
    span = (motion - 0.012) / (0.09 - 0.012)
    span = min(1.0, max(0.0, span))
    span = span * span * (3.0 - 2.0 * span)
    disappear = 0.90 + span * (0.04 - 0.90)
    return 0.028, disappear


def hold_mask(current, previous, motion: float, dt: float):  # noqa: ANN001, ANN202
    """Blend this frame's mask with the last one. New person appears quickly."""
    import numpy as np

    current = np.clip(current, 0.0, 1.0).astype(np.float32)
    if previous is None or getattr(previous, "shape", None) != current.shape:
        return current.copy()
    dt = min(max(float(dt), 0.0), 0.4)
    appear_tau, disappear_tau = _time_constants(float(motion))
    previous = previous.astype(np.float32)
    tau = np.where(current >= previous, appear_tau, disappear_tau).astype(np.float32)
    alpha = (1.0 - np.exp(-dt / tau)).astype(np.float32)
    mixed = previous + alpha * (current - previous)
    return np.clip(mixed, 0.0, 1.0).astype(np.float32)


def _guided_filter(guide, src, radius: int, eps: float):  # noqa: ANN001, ANN202
    cv2 = _cv2()
    kernel = (radius * 2 + 1, radius * 2 + 1)
    mean_i = cv2.boxFilter(guide, -1, kernel)
    mean_p = cv2.boxFilter(src, -1, kernel)
    mean_ip = cv2.boxFilter(guide * src, -1, kernel)
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide * guide, -1, kernel)
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, -1, kernel)
    mean_b = cv2.boxFilter(b, -1, kernel)
    return mean_a * guide + mean_b


def snap_mask_edges(mask, frame):  # noqa: ANN001, ANN202
    """Move the soft mask onto the real edges in the camera frame."""
    import numpy as np

    cv2 = _cv2()
    height, width = frame.shape[:2]
    guide = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    src = mask.astype(np.float32)
    if src.shape[:2] != (height, width):
        src = cv2.resize(src, (width, height), interpolation=cv2.INTER_LINEAR)
    long_side = max(height, width)
    if long_side > 720:
        scale = 720.0 / long_side
        small_w = max(1, int(round(width * scale)))
        small_h = max(1, int(round(height * scale)))
        guide_s = cv2.resize(guide, (small_w, small_h), interpolation=cv2.INTER_AREA)
        src_s = cv2.resize(src, (small_w, small_h), interpolation=cv2.INTER_AREA)
        filtered = _guided_filter(guide_s, src_s, 6, 0.01)
        filtered = cv2.resize(filtered, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        filtered = _guided_filter(guide, src, 8, 0.008)
    return np.clip(filtered, 0.0, 1.0).astype(np.float32)


def _cv2():  # noqa: ANN202
    try:
        import cv2
    except ImportError as exc:
        raise SegmentationUnavailable(_OPENCV_HINT) from exc
    return cv2


def _cover(image, width: int, height: int):  # noqa: ANN001, ANN202
    cv2 = _cv2()
    src_h, src_w = image.shape[:2]
    scale = max(width / src_w, height / src_h)
    resized = cv2.resize(image, (max(1, int(src_w * scale)), max(1, int(src_h * scale))))
    crop_y = max(0, (resized.shape[0] - height) // 2)
    crop_x = max(0, (resized.shape[1] - width) // 2)
    return resized[crop_y : crop_y + height, crop_x : crop_x + width].copy()


def blend(frame, mask, effect: CameraEffect):  # noqa: ANN001, ANN202
    """Composite `frame` over a new background. `mask` is 0..1, person = high."""
    import numpy as np

    background = _SEGMENTER.background_for(frame, effect)
    if background.shape[:2] != frame.shape[:2]:
        background = _cover(background, frame.shape[1], frame.shape[0])
    weight = mask.astype(np.float32)[..., None]
    mixed = frame.astype(np.float32) * weight + background.astype(np.float32) * (1.0 - weight)
    return np.clip(mixed, 0, 255).astype(np.uint8)


def composite_frame(frame, effect: CameraEffect):  # noqa: ANN001, ANN202
    if not effect.needs_segmentation:
        return frame
    return blend(frame, _SEGMENTER.mask(frame), effect)


def apply_preview(path: Path, effect: CameraEffect) -> Path:
    """Paint the selected look onto a captured preview still. Returns the file to show."""
    if not effect.affects_picture or not path.is_file():
        return path
    current = path
    if effect.needs_segmentation:
        cv2 = _cv2()
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            return path
        painted = composite_frame(frame, effect)
        if not cv2.imwrite(str(path), painted):
            return path
        current = path
    style = preview_filter(effect, 640, 360)
    if not style:
        return current
    from .devices import require_ffmpeg

    destination = path.with_suffix(".png" if effect.rounded else ".jpg")
    cmd = [
        require_ffmpeg(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(current),
        "-vf",
        style,
        "-frames:v",
        "1",
        str(destination),
    ]
    try:
        result = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return current
    if result.returncode == 0 and destination.is_file() and destination.stat().st_size > 0:
        return destination
    return current


class CameraFeed:
    """Read the webcam, replace its background, and write raw BGR frames to a pipe."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self._read_fd: int | None = None
        self._write_fd: int | None = None
        self._closed = False

    def start(self, device: str, size: tuple[int, int], effect: CameraEffect) -> tuple[int, tuple[int, int]]:
        if effect.needs_segmentation:
            ensure_segmenter()
            reset_segmenter()
            effect.validate()
        width, height = size
        read_fd, write_fd = os.pipe()
        self._read_fd = read_fd
        self._write_fd = write_fd
        self._thread = threading.Thread(
            target=self._run,
            args=(device, width, height, effect),
            name="vmss-camera-feed",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=5):
            message = self._error or "Camera did not open for the background effect."
            self.stop()
            raise RuntimeError(message)
        if self._error:
            message = self._error
            self.stop()
            raise RuntimeError(message)
        return read_fd, (width, height)

    def handoff_read_fd(self) -> None:
        """Close this process's read end after FFmpeg has inherited it."""
        self._close_read()

    def stop(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            self._close_read()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._close_write()

    def _run(self, device: str, width: int, height: int, effect: CameraEffect) -> None:
        cap = None
        try:
            cv2 = _cv2()
            cap = _open_capture(cv2, device, width, height)
            if cap is None or not cap.isOpened():
                self._error = f"Could not open camera {device} for the background effect."
                return
            self._ready.set()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                try:
                    painted = composite_frame(frame, effect)
                except SegmentationUnavailable:
                    painted = frame
                if painted.shape[1] != width or painted.shape[0] != height:
                    painted = cv2.resize(painted, (width, height))
                if not self._write_all(np_bytes(painted)):
                    break
        except SegmentationUnavailable as exc:
            self._error = str(exc)
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc) or exc.__class__.__name__
        finally:
            self._ready.set()
            if cap is not None:
                cap.release()
            self._close_write()

    def _write_all(self, payload: bytes) -> bool:
        fd = self._write_fd
        if fd is None:
            return False
        view = memoryview(payload)
        while view:
            if self._stop.is_set():
                return False
            try:
                written = os.write(fd, view)
            except (BrokenPipeError, OSError):
                return False
            if written <= 0:
                return False
            view = view[written:]
        return True

    def _close_read(self) -> None:
        fd = self._read_fd
        self._read_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def _close_write(self) -> None:
        fd = self._write_fd
        self._write_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def np_bytes(frame) -> bytes:  # noqa: ANN001
    return frame.tobytes()


def _open_capture(cv2, device: str, width: int, height: int):  # noqa: ANN001, ANN202
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        return cap
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:  # noqa: BLE001
        pass
    return cap
