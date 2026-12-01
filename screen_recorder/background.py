"""Replace the camera background, then hand the frames to FFmpeg.

The segmentation graph is Google's MediaPipe selfie model (Apache-2.0),
converted to a float32 frozen graph that OpenCV's DNN module can run.
Pixels are RGB in the 0..1 range. The output is a 256x256 mask where
higher values are the person.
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

    def ensure(self) -> None:
        with self._lock:
            self._load()

    def mask(self, frame):  # noqa: ANN001
        import numpy as np

        with self._lock:
            net = self._load()
            cv2 = _cv2()
            blob = cv2.dnn.blobFromImage(frame, 1.0 / 255.0, (256, 256), swapRB=True)
            net.setInput(blob)
            output = net.forward()
            small = np.array(output[0, 0], dtype=np.float32)
            height, width = frame.shape[:2]
            resized = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
            softened = cv2.GaussianBlur(resized, (0, 0), 2.0)
            return np.clip(softened, 0.0, 1.0)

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
