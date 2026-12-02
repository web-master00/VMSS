"""Replace the camera background, then hand the frames to FFmpeg.

The sharp cut is MODNet (Apache-2.0), a portrait matting network. It
returns a real alpha matte: the body is solid, and only hair and the
outline stay soft. That is the same kind of cut video-call apps use.
OpenCV on Ubuntu cannot run this network, so the first background
effect downloads ONNX Runtime into the VMSS data folder.

If that library is not available, the cut falls back to Google's
MediaPipe selfie model (Apache-2.0). That mask is only a 256x256 guess,
so it is closed up before use. Stray hairs are folded into one outline
of the head and body. The inside of that outline stays solid, including
where a hand crosses the body. Only the rim against the room fades.
While the next matte is computing, the last one is shifted onto the
current frame so the room does not sit on the person. A new model cut
eases into that outline; only a real move replaces it at once.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .effects import CameraEffect, preview_filter
from .logs import log

MODEL_PATH = Path(__file__).resolve().parent / "models" / "selfie_segmentation.pb"
MATTING_PATH = Path(__file__).resolve().parent / "models" / "modnet_webcam.onnx"
_MATTING_LONG_SIDE = 320
_RUNTIME_VERSION = "1.23.2"
_RUNTIME_DIR = Path.home() / ".local" / "share" / "vmss" / "runtime"
_OPENCV_HINT = (
    "Background effects need OpenCV. Install it with: sudo apt install python3-opencv"
)


class SegmentationUnavailable(RuntimeError):
    """The person-segmentation model or OpenCV is not usable."""


class _Segmenter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._net = None
        self._session = None
        self._kind = ""
        self._image_key: tuple[str, int, int, int] | None = None
        self._image = None
        self._prev_mask = None
        self._prev_gray = None
        self._prev_time: float | None = None

    def ensure(self) -> None:
        prepare_matting_runtime()
        with self._lock:
            self._load()

    def reset(self) -> None:
        with self._lock:
            self._prev_mask = None
            self._prev_gray = None
            self._prev_time = None

    def mask(self, frame):  # noqa: ANN001
        with self._lock:
            self._load()
            cv2 = _cv2()
            if self._session is not None:
                alpha = _matting_alpha(self._session, frame)
                full = cv2.resize(
                    alpha,
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                return smooth_silhouette(full)
            boosted = _boost_contrast(frame)
            blob = cv2.dnn.blobFromImage(
                boosted, 1.0 / 255.0, (256, 256), swapRB=True
            )
            self._net.setInput(blob)
            output = self._net.forward()
            small = solidify_mask(output[0, 0].astype("float32"))
            return snap_mask_edges(small, frame)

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

    def _load(self) -> None:
        if self._kind:
            return
        if MATTING_PATH.is_file():
            runtime = _import_onnxruntime()
            if runtime is not None:
                try:
                    options = runtime.SessionOptions()
                    options.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
                    options.inter_op_num_threads = 1
                    options.graph_optimization_level = (
                        runtime.GraphOptimizationLevel.ORT_ENABLE_ALL
                    )
                    self._session = runtime.InferenceSession(
                        str(MATTING_PATH),
                        options,
                        providers=["CPUExecutionProvider"],
                    )
                except Exception as exc:  # noqa: BLE001
                    self._session = None
                    log(
                        "warn",
                        "The sharper background cut failed to start. Using the basic cut.",
                        str(exc) or exc.__class__.__name__,
                    )
                else:
                    self._kind = "matting"
                    log("info", "Background cut is using portrait matting.")
                    return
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
        self._kind = "selfie"
        log(
            "info",
            "Background cut is using the basic person mask.",
            "The sharper matting library was not available.",
        )


_SEGMENTER = _Segmenter()


def ensure_segmenter() -> None:
    _SEGMENTER.ensure()


def reset_segmenter() -> None:
    _SEGMENTER.reset()


def _runtime_dir() -> Path:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return _RUNTIME_DIR / tag


def _import_onnxruntime():  # noqa: ANN202
    """Return ONNX Runtime from the system or from VMSS's own data folder."""
    try:
        import onnxruntime

        return onnxruntime
    except ImportError:
        pass
    folder = _runtime_dir()
    if not (folder / "onnxruntime").is_dir():
        return None
    location = str(folder)
    if location not in sys.path:
        sys.path.insert(0, location)
    try:
        import onnxruntime
    except ImportError:
        return None
    return onnxruntime


def prepare_matting_runtime() -> None:
    """Download the matting library once, when the model is installed and it is missing."""
    if not MATTING_PATH.is_file() or _import_onnxruntime() is not None:
        return
    try:
        _download_runtime()
    except Exception as exc:  # noqa: BLE001
        log(
            "warn",
            "The sharper background cut could not be set up. Using the basic cut.",
            str(exc) or exc.__class__.__name__,
        )


def _download_runtime() -> None:
    import json
    import platform
    import shutil
    import urllib.request
    import zipfile

    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    machine = platform.machine()
    index = f"https://pypi.org/pypi/onnxruntime/{_RUNTIME_VERSION}/json"
    request = urllib.request.Request(index, headers={"User-Agent": "vmss"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    choice = None
    for item in payload.get("urls", []):
        name = item.get("filename", "")
        if (
            name.endswith(".whl")
            and f"-{tag}-" in name
            and machine in name
            and "manylinux" in name
        ):
            choice = item
            break
    if choice is None:
        raise RuntimeError(
            f"No matting library build for Python {tag} on {machine}."
        )
    folder = _runtime_dir()
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / choice["filename"]
    try:
        download = urllib.request.Request(
            choice["url"], headers={"User-Agent": "vmss"}
        )
        with urllib.request.urlopen(download, timeout=120) as response, wheel.open(
            "wb"
        ) as handle:
            shutil.copyfileobj(response, handle)
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(folder)
        wheel.unlink(missing_ok=True)
        if _import_onnxruntime() is None:
            raise RuntimeError("The matting library did not load after download.")
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def matting_input_size(width: int, height: int, long_side: int = _MATTING_LONG_SIDE) -> tuple[int, int]:
    """Network size for a frame. Both sides stay multiples of 32, near `long_side`."""
    scale = long_side / max(width, height, 1)
    return _multiple_of_32(width * scale), _multiple_of_32(height * scale)


def _multiple_of_32(value: float) -> int:
    return max(32, int(round(value / 32.0)) * 32)


def _matting_alpha(session, frame):  # noqa: ANN001, ANN202
    """Run MODNet. The matte is 0..1 at the network size, person = high."""
    import numpy as np

    cv2 = _cv2()
    height, width = frame.shape[:2]
    net_w, net_h = matting_input_size(width, height)
    resized = cv2.resize(frame, (net_w, net_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None]
    alpha = session.run(None, {"input": blob})[0][0, 0]
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def smooth_silhouette(mask):  # noqa: ANN001, ANN202
    """Fold stray hairs into a smooth outline of the head and body.

    A hard cutoff keeps every flyaway as its own opaque speck, which reads
    as a sticker. Hairs close to the head merge into it, isolated ones
    drop away, and the inside stays solid. Only a few pixels at the rim fade.
    """
    import numpy as np

    cv2 = _cv2()
    values = np.clip(mask, 0.0, 1.0).astype(np.float32)
    height, width = values.shape[:2]
    long_side = max(height, width, 1)
    if long_side > 360:
        scale = 360.0 / long_side
        small_w = max(32, int(round(width * scale)))
        small_h = max(32, int(round(height * scale)))
        work = cv2.resize(values, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        work = values
    merged = cv2.GaussianBlur(work, (0, 0), 1.4)
    solid = (merged >= 0.42).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, kernel)
    return _feather_outline(_fill_outline(solid), height, width)


def _fill_outline(solid):  # noqa: ANN001, ANN202
    """Fill every hole inside the outer contour.

    A hand lying across the shirt is inside the person. A hole that does
    not open onto the room is filled. The outline against the room stays.
    """
    import numpy as np

    cv2 = _cv2()
    found = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    filled = np.zeros(solid.shape, dtype=np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _feather_outline(solid, height: int, width: int):  # noqa: ANN001, ANN202
    """Fade only the outside rim. The sealed inside stays opaque."""
    import numpy as np

    cv2 = _cv2()
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 3)
    alpha = np.clip(dist / 2.2, 0.0, 1.0).astype(np.float32)
    if alpha.shape[0] != height or alpha.shape[1] != width:
        alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def close_holes(mask):  # noqa: ANN001, ANN202
    """Fill enclosed holes and leave the soft rim where it is.

    Rebuilding the outline on every frame is what makes the edge swim.
    Only a hole inside the person is closed.
    """
    import numpy as np

    values = np.clip(mask, 0.0, 1.0).astype(np.float32)
    solid = (values >= 0.55).astype(np.uint8) * 255
    if int(solid.max()) == 0:
        return values
    filled = _fill_outline(solid.copy())
    holes = (filled == 255) & (solid == 0)
    if not holes.any():
        return values
    values = values.copy()
    values[holes] = 1.0
    return values


def ease_outline(flowed, fresh, weight: float = 0.35):  # noqa: ANN001, ANN202
    """Ease a small rim change. A real move takes the new cut immediately."""
    import numpy as np

    fresh_values = np.clip(fresh, 0.0, 1.0).astype(np.float32)
    if flowed is None or getattr(flowed, "shape", None) != fresh_values.shape:
        return close_holes(fresh_values)
    flowed_values = np.clip(flowed, 0.0, 1.0).astype(np.float32)
    delta = np.abs(fresh_values - flowed_values)
    eased = flowed_values * (1.0 - weight) + fresh_values * weight
    mixed = np.where(delta >= 0.45, fresh_values, eased).astype(np.float32)
    return close_holes(mixed)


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


_FLOW = None


def _motion_from(gray, previous_gray):  # noqa: ANN001, ANN202
    """Dense flow from this frame back to the previous one."""
    global _FLOW
    cv2 = _cv2()
    if hasattr(cv2, "DISOpticalFlow_create"):
        if _FLOW is None:
            _FLOW = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        return _FLOW.calc(gray, previous_gray, None)
    return cv2.calcOpticalFlowFarneback(
        gray, previous_gray, None, 0.5, 3, 21, 3, 5, 1.1, 0
    )


def shift_mask(previous, previous_gray, gray, previous_color=None, color=None):  # noqa: ANN001, ANN202
    """Move the previous matte onto this frame, then drop parts that no longer match.

    The flow carries the outline with the person. Inside that outline the
    hand is not tracked on its own, so its motion cannot open a hole.
    A leftover hand over the window is still dropped, because that color
    is no longer the sleeve. Holes inside the outline are closed without
    redrawing the rim.
    """
    import numpy as np

    if previous is None or previous_gray is None or gray is None:
        return previous
    if previous_gray.shape != gray.shape or previous.shape != gray.shape:
        return previous
    cv2 = _cv2()
    height, width = previous.shape
    small_w, small_h = width, height
    gray_now, gray_prev = gray, previous_gray
    long_side = max(height, width)
    if long_side > 320:
        scale = 320.0 / long_side
        small_w = max(16, int(round(width * scale)))
        small_h = max(16, int(round(height * scale)))
        gray_prev = cv2.resize(previous_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        gray_now = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    flow = _motion_from(gray_now, gray_prev)
    if flow is None:
        return previous
    # A 1080p remap on every camera frame stalls the live view. The outline
    # is carried at a smaller size, then brought back to the frame.
    work_w, work_h = width, height
    if long_side > 640:
        scale = 640.0 / long_side
        work_w = max(32, int(round(width * scale)))
        work_h = max(32, int(round(height * scale)))
    if flow.shape[1] != work_w or flow.shape[0] != work_h:
        flow = cv2.resize(flow, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        flow = flow.copy()
        flow[..., 0] *= work_w / float(small_w)
        flow[..., 1] *= work_h / float(small_h)
    flow = np.clip(flow, -48.0, 48.0)
    source = previous.astype(np.float32)
    source_color = previous_color
    current_color = color
    if (work_w, work_h) != (width, height):
        source = cv2.resize(source, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if source_color is not None and source_color.shape[:2] == (height, width):
            source_color = cv2.resize(source_color, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if current_color is not None and current_color.shape[:2] == (height, width):
            current_color = cv2.resize(current_color, (work_w, work_h), interpolation=cv2.INTER_AREA)
    person = (source >= 0.8).astype(np.uint8)
    band = max(3, int(round(min(work_h, work_w) * 0.02)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band * 2 + 1, band * 2 + 1))
    interior = cv2.erode(person, kernel)
    if int(interior.max()) > 0:
        body = cv2.GaussianBlur(flow, (0, 0), band * 2)
        flow = flow.copy()
        flow[interior.astype(bool)] = body[interior.astype(bool)]
    grid_x, grid_y = np.meshgrid(np.arange(work_w), np.arange(work_h))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    warped = cv2.remap(
        source,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if (
        source_color is not None
        and current_color is not None
        and source_color.shape[:2] == (work_h, work_w)
        and current_color.shape[:2] == (work_h, work_w)
    ):
        sampled = cv2.remap(
            source_color,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        diff = np.mean(
            np.abs(sampled.astype(np.float32) - current_color.astype(np.float32)),
            axis=2,
        )
        # Light and a soft rim stay. A sleeve left over the bright window does not.
        agree = np.clip((52.0 - diff) / 10.0, 0.0, 1.0).astype(np.float32)
        warped = warped * agree
    warped = close_holes(warped)
    if warped.shape[0] != height or warped.shape[1] != width:
        warped = cv2.resize(warped, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def hold_mask(current, previous, dt: float, motion: float = 0.0):  # noqa: ANN001, ANN202
    """Use this frame's matte immediately.

    Blending with the previous cut is what left the room visible after a
    movement. The live picture shifts the last finished matte instead.
    """
    import numpy as np

    del previous, dt, motion
    return np.clip(current, 0.0, 1.0).astype(np.float32).copy()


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


def snap_mask_edges(mask, frame, radius: int | None = None, eps: float | None = None):  # noqa: ANN001, ANN202
    """Move the soft mask onto the real edges in the camera frame."""
    import numpy as np

    cv2 = _cv2()
    height, width = frame.shape[:2]
    guide = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    src = mask.astype(np.float32)
    if src.shape[:2] != (height, width):
        src = cv2.resize(src, (width, height), interpolation=cv2.INTER_LINEAR)
    long_side = max(height, width)
    if radius is None:
        radius = 6 if long_side > 720 else 8
    if eps is None:
        eps = 0.01 if long_side > 720 else 0.008
    if long_side > 720:
        scale = 720.0 / long_side
        small_w = max(1, int(round(width * scale)))
        small_h = max(1, int(round(height * scale)))
        guide_s = cv2.resize(guide, (small_w, small_h), interpolation=cv2.INTER_AREA)
        src_s = cv2.resize(src, (small_w, small_h), interpolation=cv2.INTER_AREA)
        filtered = _guided_filter(guide_s, src_s, radius, eps)
        filtered = cv2.resize(filtered, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        filtered = _guided_filter(guide, src, radius, eps)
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
            # The matte takes longer than one camera frame. A second thread
            # keeps computing it while this loop writes every camera frame
            # with the newest finished matte, so the recording stays smooth.
            shared: dict = {"frame": None, "mask": None, "gray": None, "base": None}
            shared_lock = threading.Lock()

            def _follow_camera() -> None:
                while not self._stop.is_set():
                    with shared_lock:
                        current = shared["frame"]
                        shared["frame"] = None
                    if current is None:
                        time.sleep(0.005)
                        continue
                    try:
                        matte = _SEGMENTER.mask(current)
                    except SegmentationUnavailable:
                        continue
                    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
                    with shared_lock:
                        previous = shared["mask"]
                        prev_gray = shared["gray"]
                        prev_base = shared["base"]
                    if previous is not None and prev_gray is not None and prev_base is not None:
                        flowed = shift_mask(
                            previous,
                            prev_gray,
                            gray,
                            previous_color=prev_base,
                            color=current,
                        )
                        matte = ease_outline(flowed, matte)
                    with shared_lock:
                        shared["mask"] = matte
                        shared["gray"] = gray
                        shared["base"] = current

            follower = threading.Thread(
                target=_follow_camera, name="vmss-camera-matte", daemon=True
            )
            follower.start()
            try:
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.02)
                        continue
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height))
                    with shared_lock:
                        shared["frame"] = frame.copy()
                        matte = shared["mask"]
                        base_gray = shared["gray"]
                        base = shared["base"]
                    if matte is None or matte.shape[:2] != frame.shape[:2]:
                        continue
                    if base_gray is not None and base_gray.shape[:2] == frame.shape[:2]:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        matte = shift_mask(matte, base_gray, gray, previous_color=base, color=frame)
                    try:
                        painted = blend(frame, matte, effect)
                    except SegmentationUnavailable:
                        painted = frame
                    if painted.shape[1] != width or painted.shape[0] != height:
                        painted = cv2.resize(painted, (width, height))
                    if not self._write_all(np_bytes(painted)):
                        break
            finally:
                self._stop.set()
                follower.join(timeout=2.0)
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
