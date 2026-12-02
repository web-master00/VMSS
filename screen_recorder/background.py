"""Replace the camera background, then hand the frames to FFmpeg.

The sharp cut is MODNet (Apache-2.0), a portrait matting network. It
returns a real alpha matte: the body is solid, and only hair and the
outline stay soft. That is the same kind of cut video-call apps use.
OpenCV on Ubuntu cannot run this network, so the first background
effect downloads ONNX Runtime into the VMSS data folder.

If that library is not available, the cut falls back to Google's
MediaPipe selfie model (Apache-2.0). A frame is composited only with the
matte computed from that same frame. Hair keeps a partial weight. The
old room color is removed from those partial pixels before the new
background is painted. A still edge is eased; a real move is not.
"""

from __future__ import annotations

import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

from .effects import CameraEffect, preview_filter
from .logs import log

MODEL_PATH = Path(__file__).resolve().parent / "models" / "selfie_segmentation.pb"
MATTING_PATH = Path(__file__).resolve().parent / "models" / "modnet_webcam.onnx"
# Measured on this CPU with the webcam ONNX model: 320x192 ≈ 46 ms,
# 384x224 ≈ 72 ms, 448x256 ≈ 111 ms. 320 is the largest size that still
# leaves room for the edge fit inside a camera frame interval.
_MATTING_LONG_SIDE = 320
_PROVIDER_ORDER = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "OpenVINOExecutionProvider",
    "DmlExecutionProvider",
    "MIGraphXExecutionProvider",
    "ROCMExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)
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
        self._color_key: tuple | None = None
        self._color_image = None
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
            else:
                boosted = _boost_contrast(frame)
                blob = cv2.dnn.blobFromImage(
                    boosted, 1.0 / 255.0, (256, 256), swapRB=True
                )
                self._net.setInput(blob)
                output = self._net.forward()
                alpha = output[0, 0].astype("float32")
            full = cv2.resize(
                alpha,
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            return fit_matte(full, frame)

    def background_for(self, frame, effect: CameraEffect):  # noqa: ANN001
        cv2 = _cv2()
        height, width = frame.shape[:2]
        if effect.background == "blur":
            sigma = max(14.0, width / 28.0)
            return cv2.GaussianBlur(frame, (0, 0), sigma)
        if effect.background == "color":
            import numpy as np

            key = (height, width, effect.bgr())
            if key == self._color_key and self._color_image is not None:
                return self._color_image
            canvas = np.empty((height, width, 3), dtype=np.uint8)
            canvas[:] = effect.bgr()
            self._color_image = canvas
            self._color_key = key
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
                cpus = os.cpu_count() or 4
                intra = 2 if cpus <= 4 else 4
                os.environ.setdefault("OMP_NUM_THREADS", str(intra))
                providers = select_providers(runtime.get_available_providers())
                try:
                    self._session = _open_session(runtime, providers, intra)
                except Exception as exc:  # noqa: BLE001
                    if providers != ["CPUExecutionProvider"]:
                        log(
                            "warn",
                            "Hardware matting failed. Using the CPU.",
                            str(exc) or exc.__class__.__name__,
                        )
                        try:
                            self._session = _open_session(
                                runtime, ["CPUExecutionProvider"], intra
                            )
                        except Exception as cpu_exc:  # noqa: BLE001
                            self._session = None
                            log(
                                "warn",
                                "The sharper background cut failed to start. Using the basic cut.",
                                str(cpu_exc) or cpu_exc.__class__.__name__,
                            )
                    else:
                        self._session = None
                        log(
                            "warn",
                            "The sharper background cut failed to start. Using the basic cut.",
                            str(exc) or exc.__class__.__name__,
                        )
                if self._session is not None:
                    active = list(self._session.get_providers())
                    self._kind = "matting"
                    _warm_matting_session(self._session)
                    log(
                        "info",
                        "Background cut is using portrait matting.",
                        f"provider={active[0] if active else 'unknown'} threads={intra}",
                    )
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


def select_providers(available: list[str]) -> list[str]:
    """Providers that are installed, fastest first, with CPU always last."""
    chosen = [name for name in _PROVIDER_ORDER if name in available]
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    return chosen


def _open_session(runtime, providers: list[str], intra: int):  # noqa: ANN001, ANN202
    options = runtime.SessionOptions()
    options.intra_op_num_threads = intra
    options.inter_op_num_threads = 1
    options.graph_optimization_level = runtime.GraphOptimizationLevel.ORT_ENABLE_ALL
    return runtime.InferenceSession(
        str(MATTING_PATH),
        options,
        providers=providers,
    )


def _warm_matting_session(session) -> None:  # noqa: ANN001
    import numpy as np

    width, height = matting_input_size(640, 360)
    blob = np.zeros((1, 3, height, width), dtype=np.float32)
    session.run(None, {"input": blob})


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
    import hashlib

    expected = (choice.get("digests") or {}).get("sha256")
    if not expected:
        raise RuntimeError("The matting library download has no checksum.")
    folder = _runtime_dir()
    staging = folder.with_name(folder.name + ".staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    wheel = staging / choice["filename"]
    try:
        download = urllib.request.Request(
            choice["url"], headers={"User-Agent": "vmss"}
        )
        with urllib.request.urlopen(download, timeout=120) as response, wheel.open(
            "wb"
        ) as handle:
            shutil.copyfileobj(response, handle)
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError("The matting library download failed its checksum.")
        with zipfile.ZipFile(wheel) as archive:
            for member in archive.infolist():
                parts = Path(member.filename).parts
                if member.filename.startswith("/") or ".." in parts:
                    raise RuntimeError("The matting library archive is not safe.")
            archive.extractall(staging)
        wheel.unlink(missing_ok=True)
        backup = folder.with_name(folder.name + ".bak")
        shutil.rmtree(backup, ignore_errors=True)
        if folder.exists():
            folder.rename(backup)
        staging.rename(folder)
        if _import_onnxruntime() is None:
            raise RuntimeError("The matting library did not load after download.")
        shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if not folder.exists():
            backup = folder.with_name(folder.name + ".bak")
            if backup.exists():
                backup.rename(folder)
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


def fit_matte(alpha, frame):  # noqa: ANN001, ANN202
    """Fit only the uncertain edge to the picture.

    A pixel the network already calls person or room keeps that soft value.
    The guided filter is mixed in where the network is unsure, which is
    where hair and fingers live. Nothing is forced to a hard 0 or 1.
    """
    import numpy as np

    values = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    guided = np.clip(snap_mask_edges(values, frame, radius=3, eps=0.002), 0.0, 1.0)
    uncertainty = np.clip(1.0 - np.abs(values - 0.5) * 2.0, 0.0, 1.0)
    mixed = guided * uncertainty + values * (1.0 - uncertainty)
    return np.clip(mixed, 0.0, 1.0).astype(np.float32)


def stabilize_matte(current, previous):  # noqa: ANN001, ANN202
    """Hold a still, uncertain edge. A real move replaces the cut at once.

    Confident pixels and any large change are taken from this frame.
    Only a small wobble inside the soft band is eased. There is no
    carried silhouette and no optical flow.
    """
    import numpy as np

    fresh = np.clip(current, 0.0, 1.0).astype(np.float32)
    if previous is None or getattr(previous, "shape", None) != fresh.shape:
        return fresh
    prior = np.clip(previous, 0.0, 1.0).astype(np.float32)
    delta = np.abs(fresh - prior)
    uncertain = (fresh > 0.15) & (fresh < 0.85) & (delta < 0.25)
    eased = prior * 0.45 + fresh * 0.55
    mixed = np.where(uncertain, eased, fresh)
    return mixed.astype(np.float32)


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


def _decontaminate(frame, alpha):  # noqa: ANN001, ANN202
    """Remove the old room color from partial pixels.

    MODNet does not predict a foreground color. The room showing through
    a soft hair pixel is estimated from the nearby pixels the matte calls
    room, then subtracted. Opaque pixels keep the camera color.
    """
    import numpy as np

    cv2 = _cv2()
    values = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    height, width = frame.shape[:2]
    long_side = max(height, width, 1)
    if long_side > 640:
        scale = 640.0 / long_side
        small = (
            max(32, int(round(width * scale))),
            max(32, int(round(height * scale))),
        )
        image = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        small_alpha = cv2.resize(values, small, interpolation=cv2.INTER_AREA)
    else:
        image = frame
        small_alpha = values
    room = (small_alpha <= 0.08).astype(np.float32)
    if float(room.mean()) < 0.02:
        return frame
    blurred_room = cv2.GaussianBlur(room, (0, 0), 8)
    blurred_color = cv2.GaussianBlur(
        image.astype(np.float32) * room[..., None], (0, 0), 8
    )
    estimate = blurred_color / np.maximum(blurred_room[..., None], 1e-3)
    if estimate.shape[:2] != (height, width):
        estimate = cv2.resize(estimate, (width, height), interpolation=cv2.INTER_LINEAR)
    weight = values[..., None]
    foreground = (frame.astype(np.float32) - (1.0 - weight) * estimate) / np.maximum(
        weight, 0.2
    )
    foreground = np.clip(foreground, 0.0, 255.0)
    partial = ((values > 0.08) & (values < 0.85)).astype(np.float32)[..., None]
    mixed = frame.astype(np.float32) * (1.0 - partial) + foreground * partial
    return mixed


def _masked_blur(frame, alpha, sigma: float):  # noqa: ANN001, ANN202
    """Blur only the room, so the person does not bleed into the background."""
    import numpy as np

    cv2 = _cv2()
    values = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    height, width = frame.shape[:2]
    long_side = max(height, width, 1)
    if long_side > 480:
        scale = 480.0 / long_side
        small = (
            max(32, int(round(width * scale))),
            max(32, int(round(height * scale))),
        )
        image = cv2.resize(frame, small, interpolation=cv2.INTER_AREA).astype(np.float32)
        small_alpha = cv2.resize(values, small, interpolation=cv2.INTER_AREA)
        small_sigma = max(2.0, sigma * scale)
    else:
        image = frame.astype(np.float32)
        small_alpha = values
        small_sigma = sigma
    room = np.clip(1.0 - small_alpha, 0.0, 1.0)
    numerator = cv2.GaussianBlur(image * room[..., None], (0, 0), small_sigma)
    denominator = cv2.GaussianBlur(room, (0, 0), small_sigma)
    blurred = numerator / np.maximum(denominator[..., None], 1e-3)
    if blurred.shape[:2] != (height, width):
        blurred = cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(blurred, 0.0, 255.0)


def privacy_frame(shape, effect: CameraEffect):  # noqa: ANN001, ANN202
    """A frame with the person removed, used when the cut cannot be trusted."""
    import numpy as np

    canvas = np.zeros(shape, dtype=np.uint8)
    if effect.background == "color":
        canvas[:] = effect.bgr()
    return canvas


def blend(frame, mask, effect: CameraEffect):  # noqa: ANN001, ANN202
    """Composite a decontaminated foreground over the new background."""
    import numpy as np

    alpha = np.clip(mask, 0.0, 1.0).astype(np.float32)
    if effect.background == "blur":
        sigma = max(14.0, frame.shape[1] / 28.0)
        background = _masked_blur(frame, alpha, sigma)
    else:
        background = _SEGMENTER.background_for(frame, effect)
        if background.shape[:2] != frame.shape[:2]:
            background = _cover(background, frame.shape[1], frame.shape[0])
    foreground = _decontaminate(frame, alpha)
    weight = alpha[..., None]
    mixed = foreground * weight + background.astype(np.float32) * (1.0 - weight)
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
        self._opened_size = (0, 0)

    def start(self, device: str, size: tuple[int, int], effect: CameraEffect) -> tuple[int, tuple[int, int]]:
        if effect.needs_segmentation:
            ensure_segmenter()
            reset_segmenter()
            effect.validate()
        width, height = size
        self._opened_size = (width, height)
        read_fd, write_fd = os.pipe()
        self._read_fd = read_fd
        self._write_fd = write_fd
        self._thread = threading.Thread(
            target=self._run,
            args=(device, width, height, effect),
            name="vmss-camera-feed",
            daemon=True,
        )
        os.set_blocking(write_fd, False)
        self._thread.start()
        if not self._ready.wait(timeout=8):
            message = self._error or "Camera did not open for the background effect."
            self.stop()
            raise RuntimeError(message)
        if self._error:
            message = self._error
            self.stop()
            raise RuntimeError(message)
        return read_fd, self._opened_size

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
        capture = None
        try:
            cv2 = _cv2()
            cv2.setNumThreads(1)
            cap = _open_capture(cv2, device, width, height)
            if cap is None or not cap.isOpened():
                self._error = f"Could not open camera {device} for the background effect."
                return
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
            actual_w -= actual_w % 2
            actual_h -= actual_h % 2
            actual_w = max(2, actual_w)
            actual_h = max(2, actual_h)
            self._opened_size = (actual_w, actual_h)
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            fourcc_name = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
            log(
                "info",
                "Camera opened for the background",
                f"asked={width}x{height} actual={actual_w}x{actual_h} "
                f"fps={cap.get(cv2.CAP_PROP_FPS):.2f} format={fourcc_name!r}",
            )
            self._ready.set()
            slot: dict = {"item": None}
            slot_lock = threading.Lock()
            slot_ready = threading.Event()

            def _capture() -> None:
                frame_id = 0
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.02)
                        continue
                    if frame.shape[1] != actual_w or frame.shape[0] != actual_h:
                        frame = cv2.resize(frame, (actual_w, actual_h))
                    item = (frame_id, time.monotonic_ns(), frame)
                    frame_id += 1
                    with slot_lock:
                        slot["item"] = item
                        slot_ready.set()

            capture = threading.Thread(target=_capture, name="vmss-camera-capture", daemon=True)
            capture.start()
            previous = None
            failures = 0
            origin_mono: float | None = None
            origin_ts: int | None = None
            stats = {"out": 0, "infer_ms": []}
            last_log = time.monotonic()
            while not self._stop.is_set():
                if not slot_ready.wait(0.2):
                    continue
                with slot_lock:
                    item = slot["item"]
                    slot["item"] = None
                    slot_ready.clear()
                if item is None:
                    continue
                _frame_id, timestamp_ns, frame = item
                try:
                    started = time.perf_counter()
                    alpha = stabilize_matte(_SEGMENTER.mask(frame), previous)
                    painted = blend(frame, alpha, effect)
                    infer_ms = (time.perf_counter() - started) * 1000.0
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    message = str(exc) or exc.__class__.__name__
                    log("error", "Background cut failed", message)
                    if failures < 3:
                        continue
                    self._error = (
                        "Background replacement stopped so the room would not be shown. "
                        + message
                    )
                    self._write_all(np_bytes(privacy_frame(frame.shape, effect)))
                    break
                failures = 0
                previous = alpha
                self._pace(origin_mono, origin_ts, timestamp_ns)
                if origin_mono is None:
                    origin_mono = time.monotonic()
                    origin_ts = timestamp_ns
                if self._stop.is_set() or not self._write_all(np_bytes(painted)):
                    break
                stats["out"] += 1
                stats["infer_ms"].append(infer_ms)
                now = time.monotonic()
                if now - last_log >= 5.0 and stats["infer_ms"]:
                    samples = sorted(stats["infer_ms"])
                    mid = samples[len(samples) // 2]
                    high = samples[min(len(samples) - 1, int(len(samples) * 0.95))]
                    log(
                        "info",
                        "Background timing",
                        f"processed={stats['out']} infer_p50_ms={mid:.0f} infer_p95_ms={high:.0f}",
                    )
                    stats = {"out": 0, "infer_ms": []}
                    last_log = now
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc) or exc.__class__.__name__
        finally:
            self._ready.set()
            self._stop.set()
            if capture is not None:
                capture.join(timeout=1.0)
            if cap is not None:
                cap.release()
            self._close_write()

    def _pace(self, origin_mono: float | None, origin_ts: int | None, timestamp_ns: int) -> None:
        if origin_mono is None or origin_ts is None:
            return
        target = origin_mono + max(0.0, (timestamp_ns - origin_ts) / 1_000_000_000)
        while not self._stop.is_set() and time.monotonic() < target:
            time.sleep(0.004)

    def _write_all(self, payload: bytes) -> bool:
        fd = self._write_fd
        if fd is None:
            return False
        view = memoryview(payload)
        while view:
            if self._stop.is_set():
                return False
            _, writable, _ = select.select([], [fd], [], 0.05)
            if not writable:
                continue
            try:
                written = os.write(fd, view)
            except BlockingIOError:
                continue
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
