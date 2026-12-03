"""Replace the camera background, then hand the frames to FFmpeg.

The sharp cut is MODNet (Apache-2.0), a portrait matting network. It
returns a real alpha matte: the body is solid, and only hair and the
outline stay soft. That is the same kind of cut video-call apps use.
OpenCV on Ubuntu cannot run this network, so the first background
effect downloads ONNX Runtime into the VMSS data folder.

If that library is not available, or it is too slow to keep up with the
camera, the cut uses Google's MediaPipe selfie model (Apache-2.0). Each
frame is composited only with the matte from that same frame. The edge
is fitted on a small matte and scaled up once. A still edge is eased; a
real move is not. The recording reports how many of those frames were
actually processed.
"""

from __future__ import annotations

import os
import select
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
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
# A 30 fps frame is 33 ms. The cut itself must finish with time left for the
# pipe and the encoder, so a model that merely equals this budget is too slow.
_FRAME_BUDGET_MS = 34.0
_DETAIL_BUDGET_MS = 42.0
_HEADROOM_MS = 8.0
_MEASURE_PASSES = 8
_MEASURE_WARMUP = 2
# Raw video stamps each write on a 30 fps grid. Two writes inside one tick
# share a timestamp and the second picture is dropped.
_TICK_S = 1.0 / 30.0


def pace_due(
    now: float,
    captured: float,
    last_write: float | None,
    tick: float = _TICK_S,
) -> float:
    """Monotonic time when a frame captured at ``captured`` may be written.

    A capture that is already in the past is due immediately. The only extra
    wait is one rawvideo tick after the previous write, so a stall before the
    first frame is not added to every later frame.
    """
    due = captured if captured > now else now
    if last_write is not None:
        due = max(due, last_write + tick)
    return due


def skipped_frames(last_id: int, frame_id: int) -> int:
    """How many frame ids were replaced between two frames the writer kept."""
    if last_id >= 0 and frame_id > last_id + 1:
        return frame_id - last_id - 1
    return 0


def format_delivery(stats: dict) -> str:
    """One line of camera, writer, and pacing rates for the saved-file log."""
    return (
        f"negotiated_fps={stats.get('negotiated_fps', 0):.2f} "
        f"acquisition_fps={stats.get('acquisition_fps', 0):.2f} "
        f"writer_fps={stats.get('writer_fps', 0):.2f} "
        f"capture_dropped={int(stats.get('capture_dropped', 0))} "
        f"writer_replacements={int(stats.get('encode_replaced', 0))} "
        f"skipped_ids={int(stats.get('skipped_ids', 0))} "
        f"pace_p50_ms={stats.get('pace_p50_ms', 0):.1f}"
    )


class StageLog:
    """Per-stage samples for one recording. Safe to call from the worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, list[float]] = {}
        self.captured = 0
        self.written = 0
        self.capture_dropped = 0
        self.encode_replaced = 0
        self.max_capture_queued = 0
        self.max_writer_queued = 0
        self.last_written_id = -1
        self.skipped_ids = 0

    def summary(self, elapsed_s: float, negotiated_fps: float) -> dict[str, float]:
        """Rates for the log after the recording stops. Does not clear samples."""
        samples = self.snapshot()
        arrival = samples.get("arrival") or []
        pace = samples.get("pace") or []
        elapsed = max(elapsed_s, 0.001)
        if len(arrival) >= 2:
            acquisition = 1000.0 / max(percentile(arrival, 0.50), 0.001)
        else:
            acquisition = self.captured / elapsed
        return {
            "negotiated_fps": float(negotiated_fps),
            "acquisition_fps": acquisition,
            "writer_fps": self.written / elapsed,
            "captured": float(self.captured),
            "written": float(self.written),
            "capture_dropped": float(self.capture_dropped),
            "encode_replaced": float(self.encode_replaced),
            "skipped_ids": float(self.skipped_ids),
            "pace_p50_ms": percentile(pace, 0.50),
        }

    def add(self, name: str, started: float) -> None:
        self.add_value(name, (time.perf_counter() - started) * 1000.0)

    def add_value(self, name: str, value: float) -> None:
        with self._lock:
            bucket = self._samples.setdefault(name, [])
            bucket.append(value)
            if len(bucket) > 4000:
                del bucket[:2000]

    def snapshot(self) -> dict[str, list[float]]:
        with self._lock:
            return {name: list(values) for name, values in self._samples.items()}

    def take(self) -> dict[str, list[float]]:
        with self._lock:
            samples = self._samples
            self._samples = {}
            return samples


def percentile(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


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
        self._sessions: dict | None = None
        self._choice: dict = {}
        self._stages: StageLog | None = None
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
            alpha = self._infer_unlocked(frame, self._fallback_profile())
        full, _small = prepare_alpha(alpha, frame, None, refine=False)
        if getattr(full, "dtype", None) is not None and full.dtype.kind == "u":
            import numpy as np

            return full.astype(np.float32) * np.float32(1.0 / 255.0)
        return full

    def _fallback_profile(self) -> CutProfile:
        if self._sessions:
            provider = next(iter(self._sessions))
            return CutProfile("modnet", provider, False, 0.0)
        return CutProfile("selfie", "opencv-dnn", False, 0.0)

    def infer(self, frame, profile: CutProfile):  # noqa: ANN001, ANN202
        with self._lock:
            self._load()
            return self._infer_unlocked(frame, profile)

    def _infer_unlocked(self, frame, profile: CutProfile):  # noqa: ANN001, ANN202
        if profile.model == "modnet" and self._sessions:
            session = self._sessions.get(profile.provider) or next(iter(self._sessions.values()))
            return _matting_alpha(session, frame)
        if self._net is None:
            raise SegmentationUnavailable(
                "No background model is available. Reinstall VMSS from the repository."
            )
        cv2 = _cv2()
        started = time.perf_counter()
        blob = cv2.dnn.blobFromImage(frame, 1.0 / 255.0, (256, 256), swapRB=True)
        if self._stages is not None:
            self._stages.add("preprocess", started)
        started = time.perf_counter()
        self._net.setInput(blob)
        output = self._net.forward()[0, 0].astype("float32")
        if self._stages is not None:
            self._stages.add("inference", started)
        return output

    def choose(self, frame, mode: str, background: str = "color") -> CutProfile:  # noqa: ANN001
        """Time the models that actually run here, then keep a sustainable one."""
        key = (mode, background, frame.shape[0], frame.shape[1])
        cached = self._choice.get(key)
        if cached is not None:
            return cached
        with self._lock:
            self._load()
            measurements = self._measure_unlocked(frame, background)
        if not measurements:
            raise SegmentationUnavailable(
                "No background model is available. Reinstall VMSS from the repository."
            )
        chosen = pick_profile(measurements, mode)
        self._choice[key] = chosen
        summary = "; ".join(
            f"{item.model}/{item.provider} refine={int(item.refine)} {item.p50_ms:.0f}ms"
            for item in measurements
        )
        detail = (
            f"chose {chosen.model}/{chosen.provider} refine={int(chosen.refine)} "
            f"{chosen.p50_ms:.0f}ms mode={mode}"
        )
        modnet_measured = any(item.model == "modnet" for item in measurements)
        if mode == "high" and modnet_measured and chosen.model != "modnet":
            log(
                "warn",
                "High quality portrait matting is too slow to keep the recording smooth. Using the faster cut.",
                detail,
            )
        elif mode == "high" and chosen.sustained_ms() > _DETAIL_BUDGET_MS - _HEADROOM_MS:
            log(
                "warn",
                "High quality cannot keep a smooth recording on this computer. Using the faster cut.",
                detail,
            )
        elif mode != "performance" and chosen.sustained_ms() > _FRAME_BUDGET_MS - _HEADROOM_MS:
            log(
                "warn",
                "This computer cannot cut every camera frame at 30 fps. Using the fastest cut.",
                detail,
            )
        log("info", "Background cut measured", f"{summary} | {detail}")
        return chosen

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
        intra, cv_threads = _thread_budget()
        _cv2().setNumThreads(cv_threads)
        os.environ.setdefault("OMP_NUM_THREADS", str(intra))
        self._sessions = {}
        self._load_modnet(intra)
        self._load_selfie()
        if not self._sessions and self._net is None:
            raise SegmentationUnavailable(
                "Person segmentation model is missing "
                f"({MODEL_PATH.name}). Reinstall VMSS from the repository."
            )
        self._kind = "ready"

    def _load_modnet(self, intra: int) -> None:
        if not MATTING_PATH.is_file():
            return
        runtime = _import_onnxruntime()
        if runtime is None:
            log(
                "info",
                "Portrait matting is not installed. Using the real-time person mask.",
                "",
            )
            return
        for name in select_providers(list(runtime.get_available_providers())):
            try:
                session = _open_session(runtime, [name], intra)
                active = list(session.get_providers())
                if not active or active[0] != name:
                    used = active[0] if active else "nothing"
                    log(
                        "warn",
                        f"{name} did not run the portrait model.",
                        f"The session used {used}.",
                    )
                    continue
                _warm_matting_session(session)
            except Exception as exc:  # noqa: BLE001
                log(
                    "warn",
                    f"{name} did not run the portrait model.",
                    str(exc) or exc.__class__.__name__,
                )
                continue
            self._sessions[name] = session
            self._session = session
            log("info", "Portrait matting can run.", f"provider={name} threads={intra}")

    def _load_selfie(self) -> None:
        if self._net is not None or not MODEL_PATH.is_file():
            return
        cv2 = _cv2()
        net = cv2.dnn.readNet(str(MODEL_PATH))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._net = net
        log("info", "Real-time person mask is ready.", "opencv-dnn")

    def _measure_unlocked(self, frame, background: str) -> list[CutProfile]:  # noqa: ANN001
        import numpy as np

        runners: list[tuple[str, str]] = []
        if self._net is not None:
            runners.append(("selfie", "opencv-dnn"))
        for name in self._sessions or {}:
            runners.append(("modnet", name))
        found: list[CutProfile] = []
        blank = np.zeros_like(frame)
        for model, provider in runners:
            for refine in (False, True):
                profile = CutProfile(model, provider, refine, 0.0)
                times: list[float] = []
                previous = None
                for _ in range(_MEASURE_PASSES):
                    started = time.perf_counter()
                    alpha = self._infer_unlocked(frame, profile)
                    alpha, previous = prepare_alpha(alpha, frame, previous, refine)
                    if background == "blur":
                        plate = room_blur(frame, alpha, max(14.0, frame.shape[1] / 28.0))
                    else:
                        plate = blank
                    compose_bgr(frame, plate, alpha)
                    times.append((time.perf_counter() - started) * 1000.0)
                samples = times[_MEASURE_WARMUP:]
                found.append(
                    CutProfile(
                        model,
                        provider,
                        refine,
                        percentile(samples, 0.50),
                        percentile(samples, 0.95),
                    )
                )
        return found


_SEGMENTER = _Segmenter()


def ensure_segmenter() -> None:
    _SEGMENTER.ensure()


def reset_segmenter() -> None:
    _SEGMENTER.reset()


@dataclass(frozen=True)
class CutProfile:
    """One measured way to cut a frame. The recording keeps one of these."""

    model: str
    provider: str
    refine: bool
    p50_ms: float
    # Negative means the caller only stored a median. Sustained p95 is what
    # the budget uses once a recording has measured several passes.
    p95_ms: float = -1.0

    def sustained_ms(self) -> float:
        if self.p95_ms < 0:
            return self.p50_ms
        return max(self.p50_ms, self.p95_ms)


def _thread_budget() -> tuple[int, int]:
    """ONNX threads, then OpenCV threads. The two do not share the whole CPU."""
    cpus = os.cpu_count() or 4
    intra = 2 if cpus <= 4 else 4
    opencv_threads = 1 if cpus <= 4 else 2
    return intra, opencv_threads


def pick_profile(measurements: list[CutProfile], mode: str) -> CutProfile:
    """Prefer a sharper cut only while sustained timing still has headroom."""
    if not measurements:
        raise SegmentationUnavailable("No background model could be measured.")
    fastest = min(measurements, key=lambda item: (item.p50_ms, int(item.refine)))
    if mode == "performance":
        return fastest
    budget = _DETAIL_BUDGET_MS if mode == "high" else _FRAME_BUDGET_MS
    limit = budget - _HEADROOM_MS
    within = [item for item in measurements if item.sustained_ms() <= limit]
    if not within:
        return fastest
    return max(within, key=lambda item: (item.model == "modnet", item.refine, -item.p50_ms))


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


def prepare_alpha(alpha, frame, previous, refine: bool):  # noqa: ANN001, ANN202
    """Fit the edge on a small matte, then scale it once to the camera frame.

    The full-size guided filter and the full-size blend were the 0.1.10
    regression: together they left about four new pictures per second.
    Confident pixels keep the network value. Stabilizing happens at the
    small size, so a moved hand is dropped before the matte is enlarged.
    """
    import numpy as np

    cv2 = _cv2()
    height, width = frame.shape[:2]
    long_side = max(height, width, 1)
    if long_side > 320:
        scale = 320.0 / long_side
        small_w = max(32, int(round(width * scale)))
        small_h = max(32, int(round(height * scale)))
    else:
        small_w, small_h = width, height
    src = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    if src.shape[:2] != (small_h, small_w):
        src = cv2.resize(src, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    if refine:
        guide = cv2.cvtColor(
            cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32) * np.float32(1.0 / 255.0)
        guided = np.clip(_guided_filter(guide, src, 2, 0.01), 0.0, 1.0)
        uncertainty = np.clip(1.0 - np.abs(src - 0.5) * 2.0, 0.0, 1.0)
        src = guided * uncertainty + src * (1.0 - uncertainty)
    src = stabilize_matte(src, previous)
    return _coverage(src, width, height), src


def _coverage(src, width: int, height: int):  # noqa: ANN001, ANN202
    """Turn the small float matte into one full-frame uint8 coverage buffer.

    Refinement stays in float at the small size. The full-frame copy is 8-bit
    because the blend already rounds to 8 bits, and a second float frame was
    most of the matte cost. The buffer is reused by this thread.
    """
    import numpy as np

    from .composite import _alpha_u8

    cv2 = _cv2()
    small = _alpha_u8(src)
    if small.shape == (height, width):
        return np.ascontiguousarray(small)
    local = getattr(_COVERAGE, "buf", None)
    if local is None or local.shape != (height, width):
        local = np.empty((height, width), np.uint8)
        _COVERAGE.buf = local
    cv2.resize(small, (width, height), dst=local, interpolation=cv2.INTER_LINEAR)
    return local


_COVERAGE = threading.local()


def compose_bgr(foreground, background, alpha, destination=None):  # noqa: ANN001, ANN202
    """Full-resolution composite in 8-bit. Opaque pixels stay the camera pixel."""
    from .composite import compose_bgr as _compose_bgr

    return _compose_bgr(foreground, background, alpha, destination)


def room_blur(frame, alpha, sigma: float):  # noqa: ANN001, ANN202
    """Blur the room at a low resolution so the person does not tint it."""
    import numpy as np

    cv2 = _cv2()
    if getattr(alpha, "dtype", None) is not None and alpha.dtype.kind == "u":
        alpha = alpha.astype(np.float32) * np.float32(1.0 / 255.0)
    height, width = frame.shape[:2]
    long_side = max(height, width, 1)
    if long_side > 240:
        scale = 240.0 / long_side
        small = (
            max(32, int(round(width * scale))),
            max(32, int(round(height * scale))),
        )
        image = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        small_alpha = cv2.resize(alpha, small, interpolation=cv2.INTER_AREA)
        small_sigma = max(2.0, sigma * scale)
    else:
        image = frame
        small_alpha = alpha
        small_sigma = sigma
    room = np.clip(1.0 - small_alpha, 0.0, 1.0).astype(np.float32)
    numerator = cv2.GaussianBlur(image.astype(np.float32) * room[..., None], (0, 0), small_sigma)
    denominator = cv2.GaussianBlur(room, (0, 0), small_sigma)
    blurred = numerator / np.maximum(denominator[..., None], 1e-3)
    blurred = np.clip(blurred, 0.0, 255.0).astype(np.uint8)
    if blurred.shape[:2] != (height, width):
        blurred = cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)
    return blurred


def paint_frame(frame, effect: CameraEffect, profile: CutProfile, previous, destination=None):  # noqa: ANN001, ANN202
    """Cut and composite `frame` with `profile`. Returns the picture and the small matte."""
    stages = _SEGMENTER._stages
    started = time.perf_counter()
    alpha = _SEGMENTER.infer(frame, profile)
    infer_ms = (time.perf_counter() - started) * 1000.0
    composed = time.perf_counter()
    matte_started = composed
    full, small = prepare_alpha(alpha, frame, previous, profile.refine)
    if stages is not None:
        stages.add("matte", matte_started)
    background_started = time.perf_counter()
    if effect.background == "blur":
        sigma = max(14.0, frame.shape[1] / 28.0)
        background = room_blur(frame, full, sigma)
    else:
        background = _SEGMENTER.background_for(frame, effect)
        if background.shape[:2] != frame.shape[:2]:
            background = _cover(background, frame.shape[1], frame.shape[0])
    if stages is not None:
        stages.add("background", background_started)
    blend_started = time.perf_counter()
    painted = compose_bgr(frame, background, full, destination)
    if stages is not None:
        stages.add("composite", blend_started)
    compose_ms = (time.perf_counter() - composed) * 1000.0
    return painted, small, infer_ms, compose_ms


def blend(frame, mask, effect: CameraEffect):  # noqa: ANN001, ANN202
    """Composite `frame` over a new background. `mask` is 0..1, person = high."""
    import numpy as np

    alpha = np.clip(mask, 0.0, 1.0).astype(np.float32)
    if alpha.shape[:2] != frame.shape[:2]:
        cv2 = _cv2()
        alpha = cv2.resize(alpha, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
    if effect.background == "blur":
        sigma = max(14.0, frame.shape[1] / 28.0)
        background = room_blur(frame, alpha, sigma)
    else:
        background = _SEGMENTER.background_for(frame, effect)
        if background.shape[:2] != frame.shape[:2]:
            background = _cover(background, frame.shape[1], frame.shape[0])
    return compose_bgr(frame, background, alpha).copy()


def composite_frame(frame, effect: CameraEffect):  # noqa: ANN001, ANN202
    if not effect.needs_segmentation:
        return frame
    profile = _SEGMENTER.choose(frame, effect.quality, effect.background)
    painted, _small, _infer_ms, _compose_ms = paint_frame(frame, effect, profile, None)
    return painted.copy()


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
        self._last_write_mono: float | None = None
        self._negotiated_fps = 0.0
        self.delivery: dict[str, float] | None = None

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
        segment = None
        stages = StageLog()
        flush = {"array": None}
        run_started = time.monotonic()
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
            self._negotiated_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            log(
                "info",
                "Camera opened for the background",
                f"asked={width}x{height} actual={actual_w}x{actual_h} "
                f"fps={self._negotiated_fps:.2f} format={fourcc_name!r}",
            )
            # Measure the cut before anything is waiting on this pipe. Doing
            # it on the first recorded frame made that frame's capture time
            # the origin, and every later frame then waited out the same gap.
            chosen = None
            if effect.needs_segmentation:
                warmup_ok, warmup = cap.read()
                if warmup_ok and warmup is not None:
                    try:
                        chosen = _SEGMENTER.choose(
                            warmup, effect.quality, effect.background
                        )
                    except SegmentationUnavailable as exc:
                        self._error = str(exc)
                        self._ready.set()
                        return
            self._ready.set()
            from .composite import native_load_error, using_native

            if using_native():
                log("info", "Portable blender loaded.", "blend.so")
            else:
                log("warn", "Portable blender is unavailable.", native_load_error())
            _SEGMENTER._stages = stages
            slot: dict = {"item": None, "dropped": 0}
            slot_lock = threading.Lock()
            slot_ready = threading.Event()

            def _capture() -> None:
                frame_id = 0
                previous_ns = None
                while not self._stop.is_set():
                    started = time.perf_counter()
                    ok, frame = cap.read()
                    stages.add("camera_read", started)
                    if not ok or frame is None:
                        time.sleep(0.02)
                        continue
                    if frame.shape[1] != actual_w or frame.shape[0] != actual_h:
                        frame = cv2.resize(frame, (actual_w, actual_h))
                    now_ns = time.monotonic_ns()
                    if previous_ns is not None:
                        stages.add_value("arrival", (now_ns - previous_ns) / 1_000_000)
                    previous_ns = now_ns
                    item = (frame_id, now_ns, frame)
                    frame_id += 1
                    with slot_lock:
                        if slot["item"] is not None:
                            slot["dropped"] += 1
                            stages.capture_dropped += 1
                        slot["item"] = item
                        stages.max_capture_queued = max(stages.max_capture_queued, 1)
                        slot_ready.set()
                    stages.captured += 1

            capture = threading.Thread(target=_capture, name="vmss-camera-capture", daemon=True)
            capture.start()
            # Two pictures. The writer owns one while it is on the pipe.
            # Segmentation reuses the other, or the queued one if the writer
            # has not taken it yet. The queue never holds more than one frame.
            import numpy as np

            buffers = {"pair": None}
            holding = {"array": None}
            outgoing: dict = {"array": None, "meta": None, "replaced": 0}
            outgoing_lock = threading.Lock()
            outgoing_ready = threading.Event()
            profile_box: dict = {"profile": chosen}

            def _borrow():
                with outgoing_lock:
                    for candidate in buffers["pair"]:
                        if candidate is not outgoing["array"] and candidate is not holding["array"]:
                            return candidate
                    queued = outgoing["array"]
                    outgoing["array"] = None
                    outgoing["meta"] = None
                    outgoing["replaced"] += 1
                    stages.encode_replaced += 1
                    outgoing_ready.clear()
                    return queued

            def _segment() -> None:
                previous = None
                failures = 0
                while not self._stop.is_set():
                    waited = time.perf_counter()
                    if not slot_ready.wait(0.2):
                        continue
                    stages.add("segment_wait", waited)
                    with slot_lock:
                        item = slot["item"]
                        dropped_now = slot["dropped"]
                        slot["item"] = None
                        slot["dropped"] = 0
                        slot_ready.clear()
                    if item is None:
                        continue
                    frame_id, timestamp_ns, frame = item
                    try:
                        profile = profile_box["profile"]
                        if profile is None:
                            profile = _SEGMENTER.choose(frame, effect.quality, effect.background)
                            profile_box["profile"] = profile
                        if buffers["pair"] is None:
                            buffers["pair"] = [
                                np.empty(frame.shape, np.uint8),
                                np.empty(frame.shape, np.uint8),
                            ]
                        destination = _borrow()
                        _painted, previous, infer_ms, compose_ms = paint_frame(
                            frame, effect, profile, previous, destination
                        )
                        fatal = False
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
                        if buffers["pair"] is None:
                            buffers["pair"] = [
                                np.empty(frame.shape, np.uint8),
                                np.empty(frame.shape, np.uint8),
                            ]
                        destination = _borrow()
                        privacy = privacy_frame(frame.shape, effect)
                        destination[:] = privacy
                        infer_ms = 0.0
                        compose_ms = 0.0
                        fatal = True
                    failures = 0
                    with outgoing_lock:
                        if outgoing["array"] is not None:
                            outgoing["replaced"] += 1
                            stages.encode_replaced += 1
                        outgoing["array"] = destination
                        outgoing["meta"] = (
                            frame_id,
                            timestamp_ns,
                            infer_ms,
                            compose_ms,
                            dropped_now,
                            fatal,
                        )
                        stages.max_writer_queued = max(stages.max_writer_queued, 1)
                        outgoing_ready.set()
                    if fatal:
                        break

            segment = threading.Thread(target=_segment, name="vmss-camera-segment", daemon=True)
            segment.start()
            run_started = time.monotonic()
            last_log = run_started
            while not self._stop.is_set():
                waited = time.perf_counter()
                if not outgoing_ready.wait(0.2):
                    continue
                stages.add("writer_wait", waited)
                with outgoing_lock:
                    array = outgoing["array"]
                    meta = outgoing["meta"]
                    outgoing["array"] = None
                    outgoing["meta"] = None
                    outgoing["replaced"] = 0
                    holding["array"] = array
                    outgoing_ready.clear()
                if array is None or meta is None:
                    holding["array"] = None
                    continue
                frame_id, timestamp_ns, infer_ms, compose_ms, _dropped_now, fatal = meta
                if not fatal:
                    paced = time.perf_counter()
                    self._pace(timestamp_ns)
                    stages.add("pace", paced)
                pipe_started = time.perf_counter()
                wrote = self._write_all(array)
                stages.add("pipe", pipe_started)
                holding["array"] = None
                if not wrote:
                    break
                flush["array"] = array
                if fatal:
                    break
                stages.skipped_ids += skipped_frames(stages.last_written_id, frame_id)
                stages.last_written_id = frame_id
                stages.written += 1
                stages.add_value("infer_total", infer_ms)
                stages.add_value("compose_total", compose_ms)
                now = time.monotonic()
                if now - last_log >= 5.0:
                    self._log_stages(stages, profile_box["profile"], now - last_log)
                    last_log = now
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc) or exc.__class__.__name__
        finally:
            self._ready.set()
            self._stop.set()
            if segment is not None:
                segment.join(timeout=1.0)
            if capture is not None:
                capture.join(timeout=1.0)
            # FFmpeg 4.4 drops the last passthrough frame because its duration
            # is only known when another frame arrives. Repeat it once. On this
            # version that trailer is the frame that is discarded.
            trailer = flush["array"]
            if trailer is not None and self._write_fd is not None:
                self._write_all(trailer, finish=True)
            if cap is not None:
                cap.release()
            self._close_write()
            _SEGMENTER._stages = None
            if stages.written or stages.captured:
                self.delivery = stages.summary(
                    time.monotonic() - run_started, self._negotiated_fps
                )
                self._log_stages(stages, None, None)

    def _log_stages(self, stages: StageLog, profile: CutProfile | None, elapsed: float | None) -> None:
        samples = stages.take()
        window = len(samples.get("pipe") or [])
        parts = []
        for name in (
            "arrival",
            "camera_read",
            "segment_wait",
            "preprocess",
            "inference",
            "matte",
            "background",
            "composite",
            "writer_wait",
            "pace",
            "pipe",
            "infer_total",
            "compose_total",
        ):
            values = samples.get(name)
            if not values:
                continue
            parts.append(
                f"{name}={percentile(values, 0.5):.1f}/{percentile(values, 0.95):.1f}/{percentile(values, 0.99):.1f}"
            )
        rate = ""
        if elapsed and window:
            rate = f"written_fps={window / elapsed:.1f} "
        log(
            "info",
            "Background timing",
            (
                f"{rate}captured={stages.captured} written_id={stages.last_written_id} "
                f"capture_dropped={stages.capture_dropped} encode_replaced={stages.encode_replaced} "
                f"skipped_ids={stages.skipped_ids} "
                f"queue_capture={stages.max_capture_queued} queue_writer={stages.max_writer_queued} "
                f"model={profile.model if profile else '-'} "
                f"provider={profile.provider if profile else '-'} "
                + " ".join(parts)
            ),
        )

    def _pace(self, timestamp_ns: int) -> None:
        """Write a frame that has already been captured, one tick after the last.

        ``timestamp_ns`` is the monotonic capture time. A frame whose capture
        is already in the past is written now. A startup stall is not added
        to the frames that follow.
        """
        captured = timestamp_ns / 1_000_000_000
        while not self._stop.is_set():
            now = time.monotonic()
            due = pace_due(now, captured, self._last_write_mono, _TICK_S)
            if due <= now + 0.0005:
                break
            time.sleep(min(0.001, due - now))
        self._last_write_mono = time.monotonic()

    def _write_all(self, payload, finish: bool = False) -> bool:  # noqa: ANN001
        fd = self._write_fd
        if fd is None:
            return False
        view = memoryview(payload).cast("B")
        started = False
        while len(view):
            if self._stop.is_set() and not finish and not started:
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
            started = True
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
    # One driver buffer made 1080p MJPEG miss the next camera frame: read()
    # then blocked for two frame times while CAP_PROP_FPS still said 30.
    # Four buffers are requested so the sensor can keep its rate. That
    # request has not been confirmed on a physical webcam. The app still
    # publishes only the newest frame. FPS is set again because changing
    # the queue restarts the stream on some drivers.
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    except Exception:  # noqa: BLE001
        pass
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap
