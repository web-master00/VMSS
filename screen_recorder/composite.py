"""Full-resolution background blend.

The fast path is a small C function built with portable compiler flags and
shipped inside the package. OpenCV remains the fallback when that library is
absent or fails to load. Either path uses the same rounding.
"""

from __future__ import annotations

import ctypes
import subprocess
import threading
from pathlib import Path

import numpy as np

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_LIBRARY_PATH = _NATIVE_DIR / "blend.so"
_LOCK = threading.Lock()
_LIBRARY = None
_LOAD_ATTEMPTED = False
_LOAD_ERROR = ""
_LOCAL = threading.local()


class BlendError(ValueError):
    """The frames cannot be composited."""


def using_native() -> bool:
    return _load() is not None


def native_load_error() -> str:
    """Why the portable library did not load. Empty when it is in use."""
    _load()
    return _LOAD_ERROR


def build_native(compiler: str = "gcc") -> Path:
    """Compile the portable blender next to its source. Used by packaging and tests."""
    source = _NATIVE_DIR / "blend.c"
    if not source.is_file():
        raise FileNotFoundError(str(source))
    _NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        "-O3",
        "-fPIC",
        "-shared",
        "-o",
        str(_LIBRARY_PATH),
        str(source),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "compile failed").strip()
        raise RuntimeError(detail)
    _reset_library()
    return _LIBRARY_PATH


def compose_bgr(foreground, background, alpha, destination=None):  # noqa: ANN001
    """Blend BGR frames.

    A float matte is 0..1, person = high. A uint8 matte is coverage 0..255
    and is blended without being expanded back to float. `destination`, when
    given, receives the picture so the caller can hand that buffer to the
    encoder without another copy.
    """
    fg, bg, matte = _prepare(foreground, background, alpha)
    library = _load()
    out = destination if destination is not None else _output_buffer(fg.shape)
    if destination is not None and (out.shape != fg.shape or out.dtype != np.uint8 or not out.flags.c_contiguous):
        raise BlendError("The output buffer must be a contiguous uint8 frame of the same size.")
    if library is None:
        floated = matte.astype(np.float32) * np.float32(1.0 / 255.0) if matte.dtype == np.uint8 else matte
        _opencv_blend(fg, bg, floated, out)
        return out
    if matte.dtype == np.uint8:
        status = library.blend_bgr_u8(
            fg.ctypes.data_as(ctypes.c_void_p),
            int(fg.strides[0]),
            bg.ctypes.data_as(ctypes.c_void_p),
            int(bg.strides[0]),
            matte.ctypes.data_as(ctypes.c_void_p),
            int(matte.strides[0]),
            out.ctypes.data_as(ctypes.c_void_p),
            int(out.strides[0]),
            int(fg.shape[1]),
            int(fg.shape[0]),
        )
    else:
        status = library.blend_bgr_f32(
            fg.ctypes.data_as(ctypes.c_void_p),
            int(fg.strides[0]),
            bg.ctypes.data_as(ctypes.c_void_p),
            int(bg.strides[0]),
            matte.ctypes.data_as(ctypes.c_void_p),
            int(matte.strides[0] // matte.itemsize),
            out.ctypes.data_as(ctypes.c_void_p),
            int(out.strides[0]),
            int(fg.shape[1]),
            int(fg.shape[0]),
        )
    if status != 0:
        raise BlendError("The native blender rejected the frame.")
    # The buffer is reused on the next call from this thread. Callers that
    # keep the picture copy it. The recorder copies it into the encoder
    # immediately, so the hot path does not allocate a second frame.
    return out


def _prepare(foreground, background, alpha):  # noqa: ANN001
    fg = np.asarray(foreground)
    bg = np.asarray(background)
    coverage = np.asarray(alpha)
    if coverage.dtype == np.uint8:
        matte = coverage
    else:
        matte = np.asarray(alpha, dtype=np.float32)
    if fg.ndim != 3 or fg.shape[2] != 3 or fg.dtype != np.uint8:
        raise BlendError("The camera frame must be a uint8 BGR image.")
    if bg.shape != fg.shape or bg.dtype != np.uint8:
        raise BlendError("The background must match the camera frame.")
    if matte.shape[:2] != fg.shape[:2] or matte.ndim not in (2, 3):
        raise BlendError("The matte must match the camera frame.")
    if matte.ndim == 3:
        if matte.shape[2] != 1:
            raise BlendError("The matte must be a single channel.")
        matte = matte[:, :, 0]
    if fg.size == 0:
        raise BlendError("The frame is empty.")
    if not fg.flags.c_contiguous or any(stride < 0 for stride in fg.strides):
        fg = np.ascontiguousarray(fg)
    if not bg.flags.c_contiguous or any(stride < 0 for stride in bg.strides):
        bg = np.ascontiguousarray(bg)
    if not matte.flags.c_contiguous or any(stride < 0 for stride in matte.strides):
        matte = np.ascontiguousarray(matte)
    return fg, bg, matte


def _output_buffer(shape: tuple[int, ...]) -> np.ndarray:
    cached = getattr(_LOCAL, "output", None)
    if cached is None or cached.shape != shape:
        cached = np.empty(shape, dtype=np.uint8)
        _LOCAL.output = cached
    return cached


def _alpha_u8(matte: np.ndarray) -> np.ndarray:
    """Match the C conversion: float32, half rounds away from zero."""
    values = np.asarray(matte, dtype=np.float32)
    scaled = np.floor(values * np.float32(255.0) + np.float32(0.5))
    scaled = np.where(values <= 0.0, 0.0, np.where(values >= 1.0, 255.0, scaled))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _reference_blend(fg, bg, matte, out):  # noqa: ANN001
    if matte.dtype == np.uint8:
        scale = matte.astype(np.uint16)
    else:
        scale = _alpha_u8(matte).astype(np.uint16)
    inverse = np.uint16(255) - scale
    mixed = fg.astype(np.uint16) * scale[..., None] + bg.astype(np.uint16) * inverse[..., None]
    out[:] = ((mixed + np.uint16(127)) // np.uint16(255)).astype(np.uint8)


def _opencv_blend(fg, bg, matte, out):  # noqa: ANN001
    """The previous production composite, kept for the speed comparison."""
    import cv2

    coverage = np.clip(np.rint(matte * 255.0), 0, 255).astype(np.uint8)
    color = cv2.cvtColor(coverage, cv2.COLOR_GRAY2BGR)
    person = cv2.multiply(fg, color, scale=1.0 / 255.0)
    room = cv2.multiply(bg, cv2.bitwise_not(color), scale=1.0 / 255.0)
    cv2.add(person, room, dst=out)


def _bind(library, name: str) -> None:
    fn = getattr(library, name)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int


def _load():
    global _LIBRARY, _LOAD_ATTEMPTED, _LOAD_ERROR
    with _LOCK:
        if _LOAD_ATTEMPTED:
            return _LIBRARY
        _LOAD_ATTEMPTED = True
        _LOAD_ERROR = ""
        if not _LIBRARY_PATH.is_file():
            _LOAD_ERROR = f"{_LIBRARY_PATH} is not installed. Using the OpenCV blend."
            return None
        try:
            library = ctypes.CDLL(str(_LIBRARY_PATH))
        except OSError as exc:
            _LOAD_ERROR = f"{_LIBRARY_PATH} did not load ({exc}). Using the OpenCV blend."
            return None
        try:
            _bind(library, "blend_bgr_f32")
            _bind(library, "blend_bgr_u8")
        except AttributeError as exc:
            _LOAD_ERROR = f"{_LIBRARY_PATH} is missing a blend entry ({exc}). Using the OpenCV blend."
            return None
        _LIBRARY = library
        return _LIBRARY


def _reset_library() -> None:
    global _LIBRARY, _LOAD_ATTEMPTED, _LOAD_ERROR
    with _LOCK:
        _LIBRARY = None
        _LOAD_ATTEMPTED = False
        _LOAD_ERROR = ""
