"""Background options, output shape, and the FFmpeg filters that paint them."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

SHAPES = ("full", "landscape", "reel", "square", "round")
BACKGROUNDS = ("off", "blur", "color", "image")
QUALITIES = ("auto", "performance", "high")
DEFAULT_BACKGROUND_COLOR = "#241430"
LOOK_PATH = Path.home() / ".local" / "share" / "vmss" / "camera-look.json"
BACKGROUND_DIR = Path.home() / ".local" / "share" / "vmss" / "backgrounds"


def camera_capture_size(include_screen: bool, device: str | None = None) -> tuple[int, int]:
    """Camera size before a picture-in-picture scale.

    Screen recordings keep a small 640x360 camera. A camera-only recording
    uses the camera's sharpest 30 fps MJPEG mode, and the file keeps that
    size instead of being stretched to the monitor. The probe stays at 30 fps
    because these cameras reject other rates.
    """
    if include_screen:
        return (640, 360)
    from .devices import best_mjpeg_mode

    return best_mjpeg_mode(device) or (1280, 720)


def _flag(payload: dict, key: str) -> bool:
    value = payload.get(key, False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _choice(payload: dict, key: str, allowed: tuple[str, ...], default: str) -> str:
    value = str(payload.get(key, default) or default).strip().lower()
    return value if value in allowed else default


@dataclass
class CameraEffect:
    """Output shape plus an optional segmented camera background."""

    shape: str = "full"
    rounded: bool = False
    background: str = "off"
    background_color: str = DEFAULT_BACKGROUND_COLOR
    background_image: str | None = None
    quality: str = "auto"

    @classmethod
    def from_payload(cls, payload: dict) -> CameraEffect:
        color = str(payload.get("background_color") or DEFAULT_BACKGROUND_COLOR).strip()
        if not _hex_color(color):
            color = DEFAULT_BACKGROUND_COLOR
        image = str(payload.get("background_image") or "").strip()
        return cls(
            shape=_choice(payload, "shape", SHAPES, "full"),
            rounded=_flag(payload, "rounded"),
            background=_choice(payload, "background", BACKGROUNDS, "off"),
            background_color=color,
            background_image=image or None,
            quality=_choice(payload, "quality", QUALITIES, "auto"),
        )

    @property
    def needs_segmentation(self) -> bool:
        return self.background != "off"

    @property
    def affects_picture(self) -> bool:
        return self.needs_segmentation

    def validate(self) -> None:
        if self.background == "image":
            path = Path(self.background_image) if self.background_image else None
            if path is None or not path.is_file():
                raise RuntimeError("Choose a background image before recording.")

    def describe(self) -> str:
        parts: list[str] = []
        if self.shape != "full":
            parts.append(self.shape)
        if self.rounded and self.shape != "round":
            parts.append("rounded")
        if self.background == "blur":
            parts.append("room-blur")
        elif self.background == "color":
            parts.append("room-color")
        elif self.background == "image":
            parts.append("room-image")
        if self.needs_segmentation:
            parts.append(self.quality)
        return ", ".join(parts) if parts else "plain"

    def bgr(self) -> tuple[int, int, int]:
        color = self.background_color[1:]
        red = int(color[0:2], 16)
        green = int(color[2:4], 16)
        blue = int(color[4:6], 16)
        return blue, green, red


def remember_background_image(source: Path, folder: Path = BACKGROUND_DIR) -> Path:
    """Copy a chosen picture into VMSS's own folder and return that copy."""
    if not source.is_file():
        raise RuntimeError("Choose a background image before recording.")
    folder.mkdir(parents=True, exist_ok=True)
    suffix = source.suffix.lower() if source.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} else ".png"
    destination = folder / f"background{suffix}"
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)
    return destination


def save_look(effect: CameraEffect, path: Path = LOOK_PATH) -> None:
    payload = {
        "shape": effect.shape,
        "rounded": effect.rounded,
        "background": effect.background,
        "background_color": effect.background_color,
        "background_image": effect.background_image or "",
        "quality": effect.quality,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_saved_look(path: Path = LOOK_PATH) -> dict:
    """Return the last camera look. A missing image is not treated as selected."""
    blank = CameraEffect()
    if not path.is_file():
        return _look_payload(blank)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return _look_payload(blank)
    if not isinstance(raw, dict):
        return _look_payload(blank)
    effect = CameraEffect.from_payload(raw)
    image = Path(effect.background_image) if effect.background_image else None
    if effect.background == "image" and (image is None or not image.is_file()):
        effect.background = "off"
        effect.background_image = None
    return _look_payload(effect)


def _look_payload(effect: CameraEffect) -> dict:
    return {
        "shape": effect.shape,
        "rounded": effect.rounded,
        "background": effect.background,
        "background_color": effect.background_color,
        "background_image": effect.background_image or "",
        "quality": effect.quality,
    }


def _hex_color(value: str) -> bool:
    if len(value) != 7 or not value.startswith("#"):
        return False
    try:
        int(value[1:], 16)
    except ValueError:
        return False
    return True


def rounded_geq(radius: int) -> str:
    """Alpha mask that keeps a rounded rectangle. Commas are escaped for filter_complex."""
    radius = max(4, int(radius))
    alpha = (
        f"if(gt(abs(W/2-X)\\,W/2-{radius})*gt(abs(H/2-Y)\\,H/2-{radius})\\,"
        f"if(lte(hypot(abs(W/2-X)-(W/2-{radius})\\,abs(H/2-Y)-(H/2-{radius}))\\,{radius})\\,255\\,0)\\,255)"
    )
    return f"geq=lum='p(X\\,Y)':cb='p(X\\,Y)':cr='p(X\\,Y)':a='{alpha}'"


def camera_filter(
    effect: CameraEffect,
    camera_index: int,
    fps: int,
    output_label: str,
    *,
    pip: tuple[int, int] | None,
) -> str:
    """FFmpeg chain from the camera input to a labeled stream."""
    del effect
    steps = [f"[{camera_index}:v]fps={fps}"]
    if pip is not None:
        width, height = pip
        steps.append(f"scale={width}:{height}:force_original_aspect_ratio=decrease")
        steps.append(f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
    steps.append(f"format=yuv420p[{output_label}]")
    return ",".join(steps)


def preview_filter(effect: CameraEffect, width: int, height: int) -> str:
    """Kept for the preview path. Shape is applied to the finished recording."""
    del effect, width, height
    return ""


def _even(value: float) -> int:
    rounded = int(round(value))
    if rounded % 2:
        rounded -= 1
    return max(2, rounded)


def frame_size(width: int, height: int, shape: str) -> tuple[int, int]:
    """Largest even frame of `shape` that fits inside the captured picture."""
    width = _even(width)
    height = _even(height)
    if shape == "landscape":
        return _fit_ratio(width, height, 16, 9)
    if shape == "reel":
        return _fit_ratio(width, height, 9, 16)
    if shape in {"square", "round"}:
        side = min(width, height)
        return side, side
    return width, height


def _fit_ratio(width: int, height: int, ratio_w: int, ratio_h: int) -> tuple[int, int]:
    if width * ratio_h >= height * ratio_w:
        out_h = height
        out_w = _even(out_h * ratio_w / ratio_h)
    else:
        out_w = width
        out_h = _even(out_w * ratio_h / ratio_w)
    return min(out_w, width), min(out_h, height)


def output_shape_chain(
    effect: CameraEffect,
    width: int,
    height: int,
    fps: int,
    source: str = "vsrc",
) -> str | None:
    """Crop `[source]` into `[vout]`. None when the recording stays full-frame.

    Round is a circle. Rounded corners soften the other shapes. The area
    outside the shape is black, so a normal video file can play it.
    """
    out_w, out_h = frame_size(width, height, effect.shape)
    same = (out_w, out_h) == (_even(width), _even(height))
    mask = effect.shape == "round" or (effect.rounded and effect.shape != "round")
    if same and not mask:
        return None
    crop = f"crop={out_w}:{out_h}:(iw-{out_w})/2:(ih-{out_h})/2"
    if not mask:
        return f"[{source}]{crop}[vout]"
    radius = min(out_w, out_h) // 2 if effect.shape == "round" else max(16, min(out_w, out_h) // 10)
    return (
        f"[{source}]{crop},format=yuva420p,{rounded_geq(radius)}[cut];"
        f"color=c=black:s={out_w}x{out_h}:r={fps},format=yuv420p[mat];"
        f"[mat][cut]overlay=0:0:format=auto,format=yuv420p[vout]"
    )
