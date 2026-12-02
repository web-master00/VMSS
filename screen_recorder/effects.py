"""Camera look options and the FFmpeg filters that paint them."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

TINTS = ("none", "warm", "cool", "mono")
BACKGROUNDS = ("off", "blur", "color", "image")
DEFAULT_BACKGROUND_COLOR = "#241430"
LOOK_PATH = Path.home() / ".local" / "share" / "vmss" / "camera-look.json"
BACKGROUND_DIR = Path.home() / ".local" / "share" / "vmss" / "backgrounds"

_TINT_FILTERS = {
    "warm": "colorbalance=rs=0.10:gs=0.03:bs=-0.12:rm=0.05:bm=-0.05",
    "cool": "colorbalance=rs=-0.08:gs=0.02:bs=0.12:rm=-0.04:bm=0.06",
    "mono": "hue=s=0",
}


def camera_capture_size(include_screen: bool) -> tuple[int, int]:
    """Native camera size before the picture-in-picture scale.

    These cameras only expose 30 fps MJPEG modes. Asking for 25 fps makes
    FFmpeg's probe hang, so the capture size stays on a known 30 fps mode.
    """
    return (640, 360) if include_screen else (1280, 720)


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
    """Whole-camera styling plus an optional segmented background."""

    blur: bool = False
    tint: str = "none"
    frame: bool = False
    rounded: bool = False
    background: str = "off"
    background_color: str = DEFAULT_BACKGROUND_COLOR
    background_image: str | None = None

    @classmethod
    def from_payload(cls, payload: dict) -> CameraEffect:
        color = str(payload.get("background_color") or DEFAULT_BACKGROUND_COLOR).strip()
        if not _hex_color(color):
            color = DEFAULT_BACKGROUND_COLOR
        image = str(payload.get("background_image") or "").strip()
        return cls(
            blur=_flag(payload, "camera_blur"),
            tint=_choice(payload, "camera_tint", TINTS, "none"),
            frame=_flag(payload, "camera_frame"),
            rounded=_flag(payload, "camera_rounded"),
            background=_choice(payload, "background", BACKGROUNDS, "off"),
            background_color=color,
            background_image=image or None,
        )

    @property
    def needs_segmentation(self) -> bool:
        return self.background != "off"

    @property
    def affects_picture(self) -> bool:
        return self.needs_segmentation or self.blur or self.tint != "none" or self.frame or self.rounded

    def validate(self) -> None:
        if self.background == "image":
            path = Path(self.background_image) if self.background_image else None
            if path is None or not path.is_file():
                raise RuntimeError("Choose a background image before recording.")

    def describe(self) -> str:
        parts: list[str] = []
        if self.blur:
            parts.append("blur")
        if self.tint != "none":
            parts.append(self.tint)
        if self.frame:
            parts.append("frame")
        if self.rounded:
            parts.append("rounded")
        if self.background == "blur":
            parts.append("room-blur")
        elif self.background == "color":
            parts.append("room-color")
        elif self.background == "image":
            parts.append("room-image")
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
        "camera_blur": effect.blur,
        "camera_tint": effect.tint,
        "camera_frame": effect.frame,
        "camera_rounded": effect.rounded,
        "background": effect.background,
        "background_color": effect.background_color,
        "background_image": effect.background_image or "",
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
        "camera_blur": effect.blur,
        "camera_tint": effect.tint,
        "camera_frame": effect.frame,
        "camera_rounded": effect.rounded,
        "background": effect.background,
        "background_color": effect.background_color,
        "background_image": effect.background_image or "",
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
    steps = [f"[{camera_index}:v]fps={fps}"]
    steps.extend(_style_steps(effect, pip))
    pixel_format = "yuva420p" if effect.rounded else "yuv420p"
    steps.append(f"format={pixel_format}[{output_label}]")
    return ",".join(steps)


def preview_filter(effect: CameraEffect, width: int, height: int) -> str:
    """Same look, for one preview frame. Empty when the frame needs no styling.

    The preview image is already the camera frame, so the picture-in-picture
    scale is left off. Rounded corners are emitted as RGBA so a PNG can keep
    the transparent corners.
    """
    if not (effect.blur or effect.tint != "none" or effect.frame or effect.rounded):
        return ""
    steps = _style_steps(effect, (width, height))
    steps = [step for step in steps if not step.startswith("scale=") and not step.startswith("pad=")]
    if effect.rounded:
        steps.append("format=rgba")
    return ",".join(steps)


def _style_steps(effect: CameraEffect, pip: tuple[int, int] | None) -> list[str]:
    steps: list[str] = []
    if effect.blur:
        steps.append("gblur=sigma=10")
    tint = _TINT_FILTERS.get(effect.tint)
    if tint:
        steps.append(tint)
    if pip is not None:
        width, height = pip
        steps.append(f"scale={width}:{height}:force_original_aspect_ratio=decrease")
        steps.append(f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
        radius = max(12, min(width, height) // 6)
    else:
        radius = 48
    if effect.frame:
        steps.append("drawbox=x=0:y=0:w=iw:h=ih:color=white@0.92:t=6")
    if effect.rounded:
        steps.append("format=yuva420p")
        steps.append(rounded_geq(radius))
    return steps
