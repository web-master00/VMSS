"""Estimate how long a recording can fit on disk (iPhone-style)."""

from __future__ import annotations

import os
from pathlib import Path

from .devices import screen_size

# Leave headroom so the OS and other apps do not run out suddenly.
RESERVE_BYTES = 512 * 1024 * 1024

# Conservative average bitrate for 1080p screen + AAC (bits/sec).
# Real CRF encodes vary; overestimate so available time is a safe ceiling.
BASE_BITS_PER_SEC = 5_200_000
BASE_PIXELS = 1920 * 1080


def _ensure_dir(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.exists() and path.is_file():
        return path.parent
    path.mkdir(parents=True, exist_ok=True)
    return path


def estimate_bitrate_bps(width: int | None = None, height: int | None = None) -> int:
    if width is None or height is None:
        width, height = screen_size()
    scale = max(0.35, (width * height) / BASE_PIXELS)
    return int(BASE_BITS_PER_SEC * scale)


def recording_budget(output_dir: str | Path) -> dict:
    """Return free space and max recordable seconds for the output volume."""
    folder = _ensure_dir(Path(output_dir))
    usage = os.statvfs(folder)
    free_bytes = usage.f_bavail * usage.f_frsize
    usable = max(0, free_bytes - RESERVE_BYTES)

    width, height = screen_size()
    bits_per_sec = estimate_bitrate_bps(width, height)
    bytes_per_sec = max(1, bits_per_sec // 8)
    max_seconds = int(usable // bytes_per_sec) if usable > 0 else 0

    return {
        "output_dir": str(folder),
        "free_bytes": free_bytes,
        "usable_bytes": usable,
        "reserve_bytes": RESERVE_BYTES,
        "bytes_per_sec": bytes_per_sec,
        "bits_per_sec": bits_per_sec,
        "max_seconds": max_seconds,
        "free_label": _format_bytes(free_bytes),
        "max_label": _format_duration(max_seconds),
    }


def _format_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(n)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit in ("B", "KB"):
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def _format_duration(seconds: int) -> str:
    if seconds <= 0:
        return "0:00"
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h >= 24:
        days = h // 24
        rh = h % 24
        return f"{days}d {rh}h {m:02d}m"
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"
