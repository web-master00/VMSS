"""Persistent, per-capture-configuration A/V sync calibration."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

CALIBRATION_PATH = Path.home() / ".local" / "share" / "vmss" / "sync-calibrations.json"
SCHEMA_VERSION = 1


def _camera_identity(device: str | None) -> dict[str, str]:
    """Return stable V4L2 metadata when the driver exposes it."""
    fallback = {"device": device or "none"}
    if not device:
        return fallback
    try:
        output = subprocess.check_output(
            ["v4l2-ctl", "--device", device, "-D"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return fallback

    fields: dict[str, str] = {}
    labels = {
        "Driver name": "driver",
        "Card type": "card",
        "Bus info": "bus_info",
    }
    for line in output.splitlines():
        for label, key in labels.items():
            if line.strip().startswith(f"{label} :") or line.strip().startswith(f"{label}:"):
                fields[key] = line.split(":", 1)[1].strip()
    return fields or fallback


def profile_for(
    *,
    camera_device: str | None,
    mic_device: str | None,
    include_camera: bool,
    include_system: bool,
    include_screen: bool,
) -> dict[str, Any]:
    """Build a semantic identity for a calibration, not an ffmpeg command."""
    capture_size = "640x360" if include_screen else "1280x720"
    identity: dict[str, Any] = {
        "camera": _camera_identity(camera_device) if include_camera else {"device": "none"},
        "capture_mode": {
            "size": capture_size if include_camera else "none",
            "fps": 30 if include_camera else 0,
            "pixel_format": "mjpeg" if include_camera else "none",
        },
        "microphone": mic_device or "none",
        "audio_backend": "pulse",
        "system_audio": bool(include_system),
        "video_encoder": "libx264",
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return {
        "key": hashlib.sha256(encoded).hexdigest()[:24],
        "identity": identity,
        "diagnostics": {
            "camera_path": camera_device or "none",
            "kernel": os.uname().release,
        },
    }


def _load() -> dict[str, Any]:
    try:
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": SCHEMA_VERSION, "profiles": {}}
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        return {"version": SCHEMA_VERSION, "profiles": {}}
    return data


def lookup(profile: dict[str, Any]) -> dict[str, Any] | None:
    item = _load()["profiles"].get(profile["key"])
    return item if isinstance(item, dict) else None


def save(profile: dict[str, Any], audio_advance_ms: int) -> dict[str, Any]:
    """Save a user-confirmed semantic correction (positive means advance audio)."""
    data = _load()
    item = {
        "identity": profile["identity"],
        "diagnostics": profile["diagnostics"],
        "audio_advance_ms": int(audio_advance_ms),
    }
    data["version"] = SCHEMA_VERSION
    data["profiles"][profile["key"]] = item
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = CALIBRATION_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(CALIBRATION_PATH)
    return item


def remove(profile: dict[str, Any]) -> bool:
    data = _load()
    if profile["key"] not in data["profiles"]:
        return False
    del data["profiles"][profile["key"]]
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = CALIBRATION_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(CALIBRATION_PATH)
    return True
