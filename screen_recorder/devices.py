"""Detect screen, cameras, mic, and system-audio (sink monitor) devices."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioDevice:
    name: str
    description: str


@dataclass(frozen=True)
class CameraDevice:
    path: str
    name: str


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg is not installed. Install it with: sudo apt install ffmpeg")
    return path


def display_name() -> str:
    return os.environ.get("DISPLAY", ":0")


def session_type() -> str:
    """Return the active graphical session type with a conservative fallback."""
    value = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()
    if value in {"wayland", "x11"}:
        return value
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "unknown"


def capture_backend() -> str:
    """Name the backend VMSS should use for desktop pixels."""
    active_session = session_type()
    if active_session == "wayland":
        return "portal"
    if active_session == "x11":
        return "x11grab"
    return "unsupported"


def wayland_portal_diagnostics() -> dict[str, bool]:
    """Report Wayland prerequisites without assuming a compositor backend."""
    gst_inspect = shutil.which("gst-inspect-1.0")
    pipewire_plugin = False
    if gst_inspect:
        try:
            pipewire_plugin = (
                subprocess.run(
                    [gst_inspect, "pipewiresrc"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                    check=False,
                ).returncode
                == 0
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    pipewire_service = False
    if shutil.which("systemctl"):
        try:
            pipewire_service = (
                subprocess.run(
                    ["systemctl", "--user", "is-active", "--quiet", "pipewire"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                    check=False,
                ).returncode
                == 0
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {
        "portal_service": bool(shutil.which("xdg-desktop-portal")),
        "pipewire_service": pipewire_service,
        "gstreamer_pipewire": pipewire_plugin,
    }


def screen_size() -> tuple[int, int]:
    """Return primary X display dimensions; Wayland size comes from the portal stream."""
    if session_type() == "wayland":
        return 1920, 1080
    try:
        out = subprocess.check_output(
            ["xdpyinfo"],
            text=True,
            stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
        )
        match = re.search(r"dimensions:\s+(\d+)x(\d+)", out)
        if match:
            return int(match.group(1)), int(match.group(2))
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        pass
    return 1920, 1080


def list_cameras() -> list[CameraDevice]:
    cameras: list[CameraDevice] = []
    for path in sorted(Path("/dev").glob("video*")):
        name = _v4l2_name(str(path)) or path.name
        # Prefer capture devices; skip pure metadata nodes when possible.
        if _is_capture_device(str(path)):
            cameras.append(CameraDevice(path=str(path), name=name))
    if not cameras:
        # Still show any video* nodes so the user can try them.
        for path in sorted(Path("/dev").glob("video*")):
            cameras.append(CameraDevice(path=str(path), name=_v4l2_name(str(path)) or path.name))
    return cameras


def _v4l2_name(device: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "--device", device, "--info"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            if "Card type" in line or "Card" in line:
                return line.split(":", 1)[-1].strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    return None


def best_mjpeg_mode(device: str | None) -> tuple[int, int] | None:
    """Largest 30 fps MJPEG mode at or below 1920x1080.

    A webcam tester shows this mode directly. Asking below it, then stretching
    the frame up to the screen, is what makes the saved recording look soft.
    """
    if not device:
        return None
    try:
        listing = subprocess.check_output(
            ["v4l2-ctl", "--device", device, "--list-formats-ext"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None
    return mjpeg_mode_from_listing(listing)


def mjpeg_mode_from_listing(listing: str) -> tuple[int, int] | None:
    """Pick the sharpest 30 fps MJPEG size from `v4l2-ctl --list-formats-ext` text."""
    best: tuple[int, int] | None = None
    best_area = 0
    mjpg = False
    size: tuple[int, int] | None = None
    for line in listing.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and "'" in stripped:
            mjpg = "MJPG" in stripped or "Motion-JPEG" in stripped
            size = None
            continue
        if not mjpg:
            continue
        if "Size" in stripped:
            match = re.search(r"(\d+)x(\d+)", stripped)
            size = (int(match.group(1)), int(match.group(2))) if match else None
            continue
        if size is None or "fps" not in stripped:
            continue
        match = re.search(r"\(([\d.]+)\s*fps\)", stripped)
        if match is None or abs(float(match.group(1)) - 30.0) >= 1.0:
            continue
        width, height = size
        if width > 1920 or height > 1080:
            continue
        width -= width % 2
        height -= height % 2
        area = width * height
        if width >= 640 and height >= 360 and area > best_area:
            best = (width, height)
            best_area = area
    return best


def _is_capture_device(device: str) -> bool:
    """True only for real streaming capture nodes (skip UVC metadata nodes)."""
    try:
        formats = subprocess.check_output(
            ["v4l2-ctl", "--device", device, "--list-formats-ext"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return True
    # Metadata-only nodes list Video Capture with no pixel formats.
    has_pixels = any(
        token in formats
        for token in ("MJPG", "Motion-JPEG", "YUYV", "YUYV 4:2:2", "NV12", "RGB")
    )
    return has_pixels and "Type: Video Capture" in formats


def list_pulse_sources() -> list[AudioDevice]:
    return _pactl_list("sources")


def list_pulse_sinks() -> list[AudioDevice]:
    return _pactl_list("sinks")


def _pactl_list(kind: str) -> list[AudioDevice]:
    try:
        out = subprocess.check_output(
            ["pactl", "list", "short", kind],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []

    devices: list[AudioDevice] = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            name = parts[1]
            desc = name
            devices.append(AudioDevice(name=name, description=desc))
    return devices


def list_mics() -> list[AudioDevice]:
    """Input sources excluding sink monitors."""
    return [
        AudioDevice(name=d.name, description=_pulse_description("source", d.name) or human_label(d.name))
        for d in list_pulse_sources()
        if not d.name.endswith(".monitor")
    ]


def list_system_monitors() -> list[AudioDevice]:
    """Sink monitors for capturing what plays through speakers."""
    monitors = [s for s in list_pulse_sources() if s.name.endswith(".monitor")]
    devices: list[AudioDevice] = []
    for m in monitors:
        label = _pulse_description("source", m.name) or human_label(m.name)
        devices.append(AudioDevice(name=m.name, description=label))
    # Ensure default sink monitor is present even if listing lagged.
    default = default_system_monitor()
    if default and all(d.name != default.name for d in devices):
        devices.insert(
            0,
            AudioDevice(
                name=default.name,
                description=_pulse_description("source", default.name) or human_label(default.name),
            ),
        )
    return devices


def _pulse_description(kind: str, name: str) -> str | None:
    """Best-effort friendly label from `pactl list sources|sinks`."""
    try:
        out = subprocess.check_output(
            ["pactl", "list", f"{kind}s"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    blocks = out.split(f"{kind.capitalize()} #")
    for block in blocks:
        if f"Name: {name}" not in block:
            continue
        for line in block.splitlines():
            if line.strip().startswith("Description:"):
                return line.split(":", 1)[-1].strip()
    return None


def is_webcam_mic(device: AudioDevice) -> bool:
    """Built-in webcam mics often introduce USB buzz / vibration noise."""
    blob = f"{device.name} {device.description}".lower()
    return any(
        token in blob
        for token in (
            "webcam",
            "camera",
            "808 camera",
            "general_webcam",
            "general webcam",
        )
    )


def prefer_mic(mics: list[AudioDevice], preferred_name: str | None = None) -> AudioDevice | None:
    """Pick a mic, strongly preferring dedicated mics over webcam mics."""
    if not mics:
        return None
    dedicated = [m for m in mics if not is_webcam_mic(m)]
    pool = dedicated or mics
    if preferred_name:
        for mic in pool:
            if mic.name == preferred_name:
                return mic
        # If Pulse default is a webcam mic, ignore it when a better mic exists.
        for mic in mics:
            if mic.name == preferred_name and not dedicated:
                return mic
    return pool[0]


def default_mic() -> AudioDevice | None:
    pulse_default: str | None = None
    try:
        pulse_default = subprocess.check_output(
            ["pactl", "get-default-source"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if pulse_default.endswith(".monitor"):
            pulse_default = None
    except (FileNotFoundError, subprocess.CalledProcessError):
        pulse_default = None
    return prefer_mic(list_mics(), pulse_default)


def wake_pulse_sources(*names: str) -> None:
    """Resume suspended Pulse sources so ffmpeg can open them without delay."""
    for name in dict.fromkeys(names):
        if not name:
            continue
        try:
            subprocess.run(
                ["pactl", "suspend-source", name, "0"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass


@dataclass
class PulseAudioMix:
    """Live Pulse mix so mic + system share one clock before ffmpeg."""

    monitor: str
    module_ids: list[int]


_MIX_SINK = "vmss_mix"


def _pactl_out(*args: str, timeout: float = 3.0) -> str:
    return subprocess.check_output(
        ["pactl", *args],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    ).strip()


def _pactl_load(*args: str) -> int:
    out = _pactl_out("load-module", *args)
    return int(out.splitlines()[-1].strip())


def cleanup_pulse_mix() -> None:
    """Unload any leftover VMSS mix modules from a previous crashed session."""
    try:
        modules = _pactl_out("list", "modules", "short")
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return
    for line in modules.splitlines():
        # 42\tmodule-null-sink\tsink_name=vmss_mix\t...
        if _MIX_SINK not in line and "VMSS_Mix" not in line:
            continue
        mod_id = line.split()[0]
        try:
            subprocess.run(
                ["pactl", "unload-module", mod_id],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass


def start_pulse_mix(
    mic: str | None,
    system: str | None,
    *,
    system_volume: float = 0.55,
) -> PulseAudioMix | None:
    """
    Combine mic + system into one Pulse monitor.

    Capturing that single monitor is the reliable way to keep both audio
    sources locked together (ffmpeg amix of two pulse inputs often drifts).
    """
    if not mic or not system:
        return None
    cleanup_pulse_mix()
    wake_pulse_sources(mic, system)
    module_ids: list[int] = []
    try:
        module_ids.append(
            _pactl_load(
                "module-null-sink",
                f"sink_name={_MIX_SINK}",
                "sink_properties=device.description=VMSS_Mix",
            )
        )
        # Low latency loopbacks so mic/system land on the same realtime clock.
        module_ids.append(
            _pactl_load(
                "module-loopback",
                f"source={mic}",
                f"sink={_MIX_SINK}",
                "latency_msec=20",
            )
        )
        module_ids.append(
            _pactl_load(
                "module-loopback",
                f"source={system}",
                f"sink={_MIX_SINK}",
                "latency_msec=20",
            )
        )
        # Soften system audio relative to the mic (matches prior amix volume).
        try:
            sinks = _pactl_out("list", "sink-inputs", "short")
            for line in sinks.splitlines():
                parts = line.split()
                if len(parts) < 2:
                    continue
                # sink-input-id sink-id client-id ...
                if parts[1] != _MIX_SINK and _MIX_SINK not in line:
                    # short format: ID\tSINK\tCLIENT\t... module may list sink name
                    continue
                # Identify system loopback by matching later — set volume on all
                # inputs to mix, then boost isn't easy; set second input quieter.
                pass
            # Set volume on sink-inputs feeding vmss_mix: first=mic 100%, second=system.
            inputs = [
                ln.split()[0]
                for ln in sinks.splitlines()
                if ln.split() and (len(ln.split()) > 1 and ln.split()[1] == _MIX_SINK)
            ]
            if len(inputs) >= 2:
                pct = max(1, min(100, int(round(system_volume * 100))))
                subprocess.run(
                    ["pactl", "set-sink-input-volume", inputs[1], f"{pct}%"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                )
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
            pass

        monitor = f"{_MIX_SINK}.monitor"
        # Ensure the monitor source exists / is awake.
        wake_pulse_sources(monitor)
        return PulseAudioMix(monitor=monitor, module_ids=module_ids)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
        stop_pulse_mix(PulseAudioMix(monitor=f"{_MIX_SINK}.monitor", module_ids=module_ids))
        return None


def stop_pulse_mix(mix: PulseAudioMix | None) -> None:
    if mix is None:
        cleanup_pulse_mix()
        return
    for mod_id in reversed(mix.module_ids):
        try:
            subprocess.run(
                ["pactl", "unload-module", str(mod_id)],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass
    cleanup_pulse_mix()


def default_system_monitor() -> AudioDevice | None:
    """Pulse sink monitor — this is how you capture system/speaker audio."""
    try:
        sink = subprocess.check_output(
            ["pactl", "get-default-sink"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if sink:
            monitor = f"{sink}.monitor"
            return AudioDevice(
                name=monitor,
                description=_pulse_description("source", monitor) or human_label(monitor),
            )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    monitors = [s for s in list_pulse_sources() if s.name.endswith(".monitor")]
    if not monitors:
        return None
    m = monitors[0]
    return AudioDevice(
        name=m.name,
        description=_pulse_description("source", m.name) or human_label(m.name),
    )


def human_label(device_name: str) -> str:
    """Shorten long Pulse/ALSA names for the UI."""
    name = device_name
    name = re.sub(r"^alsa_(input|output)\.", "", name)
    name = name.replace(".monitor", " (system)")
    name = name.replace("_", " ")
    if len(name) > 56:
        name = name[:53] + "..."
    return name
