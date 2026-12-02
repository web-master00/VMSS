"""Grab low-res screen/camera frames for the idle live preview."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from .devices import display_name, require_ffmpeg, screen_size

PREVIEW_PATH = Path("/tmp/vmss-live.jpg")
CAMERA_PREVIEW_PATH = Path("/tmp/vmss-cam-live.jpg")
RECORD_PREVIEW_PATH = Path("/tmp/vmss-rec-live.jpg")


class ScreenPreviewStream:
    """Keep one lightweight X11 capture alive for a responsive idle preview."""

    def __init__(self, output: Path = PREVIEW_PATH) -> None:
        self.output = output
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self, *, fps: int = 12, width: int = 960) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        ffmpeg = require_ffmpeg()
        screen_width, screen_height = screen_size()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-nostdin",
                "-loglevel",
                "error",
                "-fflags",
                "nobuffer",
                "-f",
                "x11grab",
                "-draw_mouse",
                "1",
                "-framerate",
                str(fps),
                "-video_size",
                f"{screen_width}x{screen_height}",
                "-i",
                display_name(),
                "-vf",
                f"fps={fps},scale={width}:-2:flags=fast_bilinear",
                "-q:v",
                "10",
                "-f",
                "image2",
                "-update",
                "1",
                "-atomic_writing",
                "1",
                str(self.output),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=1)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _run_ffmpeg(cmd: list[str], *, timeout: float) -> bool:
    """Run ffmpeg in its own process group so we can hard-kill hangs."""
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    try:
        proc.wait(timeout=timeout)
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        return False


def capture_camera_frame(
    device: str,
    output: Path = CAMERA_PREVIEW_PATH,
    *,
    width: int = 640,
    height: int = 360,
    quality: int = 7,
) -> Path | None:
    """Capture one JPEG frame from a v4l2 camera."""
    ffmpeg = require_ffmpeg()
    output.parent.mkdir(parents=True, exist_ok=True)

    attempts = [
        ["-input_format", "mjpeg", "-video_size", f"{width}x{height}"],
        ["-input_format", "mjpeg"],
        ["-video_size", f"{width}x{height}"],
    ]
    for extra in attempts:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "v4l2",
            *extra,
            "-use_wallclock_as_timestamps",
            "1",
            "-i",
            device,
            "-frames:v",
            "1",
            "-q:v",
            str(quality),
            str(output),
        ]
        if _run_ffmpeg(cmd, timeout=2.5) and output.exists() and output.stat().st_size > 0:
            return output
    return None


def capture_preview_frame(
    output: Path = PREVIEW_PATH,
    *,
    max_width: int = 1280,
    quality: int = 7,
) -> Path | None:
    """Capture one JPEG frame of the X11 display. Returns path on success."""
    ffmpeg = require_ffmpeg()
    width, height = screen_size()
    display = display_name()
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "x11grab",
        "-video_size",
        f"{width}x{height}",
        "-i",
        display,
        "-frames:v",
        "1",
        "-vf",
        f"scale={max_width}:-1",
        "-q:v",
        str(quality),
        str(output),
    ]
    if _run_ffmpeg(cmd, timeout=3.0) and output.exists() and output.stat().st_size > 0:
        return output
    return None


def release_camera_device(device: str | None, *, settle: float = 0.35) -> None:
    """Kill leftover preview ffmpeg processes so the camera node is free for recording."""
    if not device:
        return
    patterns = [
        f"ffmpeg.*{device}",
        "ffmpeg.*vmss-cam-live\\.jpg",
    ]
    for pattern in patterns:
        try:
            subprocess.run(
                ["pkill", "-9", "-f", pattern],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass
    time.sleep(settle)


def camera_device_free(device: str) -> bool:
    """Return True if we can briefly open the camera (not busy)."""
    ffmpeg = require_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "v4l2",
        "-input_format",
        "mjpeg",
        "-i",
        device,
        "-frames:v",
        "1",
        "-f",
        "null",
        "-",
    ]
    return _run_ffmpeg(cmd, timeout=2.0)
