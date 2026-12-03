"""Build and run ffmpeg recording sessions."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .background import CameraFeed
from .devices import require_ffmpeg, screen_size
from .effects import CameraEffect, camera_capture_size, camera_filter, output_shape_chain
from .preview import RECORD_PREVIEW_PATH

_FPS_MODE: bool | None = None


def output_sync_args(ffmpeg: str) -> list[str]:
    """Keep one stored frame per submitted frame.

    FFmpeg 5 renamed `-vsync 0` to `-fps_mode passthrough`. Ubuntu 22.04's
    FFmpeg 4.4 only has `-vsync`, and that mode still drops the final frame
    unless the writer sends one trailer after the real frames.
    """
    global _FPS_MODE
    if _FPS_MODE is None:
        try:
            result = subprocess.run(
                [ffmpeg, "-h", "full"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            _FPS_MODE = "-fps_mode" in result.stdout
        except (OSError, subprocess.TimeoutExpired):
            _FPS_MODE = False
    if _FPS_MODE:
        return ["-fps_mode", "passthrough"]
    return ["-vsync", "0"]

# A positive calibration advances audio relative to video. It is deliberately
# per-device and saved by sync.py; there is no global hardware guess.
DEFAULT_AUDIO_ADVANCE_MS = 0


@dataclass
class RecordConfig:
    output_dir: Path
    include_screen: bool = True
    include_camera: bool = True
    include_mic: bool = True
    include_system: bool = True
    camera_device: str | None = None
    mic_device: str | None = None
    system_device: str | None = None
    # Single Pulse source to capture (mic, system monitor, or vmss_mix.monitor).
    audio_device: str | None = None
    display: str = ":0"
    # `x11grab` captures directly in ffmpeg; `rawvideo` receives authorized
    # Wayland PipeWire frames through Recorder.write_video_frame().
    screen_backend: str = "x11grab"
    screen_width: int | None = None
    screen_height: int | None = None
    fps: int = 25
    camera_width: int = 320
    camera_height: int = 240
    camera_margin: int = 24
    # Positive advances audio; negative delays it. User-confirmed per-device value.
    audio_advance_ms: int = DEFAULT_AUDIO_ADVANCE_MS
    # Rectangle occupied by the native teleprompter. It is painted over in the
    # captured video so the user can read it without it appearing in the take.
    screen_mask_rect: tuple[int, int, int, int] | None = None
    effect: CameraEffect = field(default_factory=CameraEffect)
    # Set when a segmented camera is fed as raw BGR instead of a V4L2 device.
    camera_feed: str | None = None
    camera_feed_fd: int | None = None
    camera_feed_size: tuple[int, int] | None = None


class Recorder:
    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._output_path: Path | None = None
        self._stderr_tail: str = ""
        self._stderr_full: str = ""
        self._on_stopped: Callable[[int, str], None] | None = None
        self._spawn_mono: float | None = None
        self._first_stderr_mono: float | None = None
        self._input_events: list[dict] = []
        self._expected_video_frame_bytes: int | None = None
        self._camera_feed: CameraFeed | None = None
        self._feed_lock = threading.Lock()
        self.requested_video_fps: float | None = None
        self.last_delivery: dict | None = None

    @property
    def is_recording(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def output_path(self) -> Path | None:
        return self._output_path

    @property
    def last_stderr(self) -> str:
        return self._stderr_tail.strip()

    @property
    def full_stderr(self) -> str:
        return self._stderr_full.strip()

    @property
    def input_events(self) -> list[dict]:
        return list(self._input_events)

    @property
    def spawn_mono(self) -> float | None:
        return self._spawn_mono

    def write_video_frame(self, frame: bytes) -> None:
        """Feed a BGRA Wayland frame to ffmpeg's raw video input."""
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return
        if (
            self._expected_video_frame_bytes is not None
            and len(frame) != self._expected_video_frame_bytes
        ):
            return
        try:
            proc.stdin.write(frame)
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def start(
        self, config: RecordConfig, on_stopped: Callable[[int, str], None] | None = None
    ) -> tuple[Path, dict[str, str]]:
        if self.is_recording:
            raise RuntimeError("Already recording")

        ffmpeg = require_ffmpeg()
        config.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = config.output_dir / f"recording-{stamp}.mp4"
        feed: CameraFeed | None = None
        self.last_delivery = None
        self.requested_video_fps = float(config.fps)
        if config.include_camera and config.effect.needs_segmentation:
            if not config.camera_device:
                raise RuntimeError("No camera selected")
            config.effect.validate()
            feed = CameraFeed()
            try:
                fd, feed_size = feed.start(
                    config.camera_device,
                    camera_capture_size(config.include_screen, config.camera_device),
                    config.effect,
                )
            except Exception:
                feed.stop()
                raise
            config.camera_feed_fd = fd
            config.camera_feed = f"pipe:{fd}"
            config.camera_feed_size = feed_size
            self._camera_feed = feed
            if not config.include_screen:
                self.requested_video_fps = 30.0

        try:
            cmd = self._build_command(ffmpeg, config, output)
        except Exception:
            self.close_camera_feed()
            raise
        summary = self._summarize_command(cmd, config)
        summary["timeline"] = self._timeline_plan(config)
        encode = "x264 crf=23 veryfast zerolatency" if config.include_screen else "x264 crf=18 veryfast zerolatency"
        summary["capture_profile"] = (
            "bounded queues audio=64/video=256 · fflags=nobuffer · "
            "pulse probe=32B/0s fragment=4096B · "
            f"v4l2 probe=1MB/0.5s · {encode}"
        )
        summary["audio_lead_ms"] = str(config.audio_advance_ms)
        direction = "advance" if config.audio_advance_ms >= 0 else "delay"
        summary["sync_notes"] = (
            f"audio_{direction}={abs(config.audio_advance_ms)}ms · "
            "shared wall-clock + copyts · no per-stream PTS-STARTPTS · "
            "avoid_negative_ts=make_zero · no output -r"
        )
        self._stderr_tail = ""
        self._stderr_full = ""
        self._input_events = []
        self._expected_video_frame_bytes = (
            config.screen_width * config.screen_height * 4
            if config.screen_backend == "rawvideo"
            and config.screen_width is not None
            and config.screen_height is not None
            else None
        )
        self._first_stderr_mono = None
        self._on_stopped = on_stopped
        self._output_path = output

        self._spawn_mono = time.monotonic()
        pass_fds: tuple[int, ...] = ()
        if config.camera_feed_fd is not None:
            pass_fds = (config.camera_feed_fd,)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if config.screen_backend == "rawvideo" else subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=os.environ.copy(),
                start_new_session=True,
                pass_fds=pass_fds,
            )
        except Exception:
            self.close_camera_feed()
            raise
        if feed is not None:
            feed.handoff_read_fd()
        summary["pid"] = str(self._proc.pid)
        summary["spawn_iso"] = datetime.now().isoformat(timespec="milliseconds")

        threading.Thread(target=self._watch, daemon=True).start()
        return output, summary

    @staticmethod
    def _timeline_plan(config: RecordConfig) -> str:
        parts: list[str] = []
        n = 0
        # Audio first — mix is pre-warmed during countdown; opening it last caused ~2s A/V skew.
        if config.include_mic or config.include_system:
            mix = "mix already running" if "vmss_mix" in (config.audio_device or "") else "mic/system source"
            parts.append(
                f"[{n}] AUDIO pulse {config.audio_device} wallclock=yes "
                f"(opens first — {mix})"
            )
            n += 1
        if config.include_screen:
            source = (
                f"{config.screen_backend} {config.screen_width}x{config.screen_height}"
                if config.screen_backend == "rawvideo"
                else f"x11grab {config.display}"
            )
            parts.append(
                f"[{n}] SCREEN {source} wallclock=yes"
            )
            n += 1
        if config.include_camera:
            if config.camera_feed:
                source = f"segmented {config.camera_feed} {config.effect.describe()}"
            else:
                source = f"v4l2 {config.camera_device} look={config.effect.describe()}"
            if config.camera_feed and not config.include_screen:
                rate = "passthrough, no fps lock"
            else:
                rate = f"native ~30 fps in → filter locks to {config.fps}"
            parts.append(
                f"[{n}] CAMERA {source} wallclock=yes ({rate})"
            )
        return " | ".join(parts) if parts else "(none)"

    @staticmethod
    def _summarize_command(cmd: list[str], config: RecordConfig) -> dict[str, str]:
        inputs: list[str] = []
        i = 0
        while i < len(cmd) - 1:
            if cmd[i] == "-i":
                src = cmd[i + 1]
                fmt = "?"
                wall = "native"
                for k in range(i - 1, max(-1, i - 16), -1):
                    if cmd[k] == "-f" and k + 1 < i:
                        fmt = cmd[k + 1]
                        break
                window = cmd[max(0, i - 16) : i]
                if "-use_wallclock_as_timestamps" in window:
                    wall = "wallclock"
                inputs.append(f"{fmt}:{src}({wall})")
            i += 1
        filter_graph = ""
        if "-filter_complex" in cmd:
            filter_graph = cmd[cmd.index("-filter_complex") + 1]
        return {
            "inputs": " → ".join(inputs) if inputs else "(none)",
            "filter": filter_graph or "(none)",
            "command": " ".join(cmd),
            "sources": (
                f"screen={config.include_screen} camera={config.include_camera} "
                f"mic={config.include_mic} system={config.include_system} "
                f"audio={config.audio_device or '-'}"
            ),
        }

    def close_camera_feed(self) -> None:
        with self._feed_lock:
            feed = self._camera_feed
            self._camera_feed = None
        if feed is not None:
            feed.stop()
            if feed.delivery:
                self.last_delivery = feed.delivery

    def stop(self, timeout: float = 15.0) -> None:
        proc = self._proc
        try:
            if proc is None or proc.poll() is not None:
                return
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                return

            try:
                proc.wait(timeout=timeout)
                return
            except subprocess.TimeoutExpired:
                pass

            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return

            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        finally:
            self.close_camera_feed()

    def _watch(self) -> None:
        proc = self._proc
        if proc is None:
            return
        chunks: list[str] = []
        assert proc.stderr is not None
        t0 = self._spawn_mono or time.monotonic()
        for raw_line in proc.stderr:
            line = raw_line.decode(errors="replace")
            now = time.monotonic()
            if self._first_stderr_mono is None:
                self._first_stderr_mono = now
            rel_ms = int((now - t0) * 1000)
            chunks.append(line)
            low = line.lower()
            kind = None
            if "v4l2" in low or "/dev/video" in low:
                kind = "camera"
            elif "x11grab" in low or "pipe:0" in low:
                kind = "screen"
            elif "rawvideo" in low or "pipe:" in low:
                # The segmented camera is a raw pipe other than the Wayland screen.
                kind = "camera"
            elif "pulse" in low or "vmss_mix" in low:
                kind = "audio"
            if kind is not None:
                self._input_events.append(
                    {
                        "kind": kind,
                        "ms": rel_ms,
                        "line": line.strip(),
                    }
                )
            if len(chunks) > 200:
                chunks = chunks[-200:]
        code = proc.wait()
        self._stderr_full = "".join(chunks)
        self._stderr_tail = "".join(chunks[-40:])
        self.close_camera_feed()
        callback = self._on_stopped
        self._proc = None
        if callback:
            callback(code, self._stderr_full)

    @staticmethod
    def probe_file(path: Path, *, audio_advance_ms: int = 0) -> str:
        """Return a short ffprobe timing summary for A/V diagnostics."""
        return Recorder.format_probe(
            Recorder.probe_file_data(path, audio_advance_ms=audio_advance_ms)
        )

    @staticmethod
    def format_probe(data: dict) -> str:
        if data.get("error"):
            return str(data["error"])
        parts: list[str] = []
        if data.get("file_duration") is not None:
            parts.append(f"file_duration={data['file_duration']}s")
        for stream in data.get("streams") or []:
            extra = ""
            if stream.get("codec_type") == "video":
                extra = f" fps={stream.get('avg_frame_rate', '?')} frames={stream.get('nb_frames', '?')}"
            parts.append(
                f"stream[{stream.get('index')}] {stream.get('codec_type')}/"
                f"{stream.get('codec_name')} start={stream.get('start_time')}s "
                f"duration={stream.get('duration')}s{extra}"
            )
        if data.get("lipsync"):
            parts.append(data["lipsync"])
        if data.get("frame_check"):
            parts.append(data["frame_check"])
        return " · ".join(parts) if parts else "(no streams)"

    @staticmethod
    def probe_file_data(
        path: Path, *, audio_advance_ms: int = 0, requested_fps: float | None = None
    ) -> dict:
        """Structured ffprobe result including a lipsync start-delta hint."""
        ffprobe = shutil.which("ffprobe")
        if not ffprobe or not path.is_file():
            return {"error": "(ffprobe unavailable)"}
        try:
            raw = subprocess.check_output(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration:stream=index,codec_type,codec_name,start_time,duration,avg_frame_rate,nb_frames",
                    "-of",
                    "json",
                    str(path),
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            data = json.loads(raw)
        except (
            FileNotFoundError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            json.JSONDecodeError,
            OSError,
        ):
            return {"error": "(ffprobe failed)"}

        streams = data.get("streams") or []
        out: dict = {
            "file_duration": (data.get("format") or {}).get("duration"),
            "streams": streams,
        }
        v_start = None
        a_start = None
        v_duration = None
        a_duration = None
        v_frame_rate = None
        v_frames = None
        for stream in streams:
            try:
                st = float(stream.get("start_time"))
            except (TypeError, ValueError):
                st = None
            try:
                duration = float(stream.get("duration"))
            except (TypeError, ValueError):
                duration = None
            if stream.get("codec_type") == "video":
                if v_start is None and st is not None:
                    v_start = st
                if v_duration is None:
                    v_duration = duration
                if v_frame_rate is None:
                    try:
                        numerator, denominator = str(stream.get("avg_frame_rate", "")).split("/", 1)
                        v_frame_rate = float(numerator) / float(denominator)
                    except (TypeError, ValueError, ZeroDivisionError):
                        pass
                if v_frames is None:
                    try:
                        v_frames = int(stream.get("nb_frames"))
                    except (TypeError, ValueError):
                        pass
            elif stream.get("codec_type") == "audio":
                if a_start is None and st is not None:
                    a_start = st
                if a_duration is None:
                    a_duration = duration
        if v_start is not None and a_start is not None:
            delta_ms = (a_start - v_start) * 1000.0
            lead_ms = float(audio_advance_ms)
            # After asetpts lead + make_zero, video often starts ~lead_ms later than
            # audio. That is expected — it is NOT a measure of mid-stream lip-sync.
            residual_vs_lead_ms = delta_ms + lead_ms  # ~0 if container mirrors the lead
            if abs(delta_ms + lead_ms) < 40:
                hint = (
                    f"container offset≈applied lead ({lead_ms:.0f}ms) — expected; "
                    f"trust ears for mid-stream (lips-then-sound ⇒ need bigger lead)"
                )
            elif delta_ms > 0:
                hint = (
                    f"container: audio starts {delta_ms:.0f}ms AFTER video "
                    f"(unusual after lead)"
                )
            else:
                hint = (
                    f"container: audio starts {abs(delta_ms):.0f}ms BEFORE video "
                    f"(lead={lead_ms:.0f}ms, residual_vs_lead={residual_vs_lead_ms:.0f}ms)"
                )
            out["lipsync"] = (
                f"video_start={v_start:.6f}s audio_start={a_start:.6f}s · {hint} · "
                f"applied_audio_advance={int(lead_ms)}ms"
            )
            out["av_start_delta_ms"] = delta_ms
            out["residual_vs_lead_ms"] = residual_vs_lead_ms
        else:
            out["lipsync"] = "could not compare video/audio start_time"
        if v_duration is not None and a_duration is not None:
            duration_delta_ms = (a_duration - v_duration) * 1000.0
            out["av_duration_delta_ms"] = duration_delta_ms
            out["duration_check"] = (
                f"audio_duration − video_duration={duration_delta_ms:.0f}ms "
                "(large end-of-record difference can come from stopping ffmpeg; "
                "it does not by itself prove mid-stream lip-sync drift)"
            )
        if v_duration is not None and v_frame_rate is not None and v_frames is not None:
            rate = v_frame_rate
            if requested_fps is not None and requested_fps > 0:
                rate = requested_fps
            expected_frames = round(v_duration * rate)
            frame_gap = expected_frames - v_frames
            out["stored_fps"] = v_frame_rate
            out["requested_fps"] = rate
            out["video_frame_gap"] = frame_gap
            out["frame_check"] = (
                f"video_frames={v_frames} stored_fps={v_frame_rate:g} "
                f"requested_fps={rate:g} expected≈{expected_frames} at {rate:g}fps "
                f"frame_gap={frame_gap} (positive suggests dropped/late video frames)"
            )
        return out

    def _build_command(self, ffmpeg: str, config: RecordConfig, output: Path) -> list[str]:
        if not config.include_screen and not config.include_camera:
            raise RuntimeError("Enable screen and/or camera")
        if config.include_camera and not config.camera_device:
            raise RuntimeError("No camera selected")

        want_audio = config.include_mic or config.include_system
        audio_dev = config.audio_device
        if want_audio and not audio_dev:
            # Fallback if UI didn't pre-build a mix / single source.
            if config.include_mic and config.include_system:
                raise RuntimeError("Audio mix not ready (mic + system)")
            audio_dev = config.mic_device if config.include_mic else config.system_device
            if not audio_dev:
                raise RuntimeError("No audio device selected")

        camera_size = None
        if config.include_camera:
            camera_size = config.camera_feed_size or camera_capture_size(
                config.include_screen, config.camera_device
            )
        if config.include_screen:
            width, height = (
                (config.screen_width, config.screen_height)
                if config.screen_backend == "rawvideo"
                and config.screen_width is not None
                and config.screen_height is not None
                else screen_size()
            )
        elif camera_size is not None:
            width, height = camera_size
        else:
            width, height = screen_size()
        fps = config.fps
        cmd: list[str] = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "info",
            # All inputs use the same wall clock. Keep relative input PTS intact
            # until the muxer shifts the combined file to a zero-based timeline.
            "-copyts",
            "-start_at_zero",
        ]

        # Bound live-input buffering. Video gets a modestly larger queue than PCM
        # audio because a 1080p X11 frame can momentarily block the filter graph.
        audio_queue = "64"
        video_queue = "256"
        idx = 0
        screen_i: int | None = None
        camera_i: int | None = None
        audio_i: int | None = None

        # Open the pre-warmed Pulse mix FIRST. Logs showed audio opening ~2.3s after
        # screen when it was last — that alone desyncs sound from picture.
        if want_audio and audio_dev:
            cmd += [
                "-thread_queue_size",
                audio_queue,
                "-fflags",
                "nobuffer",
                "-use_wallclock_as_timestamps",
                "1",
                # Pulse supplies known PCM. The default multi-second stream analysis
                # delays the entire graph and is the source of the ~2s audio start.
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
                # 4096 bytes is ~21ms at 48kHz stereo s16; do not leave Pulse to
                # negotiate a large server-side buffer for this live capture.
                "-fragment_size",
                "4096",
                "-f",
                "pulse",
                "-i",
                audio_dev,
            ]
            audio_i = idx
            idx += 1

        if config.include_screen:
            if config.screen_backend == "rawvideo":
                cmd += [
                    "-thread_queue_size",
                    video_queue,
                    "-fflags",
                    "nobuffer",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "bgra",
                    "-framerate",
                    str(fps),
                    "-video_size",
                    f"{width}x{height}",
                    "-i",
                    "pipe:0",
                ]
            else:
                cmd += [
                    "-thread_queue_size",
                    video_queue,
                    "-fflags",
                    "nobuffer",
                    "-use_wallclock_as_timestamps",
                    "1",
                    "-probesize",
                    "1000000",
                    "-analyzeduration",
                    "0",
                    "-f",
                    "x11grab",
                    "-draw_mouse",
                    "1",
                    "-framerate",
                    str(fps),
                    "-video_size",
                    f"{width}x{height}",
                    "-i",
                    config.display,
                ]
            screen_i = idx
            idx += 1

        if config.include_camera:
            # Camera-only keeps the camera's own 30 fps size. A screen recording
            # uses a small picture-in-picture. Requesting 25 fps made the probe hang.
            cam_cap_w, cam_cap_h = camera_size or camera_capture_size(
                config.include_screen, config.camera_device
            )
            cmd += [
                "-thread_queue_size",
                video_queue,
                "-fflags",
                "nobuffer",
                "-use_wallclock_as_timestamps",
                "1",
            ]
            if config.camera_feed:
                feed_w, feed_h = config.camera_feed_size or (cam_cap_w, cam_cap_h)
                cmd += [
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "bgr24",
                    "-framerate",
                    "30",
                    "-video_size",
                    f"{feed_w}x{feed_h}",
                    "-i",
                    config.camera_feed,
                ]
            else:
                cmd += [
                    # Keep the MJPEG probe short so it does not accumulate stale audio.
                    "-probesize",
                    "1000000",
                    "-analyzeduration",
                    "500000",
                    "-f",
                    "v4l2",
                    "-input_format",
                    "mjpeg",
                    "-framerate",
                    "30",
                    "-video_size",
                    f"{cam_cap_w}x{cam_cap_h}",
                    "-i",
                    config.camera_device or "",
                ]
            camera_i = idx
            idx += 1

        filters: list[str] = []
        mask_filter = ""
        if screen_i is not None and config.screen_mask_rect is not None:
            x, y, mask_w, mask_h = config.screen_mask_rect
            # Keep the filter valid even when a multi-monitor coordinate lies
            # partly outside the root area ffmpeg is currently capturing.
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            mask_w = max(1, min(mask_w, width - x))
            mask_h = max(1, min(mask_h, height - y))
            mask_filter = f"drawbox=x={x}:y={y}:w={mask_w}:h={mask_h}:color=black:t=fill,"
        # fps= before overlay: match rates (cam often 30) while keeping wall-clock starts
        # so overlay still lines up real moments.
        shape = output_shape_chain(config.effect, width, height, fps)
        video_label = "vsrc" if shape else "vout"
        if screen_i is not None and camera_i is not None:
            margin = config.camera_margin
            cam = camera_filter(
                config.effect,
                camera_i,
                fps,
                "cam",
                pip=(config.camera_width, config.camera_height),
            )
            filters.append(
                f"[{screen_i}:v]fps={fps},{mask_filter}format=yuv420p[bg];"
                f"{cam};"
                f"[bg][cam]overlay=W-w-{margin}:H-h-{margin}:format=auto:eof_action=repeat[{video_label}]"
            )
        elif camera_i is not None:
            if config.camera_feed and not config.include_screen:
                # Each pipe frame is already one processed picture, paced to
                # its capture time. An fps filter would invent duplicates.
                filters.append(f"[{camera_i}:v]format=yuv420p[camfull]")
            else:
                filters.append(camera_filter(config.effect, camera_i, fps, "camfull", pip=None))
            # The saved camera recording stays at the captured size. Scaling it
            # up to the monitor is what softened the picture.
            if camera_size == (width, height):
                filters.append(f"[camfull]format=yuv420p[{video_label}]")
            else:
                filters.append(
                    f"[camfull]scale={width}:{height}:force_original_aspect_ratio=increase,"
                    f"crop={width}:{height}[{video_label}]"
                )
        else:
            assert screen_i is not None
            filters.append(
                f"[{screen_i}:v]fps={fps},{mask_filter}format=yuv420p[{video_label}]"
            )
        if shape:
            filters.append(shape)

        # Do NOT setpts=PTS-STARTPTS here — that resets video independently from audio
        # and causes "lips move, then sound" (video leads). Keep wall-clock PTS;
        # the muxer shifts everything together with avoid_negative_ts=make_zero.
        # The UI preview is deliberately downscaled before JPEG encoding.  A
        # 10fps 960px-wide frame feels responsive while avoiding full-HD JPEG
        # writes competing with the actual recording pipeline.
        if config.camera_feed and not config.include_screen:
            filters.append(
                "[vout]split=2[vrec][vpre];"
                "[vpre]fps=10,scale=960:-2:flags=fast_bilinear[vprev]"
            )
        else:
            filters.append(
                f"[vout]fps={fps},split=2[vrec][vpre];"
                f"[vpre]fps=10,scale=960:-2:flags=fast_bilinear[vprev]"
            )

        audio_map: str | None = None
        if audio_i is not None:
            # Apply the user-confirmed semantic correction at the recorder boundary.
            # Positive advance moves audio earlier; negative values delay it.
            audio_shift_s = config.audio_advance_ms / 1000.0
            pts = (
                f"PTS-{audio_shift_s:g}/TB"
                if audio_shift_s >= 0
                else f"PTS+{abs(audio_shift_s):g}/TB"
            )
            audio_filters = (
                f"[{audio_i}:a]"
                f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                f"highpass=f=80,lowpass=f=15000,"
            )
            # A direct microphone needs its capture timing left alone. The optional
            # mic+system mix alone gets bounded drift correction for long recordings.
            if config.include_system:
                audio_filters += "aresample=async=1,"
            audio_filters += f"asetpts={pts}[aout]"
            filters.append(audio_filters)
            audio_map = "[aout]"

        cmd += ["-filter_complex", ";".join(filters)]
        cmd += ["-map", "[vrec]"]
        if audio_map:
            cmd += ["-map", audio_map]

        # Screen capture stays small. A camera-only file keeps more detail.
        # zerolatency on both stops the encoder from holding frames, which
        # made the live preview jump.
        if config.include_screen:
            video_codec = ["-preset", "veryfast", "-tune", "zerolatency", "-crf", "23"]
        else:
            video_codec = [
                "-preset",
                "veryfast",
                "-tune",
                "zerolatency",
                "-crf",
                "18",
                # The tune would stamp a constant frame rate over late mattes
                # and make a pause play back as a jump.
                "-x264-params",
                "force-cfr=0",
            ]
        cmd += [
            # Shared t=0 for all streams (preserves relative A/V + PiP timing).
            "-avoid_negative_ts",
            "make_zero",
            "-c:v",
            "libx264",
            *video_codec,
            "-pix_fmt",
            "yuv420p",
            # No -r here — it regenerates video timestamps and breaks lip-sync.
        ]
        if audio_map:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        # Camera-only frames already carry their capture time. The default
        # CFR mode invents pictures when a matte arrives late.
        if config.camera_feed and not config.include_screen:
            cmd += output_sync_args(ffmpeg)
        cmd += ["-max_muxing_queue_size", "9999", str(output)]

        # Second output is JPEG-only (no audio) — does not remux A/V of the MP4.
        RECORD_PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
        cmd += [
            "-map",
            "[vprev]",
            "-an",
            "-f",
            "image2",
            "-update",
            "1",
            "-atomic_writing",
            "1",
            "-q:v",
            "8",
            str(RECORD_PREVIEW_PATH),
        ]
        return cmd
