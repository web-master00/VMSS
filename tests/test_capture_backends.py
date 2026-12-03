"""Focused tests for backend selection and Wayland ffmpeg input construction."""

from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from screen_recorder.devices import capture_backend, mjpeg_mode_from_listing, session_type
from screen_recorder.recorder import RecordConfig, Recorder


class CaptureBackendTests(unittest.TestCase):
    def test_wayland_session_selects_portal_backend(self) -> None:
        with patch.dict(
            os.environ,
            {"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0"},
            clear=False,
        ):
            self.assertEqual(session_type(), "wayland")
            self.assertEqual(capture_backend(), "portal")

    def test_rawvideo_command_uses_pipe_stdin_at_portal_dimensions(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=True,
            include_camera=False,
            include_mic=False,
            include_system=False,
            screen_backend="rawvideo",
            screen_width=1600,
            screen_height=900,
        )
        with patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))

        self.assertIn("rawvideo", command)
        self.assertIn("pipe:0", command)
        self.assertIn("1600x900", command)
        self.assertIn("bgra", command)

    def test_x11_command_keeps_x11grab_input(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=True,
            include_camera=False,
            include_mic=False,
            include_system=False,
            screen_backend="x11grab",
            display=":99",
        )
        with patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))

        self.assertIn("x11grab", command)
        self.assertIn(":99", command)
        self.assertNotIn("pipe:0", command)
        self.assertIn("23", command)
        self.assertIn("zerolatency", command)

    def test_camera_only_keeps_the_camera_frame(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=False,
            include_camera=True,
            include_mic=False,
            include_system=False,
            camera_device="/dev/video0",
        )
        with (
            patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)),
            patch("screen_recorder.devices.best_mjpeg_mode", return_value=(1920, 1080)),
        ):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))
        graph = command[command.index("-filter_complex") + 1]
        self.assertNotIn("overlay=", graph)
        self.assertNotIn("force_original_aspect_ratio=increase", graph)
        self.assertIn("1920x1080", command)
        self.assertIn("18", command)
        self.assertIn("zerolatency", command)
        self.assertIn("-atomic_writing", command)
        self.assertIn("force-cfr=0", command)

    def test_processed_camera_frames_are_not_duplicated(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=False,
            include_camera=True,
            include_mic=False,
            include_system=False,
            camera_device="/dev/video0",
            camera_feed="pipe:3",
            camera_feed_fd=3,
            camera_feed_size=(1280, 720),
        )
        with patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))
        graph = command[command.index("-filter_complex") + 1]
        self.assertNotIn("fps=25", graph)
        self.assertIn("split=2", graph)
        self.assertIn("-vsync", command)
        self.assertEqual(command[command.index("-vsync") + 1], "0")
        self.assertNotIn("-fps_mode", command)
        timeline = Recorder()._timeline_plan(config)
        self.assertIn("passthrough, no fps lock", timeline)
        self.assertNotIn("locks to", timeline)

    def test_the_sharpest_30fps_mjpeg_mode_is_chosen(self) -> None:
        listing = """
        [0]: 'YUYV' (YUYV 4:2:2)
                Size: Discrete 1920x1080
                        Interval: Discrete 0.033s (30.000 fps)
        [1]: 'MJPG' (Motion-JPEG, compressed)
                Size: Discrete 1280x720
                        Interval: Discrete 0.033s (30.000 fps)
                Size: Discrete 1920x1080
                        Interval: Discrete 0.067s (15.000 fps)
                        Interval: Discrete 0.033s (30.000 fps)
                Size: Discrete 3840x2160
                        Interval: Discrete 0.033s (30.000 fps)
        """
        self.assertEqual(mjpeg_mode_from_listing(listing), (1920, 1080))

    def test_frame_gap_uses_the_requested_rate(self) -> None:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("ffmpeg is not installed")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "slow.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=32x32:r=2:d=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
                ],
                check=True,
            )
            data = Recorder.probe_file_data(path, requested_fps=30)
        self.assertIn("stored_fps=", data["frame_check"])
        self.assertIn("requested_fps=30", data["frame_check"])
        self.assertGreaterEqual(data["video_frame_gap"], 20)


if __name__ == "__main__":
    unittest.main()
