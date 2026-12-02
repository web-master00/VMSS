"""Focused tests for backend selection and Wayland ffmpeg input construction."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from screen_recorder.devices import capture_backend, session_type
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

    def test_camera_only_fills_the_screen_frame(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=False,
            include_camera=True,
            include_mic=False,
            include_system=False,
            camera_device="/dev/video0",
        )
        with patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))
        graph = command[command.index("-filter_complex") + 1]
        self.assertNotIn("overlay=", graph)
        self.assertIn("scale=1920:1080:force_original_aspect_ratio=increase", graph)
        self.assertIn("crop=1920:1080[vout]", graph)


if __name__ == "__main__":
    unittest.main()
