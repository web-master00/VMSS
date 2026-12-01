"""Camera look filters and background compositing."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from screen_recorder.background import MODEL_PATH, SegmentationUnavailable, blend, ensure_segmenter
from screen_recorder.effects import CameraEffect, camera_filter, preview_filter
from screen_recorder.recorder import RecordConfig, Recorder


class CameraEffectTests(unittest.TestCase):
    def test_unknown_choices_fall_back(self) -> None:
        effect = CameraEffect.from_payload(
            {"camera_tint": "neon", "background": "hologram", "background_color": "blue"}
        )
        self.assertEqual(effect.tint, "none")
        self.assertEqual(effect.background, "off")
        self.assertEqual(effect.background_color, "#241430")

    def test_image_background_requires_a_file(self) -> None:
        effect = CameraEffect(background="image", background_image="/tmp/does-not-exist-vmss.png")
        with self.assertRaises(RuntimeError):
            effect.validate()

    def test_plain_pip_filter_matches_the_original_chain(self) -> None:
        chain = camera_filter(CameraEffect(), 2, 25, "cam", pip=(320, 240))
        self.assertEqual(
            chain,
            "[2:v]fps=25,"
            "scale=320:240:force_original_aspect_ratio=decrease,"
            "pad=320:240:(ow-iw)/2:(oh-ih)/2,"
            "format=yuv420p[cam]",
        )

    def test_style_filters_are_applied_before_the_overlay(self) -> None:
        effect = CameraEffect(blur=True, tint="warm", frame=True, rounded=True)
        chain = camera_filter(effect, 1, 25, "cam", pip=(320, 240))
        self.assertIn("gblur=sigma=10", chain)
        self.assertIn("colorbalance=rs=0.10", chain)
        self.assertIn("drawbox=", chain)
        self.assertIn("geq=", chain)
        self.assertIn("\\,", chain)
        self.assertTrue(chain.endswith("format=yuva420p[cam]"))
        preview = preview_filter(effect, 640, 360)
        self.assertNotIn("scale=", preview)
        self.assertIn("format=rgba", preview)

    def test_recording_command_keeps_v4l2_for_style_only(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=True,
            include_camera=True,
            include_mic=False,
            include_system=False,
            camera_device="/dev/video0",
            effect=CameraEffect(blur=True, tint="mono"),
        )
        with patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))
        self.assertIn("v4l2", command)
        self.assertNotIn("bgr24", command)
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("gblur=sigma=10", graph)
        self.assertIn("hue=s=0", graph)

    def test_segmented_background_uses_a_raw_pipe(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=True,
            include_camera=True,
            include_mic=False,
            include_system=False,
            camera_device="/dev/video0",
            effect=CameraEffect(background="blur", rounded=True),
            camera_feed="pipe:17",
            camera_feed_fd=17,
            camera_feed_size=(640, 360),
        )
        with patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))
        self.assertIn("pipe:17", command)
        self.assertIn("bgr24", command)
        self.assertNotIn("v4l2", command)
        self.assertNotIn("/dev/video0", command)
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("geq=", graph)


class BackgroundBlendTests(unittest.TestCase):
    def test_color_replaces_only_the_background(self) -> None:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[:] = (10, 20, 30)
        mask = np.zeros((8, 8), dtype=np.float32)
        mask[2:6, 2:6] = 1
        effect = CameraEffect(background="color", background_color="#00ff00")
        mixed = blend(frame, mask, effect)
        self.assertEqual(tuple(mixed[0, 0]), (0, 255, 0))
        self.assertEqual(tuple(mixed[3, 3]), (10, 20, 30))

    def test_full_person_mask_keeps_the_camera(self) -> None:
        frame = np.full((4, 4, 3), 40, dtype=np.uint8)
        mask = np.ones((4, 4), dtype=np.float32)
        mixed = blend(frame, mask, CameraEffect(background="blur"))
        self.assertTrue(np.array_equal(mixed, frame))

    def test_model_mask_has_the_frame_shape(self) -> None:
        if not MODEL_PATH.is_file():
            self.skipTest("segmentation model is not installed")
        try:
            ensure_segmenter()
        except SegmentationUnavailable as exc:
            self.skipTest(str(exc))
        from screen_recorder.background import _SEGMENTER

        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frame[20:70, 60:110] = (180, 160, 140)
        mask = _SEGMENTER.mask(frame)
        self.assertEqual(mask.shape, (90, 160))
        self.assertGreaterEqual(float(mask.min()), 0.0)
        self.assertLessEqual(float(mask.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
