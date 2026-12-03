"""Camera look filters and background compositing."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from screen_recorder.background import (
    MODEL_PATH,
    SegmentationUnavailable,
    CameraFeed,
    CutProfile,
    blend,
    ensure_segmenter,
    close_holes,
    ease_outline,
    hold_mask,
    matting_input_size,
    format_delivery,
    pace_due,
    pick_profile,
    shift_mask,
    skipped_frames,
    fit_matte,
    privacy_frame,
    select_providers,
    snap_mask_edges,
    stabilize_matte,
    smooth_silhouette,
    solidify_mask,
)
from screen_recorder.effects import (
    CameraEffect,
    camera_filter,
    frame_size,
    load_saved_look,
    output_shape_chain,
    remember_background_image,
    save_look,
)
from screen_recorder.recorder import RecordConfig, Recorder


class CameraEffectTests(unittest.TestCase):
    def test_unknown_choices_fall_back(self) -> None:
        effect = CameraEffect.from_payload(
            {"shape": "hexagon", "background": "hologram", "background_color": "blue"}
        )
        self.assertEqual(effect.shape, "full")
        self.assertEqual(effect.background, "off")
        self.assertEqual(effect.background_color, "#241430")
        self.assertEqual(effect.quality, "auto")

    def test_quality_choice_is_kept(self) -> None:
        effect = CameraEffect.from_payload({"quality": "high", "background": "color"})
        self.assertEqual(effect.quality, "high")
        effect = CameraEffect.from_payload({"quality": "cinematic"})
        self.assertEqual(effect.quality, "auto")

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

    def test_shapes_fit_inside_a_widescreen_frame(self) -> None:
        self.assertEqual(frame_size(1920, 1080, "full"), (1920, 1080))
        self.assertEqual(frame_size(1920, 1080, "landscape"), (1920, 1080))
        self.assertEqual(frame_size(1920, 1080, "square"), (1080, 1080))
        self.assertEqual(frame_size(1920, 1080, "round"), (1080, 1080))
        reel_w, reel_h = frame_size(1920, 1080, "reel")
        self.assertGreater(reel_h, reel_w)
        self.assertEqual(reel_w % 2, 0)
        self.assertEqual(reel_h % 2, 0)
        self.assertIsNone(output_shape_chain(CameraEffect(), 1920, 1080, 25))
        circle = output_shape_chain(CameraEffect(shape="round"), 1920, 1080, 25)
        self.assertIn("crop=1080:1080", circle)
        self.assertIn("geq=", circle)
        self.assertIn("color=c=black:s=1080x1080", circle)
        soft = output_shape_chain(CameraEffect(shape="landscape", rounded=True), 1920, 1080, 25)
        self.assertIn("crop=1920:1080", soft)
        self.assertIn("geq=", soft)

    def test_chosen_background_image_is_remembered(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            chosen = root / "room.jpg"
            chosen.write_bytes(b"jpeg")
            store = root / "camera-look.json"
            folder = root / "backgrounds"
            stored = remember_background_image(chosen, folder)
            self.assertTrue(stored.is_file())
            self.assertEqual(stored.parent, folder)
            save_look(
                CameraEffect(background="image", background_image=str(stored)),
                store,
            )
            loaded = load_saved_look(store)
        self.assertEqual(loaded["background"], "image")
        self.assertEqual(loaded["background_image"], str(stored))

    def test_missing_saved_image_is_not_selected(self) -> None:
        with TemporaryDirectory() as tmp:
            store = Path(tmp) / "camera-look.json"
            save_look(
                CameraEffect(background="image", background_image=str(Path(tmp) / "gone.jpg")),
                store,
            )
            loaded = load_saved_look(store)
        self.assertEqual(loaded["background"], "off")
        self.assertEqual(loaded["background_image"], "")

    def test_shape_crops_the_screen_without_replacing_the_camera(self) -> None:
        config = RecordConfig(
            output_dir=Path("/tmp"),
            include_screen=True,
            include_camera=True,
            include_mic=False,
            include_system=False,
            camera_device="/dev/video0",
            effect=CameraEffect(shape="square", rounded=True),
        )
        with patch("screen_recorder.recorder.screen_size", return_value=(1920, 1080)):
            command = Recorder()._build_command("ffmpeg", config, Path("/tmp/out.mp4"))
        self.assertIn("v4l2", command)
        self.assertNotIn("bgr24", command)
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("crop=1080:1080", graph)
        self.assertIn("geq=", graph)
        self.assertNotIn("gblur", graph)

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

    def test_hair_stays_partial_and_the_body_stays_solid(self) -> None:
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, 16:] = 220
        alpha = np.zeros((32, 32), dtype=np.float32)
        alpha[:, 20:] = 0.95
        alpha[:, 12:20] = 0.4
        fitted = fit_matte(alpha, frame)
        self.assertGreater(float(fitted[:, 24].mean()), 0.85)
        self.assertLess(float(fitted[:, 2].mean()), 0.12)
        self.assertGreater(float(fitted[:, 15].mean()), 0.1)
        self.assertLess(float(fitted[:, 15].mean()), 0.9)

    def test_a_moved_hand_is_not_kept_from_the_previous_matte(self) -> None:
        previous = np.zeros((8, 40), dtype=np.float32)
        previous[:, :12] = 1.0
        current = np.zeros((8, 40), dtype=np.float32)
        current[:, 24:] = 1.0
        mixed = stabilize_matte(current, previous)
        self.assertLess(float(mixed[:, 4].mean()), 0.05)
        self.assertGreater(float(mixed[:, 30].mean()), 0.9)

    def test_a_still_soft_edge_is_eased(self) -> None:
        previous = np.full((4, 4), 0.45, dtype=np.float32)
        current = np.full((4, 4), 0.55, dtype=np.float32)
        mixed = stabilize_matte(current, previous)
        self.assertGreater(float(mixed[0, 0]), 0.45)
        self.assertLess(float(mixed[0, 0]), 0.55)

    def test_a_failed_cut_does_not_show_the_camera(self) -> None:
        frame = np.full((6, 8, 3), 200, dtype=np.uint8)
        hidden = privacy_frame(frame.shape, CameraEffect(background="color", background_color="#00ff00"))
        self.assertFalse(np.array_equal(hidden, frame))
        self.assertEqual(tuple(hidden[0, 0]), (0, 255, 0))

    def test_a_slow_model_is_not_used_when_a_fast_one_fits(self) -> None:
        slow = CutProfile("modnet", "CPUExecutionProvider", True, 80.0)
        fast_plain = CutProfile("selfie", "opencv-dnn", False, 18.0)
        fast_refine = CutProfile("selfie", "opencv-dnn", True, 22.0)
        detailed = CutProfile("modnet", "CUDAExecutionProvider", True, 12.0)
        auto = pick_profile([slow, fast_plain, fast_refine], "auto")
        self.assertEqual(auto.model, "selfie")
        self.assertTrue(auto.refine)
        performance = pick_profile([slow, fast_plain, fast_refine], "performance")
        self.assertEqual((performance.model, performance.refine), ("selfie", False))
        high = pick_profile([slow, fast_plain, fast_refine, detailed], "high")
        self.assertEqual(high.provider, "CUDAExecutionProvider")
        fallback = pick_profile([slow, fast_plain], "high")
        self.assertEqual(fallback.model, "selfie")
        # A model whose median equals the frame budget, with a worse p95,
        # does not beat a faster cut that still has headroom.
        barely = CutProfile("modnet", "CPUExecutionProvider", False, 34.0, 37.0)
        auto_again = pick_profile([barely, fast_plain, fast_refine], "auto")
        self.assertEqual(auto_again.model, "selfie")
        self.assertTrue(auto_again.refine)

    def test_a_startup_stall_is_not_added_to_later_frames(self) -> None:
        tick = 1.0 / 30.0
        # The first frame was captured at 0 and is ready only after a 500 ms
        # model measurement. It is written then, not held for another 500 ms.
        first = pace_due(0.500, 0.000, None, tick)
        self.assertAlmostEqual(first, 0.500, places=3)
        # The next camera frame is already captured by the time it is ready.
        second = pace_due(0.570, 0.560, first, tick)
        self.assertAlmostEqual(second, 0.570, places=3)
        self.assertLess(second - first, 0.080)
        # A one second stall behaves the same way.
        late_first = pace_due(1.000, 0.000, None, tick)
        following = pace_due(1.080, 1.060, late_first, tick)
        self.assertLess(following - late_first, 0.090)

    def test_a_natural_camera_cadence_is_written_when_it_arrives(self) -> None:
        tick = 1.0 / 30.0
        last = None
        extra = 0.0
        # About 14 fps, the arrival interval measured on the test webcam.
        # Each frame is ready a few milliseconds after capture.
        for index in range(40):
            captured = index * 0.070
            ready = captured + 0.004
            due = pace_due(ready, captured, last, tick)
            extra += due - ready
            last = due
        self.assertLess(extra, tick)
        # A steady 30 fps stream stays on that cadence too.
        last = None
        extra = 0.0
        for index in range(40):
            captured = index * tick
            ready = captured + 0.002
            due = pace_due(ready, captured, last, tick)
            extra += due - ready
            last = due
        self.assertLess(extra, tick)

    def test_frames_stay_one_tick_apart_when_they_arrive_together(self) -> None:
        tick = 1.0 / 30.0
        first = pace_due(1.000, 0.990, None, tick)
        burst = pace_due(1.010, 1.005, first, tick)
        self.assertAlmostEqual(burst, first + tick, places=3)

    def test_irregular_arrivals_follow_the_camera(self) -> None:
        tick = 1.0 / 30.0
        # ready time, capture time. Gaps are 20, 80, 25 and 200 ms.
        events = [
            (0.000, 0.000),
            (0.020, 0.015),
            (0.100, 0.095),
            (0.125, 0.120),
            (0.330, 0.320),
        ]
        last = None
        written = []
        for ready, captured in events:
            due = pace_due(ready, captured, last, tick)
            written.append(due)
            last = due
        gaps = [b - a for a, b in zip(written, written[1:])]
        self.assertGreaterEqual(min(gaps), tick - 0.001)
        self.assertGreater(gaps[1], 0.060)
        self.assertGreater(gaps[3], 0.180)
        self.assertLess(max(gaps), 0.400)

    def test_slow_encoding_does_not_add_a_fixed_wait(self) -> None:
        tick = 1.0 / 30.0
        last = pace_due(0.100, 0.030, None, tick)
        # The encoder is already 100 ms late. The next frame is written when
        # it is ready, not 400 ms after that.
        nxt = pace_due(0.200, 0.063, last, tick)
        self.assertAlmostEqual(nxt, 0.200, places=3)

    def test_variable_frame_rate_tracks_arrivals(self) -> None:
        tick = 1.0 / 30.0
        last = None
        written = []
        # 15 fps, then 30 fps. Capture is slightly before the frame is ready.
        for step in (1 / 15, 1 / 15, 1 / 30, 1 / 30):
            captured = 0.0 if not written else written[-1] + step - 0.005
            ready = captured + 0.005
            due = pace_due(ready, captured, last, tick)
            written.append(due)
            last = due
        gaps = [b - a for a, b in zip(written, written[1:])]
        self.assertGreater(gaps[0], 0.060)
        self.assertAlmostEqual(gaps[2], tick, places=2)

    def test_replaced_frame_ids_are_counted(self) -> None:
        self.assertEqual(skipped_frames(-1, 0), 0)
        self.assertEqual(skipped_frames(0, 1), 0)
        self.assertEqual(skipped_frames(0, 2), 1)
        self.assertEqual(skipped_frames(2, 5), 2)

    def test_a_stopped_writer_does_not_hold_a_late_frame(self) -> None:
        # Shutdown writes the last frame without pacing. A frame that is
        # already late is due immediately, so a stop mid-recording does not
        # invent another wait.
        tick = 1.0 / 30.0
        due = pace_due(5.000, 4.200, 4.900, tick)
        self.assertAlmostEqual(due, 5.000, places=3)

    def test_delivery_report_names_each_rate(self) -> None:
        text = format_delivery(
            {
                "negotiated_fps": 30.0,
                "acquisition_fps": 14.5,
                "writer_fps": 2.1,
                "capture_dropped": 6,
                "encode_replaced": 448,
                "skipped_ids": 448,
                "pace_p50_ms": 450.0,
            }
        )
        self.assertIn("negotiated_fps=30.00", text)
        self.assertIn("acquisition_fps=14.50", text)
        self.assertIn("writer_fps=2.10", text)
        self.assertIn("writer_replacements=448", text)

    def test_the_camera_feed_can_be_created_before_a_size_is_known(self) -> None:
        feed = CameraFeed()
        self.assertEqual(feed._opened_size, (0, 0))

    def test_cpu_stays_available_when_no_gpu_provider_is_installed(self) -> None:
        chosen = select_providers(["CPUExecutionProvider"])
        self.assertEqual(chosen, ["CPUExecutionProvider"])
        chosen = select_providers(["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(chosen[0], "CUDAExecutionProvider")
        self.assertIn("CPUExecutionProvider", chosen)

    def test_matting_size_stays_on_the_model_grid(self) -> None:
        width, height = matting_input_size(1280, 720)
        self.assertEqual(width % 32, 0)
        self.assertEqual(height % 32, 0)
        self.assertEqual(max(width, height), 320)

    def test_stray_hairs_fold_into_a_smooth_silhouette(self) -> None:
        mask = np.zeros((80, 80), dtype=np.float32)
        yy, xx = np.ogrid[:80, :80]
        mask[(yy - 34) ** 2 + (xx - 36) ** 2 <= 16 ** 2] = 1.0
        mask[10:28, 58] = 0.85
        mask[70, 70] = 0.95
        smooth = smooth_silhouette(mask)
        self.assertGreater(float(smooth[34, 36]), 0.95)
        self.assertLess(float(smooth[12, 58]), 0.15)
        self.assertLess(float(smooth[70, 70]), 0.15)
        fringe = int(((smooth > 0.2) & (smooth < 0.8)).sum())
        self.assertGreater(fringe, 20)

    def test_a_hole_inside_the_outline_is_filled(self) -> None:
        mask = np.zeros((80, 80), dtype=np.float32)
        yy, xx = np.ogrid[:80, :80]
        outer = (yy - 40) ** 2 + (xx - 40) ** 2 <= 28 ** 2
        inner = (yy - 40) ** 2 + (xx - 40) ** 2 <= 8 ** 2
        mask[outer] = 1.0
        mask[inner] = 0.0
        smooth = smooth_silhouette(mask)
        self.assertGreater(float(smooth[40, 40]), 0.95)

    def test_a_gap_open_to_the_room_stays_open(self) -> None:
        mask = np.ones((60, 80), dtype=np.float32)
        mask[:, :5] = 0.0
        mask[20:40, 5:40] = 0.0
        smooth = smooth_silhouette(mask)
        self.assertLess(float(smooth[30, 20]), 0.2)
        self.assertGreater(float(smooth[10, 50]), 0.95)

    def test_a_hole_closes_without_moving_the_rim(self) -> None:
        mask = np.zeros((40, 40), dtype=np.float32)
        mask[6:34, 6:34] = 1.0
        mask[5, 6:34] = 0.4
        mask[18:22, 18:22] = 0.0
        closed = close_holes(mask)
        self.assertGreater(float(closed[20, 20]), 0.95)
        self.assertAlmostEqual(float(closed[5, 20]), 0.4, places=4)

    def test_a_small_rim_change_is_eased(self) -> None:
        flowed = np.full((8, 8), 0.40, dtype=np.float32)
        fresh = np.full((8, 8), 0.55, dtype=np.float32)
        mixed = ease_outline(flowed, fresh)
        self.assertAlmostEqual(float(mixed[0, 0]), 0.4525, places=3)

    def test_a_real_move_takes_the_new_cut(self) -> None:
        flowed = np.zeros((8, 8), dtype=np.float32)
        flowed[:, :4] = 1.0
        fresh = np.zeros((8, 8), dtype=np.float32)
        fresh[:, 4:] = 1.0
        mixed = ease_outline(flowed, fresh)
        self.assertGreater(float(mixed[0, 6]), 0.9)
        self.assertLess(float(mixed[0, 1]), 0.1)

    def test_a_hole_in_the_person_is_filled(self) -> None:
        mask = np.ones((32, 32), dtype=np.float32)
        mask[14:18, 14:18] = 0
        solid = solidify_mask(mask)
        self.assertGreater(float(solid[16, 16]), 0.8)

    def test_sure_room_drops_the_old_cut_immediately(self) -> None:
        high = np.full((4, 4), 1.0, dtype=np.float32)
        room = np.full((4, 4), 0.05, dtype=np.float32)
        held = hold_mask(room, high, dt=1.0 / 30.0)
        self.assertLess(float(held[0, 0]), 0.1)

    def test_the_new_cut_replaces_the_old_one_immediately(self) -> None:
        high = np.full((4, 4), 0.9, dtype=np.float32)
        hair = np.full((4, 4), 0.4, dtype=np.float32)
        held = hold_mask(hair, high, dt=1.0 / 30.0)
        self.assertAlmostEqual(float(held[0, 0]), 0.4, places=5)

    def test_the_previous_cut_follows_motion(self) -> None:
        previous = np.zeros((40, 48), dtype=np.float32)
        previous[10:30, 8:20] = 1.0
        previous_gray = np.zeros((40, 48), dtype=np.uint8)
        previous_gray[10:30, 8:20] = 220
        gray = np.zeros((40, 48), dtype=np.uint8)
        gray[10:30, 16:28] = 220
        moved = shift_mask(previous, previous_gray, gray)
        stayed = float(moved[10:30, 8:14].mean())
        followed = float(moved[10:30, 16:28].mean())
        self.assertGreater(followed, stayed)

    def test_a_moved_hand_does_not_leave_a_ghost(self) -> None:
        previous = np.zeros((40, 48), dtype=np.float32)
        previous[10:30, 8:20] = 1.0
        previous_gray = np.zeros((40, 48), dtype=np.uint8)
        previous_gray[10:30, 8:20] = 80
        gray = np.zeros((40, 48), dtype=np.uint8)
        gray[10:30, 16:28] = 80
        before = np.zeros((40, 48, 3), dtype=np.uint8)
        before[10:30, 8:20] = (40, 30, 160)
        after = np.zeros((40, 48, 3), dtype=np.uint8)
        after[10:30, 16:28] = (40, 30, 160)
        after[10:30, 8:16] = (230, 230, 230)
        moved = shift_mask(
            previous,
            previous_gray,
            gray,
            previous_color=before,
            color=after,
        )
        self.assertLess(float(moved[10:30, 8:14].mean()), 0.2)

    def test_the_mask_snaps_to_a_real_edge(self) -> None:
        frame = np.zeros((48, 48, 3), dtype=np.uint8)
        frame[:, 24:] = 255
        mask = np.zeros((48, 48), dtype=np.float32)
        mask[:, 18:] = 1
        import cv2

        soft = cv2.GaussianBlur(mask, (0, 0), 4)
        snapped = snap_mask_edges(soft, frame)
        raw_step = abs(float(soft[:, 25].mean() - soft[:, 23].mean()))
        snap_step = abs(float(snapped[:, 25].mean() - snapped[:, 23].mean()))
        self.assertGreater(snap_step, raw_step)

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
