"""Correctness of the portable compositor and its OpenCV fallback."""

from __future__ import annotations

import unittest

import numpy as np

from screen_recorder.composite import BlendError, build_native, compose_bgr, using_native


def reference(foreground, background, alpha):
    from screen_recorder.composite import _alpha_u8

    matte = np.asarray(alpha, dtype=np.float32)
    if matte.ndim == 3:
        matte = matte[:, :, 0]
    scale = _alpha_u8(matte).astype(np.uint16)
    inverse = np.uint16(255) - scale
    mixed = foreground.astype(np.uint16) * scale[..., None] + background.astype(np.uint16) * inverse[..., None]
    return ((mixed + np.uint16(127)) // np.uint16(255)).astype(np.uint8)


class NativeBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build_native()
        if not using_native():
            raise unittest.SkipTest("The portable blender did not load.")

    def test_transparent_keeps_the_background(self) -> None:
        foreground = np.full((6, 8, 3), 30, np.uint8)
        background = np.full((6, 8, 3), 200, np.uint8)
        alpha = np.zeros((6, 8), np.float32)
        mixed = compose_bgr(foreground, background, alpha)
        self.assertTrue(np.array_equal(mixed, background))

    def test_opaque_keeps_the_camera(self) -> None:
        foreground = np.full((5, 7, 3), (10, 20, 40), np.uint8)
        background = np.full((5, 7, 3), 5, np.uint8)
        alpha = np.ones((5, 7), np.float32)
        mixed = compose_bgr(foreground, background, alpha)
        self.assertTrue(np.array_equal(mixed, foreground))

    def test_partial_matches_the_reference(self) -> None:
        rng = np.random.default_rng(4)
        foreground = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        background = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        alpha = rng.random((48, 64), dtype=np.float32)
        mixed = compose_bgr(foreground, background, alpha)
        self.assertTrue(np.array_equal(mixed, reference(foreground, background, alpha)))

    def test_several_resolutions(self) -> None:
        rng = np.random.default_rng(9)
        for height, width in ((1, 1), (2, 3), (17, 19), (90, 160)):
            foreground = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            background = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            alpha = rng.random((height, width), dtype=np.float32)
            mixed = compose_bgr(foreground, background, alpha)
            self.assertTrue(np.array_equal(mixed, reference(foreground, background, alpha)))

    def test_noncontiguous_and_negative_stride_match_the_reference(self) -> None:
        rng = np.random.default_rng(11)
        foreground = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
        background = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
        alpha = rng.random((20, 30), dtype=np.float32)
        flipped = foreground[:, ::-1, :]
        wider = np.zeros((20, 40, 3), np.uint8)
        wider[:, 5:35, :] = background
        window = wider[:, 5:35, :]
        wide_alpha = np.zeros((20, 40), np.float32)
        wide_alpha[:, 5:35] = alpha
        taken = wide_alpha[:, 5:35]
        self.assertFalse(flipped.flags.c_contiguous)
        self.assertFalse(window.flags.c_contiguous)
        self.assertFalse(taken.flags.c_contiguous)
        mixed = compose_bgr(flipped, window, taken)
        self.assertTrue(np.array_equal(mixed, reference(flipped, window, taken)))

    def test_a_single_channel_matte_is_accepted(self) -> None:
        foreground = np.full((4, 4, 3), 80, np.uint8)
        background = np.zeros((4, 4, 3), np.uint8)
        alpha = np.full((4, 4, 1), 0.5, np.float32)
        mixed = compose_bgr(foreground, background, alpha)
        self.assertTrue(np.array_equal(mixed, reference(foreground, background, alpha)))

    def test_invalid_inputs_are_rejected(self) -> None:
        frame = np.zeros((4, 4, 3), np.uint8)
        alpha = np.ones((4, 4), np.float32)
        with self.assertRaises(BlendError):
            compose_bgr(frame, frame[:, :, :2], alpha)
        with self.assertRaises(BlendError):
            compose_bgr(frame, frame, np.ones((3, 3), np.float32))
        with self.assertRaises(BlendError):
            compose_bgr(np.zeros((0, 4, 3), np.uint8), np.zeros((0, 4, 3), np.uint8), np.zeros((0, 4), np.float32))

    def test_uint8_coverage_matches_the_float_blend(self) -> None:
        from screen_recorder.composite import _alpha_u8

        rng = np.random.default_rng(5)
        foreground = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
        background = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
        alpha = rng.random((24, 32), dtype=np.float32)
        floated = compose_bgr(foreground, background, alpha).copy()
        covered = compose_bgr(foreground, background, _alpha_u8(alpha)).copy()
        self.assertTrue(np.array_equal(floated, covered))

    def test_upsampled_coverage_stays_within_one_level_of_the_float_matte(self) -> None:
        import cv2

        from screen_recorder.background import _coverage
        from screen_recorder.composite import _alpha_u8

        rng = np.random.default_rng(6)
        small = rng.random((18, 32), dtype=np.float32)
        full = cv2.resize(small, (160, 90), interpolation=cv2.INTER_LINEAR)
        reference = _alpha_u8(np.clip(full, 0.0, 1.0))
        covered = _coverage(np.clip(small, 0.0, 1.0), 160, 90)
        delta = np.abs(reference.astype(np.int16) - covered.astype(np.int16))
        self.assertLessEqual(int(delta.max()), 1)

    def test_a_missing_library_still_blends(self) -> None:
        from screen_recorder import composite as composite_module

        composite_module._reset_library()
        original = composite_module._LIBRARY_PATH
        composite_module._LIBRARY_PATH = original.with_name("missing-blend.so")
        try:
            rng = np.random.default_rng(7)
            foreground = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            background = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            alpha = rng.random((8, 8), dtype=np.float32)
            mixed = compose_bgr(foreground, background, alpha)
            self.assertFalse(composite_module.using_native())
            self.assertIn("not installed", composite_module.native_load_error())
            self.assertEqual(mixed.shape, foreground.shape)
        finally:
            composite_module._LIBRARY_PATH = original
            composite_module._reset_library()

    def test_two_results_stay_independent(self) -> None:
        foreground = np.full((4, 4, 3), 255, np.uint8)
        background = np.zeros((4, 4, 3), np.uint8)
        first = compose_bgr(foreground, background, np.ones((4, 4), np.float32)).copy()
        second = compose_bgr(foreground, background, np.zeros((4, 4), np.float32)).copy()
        self.assertEqual(int(first[0, 0, 0]), 255)
        self.assertEqual(int(second[0, 0, 0]), 0)

    def test_the_build_does_not_request_a_specific_cpu(self) -> None:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        script = (root / "packaging" / "build-deb.sh").read_text()
        source = (root / "screen_recorder" / "composite.py").read_text()
        for text in (script, source):
            self.assertNotIn("-mavx", text)
            self.assertNotIn("-march", text)

    def test_native_is_faster_than_the_opencv_path_at_1080p(self) -> None:
        import time

        from screen_recorder import composite as composite_module

        rng = np.random.default_rng(1)
        foreground = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        background = np.empty_like(foreground)
        background[:] = (102, 160, 35)
        # A recording matte is mostly decided. Random partial alpha is the slow case.
        alpha = np.zeros((1080, 1920), np.float32)
        alpha[:, :1700] = 1.0
        alpha[:, 1700:] = rng.random((1080, 220), dtype=np.float32)

        def native() -> None:
            compose_bgr(foreground, background, alpha)

        def opencv() -> None:
            out = np.empty_like(foreground)
            composite_module._opencv_blend(
                foreground,
                background,
                alpha,
                out,
            )

        for _ in range(2):
            native()
            opencv()
        native_ms = _median_ms(native, 12)
        opencv_ms = _median_ms(opencv, 12)
        self.assertLess(native_ms, opencv_ms / 2)


def _median_ms(fn, count: int) -> float:
    import time

    samples = []
    for _ in range(count):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    return samples[len(samples) // 2]


if __name__ == "__main__":
    unittest.main()
