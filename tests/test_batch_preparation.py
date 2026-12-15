"""Invented-case checks that batched preparation equals ``prepare_case``."""

import unittest
from unittest import mock

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.data import batch_preparation
from guidewire.data.batch_preparation import Frame, model_tensors, scan, worker_count
from guidewire.data.preprocessing import STD, DINOv2Preprocessor


DEPTHS = [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0]
# One 8-bit level of the least stretched channel, in normalized units.
LEVEL = 1 / (255 * min(STD))
CONFIGURATIONS = {
    "full view": {},
    "wire crop": {"wire_localization": True},
    "contrast vessel map": {"image_filters": ("contrast_vessel_enhancement",)},
    "contrast vessel map + wire crop": {"wire_localization": True,
                                        "image_filters": ("contrast_vessel_enhancement",)},
    "filter chain + wire crop": {"wire_localization": True,
                                 "image_filters": ("masked_pixel_filling", "background_flattening",
                                                   "wire_enhancement")},
}


def dark_line(shape, start, end, width=3):
    """Boolean straight line from ``start`` to ``end`` (x, y), ``width`` px wide."""
    t = np.linspace(0, 1, 4 * max(shape))
    line = np.zeros(shape, dtype=bool)
    line[np.clip(np.rint(start[1] + (end[1] - start[1]) * t).astype(int), 0, shape[0] - 1),
         np.clip(np.rint(start[0] + (end[0] - start[0]) * t).astype(int), 0, shape[1] - 1)] = True
    return ndimage.maximum_filter(line, size=width)


def invented_case(seed, size=(200, 180)):
    """A marked goal and six noisy frames with a vessel, a light cursor and an advancing dark wire."""
    rng = np.random.default_rng(seed)
    width, height = size
    start = (int(rng.integers(40, width - 40)), int(rng.integers(30, 50)))
    end = (int(rng.integers(40, width - 40)), int(rng.integers(height - 90, height - 60)))
    vessel = dark_line((height, width), (25, height - 40), (width - 30, 45), width=9)
    frames = []
    for index in range(7):
        pixels = ndimage.gaussian_filter(rng.normal(0, 1, (height, width)), 10)
        pixels = 140 + 25 * pixels / pixels.std()
        pixels[vessel] -= 30
        pixels[dark_line(pixels.shape, start, (end[0] + index, end[1] + 2 * index))] -= 70
        pixels += rng.normal(0, 2.5, pixels.shape)
        pixels[:9] = pixels[-9:] = 255
        pixels[:, :9] = pixels[:, -9:] = 255
        cy, cx = int(rng.integers(30, height - 40)), int(rng.integers(30, width - 40))
        pixels[cy:cy + 9, cx:cx + 6] = 252
        rgb = np.repeat(np.clip(pixels, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        if index == 0:
            # The goal carries a colored target marking.
            rgb[60:66, 80:86] = (230, 30, 30)
        frames.append(Image.fromarray(rgb))
    return {"goal": frames[0], "history": frames[1:], "depth_relative_mm": list(DEPTHS),
            "history_offsets_s": list(DEPTHS)}


def static_overlay(size=(200, 180)):
    width, height = size
    mask = np.zeros((height, width), dtype=bool)
    mask[20:34, width - 60:width - 25] = True
    mask[height - 40:, :50] = True
    return mask


def preprocessor(device="cpu", size=(200, 180), **options):
    return DINOv2Preprocessor(size=56, crop_size=96, static_mask=static_overlay(size),
                              filter_device=device, **options)


class BatchPreparationTests(unittest.TestCase):
    def assertSameTensors(self, actual, expected, filtered):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.float32)
        actual = actual.cpu()
        if not filtered:
            # Without a filter only integer arithmetic and a table lookup separate the two.
            self.assertTrue(torch.equal(actual, expected))
            return
        difference = (actual - expected).abs()
        # Float32 rounding can move a filter output across a half-level; nothing more.
        self.assertLessEqual(float(difference.max()), 2.01 * LEVEL)
        self.assertLess(float((difference > 0).float().mean()), 0.01)

    def assertBatchMatchesCases(self, device):
        cases = [invented_case(seed) for seed in range(3)]
        for name, options in CONFIGURATIONS.items():
            prepare = preprocessor(device, **options)
            filtered = bool(prepare.image_filters)
            expected = [prepare.prepare_case(case) for case in cases]
            for model_history in ("all", "latest", "none"):
                with self.subTest(configuration=name, model_history=model_history, device=device):
                    batch = prepare.prepare_batch([case["goal"] for case in cases],
                                                  [case["history"] for case in cases],
                                                  model_history=model_history)
                    self.assertEqual(batch["goal"].device.type, torch.device(device).type)
                    self.assertSameTensors(batch["goal"], torch.stack([case["goal"] for case in expected]),
                                           filtered)
                    history = torch.stack([case["history"] for case in expected])
                    if model_history == "none":
                        self.assertIsNone(batch["history"])
                    else:
                        self.assertSameTensors(batch["history"],
                                               history if model_history == "all" else history[:, -1:], filtered)
                    if prepare.wire_localization:
                        self.assertEqual([tuple(box) for box in batch["crop_boxes"]],
                                         [tuple(case["preparation"]["wire_crop_box_ltrb"]) for case in expected])
                    else:
                        self.assertIsNone(batch["crop_boxes"])

    def test_batch_matches_prepare_case(self):
        self.assertBatchMatchesCases("cpu")

    def test_wire_crop_is_found_and_differs_between_cases(self):
        # Guards the comparison above against crops that all fall back to the frame center.
        cases = [invented_case(seed) for seed in range(3)]
        boxes = preprocessor(wire_localization=True).prepare_batch(
            [case["goal"] for case in cases], [case["history"] for case in cases])["crop_boxes"]
        self.assertGreater(len({tuple(box) for box in boxes}), 1)
        for left, top, right, bottom in boxes:
            self.assertEqual((right - left, bottom - top), (96, 96))

    def test_scanned_frames_and_mixed_sizes_match_prepare_case(self):
        sizes = ((200, 180), (150, 190), (200, 180), (150, 190))
        cases = [invented_case(10 + index, size) for index, size in enumerate(sizes)]
        options = CONFIGURATIONS["contrast vessel map + wire crop"]
        # Chunks of three split the frames of a case across device batches.
        with mock.patch.object(batch_preparation, "CHUNK_SIZE", 3):
            for scanned in (False, True):
                prepare = DINOv2Preprocessor(size=56, crop_size=96, **options)
                expected = [prepare.prepare_case(case) for case in cases]
                goals = [case["goal"] for case in cases]
                histories = [case["history"] for case in cases]
                if scanned:
                    goals = [prepare.scan(goal, goal=True) for goal in goals]
                    histories = [[prepare.scan(frame) for frame in history] for history in histories]
                with self.subTest(scanned=scanned):
                    batch = prepare.prepare_batch(goals, histories)
                    self.assertSameTensors(batch["goal"], torch.stack([case["goal"] for case in expected]), True)
                    self.assertSameTensors(batch["history"],
                                           torch.stack([case["history"] for case in expected]), True)
                    self.assertEqual([tuple(box) for box in batch["crop_boxes"]],
                                     [tuple(case["preparation"]["wire_crop_box_ltrb"]) for case in expected])

    def test_model_tensors_match_prepare_image(self):
        prepare = DINOv2Preprocessor(size=56)
        rng = np.random.default_rng(0)
        # Square, wide and tall sources: no padding, top/bottom padding, left/right padding.
        for width, height in ((96, 96), (120, 70), (61, 133)):
            maps = rng.integers(0, 256, (2, height, width), dtype=np.uint8)
            with self.subTest(size=(width, height)):
                expected = torch.stack([prepare.prepare_image(Image.fromarray(image).convert("RGB"))["tensor"]
                                        for image in maps])
                actual = model_tensors(prepare, torch.from_numpy(maps))
                self.assertEqual(actual.shape, (2, 3, 56, 56))
                self.assertTrue(torch.equal(actual, expected))

    def test_scan_computes_masks_only_where_a_stage_reads_them(self):
        image = invented_case(0)["goal"]
        plain = DINOv2Preprocessor(size=56)
        self.assertIsNone(plain.scan(image).ignore)
        cropping = DINOv2Preprocessor(size=56, wire_localization=True)
        self.assertIsNone(cropping.scan(image, goal=True).ignore)
        frame = cropping.scan(image)
        self.assertIsInstance(frame, Frame)
        self.assertIs(frame.image, image)
        self.assertEqual((frame.levels.dtype, frame.levels.shape), (np.uint8, (180, 200)))
        self.assertEqual((frame.ignore.dtype, frame.ignore.shape), (bool, (180, 200)))
        filtering = DINOv2Preprocessor(size=56, image_filters=("contrast_vessel_enhancement",))
        self.assertIsNotNone(filtering.scan(image, goal=True).ignore)
        # A scanned frame is not scanned again.
        self.assertIs(scan(frame).ignore, frame.ignore)

    def test_rejects_inconsistent_batches(self):
        case = invented_case(0)
        prepare = DINOv2Preprocessor(size=56)
        with self.assertRaises(ValueError):
            prepare.prepare_batch([case["goal"]], [case["history"]], model_history="newest")
        with self.assertRaises(ValueError):
            prepare.prepare_batch([], [])
        with self.assertRaises(ValueError):
            prepare.prepare_batch([case["goal"]], [])
        with self.assertRaises(ValueError):
            prepare.prepare_batch([case["goal"]] * 2, [case["history"], case["history"][:5]])
        with self.assertRaises(ValueError):
            prepare.prepare_batch([case["goal"]], [[]], model_history="latest")
        with self.assertRaises(ValueError):
            DINOv2Preprocessor(size=56, wire_localization=True).prepare_batch(
                [case["goal"]], [[]], model_history="none")
        with self.assertRaises(ValueError):
            DINOv2Preprocessor(size=56, wire_localization=True).prepare_batch(
                [case["goal"]], [[*case["history"][:5], invented_case(1, (150, 190))["goal"]]])

    def test_goal_only_batches_need_no_history(self):
        case = invented_case(0)
        prepare = DINOv2Preprocessor(size=56)
        batch = prepare.prepare_batch([case["goal"]], [[]], model_history="none")
        self.assertTrue(torch.equal(batch["goal"][0], prepare.prepare_image(case["goal"])["tensor"]))

    def test_scan_frames_match_scan(self):
        rng = np.random.default_rng(8)
        size = (140, 110)
        statics = [None, static_overlay(size), np.zeros((size[1], size[0]), dtype=bool)]
        images = []
        for trial in range(6):
            pixels = rng.integers(40, 200, (size[1], size[0])).astype(np.uint8)
            # Near-white blobs: a cursor, one too large, one in a corner, one on the static overlay.
            if trial > 0:
                pixels[50:62, 60:68] = 250
            if trial > 1:
                pixels[20:80, 15:75] = 245
            if trial > 2:
                pixels[-22:-16, -24:-17] = 255
            if trial > 3:
                pixels[rng.random(pixels.shape) < 0.002] = 240
            images.append(Image.fromarray(pixels).convert("RGB"))
        rows = [(frame, base) for frame in range(len(images)) for base in range(len(statics))]
        with torch.inference_mode():
            levels, ignore, host = batch_preparation.scan_frames(images, statics, rows, "cpu",
                                                                 batch_preparation.worker_pool())
        for row, (frame, base) in enumerate(rows):
            expected = scan(images[frame], statics[base])
            with self.subTest(frame=frame, base=base):
                self.assertTrue(np.array_equal(levels[frame].numpy(), expected.levels))
                self.assertTrue(np.array_equal(ignore[row, 0].numpy(), expected.ignore))
                self.assertTrue(np.array_equal(host(row), expected.ignore))
        # Some frames hold a cursor and some none, so both ways ran.
        cursors = [bool((ignore[row, 0].numpy() & ~ignore[0, 0].numpy()).any()) for row in range(0, len(rows), 3)]
        self.assertIn(True, cursors)
        self.assertFalse(cursors[0])

    def test_device_gray_levels_match_pillow(self):
        rng = np.random.default_rng(8)
        rgb = Image.fromarray(rng.integers(0, 256, (37, 41, 3), dtype=np.uint8))
        for image in (rgb, rgb.convert("L"), rgb.convert("RGBA")):
            with self.subTest(mode=image.mode):
                np.testing.assert_array_equal(batch_preparation.gray_levels(image, "cpu").numpy(),
                                              np.asarray(image.convert("L")))

    def test_device_prepared_images_match_prepare_image(self):
        rng = np.random.default_rng(9)
        prepare = DINOv2Preprocessor(size=56)
        images = [Image.fromarray(rng.integers(0, 256, (61, 47, 3), dtype=np.uint8)),
                  Image.fromarray(rng.integers(0, 256, (61, 47), dtype=np.uint8)),
                  Image.fromarray(rng.integers(0, 256, (30, 90, 3), dtype=np.uint8))]
        boxes = [(3, 5, 40, 42), None, (0, 0, 90, 30)]
        prepared = batch_preparation.prepare_images(prepare, images, boxes, device="cpu")
        for image, box, tensor in zip(images, boxes, prepared):
            expected = prepare.prepare_image(image if box is None else image.crop(box))["tensor"]
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)

    def test_worker_count_is_bounded(self):
        self.assertTrue(1 <= worker_count() <= batch_preparation.MAX_WORKERS)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_batch_matches_prepare_case(self):
        self.assertBatchMatchesCases("cuda")
        self.assertTrue(torch.backends.cudnn.allow_tf32)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_batch_matches_prepare_case(self):
        # MPS has no float64 for the vessel filters; the other stages run on it.
        cases = [invented_case(seed) for seed in range(3)]
        for options in ({"wire_localization": True}, {"image_filters": ("background_flattening",)},
                        {"wire_localization": True, "image_filters": ("masked_pixel_filling", "wire_enhancement")}):
            prepare = preprocessor("mps", **options)
            filtered = bool(prepare.image_filters)
            expected = [prepare.prepare_case(case) for case in cases]
            with self.subTest(options=options):
                batch = prepare.prepare_batch([case["goal"] for case in cases], [case["history"] for case in cases])
                self.assertEqual(batch["goal"].device.type, "mps")
                self.assertSameTensors(batch["goal"], torch.stack([case["goal"] for case in expected]), filtered)
                self.assertSameTensors(batch["history"], torch.stack([case["history"] for case in expected]),
                                       filtered)
                if prepare.wire_localization:
                    self.assertEqual([tuple(box) for box in batch["crop_boxes"]],
                                     [tuple(case["preparation"]["wire_crop_box_ltrb"]) for case in expected])


if __name__ == "__main__":
    unittest.main()
