"""Invented-history checks for the batched notebook 08 wire localization."""

from concurrent.futures import ThreadPoolExecutor
import heapq
import math
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.data.wire_localization import (
    CREST_UNKNOWN, CROP_SIZE, CURSOR, EDGE_MARGIN, NEIGHBOURS, RELATIVE_WIRE, _coded_pieces, _effective_margin, _frame_pieces,
    _dilated, _piece_pixels, dilate, strongest_piece,
    batched_stages, chosen_crop_box, clamped_crop_box, code_crests, end_distances, wire_crop_box,
    clean_frame, cursor_mask, geodesic_distance, gray_array, ignore_mask, keep_recurring,
    localize_wire_crop, newest_recurring, piece_midpoint, recurring_pieces, relative_stages, select_wire,
)


DEPTHS = [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0]
MASKS = ("thin", "faint", "recurring")


def frame_inputs(history, static_mask, margin=EDGE_MARGIN):
    """Gray frames and their ignore masks, as ``localize_wire_crop`` builds them."""
    grays, ignores = [], []
    for image in history:
        gray = gray_array(image)
        eff_margin = _effective_margin(gray.shape, margin)
        ignores.append(ignore_mask(gray, static=static_mask, margin=eff_margin, cursor=CURSOR))
        grays.append(gray)
    return grays, ignores


def reference_stages(history, static_mask):
    """The scipy.ndimage stages, kept as the oracle for the batched port."""
    grays, ignores = frame_inputs(history, static_mask)
    cleans = [clean_frame(gray, ignore) for gray, ignore in zip(grays, ignores)]
    return relative_stages(cleans, ignores)


def reference_localize_wire_crop(history, depth_relative_mm, *, static_mask=None,
                                 crop_size=CROP_SIZE, margin=EDGE_MARGIN):
    """The original per-frame scipy.ndimage ``localize_wire_crop``."""
    cleans, ignores = [], []
    for image in history:
        gray = gray_array(image)
        eff_margin = _effective_margin(gray.shape, margin)
        ignore = ignore_mask(gray, static=static_mask, margin=eff_margin, cursor=CURSOR)
        cleans.append(clean_frame(gray, ignore))
        ignores.append(ignore)
    stages = relative_stages(cleans, ignores)
    chosen = select_wire(stages, depth_relative_mm)
    piece = chosen["seed"]
    height, width = cleans[-1].shape
    midpoint = piece_midpoint(piece) if piece.any() else None
    center = midpoint if midpoint is not None else (width // 2, height // 2)
    return clamped_crop_box(center, width, height, size=crop_size)


def heap_geodesic_distance(region, sources):
    """The original pure-Python Dijkstra, kept as the oracle for ``geodesic_distance``."""
    distance = np.full(region.shape, np.inf)
    start = sources & region
    if not start.any():
        return distance
    ys, xs = np.nonzero(region)
    top, left = int(ys.min()), int(xs.min())
    bottom, right = int(ys.max()) + 1, int(xs.max()) + 1
    inside = region[top:bottom, left:right].tolist()
    height, width = bottom - top, right - left
    best = [[math.inf] * width for _ in range(height)]
    heap = []
    for y, x in zip(*np.nonzero(start[top:bottom, left:right])):
        best[int(y)][int(x)] = 0.0
        heap.append((0.0, int(y), int(x)))
    heapq.heapify(heap)
    while heap:
        length, y, x = heapq.heappop(heap)
        if length > best[y][x]:
            continue
        for dy, dx, step in NEIGHBOURS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < height and 0 <= nx < width and inside[ny][nx]:
                candidate = length + step
                if candidate < best[ny][nx]:
                    best[ny][nx] = candidate
                    heapq.heappush(heap, (candidate, ny, nx))
    distance[top:bottom, left:right] = np.array(best)
    return distance


def whole_frame_cursor_mask(gray, *, level, min_pixels, max_pixels, max_extent, grow, exclude=None):
    """The original ``cursor_mask``, labelling the whole frame."""
    candidates = np.asarray(gray) >= level
    if exclude is not None:
        candidates &= ~exclude
    labels, count = ndimage.label(candidates, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return np.zeros(candidates.shape, dtype=bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = np.zeros(count + 1, dtype=bool)
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        extent = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
        keep[index] = min_pixels <= sizes[index] <= max_pixels and extent <= max_extent
    kept = keep[labels]
    return ndimage.maximum_filter(kept.astype(np.uint8), size=2 * grow + 1) > 0 if grow > 0 else kept


def dark_line(shape, start, end):
    """Boolean 3 px wide straight line from ``start`` to ``end`` (x, y)."""
    height, width = shape
    t = np.linspace(0, 1, 4 * max(shape))
    line = np.zeros(shape, dtype=bool)
    line[np.clip(np.rint(start[1] + (end[1] - start[1]) * t).astype(int), 0, height - 1),
         np.clip(np.rint(start[0] + (end[0] - start[0]) * t).astype(int), 0, width - 1)] = True
    return ndimage.maximum_filter(line, size=3)


def invented_history(seed, *, size=(200, 180), frames=6, wire=True, decoy=False):
    """Noisy smooth frames with a white border, a light cursor and a slowly advancing dark wire.

    ``decoy`` adds a second dark line to the newest frame only.
    """
    rng = np.random.default_rng(seed)
    width, height = size
    start = (int(rng.integers(40, width - 40)), int(rng.integers(30, 50)))
    end = (int(rng.integers(40, width - 40)), int(rng.integers(height - 90, height - 60)))
    history = []
    for index in range(frames):
        pixels = ndimage.gaussian_filter(rng.normal(0, 1, (height, width)), 10)
        pixels = 140 + 25 * pixels / pixels.std()
        if wire:
            pixels[dark_line(pixels.shape, start, (end[0] + index, end[1] + 2 * index))] -= 70
        if decoy and index == frames - 1:
            pixels[dark_line(pixels.shape, (30, height - 25), (width - 30, height - 25))] -= 90
        pixels += rng.normal(0, 2.5, pixels.shape)
        pixels[:9] = pixels[-9:] = 255
        pixels[:, :9] = pixels[:, -9:] = 255
        cy, cx = int(rng.integers(30, height - 40)), int(rng.integers(30, width - 40))
        pixels[cy:cy + 9, cx:cx + 6] = 252
        history.append(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGB"))
    return history


def static_overlay(size=(200, 180)):
    width, height = size
    mask = np.zeros((height, width), dtype=bool)
    mask[20:34, width - 60:width - 25] = True
    mask[height - 40:, :50] = True
    return mask


def cases():
    """(name, history, static, crop_size) covering wires, overlays, no wire and a decoy."""
    out = []
    for seed in range(4):
        out.append(("wire %d" % seed, invented_history(seed), None, 96))
        out.append(("wire+static %d" % seed, invented_history(10 + seed), static_overlay(), 96))
    out.append(("no wire", invented_history(20, wire=False), None, 96))
    out.append(("no wire+static", invented_history(21, wire=False), static_overlay(), 96))
    out.append(("decoy", invented_history(22, decoy=True), None, 96))
    out.append(("two frames", invented_history(23, frames=2), None, 64))
    out.append(("one frame", invented_history(24, frames=1), None, 64))
    out.append(("wide", invented_history(25, size=(260, 150)), static_overlay((260, 150)), 512))
    return out


class WireLocalizationTests(unittest.TestCase):
    def assertBoxesMatchReference(self, device):
        for name, history, static, crop in cases():
            with self.subTest(case=name, device=device):
                depths = DEPTHS[-len(history):]
                expected = reference_localize_wire_crop(history, depths, static_mask=static, crop_size=crop)
                actual = localize_wire_crop(history, depths, static_mask=static, crop_size=crop, device=device)
                self.assertEqual(tuple(actual), tuple(expected))

    def assertStagesMatchReference(self, device):
        for name, history, static, _ in cases():
            with self.subTest(case=name, device=device):
                expected = reference_stages(history, static)
                actual = batched_stages(*frame_inputs(history, static), device=device)
                self.assertEqual(len(actual), len(expected))
                for index, (stage, reference) in enumerate(zip(actual, expected)):
                    self.assertEqual(stage["response"].dtype, np.float32)
                    # Float32 convolution rounding only.
                    self.assertLess(float(np.abs(stage["response"] - reference["response"]).max()), 1e-5)
                    for key in MASKS:
                        self.assertTrue(np.array_equal(stage[key], reference[key]), (index, key))

    def test_crop_boxes_match_scipy_reference(self):
        self.assertBoxesMatchReference("cpu")

    def test_stage_masks_match_scipy_reference(self):
        self.assertStagesMatchReference("cpu")

    def test_wire_cases_find_a_recurring_piece(self):
        # Guards the comparisons above against trivially empty masks.
        for name, history, static, _ in cases():
            if name.startswith("wire"):
                with self.subTest(case=name):
                    stages = batched_stages(*frame_inputs(history, static))
                    self.assertTrue(stages[-1]["recurring"].any())

    def test_no_wire_falls_back_to_the_frame_center(self):
        frames = [Image.new("RGB", (120, 100), (180, 180, 180)) for _ in range(6)]
        self.assertEqual(localize_wire_crop(frames, DEPTHS, crop_size=60), (30, 20, 90, 80))
        self.assertEqual(reference_localize_wire_crop(frames, DEPTHS, crop_size=60), (30, 20, 90, 80))

    def test_skipping_faint_pieces_keeps_the_other_stages(self):
        _, history, static, _ = cases()[1]
        grays, ignores = frame_inputs(history, static)
        full = batched_stages(grays, ignores)
        for stage, lean in zip(full, batched_stages(grays, ignores, faint=False)):
            self.assertNotIn("faint", lean)
            for key in ("response", "thin", "recurring"):
                self.assertTrue(np.array_equal(stage[key], lean[key]), key)

    def assertRecurringMatchesReference(self, device):
        rng = np.random.default_rng(0)
        # Pieces on the frame edge and frames narrower than the dilation window included.
        for shape in ((60, 80), (5, 40), (33, 7)):
            for radius, min_support in ((8, 1), (3, 2), (0, 1), (8, 0)):
                masks = [ndimage.maximum_filter(rng.random(shape) < 0.01, size=(2, 5)) for _ in range(5)]
                masks.append(np.zeros(shape, dtype=bool))
                with self.subTest(shape=shape, radius=radius, min_support=min_support, device=device):
                    expected = keep_recurring(masks, radius=radius, min_support=min_support)
                    actual = recurring_pieces(masks, radius=radius, min_support=min_support, device=device)
                    for mask, reference in zip(actual, expected):
                        self.assertEqual(mask.dtype, bool)
                        self.assertTrue(np.array_equal(mask, reference))

    def test_recurring_pieces_match_keep_recurring(self):
        self.assertRecurringMatchesReference("cpu")

    def test_strongest_piece_from_pixels_matches_the_labelled_one(self):
        rng = np.random.default_rng(11)
        for name, history, static, _ in cases():
            stages = batched_stages(*frame_inputs(history, static), faint=False)
            for index, stage in enumerate(stages):
                for kind in ("thin", "recurring"):
                    with self.subTest(case=name, frame=index, kind=kind):
                        expected = strongest_piece(stage[kind], stage["response"])
                        actual = strongest_piece(stage[kind], stage["response"], stage[kind + "_pixels"])
                        self.assertEqual(expected is None, actual is None)
                        if expected is not None:
                            self.assertTrue(np.array_equal(actual, expected))
        # Many pieces with equal totals: the first in raster order wins either way.
        for trial in range(20):
            mask = ndimage.maximum_filter(rng.random((40, 50)) < 0.03, size=(1, 3))
            response = np.where(trial % 2, 1.0, rng.random(mask.shape)).astype(np.float32) * np.ones(mask.shape, np.float32)
            with self.subTest(trial=trial):
                self.assertTrue(np.array_equal(strongest_piece(mask, response, _piece_pixels(mask)),
                                               strongest_piece(mask, response)))

    def test_shifted_dilation_matches_the_maximum_filter(self):
        rng = np.random.default_rng(5)
        for shape in ((60, 80), (5, 40), (33, 7), (1, 1)):
            for radius in (0, 1, 3, 5, 8, 11):
                mask = rng.random(shape) < 0.01
                # Pieces in the corners, where the square around a pixel leaves the frame.
                mask[0, 0] = mask[-1, -1] = True
                with self.subTest(shape=shape, radius=radius):
                    self.assertTrue(np.array_equal(_dilated(mask, radius), dilate(mask, radius)))
        self.assertFalse(_dilated(np.zeros((9, 9), dtype=bool), 8).any())

    def test_recurring_pieces_on_pool_threads_match(self):
        rng = np.random.default_rng(6)
        masks = [ndimage.maximum_filter(rng.random((60, 80)) < 0.01, size=(2, 5)) for _ in range(6)]
        expected = keep_recurring(masks, radius=8, min_support=1)
        kept = []
        with ThreadPoolExecutor(3) as pool:
            actual = recurring_pieces(masks, radius=8, min_support=1, pool=pool, kept=kept)
        for mask, reference, (ys, xs, _) in zip(actual, expected, kept):
            self.assertTrue(np.array_equal(mask, reference))
            self.assertEqual(len(ys), int(reference.sum()))
            self.assertTrue(reference[ys, xs].all())

    def test_newest_recurring_matches_keep_recurring(self):
        rng = np.random.default_rng(1)
        for shape in ((60, 80), (5, 40), (33, 7)):
            for radius, min_support in ((8, 1), (3, 2), (0, 1), (8, 0)):
                for frames in (1, 2, 6):
                    masks = [ndimage.maximum_filter(rng.random(shape) < 0.01, size=(2, 5)) for _ in range(frames)]
                    with self.subTest(shape=shape, radius=radius, min_support=min_support, frames=frames):
                        expected = keep_recurring(masks, radius=radius, min_support=min_support)[-1]
                        actual = newest_recurring(masks, radius=radius, min_support=min_support)
                        self.assertEqual(actual.dtype, bool)
                        self.assertTrue(np.array_equal(actual, expected))
        empty = [np.zeros((9, 9), dtype=bool)] * 3
        self.assertFalse(newest_recurring(empty, radius=8, min_support=1).any())

    def test_crest_pieces_match_the_distance_transform(self):
        rng = np.random.default_rng(3)
        shape = dict(width_range=RELATIVE_WIRE["width_range"], min_length=RELATIVE_WIRE["min_length"],
                     min_elongation=RELATIVE_WIRE["min_elongation"])
        fallbacks = 0
        for trial in range(40):
            size = (int(rng.integers(8, 90)), int(rng.integers(8, 90)))
            # Thin lines of mixed widths; some trials add a blob too thick for the search window.
            low = np.zeros(size, dtype=bool)
            for _ in range(int(rng.integers(1, 6))):
                start = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
                end = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
                low |= ndimage.maximum_filter(dark_line(size, start, end), size=int(rng.integers(1, 5)))
            if trial % 4 == 0:
                low[2:16, 3:20] = True
            code = low.astype(np.uint8) + (low & (rng.random(size) < 0.2))
            crest = code_crests(torch.from_numpy(code)[None, None])[0, 0].numpy()
            fallbacks += int((crest == CREST_UNKNOWN).any())
            with self.subTest(trial=trial):
                self.assertTrue(np.array_equal(_frame_pieces(code, crest, **shape)[0], _coded_pieces(code, **shape)))
        # Both the sorted-pixel path and the scipy fallback ran.
        self.assertTrue(0 < fallbacks < 40)

    def test_chosen_crop_box_matches_wire_crop_box(self):
        for name, history, static, crop in cases():
            with self.subTest(case=name):
                stages = batched_stages(*frame_inputs(history, static), faint=False)
                chosen = select_wire(stages, DEPTHS[-len(history):])
                expected = wire_crop_box([stage["thin"] for stage in stages], stages[-1]["response"],
                                         crop_size=crop)
                self.assertEqual(chosen_crop_box(chosen, crop_size=crop), expected)
                if chosen["tip"] is not None:
                    ends, first, second = end_distances(chosen["seed"])
                    for (x, y), distance in zip(ends, (first, second)):
                        seed = np.zeros(chosen["seed"].shape, dtype=bool)
                        seed[y, x] = True
                        self.assertTrue(np.array_equal(distance, geodesic_distance(chosen["seed"], seed)))

    def test_geodesic_distance_matches_the_python_heap(self):
        rng = np.random.default_rng(2)
        for trial in range(30):
            shape = (int(rng.integers(1, 40)), int(rng.integers(1, 40)))
            region = ndimage.binary_dilation(rng.random(shape) < 0.12, iterations=int(rng.integers(0, 3)))
            sources = rng.random(shape) < 0.03
            with self.subTest(trial=trial):
                expected = heap_geodesic_distance(region, sources)
                actual = geodesic_distance(region, sources)
                self.assertEqual(actual.dtype, np.float64)
                # Equal bit for bit, including inf on unreachable pixels.
                self.assertTrue(np.array_equal(actual, expected))
        with self.assertRaises(ValueError):
            geodesic_distance(np.ones((3, 3), dtype=bool), np.ones((3, 4), dtype=bool))

    def test_geodesic_distance_on_a_long_wire(self):
        # A wire-sized piece: diagonal steps, straight steps and a bend.
        region = dark_line((300, 260), (20, 15), (200, 150)) | dark_line((300, 260), (200, 150), (60, 280))
        seed = np.zeros_like(region)
        seed[np.nonzero(region)[0][0], np.nonzero(region)[1][0]] = True
        self.assertTrue(np.array_equal(geodesic_distance(region, seed), heap_geodesic_distance(region, seed)))

    def test_cursor_mask_matches_whole_frame_labelling(self):
        rng = np.random.default_rng(3)
        for trial in range(20):
            gray = (rng.random((70, 90)) * 0.9).astype(np.float32)
            for _ in range(int(rng.integers(0, 5))):
                y, x = int(rng.integers(0, 60)), int(rng.integers(0, 80))
                gray[y:y + int(rng.integers(1, 30)), x:x + int(rng.integers(1, 30))] = 0.97
            exclude = rng.random(gray.shape) < 0.02 if trial % 2 else None
            for grow in (0, 3):
                options = dict(CURSOR, grow=grow)
                with self.subTest(trial=trial, grow=grow):
                    self.assertTrue(np.array_equal(cursor_mask(gray, exclude=exclude, **options),
                                                   whole_frame_cursor_mask(gray, exclude=exclude, **options)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_scipy_reference(self):
        # Localization disables TF32 only inside its own convolutions and must
        # restore the caller's setting. Earlier suite tests can leave it False.
        previous = torch.backends.cudnn.allow_tf32
        self.assertBoxesMatchReference("cuda")
        self.assertStagesMatchReference("cuda")
        self.assertRecurringMatchesReference("cuda")
        self.assertEqual(torch.backends.cudnn.allow_tf32, previous)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_matches_scipy_reference(self):
        self.assertBoxesMatchReference("mps")
        self.assertStagesMatchReference("mps")
        self.assertRecurringMatchesReference("mps")


if __name__ == "__main__":
    unittest.main()
