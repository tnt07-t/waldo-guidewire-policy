"""Invented-frame checks for the device P1 maps. No dataset, weights or network."""

import unittest

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.diagnostics import single_frame_geometry as geo, vessel_maps
from guidewire.pipeline import p1_maps
from guidewire.pipeline.p1 import SCHEMAS, model_input, model_inputs
from guidewire.pipeline.p1_parity import reference_inputs


def scene(seed=0, size=(176, 150)):
    """Smooth background, dark vessels and a wire; ``dye`` scales vessel contrast per frame."""
    rng = np.random.default_rng(seed)
    width, height = size
    pad = 8
    background = ndimage.gaussian_filter(rng.normal(150, 40, (height + 2 * pad, width + 2 * pad)), 6)
    yy, xx = np.mgrid[:height + 2 * pad, :width + 2 * pad]
    vessels = np.zeros_like(background)
    for _ in range(4):
        angle, offset, radius = rng.uniform(0, np.pi), rng.uniform(-45, 45), rng.uniform(2, 6)
        distance = np.abs((xx - xx.mean()) * np.sin(angle) - (yy - yy.mean()) * np.cos(angle) - offset)
        vessels += np.exp(-(distance / radius) ** 2)

    def frame(dye, shift, wire_end):
        dy, dx = shift
        pixels = (background - 60 * dye * vessels)[pad + dy:pad + dy + height, pad + dx:pad + dx + width]
        pixels = pixels + rng.normal(0, 2, pixels.shape)
        pixels[70:72, 20:wire_end] = 40
        pixels[30:35, 120:125] = 250
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGB")

    dyes = (.4, 1.4, .9, .6, .5, .5)
    shifts = ((0, 0), (2, -2), (0, 2), (-2, 0), (0, 0), (0, 0))
    history = [frame(d, s, 70 + 4 * i) for i, (d, s) in enumerate(zip(dyes, shifts))]
    goal = frame(1., (0, 0), 20)
    return dict(history=history, goal_raw=goal, goal_xy=[140, 110],
                depth_relative_mm=[-5., -4., -3., -2., -1., 0.],
                history_offsets_s=[-1., -.8, -.6, -.4, -.2, 0.])


class DeviceMapTests(unittest.TestCase):
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        cls.case = scene()
        cls.prepared = [geo._prepare_frame(frame) for frame in cls.case["history"]]
        with torch.inference_mode():
            cls.frames = p1_maps.RouteFrames(cls.case["history"], cls.device)

    def assertMapClose(self, actual, expected):
        difference = np.abs(np.asarray(actual, dtype=np.float64) - expected)
        # Float32 convolution order differs from SciPy's; nothing more.
        self.assertLess(float(difference.max()), 4e-3)
        self.assertLess(float(difference.mean()), 1e-4)

    def test_route_frames_match_prepare_frame(self):
        with torch.inference_mode():
            for i, (clean, ignore, _) in enumerate(self.prepared):
                np.testing.assert_array_equal(self.frames.ignore_np[i], ignore)
                self.assertMapClose(self.frames.clean(i)[0, 0].cpu().numpy(), clean)

    def test_history_ranking_and_alignment_match_gallery(self):
        with torch.inference_mode():
            details = p1_maps.aligned_prior(self.frames)
        expected = vessel_maps._aligned_prior(self.prepared)
        np.testing.assert_allclose(details["area"], expected["area"], atol=2e-3)
        self.assertEqual((details["frame"], details["shift_yx"]),
                         (expected["frame"], expected["shift_yx"]))

    def test_flatten_and_fade_match_gallery(self):
        clean, ignore, _ = self.prepared[-1]
        flat = vessel_maps._flatten(clean)
        with torch.inference_mode():
            device_flat = p1_maps.flatten(self.frames.clean(-1))
            device_fade = p1_maps.fade(device_flat, self.frames.ignore[-1:])
        self.assertMapClose(device_flat[0, 0].cpu().numpy(), flat)
        self.assertMapClose(device_fade[0, 0].cpu().numpy(), vessel_maps._fade(flat, ignore))

    def test_fuse_matches_gallery_exactly(self):
        rng = np.random.default_rng(3)
        current, prior = rng.uniform(0, .5, (2, 40, 50)).astype(np.float32)
        ignored, prior_ignored = rng.uniform(size=(2, 40, 50)) < .05
        as_tensor = lambda array: torch.from_numpy(array).to(self.device)[None, None]
        for shift in ((0, 0), (4, -6), (-16, 2), (3, 16)):
            with self.subTest(shift=shift), torch.inference_mode():
                fused = p1_maps.fuse(as_tensor(current), as_tensor(prior), shift,
                                     as_tensor(ignored), as_tensor(prior_ignored))
                np.testing.assert_array_equal(
                    fused[0, 0].cpu().numpy(),
                    vessel_maps.fuse(current, prior, shift, ignored, prior_ignored))

    def test_layered_maps_match_gallery(self):
        with torch.inference_mode():
            maps, details = p1_maps.layered_maps(self.frames, ("fade", "keep"))
        faded, keep, expected = vessel_maps.layered_maps(self.prepared)
        self.assertEqual(details["frame"], expected["frame"])
        self.assertMapClose(maps["fade"], faded)
        self.assertMapClose(maps["keep"], keep)

    def test_single_recipe_rows_match_fitting_rows_exactly(self):
        rows = model_inputs(self.case, None, self.device)
        self.assertEqual(set(rows), set(SCHEMAS))
        for recipe, names in SCHEMAS.items():
            with self.subTest(recipe=recipe):
                row = model_input(self.case, None, recipe, self.device)
                self.assertEqual(row.shape, (len(names),))
                self.assertEqual(row.dtype, np.float32)
                np.testing.assert_array_equal(row, rows[recipe])

    def test_rows_stay_close_to_cpu_reference(self):
        rows = model_inputs(self.case, None, self.device)
        expected = reference_inputs(self.case, None, self.device)
        for recipe in SCHEMAS:
            with self.subTest(recipe=recipe):
                np.testing.assert_allclose(rows[recipe], expected[recipe], atol=2e-3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class CudaMapTests(DeviceMapTests):
    device = "cuda"


if __name__ == "__main__":
    unittest.main()
