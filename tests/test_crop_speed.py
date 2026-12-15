"""Fast crop preparation and encoding match the original paths. Invented inputs only."""

import unittest

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn

from guidewire.data import wire_localization as wire
from guidewire.data.preprocessing import DINOv2Preprocessor, pil_bicubic_resize
from guidewire.encoders.crop import CropEncoder, encode_images, encode_pair
from guidewire.pipeline.evaluate import crop_embeddings
from guidewire.pipeline.features import encode_crop_case, encode_crops, prepare_crops
from guidewire.pipeline.inference import Inference, reference
from guidewire.pipeline.profile_latency import differences

CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])


def noise(mode, size, seed):
    rng = np.random.default_rng(seed)
    bands = 1 if mode == "L" else 3
    pixels = rng.integers(0, 256, (size[1], size[0], bands), dtype=np.uint8)
    # Hard edges and flat extremes exercise the clipping of negative bicubic lobes.
    pixels[:, : size[0] // 4] = 255
    pixels[: size[1] // 5] = 0
    return Image.fromarray(pixels[..., 0] if mode == "L" else pixels)


def pixels_of(image):
    array = np.asarray(image)
    # A writable copy: Pillow's buffer is read-only.
    return torch.from_numpy(np.array(array[None] if array.ndim == 2 else array.transpose(2, 0, 1), order="C"))


def fixture(n, size=(128, 96)):
    def image(i, mode="L"):
        frame = Image.new(mode, size, "gray")
        draw = ImageDraw.Draw(frame)
        draw.line((8, 42, 75 + i, 44), fill="black", width=3)
        draw.rectangle((71 + i, 22, 79 + i, 26), fill="white")
        return frame
    marked = image(1, "RGB")
    ImageDraw.Draw(marked).ellipse((102, 44, 109, 51), fill="red")
    return dict(history=[image(i) for i in range(6 - n, 6)], goal_raw=image(1), goal=marked,
                goal_xy=[105, 47], depth_relative_mm=list(range(1 - n, 1)),
                history_offsets_s=[-0.2 * i for i in reversed(range(n))], label=n % 2,
                episode="e", case_id=str(n))


class PillowResizeTests(unittest.TestCase):
    def test_matches_pillow_bitwise(self):
        # Upscale (the 512 -> 518 crop), antialiased downscale, both orders of passes, one axis.
        shapes = [((512, 512), (518, 518)), ((64, 64), (56, 56)), ((40, 30), (50, 20)),
                  ((20, 100), (18, 30)), ((33, 47), (33, 61)), ((97, 13), (31, 13))]
        for device in DEVICES:
            for mode in ("L", "RGB"):
                for seed, (size, out) in enumerate(shapes):
                    with self.subTest(device=device, mode=mode, size=size, out=out):
                        image = noise(mode, size, seed)
                        expected = pixels_of(image.resize(out, resample=Image.Resampling.BICUBIC))
                        actual = pil_bicubic_resize(pixels_of(image)[None].to(device), out[::-1])[0]
                        self.assertTrue(torch.equal(actual.cpu().to(torch.uint8), expected))

    def test_prepare_pixels_matches_prepare_image(self):
        for device in DEVICES:
            prepare = DINOv2Preprocessor(56, crop_size=64, resize_device=device)
            # A square crop, and non-square images that need padding.
            for mode, size in [("L", (64, 64)), ("RGB", (64, 64)), ("L", (40, 25)), ("RGB", (21, 50))]:
                with self.subTest(device=device, mode=mode, size=size):
                    image = noise(mode, size, 7)
                    expected = prepare.prepare_image(image)["tensor"]
                    actual = prepare.prepare_pixels(prepare.crop_pixels([image], (0, 0, *size)).to(device))[0]
                    self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_prepare_crops_mixed_modes(self):
        images = [noise("RGB", (128, 96), 1), noise("L", (128, 96), 2)]
        box = (30, 10, 94, 74)
        pil = DINOv2Preprocessor(56, crop_size=64)
        for device in DEVICES:
            fast = DINOv2Preprocessor(56, crop_size=64, resize_device=device)
            for expected, actual in zip(pil.prepare_crops(images, box), fast.prepare_crops(images, box)):
                self.assertEqual(actual.device.type, device)
                self.assertTrue(torch.equal(actual.cpu(), expected))


class MidpointTests(unittest.TestCase):
    def test_three_geodesics_match_piece_midpoint(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            piece = np.zeros((40, 50), dtype=bool)
            y, x = 20, 25
            for _ in range(120):
                piece[y, x] = True
                y = int(np.clip(y + rng.integers(-1, 2), 0, 39))
                x = int(np.clip(x + rng.integers(-1, 2), 0, 49))
            boxed = piece[wire._bounds(piece)]
            self.assertEqual(wire._box_midpoint(boxed), wire.piece_midpoint(boxed))


class EncoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2), nn.BatchNorm2d(8), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()

    def test_encode_images_matches_pairs(self):
        images = torch.randn(6, 3, 32, 32)
        with torch.inference_mode():
            batched = encode_images(self.encoder, images, "cpu")
            for index in range(0, 6, 2):
                goal, latest = encode_pair(self.encoder, images[index], images[index + 1], "cpu")
                self.assertTrue(torch.equal(batched[index], goal))
                self.assertTrue(torch.equal(batched[index + 1], latest))

    def test_crop_encoder_defaults_match_batch_one(self):
        images = torch.randn(4, 3, 32, 32)
        expected = encode_images(self.encoder, images, "cpu")
        self.assertTrue(torch.equal(CropEncoder(self.encoder, "cpu")(images), expected))
        close = CropEncoder(self.encoder, "cpu", batch=4, channels_last=True)(images)
        torch.testing.assert_close(close, expected, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(CUDA, "CUDA graphs need a GPU")
    def test_cuda_graph_replays_batch_one_kernels(self):
        encoder = self.encoder.cuda()
        images = torch.randn(2, 3, 64, 64, device="cuda")
        expected = encode_images(encoder, images, "cuda")
        graphed = CropEncoder(encoder, "cuda", graph=True)
        for _ in range(3):
            self.assertTrue(torch.equal(graphed(images), expected))
        goal, latest = graphed.pair(images[0], images[1])
        self.assertTrue(torch.equal(torch.stack((goal, latest)), expected))
        fast = CropEncoder(encoder, "cuda", batch=2, channels_last=True, benchmark=True, graph=True)
        torch.testing.assert_close(fast(images), expected, rtol=1e-3, atol=1e-4)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.static = np.zeros((96, 128), bool)
        self.static[38:46, 24:29] = True
        self.encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()

    def prepare(self, resize_device=None):
        return DINOv2Preprocessor(56, wire_localization=True, crop_size=64, static_mask=self.static,
                                  resize_device=resize_device)

    def test_prefetched_extraction_matches_per_case(self):
        cases = [fixture(n) for n in (6, 4, 6, 3, 4)]
        prepare = self.prepare()
        expected = [encode_crop_case(case, prepare, self.encoder, "cpu", crop_history=3, diagnostics=True)
                    for case in cases]
        for workers, batch in [(1, 1), (3, 2), (4, 64)]:
            rows = list(crop_embeddings(cases, prepare, self.encoder, "cpu", crop_history=3,
                                        workers=workers, batch_cases=batch))
            self.assertTrue(all(row[0] is case for row, case in zip(rows, cases, strict=True)))
            for (_, goal, latest, fallback, inside), target in zip(rows, expected):
                np.testing.assert_array_equal(goal, target[0])
                np.testing.assert_array_equal(latest, target[1])
                self.assertEqual((fallback, inside), target[2:])

    def test_device_resize_matches_pillow_everywhere(self):
        case = fixture(6)
        for device in DEVICES:
            pil, fast = self.prepare(), self.prepare(device)
            goal, latest, box, fallback = prepare_crops(case, pil, 6)
            fast_goal, fast_latest, fast_box, fast_fallback = prepare_crops(case, fast, 6)
            self.assertEqual((box, fallback), (fast_box, fast_fallback))
            self.assertTrue(torch.equal(fast_goal.cpu(), goal))
            self.assertTrue(torch.equal(fast_latest.cpu(), latest))
            for a, b in zip(encode_crops(goal, latest, self.encoder, "cpu"),
                            encode_crops(fast_goal.cpu(), fast_latest.cpu(), self.encoder, "cpu")):
                np.testing.assert_array_equal(a, b)

    def test_inference_with_device_resize_matches_reference(self):
        prepare = self.prepare("cpu")
        for n in (6, 4):
            case = fixture(n)
            head = nn.Linear(32 + 2 * n, 2).eval()
            expected = reference(case, self.prepare(), self.encoder, head, "cpu", n)
            with Inference(prepare, self.encoder, head, "cpu", workers=2, conservative=False) as runner:
                self.assertEqual(differences(expected, runner.decide(case)), [])


if __name__ == "__main__":
    unittest.main()
