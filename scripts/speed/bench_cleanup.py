"""Time the per-frame cleanup stage, original against new, on synthetic native-size frames.

Covers the masked-pixel refill (history and all seven frames, the conservative
pair of fills, the tiled refill), the strict f6 route cleanup and the scan.
Needs CUDA. From the repository root:

    python scripts/speed/bench_cleanup.py --repeats 10 --warmups 3

Prints one line per measurement, then one JSON line.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guidewire.data import wire_localization as wire  # noqa: E402
from guidewire.data.image_filters import torch_ops as ops  # noqa: E402
from guidewire.pipeline import _filters  # noqa: E402


def synthetic_case(seed, frames=7):
    """Goal plus history RGB frames: smooth background, dark curvy vessels, an advancing thin
    wire, bright overlays in the manual boxes, a bright band inside the edge margin and a cursor."""
    rng = np.random.default_rng(seed)
    width, height = wire.NATIVE_SIZE
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    texture = ndimage.gaussian_filter(rng.normal(0, 1, (height, width)).astype(np.float32), 25)
    background = 150 + 40 * texture / np.abs(texture).max()
    for _ in range(6):
        amplitude, period, phase = rng.uniform(20, 120), rng.uniform(150, 500), rng.uniform(0, 2 * np.pi)
        offset, radius = rng.uniform(100, height - 100), rng.uniform(3, 12)
        distance = np.abs(yy - offset - amplitude * np.sin(2 * np.pi * xx / period + phase))
        background -= 45 * np.exp(-(distance / radius) ** 2)
    curve = 520 + 80 * np.sin(xx / 260 + 0.4)
    images = []
    for index in range(frames):
        pixels = background + rng.normal(0, 3, background.shape)
        pixels[(np.abs(yy - curve) < 1.5) & (xx < 300 + 60 * index)] = 40
        pixels[:12] = pixels[-12:] = 235
        pixels[:, :12] = pixels[:, -12:] = 235
        for left, top, right, bottom in wire.MANUAL_BOXES.values():
            pixels[top:bottom, left:right] = 250
        x, y = rng.integers(200, 800, 2)
        pixels[y:y + 14, x:x + 9] = 255
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
        images.append(Image.fromarray(np.stack([pixels] * 3, -1)))
    return images


def fitted_static():
    """Stand-in for the fitted overlay mask: the manual boxes plus one extra static strip."""
    static = _filters._fixed(wire.NATIVE_SIZE).copy()
    static[480:540, 15:70] = True
    return static


def scan_original(image, static):
    """``_filters.scan`` before caching the edge and static masks."""
    levels = np.asarray(image.convert("L"))
    ignore = wire.edge_mask(levels.shape, wire._effective_margin(levels.shape))
    if static is not None:
        ignore |= static
    level = int(np.flatnonzero(np.arange(256, dtype=np.float32) / 255 >= wire.CURSOR["level"])[0])
    box = wire._bounds((levels >= level) & ~ignore, wire.CURSOR["grow"])
    if box is not None:
        ignore[box] |= wire.cursor_mask(levels[box], exclude=ignore[box], **{**wire.CURSOR, "level": level})
    return levels, ignore


def timed(function, warmups, repeats):
    for _ in range(warmups):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start))
    return {"median_ms": statistics.median(samples), "p95_ms": float(np.percentile(samples, 95))}


def compare(name, old, new, warmups, repeats, results):
    old, new = timed(old, warmups, repeats), timed(new, warmups, repeats)
    results[name] = {"old": old, "new": new, "speedup": old["median_ms"] / new["median_ms"]}
    print(f"{name:22s} old {old['median_ms']:9.2f} ms (p95 {old['p95_ms']:9.2f})  "
          f"new {new['median_ms']:8.2f} ms (p95 {new['p95_ms']:8.2f})  x{results[name]['speedup']:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        sys.exit("bench_cleanup needs CUDA")
    device = torch.device("cuda")
    images, static = synthetic_case(args.seed), fitted_static()
    levels, masks = zip(*(_filters.scan(image, static) for image in images))
    lookup = torch.from_numpy(np.arange(256, dtype=np.float32) / 255).to(device)
    gray = lookup[torch.from_numpy(np.stack(levels)).to(device).long()][:, None]
    ignore = torch.from_numpy(np.stack(masks)).to(device)[:, None]
    results, parity = {}, {}
    w, r = args.warmups, args.repeats

    with ThreadPoolExecutor(args.workers) as pool, torch.inference_mode(), ops.exact_float32():
        compare("scan_7_frames", lambda: [scan_original(image, static) for image in images],
                lambda: [_filters.scan(image, static) for image in images], w, r, results)
        parity["scan_equal"] = all(
            np.array_equal(a, c) and np.array_equal(b, d)
            for image in images
            for (a, b), (c, d) in [(scan_original(image, static), _filters.scan(image, static))])

        def fill(frames, impl):
            return lambda: ops.smooth_fill(gray[frames], ignore[frames], impl=impl)

        compare("smooth_fill_history", fill(slice(1, None), "conv"), fill(slice(1, None), "exact"), w, r, results)
        compare("smooth_fill_all", fill(slice(None), "conv"), fill(slice(None), "exact"), w, r, results)
        # The conservative path fills twice; exact values do not depend on the batch, so once suffices.
        compare("conservative_fills", lambda: (fill(slice(1, None), "conv")(), fill(slice(None), "conv")()),
                fill(slice(None), "exact"), w, r, results)
        compare("refill", lambda: _filters.refill(gray, ignore, impl="conv"),
                lambda: _filters.refill(gray, ignore, impl="exact"), w, r, results)

        conv, exact = fill(slice(None), "conv")(), fill(slice(None), "exact")()
        parity["fill_max_abs_vs_conv"] = float((exact - conv).abs().max())
        parity["fill_pixels_differing_from_conv"] = int((exact != conv).sum())
        parity["fill_unmasked_equal"] = bool(torch.equal(exact[~ignore], gray[~ignore]))
        parity["fill_batch_independent"] = bool(torch.equal(exact[1:], fill(slice(1, None), "exact")()))
        parity["refill_max_abs_vs_conv"] = float(
            (_filters.refill(gray, ignore, impl="exact") - _filters.refill(gray, ignore, impl="conv")).abs().max())
        scipy = np.stack([_filters.scipy_fill(gray[i, 0].cpu().numpy(), masks[i], pool) for i in range(len(images))])
        parity["fill_pixels_differing_from_scipy"] = int((exact[:, 0].cpu().numpy() != scipy).sum())

        compare("route_frame", lambda: _filters.route_frame(images[-1], pool),
                lambda: _filters.route_frame(images[-1], pool, device), w, r, results)
        (old_clean, old_mask), (new_clean, new_mask) = (
            _filters.route_frame(images[-1], pool), _filters.route_frame(images[-1], pool, device))
        parity["route_clean_equal"] = bool(np.array_equal(old_clean, new_clean))
        parity["route_mask_equal"] = bool(np.array_equal(old_mask, new_mask))
        parity["route_max_abs"] = float(np.abs(old_clean - new_clean).max())

    parity["triton_used"] = ops.triton is not None and not ops._TRITON_FAILED
    for key, value in parity.items():
        print(f"{key:34s} {value}")
    print(json.dumps({"stage": "cleanup", "device": torch.cuda.get_device_name(), "seed": args.seed,
                      "warmups": w, "repeats": r, "workers": args.workers,
                      "results": results, "parity": parity}))


if __name__ == "__main__":
    main()
