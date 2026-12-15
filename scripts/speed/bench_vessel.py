"""CUDA micro-benchmark of the Frangi vessel map (stage 3) at the native frame size.

    python -m scripts.speed.bench_vessel [--repeats 30] [--warmups 5]

Times cleaned_vesselness on 7 frames (temporal map) and 1 frame (strict f6):
the original OLD path ("reference", per-frame torch.quantile), the previous
NEW path (cached kernels, top-k), and the "eager", "elementwise", "fused" and
"fast" implementations, then the ``c`` selection alone. Parity is against
"reference": max absolute difference, bit equality and differing 8-bit pixels.
The last line is JSON.
"""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guidewire.data.image_filters import torch_ops, vessel_enhancement as vessels  # noqa: E402
from guidewire.pipeline import _filters  # noqa: E402


WIDTH, HEIGHT = 1065, 1050
MARGIN = 24
BOXES = ((10, 60, 10, 320), (10, 70, 760, 1055), (985, 1040, 380, 700))


def synthetic_frames(count, seed=0):
    """Seeded [count,1,H,W] cleaned frames and ignore masks: dark curvy vessels, a thin wire, overlays."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    background = 0.62 + ndimage.gaussian_filter(rng.normal(0, 1, (HEIGHT, WIDTH)), 40).astype(np.float32) * 6
    tubes = [(rng.uniform(100, 950), rng.uniform(-0.6, 0.6), rng.uniform(10, 80), rng.uniform(0.004, 0.02),
                 rng.uniform(0, 2 * np.pi), rng.uniform(2, 10), rng.uniform(0.1, 0.3), rng.random() < 0.5)
                for _ in range(14)]
    grays, masks = [], []
    for frame in range(count):
        gray = background.copy()
        shift = 3.0 * np.sin(frame)  # Cardiac motion.
        for offset, slope, amplitude, frequency, phase, radius, depth, vertical in tubes:
            along, across = (yy, xx) if vertical else (xx, yy)
            curve = offset + slope * (along - 500) + amplitude * np.sin(frequency * along + phase) + shift
            gray -= depth * np.exp(-((across - curve) / radius) ** 2)
        wire = 400 + 0.3 * (xx - 300) + 15 * np.sin(0.01 * xx) + shift
        on_wire = (xx > 150 + 20 * frame) & (xx < 700)
        gray -= 0.25 * np.exp(-((yy - wire) / 1.2) ** 2) * on_wire
        gray += rng.normal(0, 0.01, gray.shape).astype(np.float32)
        ignore = np.zeros((HEIGHT, WIDTH), dtype=bool)
        ignore[:MARGIN], ignore[-MARGIN:], ignore[:, :MARGIN], ignore[:, -MARGIN:] = True, True, True, True
        for top, bottom, left, right in BOXES:
            ignore[top:bottom, left:right] = True
        gray = np.clip(gray, 0, 1)
        gray[ignore] = gray[~ignore].mean()  # Stand-in for the refill stage.
        grays.append(gray.astype(np.float32))
        masks.append(ignore)
    gray = torch.from_numpy(np.stack(grays)[:, None]).cuda()
    return gray, torch.from_numpy(np.stack(masks)[:, None]).cuda()


def previous_new(clean, ignore):
    """_filters.vesselness before this change: cached kernels, stacked norm, top-k ``c``."""
    eigenvalues = [vessels.hessian_eigenvalues(clean, sigma, kernels=vessels.hessian_weights(sigma, clean.device))
                   for sigma in vessels.VESSEL_SIGMAS]
    norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues]).amax(0)
    response = vessels.vesselness(eigenvalues, c=vessels.frangi_c(norm, ~ignore, method="topk"))
    return torch.where(ignore, torch.zeros_like(response), response)


def reference_c(norm, valid):
    c = torch.zeros(len(norm), 1, 1, 1, dtype=torch.float32, device=norm.device)
    for index in range(len(norm)):
        values = norm[index][valid[index]]
        if values.numel():
            c[index] = 0.5 * torch.quantile(values.double(), vessels.C_QUANTILE).float()
    return c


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
    return {"median_ms": round(statistics.median(samples), 4),
            "p95_ms": round(float(np.percentile(samples, 95)), 4)}


def levels(response):
    return torch.round(response * 255).clamp(0, 255).to(torch.uint8)


def parity(actual, expected):
    return {"max_abs_diff": float((actual - expected).abs().max()),
            "bit_equal": bool(torch.equal(actual, expected)),
            "uint8_pixels_differing": int((levels(actual) != levels(expected)).sum())}


def compare(gray, ignore, args):
    variants = {"old_reference": lambda: vessels.cleaned_vesselness(gray, ignore, impl="reference"),
                "new_previous": lambda: previous_new(gray, ignore)}
    for impl in ("eager", "elementwise", "fused", "fast"):
        if impl == "eager" or vessels.vessel_kernels is not None:
            variants[impl] = lambda impl=impl: vessels.cleaned_vesselness(gray, ignore, impl=impl)
    expected = variants["old_reference"]()
    rows = {}
    for name, function in variants.items():
        rows[name] = {**timed(function, args.warmups, args.repeats), **parity(function(), expected)}
        print(f"  {name:14s} median {rows[name]['median_ms']:9.3f} ms  p95 {rows[name]['p95_ms']:9.3f} ms  "
              f"max|d| {rows[name]['max_abs_diff']:.2e}  equal {rows[name]['bit_equal']}  "
              f"uint8 diff {rows[name]['uint8_pixels_differing']}", flush=True)
    best = min((name for name in rows if name not in ("old_reference", "new_previous")),
               key=lambda name: rows[name]["median_ms"])
    default = vessels.resolve_impl(None, gray)
    for name in (default, best):
        rows[f"speedup_{name}_vs_old"] = round(rows["old_reference"]["median_ms"] / rows[name]["median_ms"], 2)
        rows[f"speedup_{name}_vs_previous_new"] = round(
            rows["new_previous"]["median_ms"] / rows[name]["median_ms"], 2)
    rows["default"], rows["fastest"] = default, best
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    result = {"stage": "vessel", "device": torch.cuda.get_device_name(),
              "torch": torch.__version__, "triton": vessels.vessel_kernels is not None}
    with torch.inference_mode(), torch_ops.exact_float32():
        gray, ignore = synthetic_frames(7)
        route_gray, route_ignore = synthetic_frames(1, seed=1)
        print("7 frames (temporal map)")
        result["frames7"] = compare(gray, ignore, args)
        print("1 frame (strict f6)")
        result["frames1"] = compare(route_gray, route_ignore, args)

        eigenvalues = [vessels.hessian_eigenvalues(gray, sigma) for sigma in vessels.VESSEL_SIGMAS]
        norm, valid = vessels.hessian_norm(eigenvalues), ~ignore
        expected = reference_c(norm, valid)
        selections = {"torch_quantile": lambda: reference_c(norm, valid),
                      "topk": lambda: vessels.frangi_c(norm, valid, method="topk"),
                      "radix": lambda: vessels.frangi_c(norm, valid, method="radix")}
        print("c selection on 7 frames")
        result["quantile"] = {}
        for name, function in selections.items():
            row = {**timed(function, args.warmups, args.repeats), "bit_equal": bool(torch.equal(function(), expected))}
            result["quantile"][name] = row
            print(f"  {name:14s} median {row['median_ms']:9.3f} ms  p95 {row['p95_ms']:9.3f} ms  "
                  f"equal {row['bit_equal']}", flush=True)

        # Is one batched launch for the temporal stack and f6 equal to two calls?
        stack, route = _filters.vesselness_with_route(gray, ignore, route_gray, route_ignore)
        result["route_batch_bit_equal"] = bool(torch.equal(stack, _filters.vesselness(gray, ignore))
                                               and torch.equal(route, _filters.vesselness(route_gray, route_ignore)))
        separate = timed(lambda: (_filters.vesselness(gray, ignore), _filters.vesselness(route_gray, route_ignore)),
                         args.warmups, args.repeats)
        batched = timed(lambda: _filters.vesselness_with_route(gray, ignore, route_gray, route_ignore),
                        args.warmups, args.repeats)
        result["route_separate"], result["route_batched"] = separate, batched
        print(f"temporal + f6: separate {separate['median_ms']:.3f} ms, batched {batched['median_ms']:.3f} ms, "
              f"equal {result['route_batch_bit_equal']}")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
