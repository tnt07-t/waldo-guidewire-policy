"""Micro-benchmark of wire detection: old against new implementations on synthetic native frames.

Run from the repository root on a CUDA node:

    python scripts/speed/bench_wire.py [--frames 6] [--repeats 20]

Covers ``wire_codes``, ``code_crests``, ``pieces``, ``strongest``, ``detect``,
the OLD-path ``batched_stages`` and the OLD-path detection plus history
masks pair. Prints a table, then one JSON line.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guidewire.data import wire_localization as wire  # noqa: E402
from guidewire.data.image_filters import torch_ops  # noqa: E402
from guidewire.pipeline import _wire, detect  # noqa: E402


WIDTH, HEIGHT = wire.NATIVE_SIZE


def curve(rng, start, end, wiggle, samples=400):
    t = np.linspace(0, 1, samples)
    phase, cycles = rng.random(2) * 2 * np.pi, rng.uniform(0.5, 2.0, 2)
    xs = start[0] + (end[0] - start[0]) * t + wiggle * np.sin(2 * np.pi * cycles[0] * t + phase[0])
    ys = start[1] + (end[1] - start[1]) * t + wiggle * np.sin(2 * np.pi * cycles[1] * t + phase[1])
    return list(zip(xs.tolist(), ys.tolist()))


def synthetic_case(seed, frames):
    """Gray PIL frames with smooth texture, dark curvy vessels, an advancing thin wire, overlays and a white edge."""
    rng = np.random.default_rng(seed)
    vessels = Image.new("L", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(vessels)
    for _ in range(9):
        start = tuple(rng.uniform(0, [WIDTH, HEIGHT]))
        end = tuple(rng.uniform(0, [WIDTH, HEIGHT]))
        draw.line(curve(rng, start, end, rng.uniform(20, 90)), fill=int(rng.integers(25, 45)),
                  width=int(rng.integers(6, 16)), joint="curve")
    vessels = ndimage.gaussian_filter(np.asarray(vessels, dtype=np.float64), 1.5)
    path = curve(rng, (WIDTH * 0.2, HEIGHT * 0.15), (WIDTH * 0.55, HEIGHT * 0.7), 40)
    history = []
    for index in range(frames):
        texture = ndimage.gaussian_filter(rng.normal(size=(HEIGHT, WIDTH)), 12)
        pixels = 150 + 25 * texture / texture.std() - vessels
        wire_layer = Image.new("L", (WIDTH, HEIGHT), 0)
        reach = int(len(path) * (0.6 + 0.06 * index))
        ImageDraw.Draw(wire_layer).line(path[:reach], fill=70, width=3, joint="curve")
        pixels -= np.asarray(wire_layer, dtype=np.float64)
        pixels += rng.normal(0, 2.5, pixels.shape)
        for left, top, right, bottom in wire.MANUAL_BOXES.values():
            pixels[top:bottom, left:right] = 235
        pixels[:9] = pixels[-9:] = 255
        pixels[:, :9] = pixels[:, -9:] = 255
        history.append(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)))
    static = wire.dilate(wire.box_mask((HEIGHT, WIDTH), wire.MANUAL_BOXES.values()), wire.SHIFT_PAD)
    return history, static


def timed(function, warmups, repeats):
    for _ in range(warmups):
        function()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = function()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    return result, {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def old_wire_codes(clean, ignore):
    """``wire_codes`` before this change: a where, and one level upload per threshold."""
    o = wire.RELATIVE_WIRE
    clean = torch_ops.gaussian(clean, wire.WIRE_BLUR)
    response = torch_ops.black_tophat(clean, wire.WIRE_WINDOW)
    response = torch.where(ignore, torch.zeros_like(response), response)
    tops = torch_ops.masked_quantile(response, ~ignore, 0.999)
    lows = [[max(o["low"] * top, o["min_contrast"] / 2)] for top in tops]
    highs = [[max(o["high"] * top, o["min_contrast"])] for top in tops]
    above = [response >= torch.from_numpy(np.array(levels, dtype=np.float32)).to(clean.device)[:, :, None, None]
             for levels in (lows, highs)]
    return response, above[0].to(torch.uint8) + above[1].to(torch.uint8)


def old_pieces(code, crest):
    """``_wire.pieces`` before this change: the full-frame shifted dilation."""
    options = {key: wire.RELATIVE_WIRE[key] for key in ("width_range", "min_length", "min_elongation")}
    mask, pixels = wire._frame_pieces(code, crest, **options)
    return wire._dilated(mask, wire.RELATIVE_WIRE["recur_radius"]).ravel(), pixels


def old_strongest(index, frames, response, *, thin_fallback):
    """``_wire.strongest`` before this change."""
    _, (ys, xs, labels) = frames[index]
    out = np.zeros(response.shape, dtype=bool)
    if not len(labels):
        return out
    flat = ys * response.shape[1] + xs
    sizes = np.bincount(labels)
    support = np.zeros_like(sizes)
    for other, (near, _) in enumerate(frames):
        if index != other:
            support += 2 * np.bincount(labels[near[flat]], minlength=len(sizes)) >= sizes
    keep = (sizes > 0) & (support >= wire.RELATIVE_WIRE["min_support"])
    if not keep.any():
        if not thin_fallback:
            return out
        keep = sizes > 0
    scores = np.bincount(labels, weights=response[ys, xs].astype(np.float64))
    out.ravel()[flat[labels == np.argmax(np.where(keep, scores, -np.inf))]] = True
    return out


def same_detection(first, second):
    fields = ("tip_xy", "centroid_xy", "resolved_xy", "missing_tip", "fallback", "tip_kind", "flags")
    return all(getattr(first, f) == getattr(second, f) for f in fields) and np.array_equal(first.mask, second.mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("bench_wire needs CUDA")
    device = torch.device("cuda")
    history, static = synthetic_case(args.seed, args.frames)
    grays = [wire.gray_array(image) for image in history]
    ignores = [wire.ignore_mask(gray, static=static, margin=wire._effective_margin(gray.shape)) for gray in grays]
    rows = {}

    def compare(name, old, new, parity):
        old_result, old_time = timed(old, args.warmups, args.repeats)
        new_result, new_time = timed(new, args.warmups, args.repeats)
        rows[name] = {"old": old_time, "new": new_time,
                      "speedup": old_time["median_ms"] / max(new_time["median_ms"], 1e-9),
                      **parity(old_result, new_result)}
        return new_result

    with torch.inference_mode(), torch_ops.exact_float32():
        gray = torch.from_numpy(np.stack(grays)[:, None]).to(device)
        ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
        clean = torch_ops.smooth_fill(gray, ignore)
        response, codes, _, _ = compare(
            "wire_codes", lambda: old_wire_codes(clean, ignore), lambda: wire.wire_codes(clean, ignore),
            lambda old, new: {"response_max_abs_diff": float((old[0] - new[0]).abs().max()),
                              "codes_equal": bool(torch.equal(old[1], new[1]))})
        crests = compare(
            "code_crests", lambda: wire.code_crests(codes, impl="torch"), lambda: wire.code_crests(codes),
            lambda old, new: {"crests_equal": bool(torch.equal(old, new))})
        codes, crests = codes[:, 0].cpu().numpy(), crests[:, 0].cpu().numpy()
        responses = response[:, 0].cpu().numpy()

    def frames_equal(old, new):
        return all(np.array_equal(a[0], b[0]) and all(map(np.array_equal, a[1], b[1])) for a, b in zip(old, new))

    frames = compare(
        "pieces", lambda: [old_pieces(c, r) for c, r in zip(codes, crests)],
        lambda: [_wire.pieces(c, r) for c, r in zip(codes, crests)],
        lambda old, new: {"pieces_equal": frames_equal(old, new)})
    count = len(frames)

    def choose(function):
        masks = [function(i, frames, responses[i], thin_fallback=True) for i in range(count)]
        return masks + [function(count - 1, frames, responses[-1], thin_fallback=False)]

    selected = compare(
        "strongest", lambda: choose(old_strongest), lambda: choose(_wire.strongest),
        lambda old, new: {"masks_equal": all(map(np.array_equal, old, new))})
    mask = selected[-1] if selected[-1].any() else selected[-2]

    def same_detect(old, new):
        heading = (old[1] is None and new[1] is None) or (
            old[1] is not None and new[1] is not None and np.array_equal(old[1], new[1]))
        return {"detect_equal": same_detection(old[0], new[0]) and old[2] == new[2] and heading}

    compare("detect", lambda: _wire.detect(mask, impl="heap"), lambda: _wire.detect(mask), same_detect)

    def same_stages(old, new):
        keys = ("response", "thin", "recurring")
        return {"stages_equal": all(np.array_equal(a[k], b[k]) for a, b in zip(old, new) for k in keys)}

    compare("batched_stages",
            lambda: wire.batched_stages(grays, ignores, device=device, faint=False, impl="scipy"),
            lambda: wire.batched_stages(grays, ignores, device=device, faint=False), same_stages)

    depths = list(range(1 - count, 1))

    def pair(impl):
        detect._LAST_PIECES = None
        return (detect.heuristic_detection(history, depths, static_mask=static, device=device, impl=impl),
                detect.heuristic_history_masks(history, static_mask=static, device=device, impl=impl))

    compare("heuristic_detection+history_masks", lambda: pair("reference"), lambda: pair("fast"),
            lambda old, new: {"detection_equal": same_detection(old[0], new[0]),
                              "masks_equal": all(map(np.array_equal, old[1], new[1]))})

    parity_ok = all(value for row in rows.values() for key, value in row.items()
                    if key.endswith("_equal")) and rows["wire_codes"]["response_max_abs_diff"] == 0.0
    print(f"{'function':36s} {'old median':>11s} {'old p95':>9s} {'new median':>11s} {'new p95':>9s} {'speedup':>8s}")
    for name, row in rows.items():
        print(f"{name:36s} {row['old']['median_ms']:11.3f} {row['old']['p95_ms']:9.3f} "
              f"{row['new']['median_ms']:11.3f} {row['new']['p95_ms']:9.3f} {row['speedup']:7.1f}x")
    print(json.dumps({"stage": "wire", "frames": count, "seed": args.seed, "wire_found": bool(mask.any()),
                      "parity_ok": parity_ok, "results": rows}))


if __name__ == "__main__":
    main()
