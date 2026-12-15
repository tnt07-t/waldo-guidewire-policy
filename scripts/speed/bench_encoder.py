"""Crop preparation, crop encoder and training-cache throughput: old vs new, with parity.

Run from the repository root on a GPU node (synthetic seeded inputs, no data, no downloads):

    python scripts/speed/bench_encoder.py [--dinov2] [--cases 64] [--repeats 50]

Prints readable lines, then one JSON line with every timing and parity result.
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import torch  # noqa: E402

from guidewire.data.preprocessing import DINOv2Preprocessor  # noqa: E402
from guidewire.encoders.crop import CropEncoder, encode_pair  # noqa: E402
from guidewire.pipeline.evaluate import crop_embeddings  # noqa: E402
from guidewire.pipeline.features import encode_crop_case, prepare_crops  # noqa: E402

WIDTH, HEIGHT = 1065, 1050


def synthetic_case(seed, frames=6):
    """Dark curvy vessels, a thin dark wire advancing per frame, white overlay boxes and an edge margin."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    base = 150 + 20 * np.sin(xx / 170 + seed) * np.cos(yy / 210) + rng.normal(0, 4, (HEIGHT, WIDTH))
    for _ in range(5):
        phase, amp, y0 = rng.uniform(0, 6), rng.uniform(40, 160), rng.uniform(150, 900)
        curve = y0 + amp * np.sin(xx / rng.uniform(120, 260) + phase)
        base -= 45 * np.exp(-((yy - curve) / rng.uniform(5, 12)) ** 2)
    wire_y = 520 + 90 * np.sin(np.arange(WIDTH) / 140 + seed)
    images = []
    for step in range(frames + 1):
        frame = base.copy()
        reach = 300 + 40 * step
        near = np.abs(yy - wire_y[None, :]) < 1.5
        frame[near & (xx < reach)] -= 60
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame[:15], frame[-15:], frame[:, :15], frame[:, -15:] = 0, 0, 0, 0
        frame[30:70, 40:220] = 255  # Fixed overlay text box.
        frame[980:1020, 860:1040] = 230
        images.append(Image.fromarray(frame))
    goal_raw, history = images[0], images[1:]
    goal = goal_raw.convert("RGB")
    ImageDraw.Draw(goal).ellipse((700, 480, 716, 496), outline=(255, 0, 0), width=3)
    return dict(history=history, goal_raw=goal_raw, goal=goal, goal_xy=[708, 488],
                depth_relative_mm=list(range(1 - frames, 1)),
                history_offsets_s=[-0.2 * i for i in reversed(range(frames))],
                label=seed % 2, episode=str(seed), case_id=str(seed))


def static_mask():
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[26:74, 36:224] = mask[976:1024, 856:1044] = True
    return mask


def sync():
    torch.cuda.synchronize()


def timed(function, warmups, repeats):
    for _ in range(warmups):
        function()
    sync()
    values = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        function()
        sync()
        values.append(1000 * (time.perf_counter() - start))
    return {"median_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95))}


def max_diff(a, b):
    return float((a.float() - b.float()).abs().max())


def bench_crops(case, box, args, results):
    images = [case["goal"], case["history"][-1]]
    pil = DINOv2Preprocessor(518, crop_size=512)
    fast = DINOv2Preprocessor(518, crop_size=512, resize_device="cuda")
    old = timed(lambda: torch.stack(pil.prepare_crops(images, box)).cuda(), args.warmups, args.repeats)
    new = timed(lambda: fast.prepare_crops(images, box), args.warmups, args.repeats)
    pinned = fast.crop_pixels(images, box, pin=True)
    device_only = timed(lambda: fast.prepare_pixels(pinned.cuda(non_blocking=True)), args.warmups, args.repeats)
    exact = all(torch.equal(a.cuda(), b) for a, b in zip(pil.prepare_crops(images, box), fast.prepare_crops(images, box)))
    results["crop_prepare"] = {"old_pil_plus_upload": old, "new_device": new, "new_device_after_cpu_crop": device_only,
                               "speedup": old["median_ms"] / new["median_ms"], "bitwise_equal": exact}
    print(f"crop prepare: PIL {old['median_ms']:.2f} ms, device {new['median_ms']:.2f} ms, exact={exact}")


def bench_encoder(name, encoder, crops, args, results):
    goal_cpu, latest_cpu = crops
    goal, latest = goal_cpu.cuda(), latest_cpu.cuda()

    def run(model, g, l):
        with torch.inference_mode():
            return torch.stack(encode_pair(model, g, l, "cuda"))

    baseline = run(encoder, goal, latest)
    variants = {
        "old_two_batch_one_from_cpu": (encoder, goal_cpu, latest_cpu),
        "old_two_batch_one_resident": (encoder, goal, latest),
        "graph_batch_one": (CropEncoder(encoder, "cuda", graph=True), goal, latest),
        "batch2_graph": (CropEncoder(encoder, "cuda", batch=2, graph=True), goal, latest),
        "batch2_nhwc_benchmark_graph": (CropEncoder(encoder, "cuda", batch=2, channels_last=True,
                                                    benchmark=True, graph=True), goal, latest),
        "batch2_bf16_graph": (CropEncoder(encoder, "cuda", batch=2, channels_last=True, benchmark=True,
                                          precision="bfloat16", graph=True), goal, latest),
    }
    if name == "dinov2":
        variants["batch2_tf32_graph"] = (CropEncoder(encoder, "cuda", batch=2, precision="tf32", graph=True),
                                         goal, latest)
    if args.compile:
        variants["batch2_compile_graph"] = (CropEncoder(encoder, "cuda", batch=2, compile=True, graph=True),
                                            goal, latest)
    report, old = {}, {}
    for label in ("old_two_batch_one_from_cpu", "old_two_batch_one_resident"):
        model, g, l = variants[label]
        old[label] = timed(lambda: run(model, g, l), args.warmups, args.repeats)
    report.update(old)
    for label, (model, g, l) in variants.items():
        if label.startswith("old"):
            continue
        timing = timed(lambda: run(model, g, l), args.warmups, args.repeats)
        features = run(model, g, l)
        report[label] = {**timing, "max_abs_diff": max_diff(features, baseline),
                         "bitwise_equal": bool(torch.equal(features, baseline)),
                         "speedup_vs_old_from_cpu": old["old_two_batch_one_from_cpu"]["median_ms"] / timing["median_ms"]}
        print(f"{name} {label}: {timing['median_ms']:.3f} ms, diff {report[label]['max_abs_diff']:.2e}")
    results[f"encode_{name}"] = report


def bench_cache(cases, encoder, args, results):
    static = static_mask()
    old_prep = DINOv2Preprocessor(518, wire_localization=True, crop_size=512, static_mask=static, filter_device="cuda")
    new_prep = DINOv2Preprocessor(518, wire_localization=True, crop_size=512, static_mask=static, filter_device="cuda",
                                  resize_device="cuda")
    encode_crop_case(cases[0], old_prep, encoder, "cuda", diagnostics=True)  # Warm up kernels.
    sync()
    start = time.perf_counter()
    old = [encode_crop_case(case, old_prep, encoder, "cuda", diagnostics=True) for case in cases]
    sync()
    old_seconds = time.perf_counter() - start
    runs = {}
    for label, prep, model in [("prefetch_exact", new_prep, encoder),
                               ("prefetch_batched_graph", new_prep,
                                CropEncoder(encoder, "cuda", batch=32, graph=True))]:
        start = time.perf_counter()
        rows = list(crop_embeddings(cases, prep, model, "cuda", workers=args.workers, batch_cases=args.batch_cases))
        sync()
        seconds = time.perf_counter() - start
        goals = np.stack([row[1] for row in rows])
        latests = np.stack([row[2] for row in rows])
        old_goals, old_latests = np.stack([row[0] for row in old]), np.stack([row[1] for row in old])
        runs[label] = {
            "cases_per_s": len(cases) / seconds,
            "speedup": old_seconds / seconds,
            "features_bitwise_equal": bool(np.array_equal(goals, old_goals) and np.array_equal(latests, old_latests)),
            "max_abs_diff": float(max(np.abs(goals - old_goals).max(), np.abs(latests - old_latests).max())),
            "boxes_flags_equal": [tuple(row[3:]) for row in rows] == [tuple(row[2:]) for row in old],
        }
        print(f"cache {label}: {runs[label]['cases_per_s']:.2f} cases/s vs {len(cases) / old_seconds:.2f}")
    results["training_cache"] = {"old_cases_per_s": len(cases) / old_seconds, **runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-cases", type=int, default=64)
    parser.add_argument("--dinov2", action="store_true", help="Also time a randomly initialized DINOv2 Small/14")
    parser.add_argument("--compile", action="store_true", help="Also time torch.compile variants")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    from guidewire.encoders.cnn import FrameEncoder

    results = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    case = synthetic_case(0)
    box = (400, 250, 912, 762)
    bench_crops(case, box, args, results)
    crops = DINOv2Preprocessor(518, crop_size=512).prepare_crops([case["goal"], case["history"][-1]], box)
    resnet = FrameEncoder(pretrained=False).cuda().eval()
    bench_cache([synthetic_case(seed) for seed in range(args.cases)], resnet, args, results)
    bench_encoder("resnet18", resnet, crops, args, results)
    if args.dinov2:
        import timm

        from guidewire.encoders.vit import DINOv2Encoder

        backbone = timm.create_model("vit_small_patch14_dinov2", pretrained=False, num_classes=0, img_size=518)
        bench_encoder("dinov2", DINOv2Encoder(device="cuda", backbone=backbone), crops, args, results)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
