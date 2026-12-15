"""Replay saved P1 and model C heads on the same decoded validation cases."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.pipeline.evaluate import _require_scratch, _scratch_root, make_head
from guidewire.pipeline.inference import Timeline
from guidewire.pipeline.p1 import SCHEMAS, extraction_settings, model_input


def load_arm(run, summary, recipe, count, device):
    rows = summary[recipe]
    if sorted(row["seed"] for row in rows) != [0, 1, 2] or any(row["n"] != count for row in rows):
        raise ValueError(f"Incomplete or incompatible validation summary for {recipe}")
    seed = max(rows, key=lambda row: (row["balanced_accuracy"], -row["seed"]))["seed"]
    path = run / f"{recipe}-{seed}"
    checkpoint = torch.load(path.with_suffix(".pt"), map_location=device, weights_only=True)
    names = SCHEMAS[recipe]
    if checkpoint["recipe"] != recipe or tuple(checkpoint["features"]) != names:
        raise ValueError(f"Checkpoint schema mismatch for {recipe}")
    head = make_head(0, len(names)).to(device).eval()
    head.load_state_dict(checkpoint["weights"])
    probabilities = np.load(run / f"{path.name}-probability.npy", allow_pickle=False)
    if probabilities.shape != (count,) or not np.isfinite(probabilities).all():
        raise ValueError(f"Invalid saved probabilities for {recipe}")
    return seed, head, probabilities >= 0.5


def stats(samples):
    return {name: {"median_ms": float(np.median(values)),
                   "p95_ms": float(np.percentile(values, 95))}
            for name, values in samples.items()}


@torch.inference_mode()
def benchmark(cases, arms, static_mask, device, repeats):
    def stamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def decide(case, recipe, head, timeline=None):
        row = model_input(case, static_mask, recipe, device, timeline)
        action = head(torch.as_tensor(row[None], device=device)).softmax(-1)[0, 1].item() >= 0.5
        return row, action

    recipes = tuple(arms)
    result = {}
    mismatches = {}
    for recipe, (seed, head, _, _) in arms.items():
        result[recipe] = {"selected_seed": seed}
        mismatches[recipe] = {"feature_rows": 0, "actions": 0}
        for _, case in cases[:2]:
            decide(case, recipe, head)

    stages = ("route_frames", "latest_map", "latest_route")
    samples = {recipe: {"total": [], **{stage: [] for stage in stages}} for recipe in recipes}
    for repeat in range(repeats):
        for j, (idx, case) in enumerate(cases):
            # Counterbalance which arm runs first on each case.
            order = recipes if (repeat + j) % 2 == 0 else recipes[::-1]
            for recipe in order:
                _, head, expected, _ = arms[recipe]
                start = stamp()
                _, action = decide(case, recipe, head)
                samples[recipe]["total"].append(1000 * (stamp() - start))
                if action != expected[idx]:
                    raise ValueError(f"Timed decision differs for {recipe}")
    # Check fresh features and profile stages in a pass outside total timing.
    for j, (idx, case) in enumerate(cases):
        order = recipes if j % 2 == 0 else recipes[::-1]
        for recipe in order:
            timeline = Timeline(True)
            _, head, expected, features = arms[recipe]
            row, action = decide(case, recipe, head, timeline)
            mismatches[recipe]["feature_rows"] += int(
                not np.allclose(row, features[idx], rtol=1e-5, atol=1e-6)
            )
            mismatches[recipe]["actions"] += int(action != expected[idx])
            for stage in stages:
                samples[recipe][stage].append(timeline.spans[stage][1])
    if any(sum(counts.values()) for counts in mismatches.values()):
        raise ValueError(f"Saved validation replay failed for {device}: {mismatches}")
    for recipe in recipes:
        result[recipe].update(stats(samples[recipe]))
        result[recipe]["replay_mismatches"] = mismatches[recipe]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-position", type=int, choices=(0, 1), required=True)
    parser.add_argument("--run", type=Path,
                        help="Saved run; defaults to $PSCRATCH/waldo-p1-split<N>-latest")
    parser.add_argument("--variants", nargs="+", required=True,
                        choices=tuple(name for name in SCHEMAS if name != "baseline"))
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error("--threads and --repeats must be positive")
    scratch = _scratch_root()
    run = _require_scratch(args.run or scratch / f"waldo-p1-split{args.split_position}-latest",
                           scratch, "Saved run")
    root = args.data_dir or scratch / "CS5470_FinalProject/shorthorizon2"
    summary = json.loads((run / "summary.json").read_text())
    if not (run / "extraction.json").exists():
        parser.error("This run predates the device maps; extract and fit it again with train_p1")
    saved = json.loads((run / "extraction.json").read_text())
    current = extraction_settings(args.device)
    if any(saved[key] != current[key] for key in ("maps", "device", "gpu")):
        parser.error(f"Saved rows came from {saved}; replay them with the same maps and device")
    recipes = ("baseline", *dict.fromkeys(args.variants))
    missing = [name for name in recipes if name not in summary]
    if missing:
        parser.error(f"The run did not fit {missing}")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)

    dataset = GuidewireDataset(root, split_position=args.split_position, partition="validation")
    indices = np.linspace(0, len(dataset) - 1, min(16, len(dataset)), dtype=int)
    if len(indices) < 2:
        raise ValueError("Latency replay needs at least two validation cases")
    cases = [(idx, dataset.read_window(idx, 6, marked_goal=False)) for idx in indices]
    mask = np.load(run / "static_mask.npy", allow_pickle=False)
    frame_shapes = {(image.height, image.width) for _, case in cases for image in case["history"]}
    if mask.dtype != np.bool_ or frame_shapes != {mask.shape}:
        raise ValueError("Saved training mask does not match the validation frames")
    arms = {}
    with np.load(run / "validation.npz", allow_pickle=False) as cache:
        ids, labels = cache["case_ids"], cache["labels"]
        if tuple(ids) != tuple(str(dataset.records[i]["case_id"]) for i in dataset.indices):
            raise ValueError("Saved validation case order does not match the requested split")
        if any(labels[idx] != case["label"] for idx, case in cases):
            raise ValueError("Saved validation labels disagree with the dataset")
        for recipe in recipes:
            features = cache[recipe]
            if features.shape != (len(dataset), len(SCHEMAS[recipe])):
                raise ValueError(f"Invalid cached validation shape for {recipe}")
            arms[recipe] = (*load_arm(run, summary, recipe, len(dataset), device), features)
    result = benchmark(cases, arms, mask, device, args.repeats)
    print(json.dumps({
        "split_position": args.split_position, "run": str(run),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cpu_threads": torch.get_num_threads(),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "torch_version": torch.__version__,
        "cases": len(cases), "warmups_per_arm": 2, "total_repeats_per_case": args.repeats,
        "stage_repeats_per_case": 1,
        "scope": "Decoded six-frame validation inputs to CPU-visible action, batch size one",
        "stage_scope": ("Route-frame scan, latest-frame map (including P1 history fusion) "
                        "and routing host spans"),
        "arms": result,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
