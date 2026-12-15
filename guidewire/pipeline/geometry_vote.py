"""Validate the three-seed geometry vote with the heuristic pipeline.

``--evaluate-test`` also scores the vote once on the test partition and
times it on test cases instead of validation cases.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.wire_localization import fit_static_mask
from guidewire.evaluation.probes import check_partitions, metrics
from guidewire.geometry.model import load_checkpoint, model_config
from guidewire.geometry.train import run_arm
from guidewire.pipeline.detect import heuristic_history_masks
from guidewire.pipeline.evaluate import _require_scratch, _scratch_root
from guidewire.pipeline.features import transformer_inputs


SEEDS = (0, 1, 2)
TRAINING = dict(epochs=100, patience=15, batch_size=32, lr=1e-3, weight_decay=1e-2)


def case_inputs(case, static_mask, device, wire_input):
    masks = None
    if wire_input != "original-soft":
        masks = heuristic_history_masks(case["history"], static_mask=static_mask, device=device)
    return transformer_inputs(
        case, masks, static_mask, device, preserve_wire_response=wire_input == "strongest-soft",
    )


def load_partition(dataset, static_mask, device, wire_input):
    rows = []
    labels = []
    for index in range(len(dataset)):
        case = dataset[index]
        rows.append(case_inputs(case, static_mask, device, wire_input))
        labels.append(case["label"])
        if (index + 1) % 20 == 0 or index + 1 == len(dataset):
            print(f"{dataset.partition}: {index + 1}/{len(dataset)}", flush=True)
    return batch_inputs(rows, device) + (torch.tensor(labels, device=device),)


def batch_inputs(rows, device):
    geometry = torch.stack([row["geometry"] for row in rows]).to(device)
    pair = torch.stack([row["pair"] for row in rows]).to(device).float()
    positions = torch.stack([row["positions"] for row in rows]).to(device)
    series = torch.stack([row["series"] for row in rows]).to(device)
    visual = geometry.new_empty((*geometry.shape[:-1], 0))
    return visual, geometry, pair, positions, series


@torch.inference_mode()
def vote(models, data):
    votes = torch.stack([model(*data).softmax(-1)[:, 1] >= 0.5 for model in models])
    return votes.sum(0) >= 2


def predict(models, data, batch_size=8):
    """Hard three-seed votes over a whole partition, as a numpy bool array."""
    return torch.cat([vote(models, tuple(value[start:start + batch_size] for value in data[:-1]))
                      for start in range(0, len(data[-1]), batch_size)]).cpu().numpy()


def benchmark(dataset, static_mask, device, models, expected, wire_input):
    indices = np.linspace(0, len(dataset) - 1, min(16, len(dataset)), dtype=int)
    milliseconds = []
    file_milliseconds = []
    load_milliseconds = []
    head_milliseconds = []
    matches = []
    for index in [*indices[:2], *indices]:
        if device == "cuda":
            torch.cuda.synchronize()
        read_start = time.perf_counter()
        case = dataset[int(index)]
        start = time.perf_counter()
        features = batch_inputs([case_inputs(case, static_mask, device, wire_input)], device)
        if device == "cuda":
            torch.cuda.synchronize()
        head_start = time.perf_counter()
        prediction = vote(models, features).item()
        stop = time.perf_counter()
        matches.append(prediction == expected[index])
        milliseconds.append((stop - start) * 1000)
        load_milliseconds.append((start - read_start) * 1000)
        file_milliseconds.append((stop - read_start) * 1000)
        head_milliseconds.append((stop - head_start) * 1000)
    return {
        "partition": dataset.partition,
        "cases": len(indices),
        "warmup_cases": 2,
        # Raw-frame votes should equal the scored cached votes; a float flip on a borderline case can differ.
        "decisions_matching_scored_predictions": int(sum(matches[2:])),
        "scope": "decoded frames through fresh wire extraction, geometry, and three model votes",
        "milliseconds_median": float(np.median(milliseconds[2:])),
        "milliseconds_p95": float(np.percentile(milliseconds[2:], 95)),
        "head_milliseconds_median": float(np.median(head_milliseconds[2:])),
        "load_and_decode_milliseconds_median": float(np.median(load_milliseconds[2:])),
        "load_and_decode_milliseconds_p95": float(np.percentile(load_milliseconds[2:], 95)),
        "file_to_decision_milliseconds_median": float(np.median(file_milliseconds[2:])),
        "file_to_decision_milliseconds_p95": float(np.percentile(file_milliseconds[2:], 95)),
        "file_timing_note": "Includes dataset loading and decoding after scoring; filesystem caches may be warm.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split-position", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--wire-input", choices=("strongest-binary", "strongest-soft", "original-soft"),
        default="strongest-binary",
        help="Change wire evidence while holding training and voting fixed",
    )
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score the vote once on the test partition and time it on test cases")
    args = parser.parse_args(argv)
    root = _scratch_root()
    data_dir = _require_scratch(args.data_dir, root, "--data-dir")
    output = _require_scratch(args.output_dir, root, "--output-dir")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    datasets = {
        name: GuidewireDataset(data_dir, split_position=args.split_position, partition=name)
        for name in ("train", "validation", "test")
    }
    check_partitions(datasets)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    train_ds, val_ds = datasets["train"], datasets["validation"]
    static_mask = fit_static_mask(train_ds)
    train = load_partition(train_ds, static_mask, args.device, args.wire_input)
    validation = load_partition(val_ds, static_mask, args.device, args.wire_input)
    config = model_config("geometry", series="metadata")
    runs, models = [], []
    for seed in SEEDS:
        checkpoint = output / f"geometry_metadata_series_seed{seed}.pt"
        runs.append(run_arm(config, train, validation, seed=seed, training=TRAINING, checkpoint=checkpoint))
        models.append(load_checkpoint(checkpoint, args.device)[0])
        print(f"Finished seed {seed}", flush=True)
    predictions = predict(models, validation)
    labels = validation[-1].cpu().numpy()
    scores = metrics(labels, predictions.astype(float))
    test_vote = None
    timed, expected = val_ds, predictions
    if args.evaluate_test:
        test_ds = datasets["test"]
        test = load_partition(test_ds, static_mask, args.device, args.wire_input)
        test_predictions = predict(models, test)
        test_scores = metrics(test[-1].cpu().numpy(), test_predictions.astype(float))
        test_vote = {key: test_scores[key] for key in
                     ("balanced_accuracy", "accuracy", "retract_recall", "advance_recall", "confusion_matrix")}
        timed, expected = test_ds, test_predictions
    # Hard votes encode a decision rather than a probability.
    report = {
        "split_position": args.split_position,
        "device": args.device,
        "detector": "heuristic",
        "wire_input": args.wire_input,
        "train_cases": len(train_ds),
        "validation_cases": len(val_ds),
        "test_cases": len(datasets["test"]) if args.evaluate_test else None,
        "seeds": list(SEEDS),
        "training": TRAINING,
        "runs": runs,
        "vote": {key: scores[key] for key in ("balanced_accuracy", "accuracy", "retract_recall", "advance_recall")},
        "test_vote": test_vote,
        "timing": benchmark(timed, static_mask, args.device, models, expected, args.wire_input),
    }
    result = json.dumps(report, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(json.dumps({"vote": report["vote"], "test_vote": test_vote, "timing": report["timing"]}), flush=True)


if __name__ == "__main__":
    main()
