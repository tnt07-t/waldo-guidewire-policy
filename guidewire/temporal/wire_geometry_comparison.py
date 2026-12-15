"""Matched split-0 comparison of a wire crop with and without wire geometry."""

import argparse
from functools import partial
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from torch.nn.functional import pad

from guidewire.data import wire_localization as wire
from guidewire.data.dataset import GuidewireDataset
from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.encoders.vit import DINOv2Encoder
from guidewire.evaluation.probes import check_partitions
from guidewire.temporal.evaluation import assess, collect_static_images, fit, probabilities, tensors, write_json
from guidewire.temporal.models import FeatureHead


FEATURES = ("latest_distance", "distance_reduction", "latest_missing", "change_missing")


def nearest_wire_distance(stage, goal_xy):
    """Native-pixel distance to the strongest recurring wire piece."""
    box = wire._bounds(stage["recurring"])
    if box is None:
        return np.nan
    labels, ranked = wire.rank_pieces(stage["recurring"][box], stage["response"][box])
    ys, xs = np.nonzero(labels == ranked[0]["label"])
    gx, gy = goal_xy
    return float(np.hypot(xs + box[1].start - gx, ys + box[0].start - gy).min())


def crop_with_features(history, record, *, prepare):
    stages = wire.wire_crop_stages(history, static_mask=prepare.static_mask, device=prepare.filter_device)
    crop = wire.crop_box_from_stage(stages[-1], record["depth_relative_mm"], crop_size=prepare.crop_size)
    first, latest = (nearest_wire_distance(stage, record["goal_xy"]) for stage in (stages[0], stages[-1]))
    change = first - latest
    return crop, (latest, change, float(not np.isfinite(latest)), float(not np.isfinite(change)))


def normalize_geometry(train, validation):
    """Scale continuous features using training cases and mean-impute missing values."""
    train, validation = train.copy(), validation.copy()
    for column in range(2):
        values = train[np.isfinite(train[:, column]), column]
        mean, scale = (values.mean(), values.std()) if values.size else (0.0, 1.0)
        scale = scale if scale > 1e-6 else 1.0
        for features in (train, validation):
            values = features[:, column]
            features[:, column] = np.where(np.isfinite(values), (values - mean) / scale, 0.0)
    return train, validation


def head_inputs(data, geometry):
    """Give both arms the same head dimensions and aligned image embeddings."""
    history, goal, metadata, labels = data
    extra = torch.as_tensor(geometry, dtype=goal.dtype, device=goal.device)
    return pad(history, (0, extra.shape[1])), torch.cat((goal, extra), dim=1), metadata, labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=os.getenv("DATA_DIR"))
    args = parser.parse_args(argv)
    if not os.getenv("PSCRATCH") or args.data_dir is None:
        parser.error("Set PSCRATCH and DATA_DIR on Perlmutter")
    scratch = Path(os.environ["PSCRATCH"]).resolve()
    data_dir, output = args.data_dir.resolve(), args.output_dir.resolve()
    if any(scratch not in path.parents for path in (data_dir, output)) or data_dir in output.parents:
        parser.error("Keep data and outputs in separate locations under personal scratch")

    datasets = {name: GuidewireDataset(data_dir, split_position=0, partition=name)
                for name in ("train", "validation", "test")}
    check_partitions(datasets)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "extracting"})
    encoder = DINOv2Encoder(device="cuda")
    encoder.backbone.eval().requires_grad_(False)
    prepare = DINOv2Preprocessor(wire_localization=True, filter_device="cuda")
    prepare.fit_static_mask(datasets["train"])
    crop_features = partial(crop_with_features, prepare=prepare)

    start = time.perf_counter()
    extracted = []
    for partition in ("train", "validation"):
        _, features = collect_static_images(datasets[partition], prepare, encoder, "dinov2", True,
                                            batch_size=8, crop_features=crop_features)
        extracted.append(features["dinov2"])
        print(f"{partition}: extracted {len(extracted[-1]['y'])} cases", flush=True)
    arrays = [features["wire_geometry"] for features in extracted]
    geometry = normalize_geometry(*arrays)
    data = [tensors(features, "cuda") for features in extracted]
    control = [head_inputs(partition, np.zeros_like(extra)) for partition, extra in zip(data, geometry)]
    enriched = [head_inputs(partition, extra) for partition, extra in zip(data, geometry)]
    extraction_seconds = time.perf_counter() - start
    report = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "split_position": 0,
        "partition_counts": {name: len(dataset) for name, dataset in datasets.items()},
        "features": FEATURES,
        "missing_counts": [np.count_nonzero(~np.isfinite(array[:, :2]), axis=0).tolist() for array in arrays],
        "extraction_seconds": extraction_seconds,
        "results": [],
    }
    labels = data[1][-1].cpu().numpy()
    write_json(output / "status.json", {"status": "training"})

    for seed in (0, 1, 2):
        row = {"seed": seed}
        correct = {}
        for name, (train, validation) in (("crop_only", control), ("crop_geometry", enriched)):
            torch.manual_seed(seed)
            head = FeatureHead("latest_goal_mlp", feature_dim=train[1].shape[-1]).to("cuda")
            result = fit(head, train, validation, seed=seed)
            row[name] = {"best_epoch": result["best_epoch"], "validation": assess(head, validation)}
            correct[name] = (probabilities(head, validation) >= 0.5) == labels
        crop, combined = correct["crop_only"], correct["crop_geometry"]
        row["geometry_only_correct"] = int((combined & ~crop).sum())
        row["crop_only_correct"] = int((crop & ~combined).sum())
        report["results"].append(row)
        write_json(output / "metrics.json", report)
        print(f"seed {seed}: crop BA {row['crop_only']['validation']['balanced_accuracy']:.4f}, "
              f"crop + geometry BA {row['crop_geometry']['validation']['balanced_accuracy']:.4f}", flush=True)

    report["mean_geometry_minus_crop"] = {
        metric: statistics.mean(row["crop_geometry"]["validation"][metric] -
                                row["crop_only"]["validation"][metric] for row in report["results"])
        for metric in ("balanced_accuracy", "retract_recall", "advance_recall")
    }
    write_json(output / "metrics.json", report)
    write_json(output / "status.json", {"status": "completed"})


if __name__ == "__main__":
    main()
