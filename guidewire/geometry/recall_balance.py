"""Test a train-only decision threshold on cached geometry features."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from torch import load as load_cache
import torch

from guidewire.geometry.model import build_model, model_config
from guidewire.geometry.train import load
from guidewire.temporal.evaluation import fit, probabilities


def recall_at(labels, scores, cut):
    """Scores are for ADVANCE. Values below the cutoff predict RETRACT."""
    advance = scores >= cut
    retract_recall = float((~advance[labels == 0]).mean())
    advance_recall = float(advance[labels == 1].mean())
    return {
        "retract_recall": retract_recall,
        "advance_recall": advance_recall,
        "balanced_accuracy": (retract_recall + advance_recall) / 2,
        "predicted_retract": int((~advance).sum()),
    }


def balanced_cutoff(labels, scores):
    """Maximize the smaller training recall, then BA, then proximity to 0.5."""
    values = np.unique(np.asarray(scores, dtype=np.float64))
    candidates = np.unique(np.r_[0.0, 0.5, 1.0, (values[:-1] + values[1:]) * 0.5])

    def rank(cut):
        row = recall_at(labels, scores, cut)
        return (min(row["retract_recall"], row["advance_recall"]),
                row["balanced_accuracy"], -abs(cut - 0.5))

    return float(max(candidates, key=rank))


def subset(data, indices):
    index = torch.as_tensor(indices, device=data[-1].device)
    return tuple(array[index] for array in data)


def train_fixed(data, config, seed, epochs):
    """Use the final epoch, with no validation data in checkpoint selection."""
    torch.manual_seed(seed)
    model = build_model(config).to(data[-1].device)
    model.fit_normalization(data[1], data[4])
    last = {}

    def save_final(state, _epoch):
        last.update({key: value.detach().clone() for key, value in state.items()})

    fit(model, data, data, seed=seed, epochs=epochs, patience=epochs,
        weight_decay=1e-2, final_checkpoint_callback=save_final)
    model.load_state_dict(last)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args(argv)
    scratch = os.getenv("PSCRATCH")
    if not scratch or args.epochs < 1:
        parser.error("Run on Perlmutter with PSCRATCH and positive epochs")
    cache, output = args.cache_dir.resolve(), args.output_dir.resolve()
    root = Path(scratch).resolve()
    if any(root not in path.parents for path in (cache, output)) or cache in output.parents:
        parser.error("Use separate personal scratch directories for inputs and outputs")

    train, validation = (load(cache / f"{split}.pt", args.device) for split in ("train", "validation"))
    y = train[-1].cpu().numpy()
    val_y = validation[-1].cpu().numpy()
    train_groups, val_groups = (
        load_cache(cache / f"{split}.pt", map_location="cpu", weights_only=True, mmap=True)["episode"]
        for split in ("train", "validation")
    )
    if set(train_groups) & set(val_groups):
        raise ValueError("An episode appears in both partitions")
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=13).split(y, y, train_groups))
    for fitting, held in folds:
        if set(y[fitting]) != {0, 1} or set(y[held]) != {0, 1}:
            raise ValueError("Both classes are required in every fold")

    output.mkdir(mode=0o700, parents=True)
    config = model_config("geometry")
    report = {"arm": "geometry", "epochs": args.epochs, "train_counts": np.bincount(y).tolist(),
              "validation_counts": np.bincount(val_y).tolist(), "folds": len(folds), "seeds": []}
    for seed in (0, 1, 2):
        scores = np.full(len(y), np.nan)
        for index, (fitting, held) in enumerate(folds, start=1):
            model = train_fixed(subset(train, fitting), config, seed, args.epochs)
            scores[held] = probabilities(model, subset(train, held))
            print(f"seed {seed}: training fold {index} scored", flush=True)
        if not np.isfinite(scores).all():
            raise RuntimeError("Incomplete out-of-fold predictions")
        cut = balanced_cutoff(y, scores)
        final = train_fixed(train, config, seed, args.epochs)
        val_scores = probabilities(final, validation).astype(np.float64)
        row = {
            "seed": seed,
            "cutoff": cut,
            "training_oof_balanced_cutoff": recall_at(y, scores, cut),
            "validation_half": recall_at(val_y, val_scores, .5),
            "validation_balanced_cutoff": recall_at(val_y, val_scores, cut),
            "validation_score_medians_retract_advance": [
                float(np.median(val_scores[val_y == label])) for label in (0, 1)
            ],
        }
        report["seeds"].append(row)
        (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")
        print(f"seed {seed}: cutoff {cut:.4f}, validation {row['validation_balanced_cutoff']}", flush=True)


if __name__ == "__main__":
    main()
