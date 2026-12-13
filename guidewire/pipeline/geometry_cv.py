"""Episode-grouped cross-validation for the two geometry-vote wire inputs."""

import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.wire_localization import fit_static_mask
from guidewire.evaluation.probes import check_partitions, metrics
from guidewire.geometry.model import load_checkpoint, model_config
from guidewire.geometry.train import run_arm
from guidewire.pipeline.evaluate import _require_scratch, _scratch_root
from guidewire.pipeline.geometry_vote import SEEDS, TRAINING, benchmark, load_partition


FOLDS = 5
FOLD_SEED = 20261212
WIRE_INPUTS = ("original-soft", "strongest-soft")
METRICS = ("balanced_accuracy", "accuracy", "retract_recall", "advance_recall")


def episode_folds(labels, episodes):
    """Return training, checkpoint-selection, and scoring positions for each fold."""
    labels, episodes = np.asarray(labels), np.asarray(episodes)
    outer = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=FOLD_SEED)
    folds = []
    for number, (development, scoring) in enumerate(outer.split(labels, labels, episodes)):
        inner = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=FOLD_SEED + number + 1)
        train, early_stop = next(inner.split(labels[development], labels[development], episodes[development]))
        parts = development[train], development[early_stop], scoring
        if any(set(labels[part]) != {0, 1} for part in parts):
            raise ValueError(f"Fold {number} requires both actions in every partition")
        groups = [set(episodes[part]) for part in parts]
        if sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError(f"Fold {number} contains an episode in multiple partitions")
        folds.append(parts)
    held_out = np.concatenate([parts[2] for parts in folds])
    if not np.array_equal(np.sort(held_out), np.arange(len(labels))):
        raise ValueError("Every development case must be scored exactly once")
    return folds


def scores(labels, predictions):
    result = metrics(labels, predictions.astype(float))
    return {key: result[key] for key in METRICS}


def majority(probabilities):
    """Each seed casts one vote at the pipeline's fixed 0.5 threshold."""
    return (probabilities >= 0.5).sum(axis=-1) > len(SEEDS) // 2


def paired_interval(labels, episodes, baseline, candidate):
    """Bootstrap paired decisions by episode, conditional on the fitted folds."""
    groups = [np.flatnonzero(episodes == episode) for episode in np.unique(episodes)]
    rng = np.random.default_rng(FOLD_SEED)
    delta = (candidate == labels).astype(float) - (baseline == labels)
    differences = []
    for _ in range(2000):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        by_action = [rows[labels[rows] == action] for action in (0, 1)]
        if all(len(part) for part in by_action):
            differences.append(float(np.mean([delta[part].mean() for part in by_action])))
    return {
        "interval": np.percentile(differences, [2.5, 97.5]).tolist() if differences else None,
        "valid_resamples": len(differences),
    }


def view(dataset, indices, partition):
    """Reuse the source records and image loader with an explicit row subset."""
    subset = copy(dataset)
    subset.indices = tuple(int(row) for row in indices)
    subset.partition = partition
    return subset


@torch.inference_mode()
def predict(model, partition):
    return torch.cat([
        model(*(tensor[start:start + 8] for tensor in partition[:-1])).softmax(-1)[:, 1]
        for start in range(0, len(partition[-1]), 8)
    ]).cpu().numpy()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_fold(dataset, rows, parts, number, output, device, time_pipeline):
    directory = output / f"fold-{number}"
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    training, selection, scoring = [
        view(dataset, rows[part], name)
        for name, part in zip(("train", "validation", "outer"), parts)
    ]
    check_partitions({"train": training, "validation": selection, "outer": scoring})
    static_mask = fit_static_mask(training)
    config = model_config("geometry", series="metadata")
    probabilities, reports = {}, {}
    for wire_input in WIRE_INPUTS:
        train = load_partition(training, static_mask, device, wire_input)
        early_stop = load_partition(selection, static_mask, device, wire_input)
        held = load_partition(scoring, static_mask, device, wire_input)
        models, runs = [], []
        for seed in SEEDS:
            checkpoint = directory / f"{wire_input}-seed-{seed}.pt"
            runs.append(run_arm(config, train, early_stop, seed=seed, training=TRAINING, checkpoint=checkpoint))
            models.append(load_checkpoint(checkpoint, device)[0])
        probability = np.stack([predict(model, held) for model in models], axis=1)
        decisions = majority(probability)
        reports[wire_input] = {
            "vote": scores(held[-1].cpu().numpy(), decisions),
            "selection_epochs": [run["best_epoch"] for run in runs],
        }
        if time_pipeline:
            reports[wire_input]["timing"] = benchmark(scoring, static_mask, device, models, decisions, wire_input)
        probabilities[wire_input] = probability
        del train, early_stop, held, models
    # Case-level predictions, row positions, and checkpoints stay on scratch.
    np.savez_compressed(directory / "held-out.npz", rows=np.array(scoring.indices), **probabilities)
    write_json(directory / "metrics.json", reports)
    print(json.dumps({"fold": number, "results": reports}), flush=True)


def summarize(output, rows, folds, labels, episodes):
    probabilities = {name: np.empty((len(labels), len(SEEDS))) for name in WIRE_INPUTS}
    by_fold = []
    for number, (_, _, scoring) in enumerate(folds):
        directory = output / f"fold-{number}"
        with np.load(directory / "held-out.npz", allow_pickle=False) as held:
            if not np.array_equal(held["rows"], rows[scoring]):
                raise ValueError(f"Fold {number} predictions do not match the expected scoring cases")
            for name in WIRE_INPUTS:
                probabilities[name][scoring] = held[name]
        fold_report = json.loads((directory / "metrics.json").read_text())
        by_fold.append({"fold": number, "cases": len(scoring), "arms": fold_report})
    decisions = {name: majority(p) for name, p in probabilities.items()}
    pooled = {name: scores(labels, decision) for name, decision in decisions.items()}
    fold_ba = {name: np.array([fold["arms"][name]["vote"]["balanced_accuracy"] for fold in by_fold])
               for name in WIRE_INPUTS}
    report = {
        "cases": len(labels),
        "episodes": len(np.unique(episodes)),
        "fold_seed": FOLD_SEED,
        "model_seeds": SEEDS,
        "training": TRAINING,
        "out_of_fold": pooled,
        "fold_ba_mean_and_sd": {
            name: {"mean": float(values.mean()), "sd": float(values.std())}
            for name, values in fold_ba.items()
        },
        "folds": by_fold,
        "paired_ba_gain": pooled["strongest-soft"]["balanced_accuracy"] - pooled["original-soft"]["balanced_accuracy"],
        "paired_ba_gain_by_fold": (fold_ba["strongest-soft"] - fold_ba["original-soft"]).tolist(),
        "paired_ba_gain_interval": paired_interval(labels, episodes, *(decisions[name] for name in WIRE_INPUTS)),
    }
    write_json(output / "summary.json", report)
    print(json.dumps(report, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--benchmark", action="store_true", help="Measure both latency boundaries for each arm")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Check membership and print counts without opening images")
    mode.add_argument("--outer-fold", type=int, choices=range(FOLDS))
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args(argv)
    root = _scratch_root()
    data_dir = _require_scratch(args.data_dir, root, "--data-dir")
    output = _require_scratch(args.output_dir, root, "--output-dir")
    sets = {
        name: GuidewireDataset(data_dir, split_position=0, partition=name)
        for name in ("train", "validation", "test")
    }
    check_partitions(sets)
    dataset = sets["train"]
    rows = np.array(sorted((*dataset.indices, *sets["validation"].indices)))
    labels = np.array([dataset.records[i]["label"] for i in rows])
    episodes = np.array([dataset.records[i]["episode"] for i in rows])
    folds = episode_folds(labels, episodes)
    if args.plan:
        print(json.dumps({
            "test_cases_reserved": len(sets["test"]),
            "development_cases": len(rows),
            "folds": [
                {name: {"cases": len(part), "episodes": len(np.unique(episodes[part])),
                        "retract": int((labels[part] == 0).sum()), "advance": int(labels[part].sum())}
                 for name, part in zip(("fit", "early_stop", "score"), parts)}
                for parts in folds
            ],
        }, indent=2))
    elif args.summarize:
        summarize(output, rows, folds, labels, episodes)
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        output.mkdir(parents=True, exist_ok=True, mode=0o700)
        run_fold(dataset, rows, folds[args.outer_fold], args.outer_fold, output, args.device, args.benchmark)


if __name__ == "__main__":
    main()
