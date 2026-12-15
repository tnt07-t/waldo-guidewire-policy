"""Fit paired six-frame geometry classifiers from shared P1 route extractions."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.wire_localization import fit_static_mask
from guidewire.evaluation.probes import check_partitions
from guidewire.pipeline.evaluate import fit_arm
from guidewire.pipeline.p1 import SCHEMAS, model_inputs


def extract(dataset, mask, device, output):
    rows = {name: [] for name in SCHEMAS}
    labels, ids = [], []
    for pos in range(len(dataset)):
        case = dataset.read_window(pos, 6, marked_goal=False)
        vectors = model_inputs(case, mask, device)
        for name, names in SCHEMAS.items():
            row = vectors[name]
            if row.shape != (len(names),) or not np.isfinite(row).all():
                raise ValueError(f"Invalid {name} model input")
            rows[name].append(row)
        ids.append(str(case["case_id"]))
        labels.append(case["label"])
    arrays = {name: np.stack(values) for name, values in rows.items()}
    np.savez_compressed(output, **arrays, labels=labels, case_ids=ids)
    targets = torch.tensor(labels, dtype=torch.long, device=device)
    return {name: (torch.as_tensor(array, device=device), targets) for name, array in arrays.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-position", type=int, choices=(0, 1), required=True)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not os.environ.get("PSCRATCH"):
        parser.error("Set PSCRATCH for private outputs")
    scratch = Path(os.environ["PSCRATCH"])
    root = args.data_dir or scratch / "CS5470_FinalProject/shorthorizon2"
    datasets = {key: GuidewireDataset(root, split_position=args.split_position, partition=key)
                for key in ("train", "validation")}
    check_partitions(datasets)
    output = Path(tempfile.mkdtemp(dir=scratch, prefix=f"waldo-p1-split{args.split_position}-"))
    print(output, flush=True)
    (output / "schemas.json").write_text(json.dumps(SCHEMAS, indent=2))
    mask = fit_static_mask(datasets["train"])
    if mask is not None:
        np.save(output / "static_mask.npy", mask)
    data = {key: extract(dataset, mask, args.device, output / f"{key}.npz")
            for key, dataset in datasets.items()}
    summary = {}
    for name, features in SCHEMAS.items():
        scores = []
        for seed in range(3):
            run = fit_arm(data["train"][name], data["validation"][name], feature_dim=0,
                          seed=seed, epochs=100, patience=15, device=args.device)
            torch.save(dict(weights=run["head"].state_dict(), recipe=name, features=features),
                       output / f"{name}-{seed}.pt")
            np.save(output / f"{name}-{seed}-probability.npy", run["validation_probability"])
            scores.append(dict(seed=seed, best_epoch=run["best_epoch"], **run["validation"]))
        summary[name] = scores
        print(name, "mean validation balanced accuracy",
              np.mean([row["balanced_accuracy"] for row in scores]), flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
