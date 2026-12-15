"""Fit paired six-frame geometry classifiers from shared P1 route extractions.

Extraction runs one case per worker process. Each worker decodes its case,
filters it on the shared device and routes it on its own CPU core, so routing
on one case overlaps filtering on the others. Rows do not depend on the
worker count, and they are collected in dataset order.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.wire_localization import fit_static_mask
from guidewire.evaluation.probes import check_partitions
from guidewire.pipeline.evaluate import fit_arm
from guidewire.pipeline.p1 import SCHEMAS, extraction_settings, model_inputs


_WORKER = None


def _start_worker(root, split, partition, mask, device, threads):
    global _WORKER
    torch.set_num_threads(threads)
    _WORKER = GuidewireDataset(root, split_position=split, partition=partition), mask, device


def _case_rows(position, recipes):
    dataset, mask, device = _WORKER
    case = dataset.read_window(position, 6, marked_goal=False)
    return model_inputs(case, mask, device, recipes), str(case["case_id"]), case["label"]


def extracted(dataset, settings, recipes, workers):
    """Yield (rows, case id, label) in dataset order."""
    positions = range(len(dataset))
    # Count the CPUs Slurm allocated, not every core on the node.
    threads = max(1, len(os.sched_getaffinity(0)) // workers)
    if workers == 1:
        _start_worker(*settings, threads)
        yield from (_case_rows(position, recipes) for position in positions)
        return
    # CUDA cannot be re-initialized in a forked child.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_start_worker,
                             initargs=(*settings, threads)) as pool:
        yield from pool.map(_case_rows, positions, [recipes] * len(dataset))


def extract(dataset, settings, recipes, workers, output):
    rows = {name: [] for name in recipes}
    labels, ids = [], []
    start = time.perf_counter()
    for vectors, case_id, label in extracted(dataset, settings, recipes, workers):
        for name in recipes:
            row = vectors[name]
            if row.shape != (len(SCHEMAS[name]),) or not np.isfinite(row).all():
                raise ValueError(f"Invalid {name} model input")
            rows[name].append(row)
        ids.append(case_id)
        labels.append(label)
    print(f"{output.stem}: {len(ids)} cases in {time.perf_counter() - start:.1f} s", flush=True)
    if ids != [str(dataset.records[i]["case_id"]) for i in dataset.indices]:
        raise ValueError("Extracted cases are out of dataset order")
    arrays = {name: np.stack(values) for name, values in rows.items()}
    np.savez_compressed(output, **arrays, labels=labels, case_ids=ids)
    device = settings[-1]
    targets = torch.tensor(labels, dtype=torch.long, device=device)
    return {name: (torch.as_tensor(array, device=device), targets) for name, array in arrays.items()}


def link_latest(output, scratch, split, recipes):
    """Point waldo-p1-split<N>-<recipes>-latest at the newest completed run of those recipes."""
    tag = "+".join(name for name in recipes if name != "baseline") or "baseline"
    link = scratch / f"waldo-p1-split{split}-{tag}-latest"
    temporary = link.with_name(link.name + f".{os.getpid()}")
    temporary.symlink_to(output)
    os.replace(temporary, link)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-position", type=int, choices=(0, 1), required=True)
    parser.add_argument("--recipes", nargs="+", choices=tuple(SCHEMAS), default=tuple(SCHEMAS),
                        help="Recipes to fit; the C refit (baseline) is always included")
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=8,
                        help="Extraction processes sharing the device")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not os.environ.get("PSCRATCH"):
        parser.error("Set PSCRATCH for private outputs")
    recipes = ("baseline", *dict.fromkeys(name for name in args.recipes if name != "baseline"))
    scratch = Path(os.environ["PSCRATCH"])
    root = args.data_dir or scratch / "CS5470_FinalProject/shorthorizon2"
    datasets = {key: GuidewireDataset(root, split_position=args.split_position, partition=key)
                for key in ("train", "validation")}
    check_partitions(datasets)
    output = Path(tempfile.mkdtemp(dir=scratch, prefix=f"waldo-p1-split{args.split_position}-"))
    print(output, flush=True)
    (output / "schemas.json").write_text(json.dumps({name: SCHEMAS[name] for name in recipes},
                                                    indent=2))
    # Saved rows replay exactly only with the same map device.
    (output / "extraction.json").write_text(json.dumps(extraction_settings(args.device), indent=2))
    mask = fit_static_mask(datasets["train"])
    if mask is not None:
        np.save(output / "static_mask.npy", mask)
    data = {key: extract(dataset, (root, args.split_position, key, mask, args.device), recipes,
                         args.workers, output / f"{key}.npz")
            for key, dataset in datasets.items()}
    summary = {}
    for name in recipes:
        scores = []
        for seed in range(3):
            run = fit_arm(data["train"][name], data["validation"][name], feature_dim=0,
                          seed=seed, epochs=100, patience=15, device=args.device)
            torch.save(dict(weights=run["head"].state_dict(), recipe=name, features=SCHEMAS[name]),
                       output / f"{name}-{seed}.pt")
            np.save(output / f"{name}-{seed}-probability.npy", run["validation_probability"])
            scores.append(dict(seed=seed, best_epoch=run["best_epoch"], **run["validation"]))
        summary[name] = scores
        print(name, "mean validation balanced accuracy",
              np.mean([row["balanced_accuracy"] for row in scores]), flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    link_latest(output, scratch, args.split_position, recipes)


if __name__ == "__main__":
    main()
