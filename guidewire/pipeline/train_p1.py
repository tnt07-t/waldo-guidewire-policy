"""Fit paired six-frame geometry classifiers from shared P1 route extractions."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import numpy as np
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.wire_localization import fit_static_mask
from guidewire.evaluation.probes import check_partitions
from guidewire.pipeline.evaluate import fit_arm
from guidewire.pipeline.p1 import SCHEMAS, model_inputs

STOP = {"signal": None}
RESERVE_SECONDS = 60


def write_json(path, value):
    """Replace ``path`` with one JSON document, including after a partial write."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_slurm_time(text):
    """Seconds left from ``squeue`` ``%L``, or None when the field is not a clock."""
    text = (text or "").strip()
    if not text or text.upper() in {"UNLIMITED", "NOT_SET", "INVALID"}:
        return None
    days = 0
    if "-" in text:
        day_text, text = text.split("-", 1)
        days = int(day_text)
    parts = [int(part) for part in text.split(":")]
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours, minutes, seconds = 0, parts[0], parts[1]
    else:
        return None
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def slurm_remaining_seconds():
    """Seconds left in this Slurm job, or None outside an allocation."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        text = subprocess.check_output(
            ["squeue", "-j", job, "-h", "-o", "%L"], text=True, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return parse_slurm_time(text.splitlines()[0] if text.strip() else "")


def request_stop(signum, _frame):
    STOP["signal"] = int(signum)


def install_stop_handlers():
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def case_cache_path(output, partition, case_id):
    return Path(output) / "extract" / partition / f"{case_id}.npz"


def load_case_cache(path, case_id):
    with np.load(path, allow_pickle=False) as payload:
        if str(payload["case_id"]) != str(case_id):
            raise ValueError(f"Cached case id does not match {case_id}")
        rows = {}
        for name, names in SCHEMAS.items():
            row = np.asarray(payload[name])
            if row.shape != (len(names),) or not np.isfinite(row).all():
                raise ValueError(f"Invalid cached {name} row for {case_id}")
            rows[name] = row
        return rows, int(payload["label"])


def save_case_cache(path, case_id, label, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, case_id=str(case_id), label=int(label), **rows)
    temporary.replace(path)


def allocation_report(elapsed, estimated_remaining, slurm_remaining):
    """Whether the estimated remainder fits in the allocation, with a short reserve."""
    if estimated_remaining is None or slurm_remaining is None:
        return None
    return estimated_remaining + RESERVE_SECONDS <= slurm_remaining


class RunStatus:
    def __init__(self, output, split_position, device):
        self.output = Path(output)
        self.started = time.perf_counter()
        self.payload = {
            "state": "starting",
            "split_position": split_position,
            "device": device,
            "output": str(self.output),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "completed_fits": 0,
            "total_fits": len(SCHEMAS) * 3,
        }
        self.fit_seconds = []
        self.extract_started = None
        self.extract_done = 0

    def elapsed(self):
        return time.perf_counter() - self.started

    def estimate_remaining(self, cases_left):
        remaining = 0.0
        known = False
        if cases_left and self.extract_done and self.extract_started is not None:
            rate = self.extract_done / max(time.perf_counter() - self.extract_started, 1e-6)
            remaining += cases_left / rate
            known = True
        fits_left = self.payload["total_fits"] - self.payload["completed_fits"]
        if fits_left and self.fit_seconds:
            remaining += fits_left * (sum(self.fit_seconds) / len(self.fit_seconds))
            known = True
        elif fits_left:
            return None
        return remaining if known or fits_left == 0 else None

    def publish(self, state, **fields):
        slurm_remaining = slurm_remaining_seconds()
        estimated = fields.pop("estimated_remaining_seconds", None)
        if estimated is None:
            estimated = self.estimate_remaining(fields.get("cases_left", 0))
        self.payload.update(fields)
        self.payload.update({
            "state": state,
            "elapsed_seconds": self.elapsed(),
            "estimated_remaining_seconds": estimated,
            "slurm_remaining_seconds": slurm_remaining,
            "can_finish_before_allocation_end": allocation_report(
                self.elapsed(), estimated, slurm_remaining
            ),
            "stop_signal": STOP["signal"],
        })
        write_json(self.output / "status.json", self.payload)
        finish = self.payload["can_finish_before_allocation_end"]
        finish_text = "unknown" if finish is None else ("yes" if finish else "no")
        print(
            f"status {state} | elapsed {self.payload['elapsed_seconds']:.1f}s"
            f" | estimated remaining {estimated if estimated is None else round(estimated, 1)}"
            f" | allocation left {slurm_remaining}"
            f" | can finish {finish_text}",
            flush=True,
        )
        return self.payload

    def should_stop(self, cases_left=0):
        if STOP["signal"] is not None:
            return "interrupted"
        remaining = slurm_remaining_seconds()
        if remaining is not None and remaining <= RESERVE_SECONDS:
            return "allocation_ending"
        return None


def extract(dataset, mask, device, output, partition, status):
    rows = {name: [] for name in SCHEMAS}
    labels, ids = [], []
    status.extract_started = time.perf_counter()
    status.extract_done = 0
    total = len(dataset)
    for pos in range(total):
        stop = status.should_stop(total - pos)
        if stop:
            status.publish(stop, partition=partition, cases_done=pos, cases_total=total,
                           cases_left=total - pos)
            raise SystemExit(f"Stopped during {partition} extraction: {stop}")
        case = dataset.read_window(pos, 6, marked_goal=False)
        case_id = str(case["case_id"])
        cache = case_cache_path(output, partition, case_id)
        if cache.is_file():
            vectors, label = load_case_cache(cache, case_id)
            source = "cache"
        else:
            vectors = model_inputs(case, mask, device)
            label = int(case["label"])
            save_case_cache(cache, case_id, label, vectors)
            source = "extract"
        for name, names in SCHEMAS.items():
            row = vectors[name]
            if row.shape != (len(names),) or not np.isfinite(row).all():
                raise ValueError(f"Invalid {name} model input")
            rows[name].append(row)
        ids.append(case_id)
        labels.append(label)
        status.extract_done = pos + 1
        status.publish(
            f"extracting_{partition}",
            partition=partition,
            cases_done=pos + 1,
            cases_total=total,
            cases_left=total - pos - 1,
            case_id=case_id,
            case_source=source,
        )
    arrays = {name: np.stack(values) for name, values in rows.items()}
    np.savez_compressed(output / f"{partition}.npz", **arrays, labels=labels, case_ids=ids)
    targets = torch.tensor(labels, dtype=torch.long, device=device)
    return {name: (torch.as_tensor(array, device=device), targets) for name, array in arrays.items()}


def completed_seed(output, name, seed):
    checkpoint = output / f"{name}-{seed}.pt"
    probability = output / f"{name}-{seed}-probability.npy"
    record = output / f"{name}-{seed}.json"
    if checkpoint.is_file() and probability.is_file() and record.is_file():
        return json.loads(record.read_text())
    return None


def report_status(output):
    output = Path(output)
    status_path = output / "status.json"
    summary_path = output / "summary.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else None
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
    fits = []
    for name in SCHEMAS:
        for seed in range(3):
            fits.append({
                "recipe": name,
                "seed": seed,
                "checkpoint": (output / f"{name}-{seed}.pt").is_file(),
                "probability": (output / f"{name}-{seed}-probability.npy").is_file(),
                "record": (output / f"{name}-{seed}.json").is_file(),
            })
    report = {
        "output": str(output),
        "summary_complete": summary is not None and set(summary) == set(SCHEMAS)
        and all(len(summary[name]) == 3 for name in SCHEMAS),
        "status": status,
        "saved_fits": sum(item["checkpoint"] and item["probability"] and item["record"] for item in fits),
        "expected_fits": len(fits),
        "fits": fits,
        "train_cache": (output / "train.npz").is_file(),
        "validation_cache": (output / "validation.npz").is_file(),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-position", type=int, choices=(0, 1))
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Existing or new run directory. Resume reuses its case cache and finished seeds.")
    parser.add_argument("--status", type=Path, default=None,
                        help="Print whether a saved run finished, without training.")
    args = parser.parse_args()
    if args.status is not None:
        report_status(args.status)
        return
    if args.split_position is None:
        parser.error("--split-position is required unless --status is set")
    if not os.environ.get("PSCRATCH"):
        parser.error("Set PSCRATCH for private outputs")
    scratch = Path(os.environ["PSCRATCH"])
    root = args.data_dir or scratch / "CS5470_FinalProject/shorthorizon2"
    datasets = {key: GuidewireDataset(root, split_position=args.split_position, partition=key)
                for key in ("train", "validation")}
    check_partitions(datasets)
    if args.output_dir is None:
        output = Path(tempfile.mkdtemp(dir=scratch, prefix=f"waldo-p1-split{args.split_position}-"))
    else:
        output = Path(args.output_dir)
        if scratch.resolve() not in output.resolve().parents and output.resolve() != scratch.resolve():
            parser.error("--output-dir must stay under PSCRATCH")
        output.mkdir(parents=True, exist_ok=True)
    print(output, flush=True)
    install_stop_handlers()
    status = RunStatus(output, args.split_position, args.device)
    status.publish("starting", train_cases=len(datasets["train"]),
                   validation_cases=len(datasets["validation"]))
    (output / "schemas.json").write_text(json.dumps(SCHEMAS, indent=2))
    mask_path = output / "static_mask.npy"
    if mask_path.is_file():
        mask = np.load(mask_path, allow_pickle=False)
    else:
        mask = fit_static_mask(datasets["train"])
        if mask is not None:
            np.save(mask_path, mask)
    data = {key: extract(dataset, mask, args.device, output, key, status)
            for key, dataset in datasets.items()}
    summary = {}
    for name, features in SCHEMAS.items():
        scores = []
        for seed in range(3):
            stop = status.should_stop()
            if stop:
                status.publish(stop, recipe=name, seed=seed)
                raise SystemExit(f"Stopped before {name} seed {seed}: {stop}")
            saved = completed_seed(output, name, seed)
            if saved is not None:
                scores.append(saved)
                status.payload["completed_fits"] += 1
                status.publish("training", recipe=name, seed=seed, reused_seed=True,
                               best_epoch=saved["best_epoch"])
                continue
            started = time.perf_counter()

            def on_epoch(history, recipe=name, current_seed=seed):
                row = history[-1]
                print(
                    f"{recipe} seed {current_seed} epoch {row['epoch']} "
                    f"train BA {row['train']['balanced_accuracy']:.4f} "
                    f"validation BA {row['validation']['balanced_accuracy']:.4f}",
                    flush=True,
                )
                status.publish(
                    "training", recipe=recipe, seed=current_seed, epoch=row["epoch"],
                    train_balanced_accuracy=row["train"]["balanced_accuracy"],
                    validation_balanced_accuracy=row["validation"]["balanced_accuracy"],
                )
                stop_now = status.should_stop()
                if stop_now:
                    status.publish(stop_now, recipe=recipe, seed=current_seed, epoch=row["epoch"])
                    raise SystemExit(f"Stopped during {recipe} seed {current_seed}: {stop_now}")

            run = fit_arm(data["train"][name], data["validation"][name], feature_dim=0,
                          seed=seed, epochs=100, patience=15, device=args.device,
                          epoch_callback=on_epoch)
            record = dict(seed=seed, best_epoch=run["best_epoch"], epochs_run=run["epochs_run"],
                          **run["validation"])
            torch.save(dict(weights=run["head"].state_dict(), recipe=name, features=features),
                       output / f"{name}-{seed}.pt")
            np.save(output / f"{name}-{seed}-probability.npy", run["validation_probability"])
            write_json(output / f"{name}-{seed}.json", record)
            scores.append(record)
            status.fit_seconds.append(time.perf_counter() - started)
            status.payload["completed_fits"] += 1
            status.publish("training", recipe=name, seed=seed, reused_seed=False,
                           best_epoch=record["best_epoch"], epochs_run=record["epochs_run"],
                           validation_balanced_accuracy=record["balanced_accuracy"])
        summary[name] = scores
        write_json(output / "summary.partial.json", summary)
        print(name, "mean validation balanced accuracy",
              np.mean([row["balanced_accuracy"] for row in scores]), flush=True)
    write_json(output / "summary.json", summary)
    status.publish("completed", cases_left=0, estimated_remaining_seconds=0.0)


if __name__ == "__main__":
    main()
