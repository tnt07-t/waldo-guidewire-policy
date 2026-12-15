"""Run both history windows on two GPUs in one Perlmutter compute shell."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from guidewire.data.dataset import decode_workers
from guidewire.pipeline.evaluate import _require_scratch, _scratch_root, main as evaluate


def check_replay(source, split):
    """Only refit from complete, matching paired runs. Never refill the source cache."""
    for frames in (6, 4):
        report = source / f"frames{frames}" / "metrics.json"
        if not report.is_file():
            raise SystemExit(f"Wait for both windows to finish. Missing {report}")
        saved = json.loads(report.read_text())
        expected = dict(split_position=split, geometry_history=frames, crop_history=frames,
                        crop_encoder="resnet18", also_no_encoder=True, seeds=[0, 1, 2])
        if any(saved.get(k) != value for k, value in expected.items()):
            raise SystemExit(f"Wrong split or configuration in {report}")
        cache = source / "cache" if frames == 6 else source / "cache/history4"
        for part in ("train", "validation"):
            for name in (f"crop_resnet18_last{frames}_{part}.npz", f"heuristic_{part}_v2.npz"):
                if not (cache / name).is_file():
                    raise SystemExit(f"Missing paired cache file {cache / name}")


def run_window(rank, split, root, source=None):
    torch.cuda.set_device(rank)
    frames = (6, 4)[rank]
    # Both windows share the allocation, so each decodes and prefetches with half the CPUs.
    workers = max(1, decode_workers() // 2)
    print(f"GPU {rank}: split {split}, {frames} frames, {workers} CPU workers", flush=True)
    evaluate([
        "--split-position", str(split), "--history-frames", str(frames),
        "--also-no-encoder", "--output-dir", str(root / f"frames{frames}"),
        "--cache-dir", str((source or root) / "cache"), "--workers", str(workers),
    ], replay=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-position", required=True, type=int)
    parser.add_argument("--reuse-run", type=Path, help="Refit from a completed paired run's feature cache")
    args = parser.parse_args()
    if torch.cuda.device_count() < 2:
        parser.error("This launcher requires two GPUs visible in the same process")
    scratch = _scratch_root()
    source = None
    if args.reuse_run:
        source = _require_scratch(args.reuse_run, scratch, "--reuse-run")
        check_replay(source, args.split_position)
    os.environ.setdefault("DATA_DIR", str(scratch / "CS5470_FinalProject" / "shorthorizon2"))
    runs = scratch / "waldo-pipeline"
    runs.mkdir(exist_ok=True)
    prefix = "replay" if source else "paired"
    root = Path(tempfile.mkdtemp(prefix=f"{prefix}-split{args.split_position}-", dir=runs))
    print(f"Results: {root}", flush=True)
    torch.multiprocessing.spawn(run_window, args=(args.split_position, root, source), nprocs=2)


if __name__ == "__main__":
    main()
