"""Audit wire-tip errors against reserved f6 annotations, with optional nnU-Net masks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from guidewire.data.dataset import GuidewireDataset
from guidewire.data import wire_localization as wire
from guidewire.diagnostics.review_single_frame import _mask_stems, _predict_masks, _read_masks
from guidewire.diagnostics.single_frame_geometry import _border_inset, _prepare_frame
from guidewire.diagnostics.vessel_maps import fixed_tip
from guidewire.nnunet.export import read_wire_marks


MODES = ("single", "baseline", "appearance", "combined")


def largest_piece(mask):
    labels, count = wire.label_pieces(mask)
    if not count:
        return mask
    largest = np.argmax(np.bincount(labels[mask]))  # Only foreground labels enter the count.
    return labels == largest


def endpoint_errors(piece, tip_xy):
    """Return errors of the chosen and opposite ends using Tran's f6 border rule."""
    ends = wire.piece_ends(piece) if piece.any() else ()
    if len(set(ends)) < 2:
        return np.inf, np.inf
    distal = int(np.argmax([_border_inset(end, piece.shape) for end in ends]))
    errors = np.linalg.norm(np.asarray(ends) - tip_xy, axis=1)
    return errors[distal], errors[1 - distal]


def tracked_endpoint_errors(mask, prediction, tip_xy):
    """Measure the predicted tip and the opposite end of its connected piece."""
    if prediction is None:
        return np.inf, np.inf
    predicted_error = np.linalg.norm(np.subtract(prediction, tip_xy))
    if not mask.any():
        return predicted_error, np.inf
    labels, _ = wire.label_pieces(mask)
    ys, xs = np.nonzero(mask)
    nearest = np.argmin((xs - prediction[0]) ** 2 + (ys - prediction[1]) ** 2)
    ends = wire.piece_ends(labels == labels[ys[nearest], xs[nearest]])
    if len(set(ends)) < 2:
        return predicted_error, np.inf
    opposite = ends[int(np.argmax(np.linalg.norm(np.subtract(ends, prediction), axis=1)))]
    return predicted_error, np.linalg.norm(np.subtract(opposite, tip_xy))


def summarize(errors):
    chosen, opposite = np.asarray(errors).T
    detected = np.isfinite(chosen)
    correct = chosen <= 10
    wrong_end = detected & ~correct & (opposite <= 10)
    return {
        "visible_tips": len(chosen),
        "missed_detection": int((~detected).sum()),
        "tip_within_10_px": int(correct.sum()),
        "tip_within_25_px": int((chosen <= 25).sum()),
        "either_endpoint_within_10_px": int((np.minimum(chosen, opposite) <= 10).sum()),
        "wrong_end": int(wrong_end.sum()),
        "other_tip_miss": int((detected & ~correct & ~wrong_end).sum()),
        "median_error_px_when_detected": float(np.median(chosen[detected])) if detected.any() else None,
    }


def _evaluate_case(dataset, marks, mask_dir, position):
    frames, _ = dataset.read_recent(position, 3)
    prepared = [_prepare_frame(frame) for frame in frames]
    tip_xy = marks[position]["points"][0]
    errors = {}
    for mode in MODES:
        mask, tip, _, _ = fixed_tip(prepared, mode)
        errors[mode] = tracked_endpoint_errors(mask, tip, tip_xy)
    if mask_dir is not None:
        learned_mask, = _read_masks(mask_dir, _mask_stems(dataset, position, 1), frames[-1:])
        errors["nnunet_f6"] = endpoint_errors(largest_piece(learned_mask), tip_xy)
    return errors


def evaluate(dataset, marks, positions, mask_dir=None, *, workers=1):
    case = partial(_evaluate_case, dataset, marks, mask_dir)
    if workers == 1:
        rows = list(map(case, positions))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(case, positions))
    errors = {name: [row[name] for row in rows] for name in rows[0]}
    report = {name: summarize(values) for name, values in errors.items()}
    if mask_dir is not None:
        h_hits = np.asarray(errors["single"])[:, 0] <= 10
        n_hits = np.asarray(errors["nnunet_f6"])[:, 0] <= 10
        report["nnunet_only_within_10_px"] = int((n_hits & ~h_hits).sum())
        report["heuristic_only_within_10_px"] = int((h_hits & ~n_hits).sum())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("DATA_DIR"))
    parser.add_argument("--marks-csv", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument("--nnunet-masks", type=Path, help="Native f6 PNGs from the tune-only model")
    masks.add_argument("--nnunet-model", type=Path, help="Dataset 503 model directory with fold_0")
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be positive")
    scratch = os.environ.get("PSCRATCH")
    if not scratch:
        parser.error("Run on Perlmutter with PSCRATCH set")
    data_dir = args.data_dir or Path(scratch) / "CS5470_FinalProject" / "shorthorizon2"
    dataset = GuidewireDataset(data_dir, split_position=0, partition="train")
    marks = read_wire_marks(args.marks_csv)
    if any(not 0 <= position < len(dataset) for position in marks):
        parser.error("Annotation positions are outside split-0 training")
    episodes = [dataset.records[index]["episode"] for index in dataset.indices]
    tune = {episodes[pos] for pos, mark in marks.items() if mark["role"] == "tune" and mark["points"]}
    holdout = [pos for pos, mark in sorted(marks.items()) if mark["role"] == "holdout"]
    positions = [pos for pos in holdout if marks[pos]["points"]]
    if not positions:
        parser.error("No visible tips in the annotation holdout")
    if any(episodes[pos] in tune for pos in positions):
        parser.error("Visible holdout marks share an episode with the segmentation tuning marks")

    if args.nnunet_model:
        if not (args.nnunet_model / "fold_0" / "checkpoint_best.pth").is_file():
            parser.error("Dataset 503 fold-0 checkpoint is unavailable")
        if not shutil.which("nnUNetv2_predict_from_modelfolder"):
            parser.error("Activate the nnU-Net environment before generating masks")
        with tempfile.TemporaryDirectory(prefix="waldo-endpoint-audit-", dir=scratch) as run:
            mask_dir = Path(run) / "masks"
            _predict_masks(dataset, positions, args.nnunet_model, mask_dir, 1)
            report = evaluate(dataset, marks, positions, mask_dir, workers=args.workers)
    else:
        report = evaluate(dataset, marks, positions, args.nnunet_masks, workers=args.workers)
    report["invisible_holdout_marks"] = len(holdout) - len(positions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
