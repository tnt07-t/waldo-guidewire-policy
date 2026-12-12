"""Export split-0 training frames and masks to nnU-Net v2 2D PNG layout.

Supports two tasks:
- ``vessels``: uses reviewed binary/uint8 mask PNGs from ``--mask-dir`` or
  Frangi vesselness pseudo-labels (``--pseudo-labels``).
- ``wire``: rasterizes hand-marked wire polylines from ``--marks-csv``
  (``tip_marks_split0.csv`` format) or loads mask PNGs from ``--mask-dir``.

Always writes episode-grouped 5-fold splits (``splits_final.json``) so no
episode leaks across train and validation folds.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.image_filters import vessel_enhancement
from guidewire.data.wire_localization import (
    StaticPixels,
    clean_frame,
    gray_array,
    ignore_mask,
    wire_response,
)


def rasterize_polyline(points, shape, *, radius=2):
    """Draw a polyline of ``(x, y)`` points into a uint8 binary mask (0/1).

    Each consecutive segment is sampled at sub-pixel spacing and dilated by
    ``radius`` pixels (so ``radius=2`` yields a ~5 px wide band).
    """
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    if not points:
        return mask.astype(np.uint8)
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 1:
        x, y = int(round(pts[0][0])), int(round(pts[0][1]))
        if 0 <= y < height and 0 <= x < width:
            mask[y, x] = True
    else:
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            steps = max(2, int(np.ceil(np.hypot(x1 - x0, y1 - y0) * 2)) + 1)
            xs = np.rint(np.linspace(x0, x1, steps)).astype(int)
            ys = np.rint(np.linspace(y0, y1, steps)).astype(int)
            valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            mask[ys[valid], xs[valid]] = True
    if radius > 0 and mask.any():
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        disk = (xx * xx + yy * yy) <= radius * radius
        mask = ndimage.binary_dilation(mask, structure=disk)
    return mask.astype(np.uint8)


def read_wire_marks(path):
    """Read ``tip_marks_split*.csv`` -> ``{position: {"role": str, "points": [(x, y), ...]}}``."""
    marks = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            points = [
                tuple(float(v) for v in pt.split())
                for pt in row["points"].split(";")
                if pt.strip()
            ]
            marks[int(row["position"])] = {"role": row["role"], "points": points}
    return marks


def make_episode_splits(case_ids, episodes, *, n_splits=5):
    """Build episode-grouped K-fold splits compatible with nnU-Net ``splits_final.json``.

    Assigns whole episodes to folds in greedy balanced order so that no episode
    ever appears in both ``train`` and ``val`` of the same fold.
    """
    if len(case_ids) != len(episodes):
        raise ValueError("case_ids and episodes must have the same length")
    by_ep = {}
    for cid, ep in zip(case_ids, episodes):
        by_ep.setdefault(ep, []).append(cid)
    if len(by_ep) < n_splits:
        raise ValueError(f"need at least {n_splits} distinct episodes, got {len(by_ep)}")

    # Sort episodes largest-first and assign greedily to the smallest fold.
    ordered_eps = sorted(by_ep.keys(), key=lambda e: (-len(by_ep[e]), str(e)))
    fold_cases = [[] for _ in range(n_splits)]
    for ep in ordered_eps:
        target = min(range(n_splits), key=lambda f: len(fold_cases[f]))
        fold_cases[target].extend(by_ep[ep])

    splits = []
    for f in range(n_splits):
        val = sorted(fold_cases[f])
        val_set = set(val)
        train = sorted(cid for cid in case_ids if cid not in val_set)
        splits.append({"train": train, "val": val})
    return splits


def write_dataset_files(raw_dir, preprocessed_dir, *, label_name, channel_names,
                        case_ids, episodes, n_splits=5):
    """Write ``dataset.json`` and episode-grouped ``splits_final.json``."""
    raw_dir = Path(raw_dir)
    preprocessed_dir = Path(preprocessed_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    dataset_json = {
        "channel_names": {str(i): name for i, name in enumerate(channel_names)},
        "labels": {"background": 0, label_name: 1},
        "numTraining": len(case_ids),
        "file_ending": ".png",
    }
    (raw_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n")

    splits = make_episode_splits(case_ids, episodes, n_splits=n_splits)
    (preprocessed_dir / "splits_final.json").write_text(json.dumps(splits, indent=2) + "\n")
    return dataset_json, splits


def _find_mask_file(mask_dir, case_id):
    mask_dir = Path(mask_dir)
    for stem in (f"case_{case_id}", str(case_id)):
        candidate = mask_dir / f"{stem}.png"
        if candidate.is_file():
            return candidate
    return None


def _fit_static_mask(dataset):
    """Fit the static overlay mask on one newest history frame per training episode."""
    seen = set()
    stats = StaticPixels()
    for idx in range(len(dataset)):
        ep = dataset.records[dataset.indices[idx]]["episode"]
        if ep in seen:
            continue
        seen.add(ep)
        stats.add(gray_array(dataset[idx]["history"][5]))
    return stats.mask()


def fit_static_mask(dataset):
    """Fit the static overlay mask on one newest history frame per training episode."""
    seen = set()
    stats = StaticPixels()
    for idx in range(len(dataset)):
        ep = dataset.records[dataset.indices[idx]]["episode"]
        if ep in seen:
            continue
        seen.add(ep)
        _, latest, _ = dataset.read_goal_and_latest(idx)
        stats.add(gray_array(latest))
    return stats.mask()


def write_image_channels(frame, static, img_dir, cid, *, extra_tophat):
    """Write native-resolution inputs using the Dataset 503 channel order.

    Channel 0 is the cleaned grayscale frame. Channel 1, when requested, is the
    black top-hat response scaled by the 99.9th percentile of unmasked pixels.
    """
    gray = gray_array(frame)
    ign = ignore_mask(gray, static=static)
    cleaned = clean_frame(gray, ign)
    cleaned_u8 = np.clip(np.rint(cleaned * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(cleaned_u8).save(Path(img_dir) / f"{cid}_0000.png")

    if extra_tophat:
        th = wire_response(cleaned, ign)
        scale = float(np.quantile(th[~ign], 0.999)) if (~ign).any() else 1.0
        th_u8 = np.clip(np.rint((th / max(scale, 1e-6)) * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(th_u8).save(Path(img_dir) / f"{cid}_0001.png")


def export_split(
    *,
    data_dir,
    split_position,
    task,
    dataset_id,
    nnunet_raw,
    nnunet_preprocessed,
    mask_dir=None,
    marks_csv=None,
    pseudo_labels=False,
    vessel_threshold=0.15,
    wire_radius=2,
    extra_tophat=False,
    limit=None,
    n_splits=5,
    device="cpu",
):
    """Export training cases from ``split_position`` to nnU-Net v2 2D format."""
    if task not in ("vessels", "wire"):
        raise ValueError(f"unsupported task: {task}")
    if task == "vessels" and not mask_dir and not pseudo_labels:
        raise ValueError("vessels task requires --mask-dir or --pseudo-labels")
    if task == "wire" and not mask_dir and not marks_csv:
        raise ValueError("wire task requires --mask-dir or --marks-csv")

    ds = GuidewireDataset(Path(data_dir), split_position=split_position, partition="train")
    static = _fit_static_mask(ds)

    suffix = "GuidewireVessels" if task == "vessels" else "GuidewireWire"
    dataset_name = f"Dataset{dataset_id:03d}_{suffix}"
    raw_dir = Path(nnunet_raw) / dataset_name
    pre_dir = Path(nnunet_preprocessed) / dataset_name
    img_dir = raw_dir / "imagesTr"
    lbl_dir = raw_dir / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    marks = read_wire_marks(marks_csv) if marks_csv else None
    indices = list(range(len(ds)))
    if marks is not None:
        # Only export positions with visible wire marks (tune + holdout kept separate by role if desired;
        # default exports tune marks only so holdout stays untouched).
        indices = [p for p in sorted(marks) if marks[p]["role"] == "tune" and marks[p]["points"]]
    if limit is not None:
        indices = indices[:limit]

    case_ids, episodes = [], []
    for pos in indices:
        case = ds[pos]
        cid = f"case_{case['case_id']}"
        frame = case["goal_raw"] if task == "vessels" else case["history"][5]

        # Resolve target mask first; skip if mask_dir doesn't contain this case.
        if mask_dir:
            mpath = _find_mask_file(mask_dir, case["case_id"])
            if mpath is None:
                continue
            mask = (np.asarray(Image.open(mpath).convert("L")) > 0).astype(np.uint8)
        elif task == "vessels":
            resp_img = vessel_enhancement.apply_batch([frame], static, device=device)[0]
            resp = np.asarray(resp_img.convert("L"), dtype=np.float32) / 255.0
            mask = (resp >= vessel_threshold).astype(np.uint8)
        else:
            mask = rasterize_polyline(
                marks[pos]["points"], (frame.height, frame.width), radius=wire_radius
            )

        gray = gray_array(frame)
        ign = ignore_mask(gray, static=static)
        cleaned = clean_frame(gray, ign)
        cleaned_u8 = np.clip(np.rint(cleaned * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(cleaned_u8).save(img_dir / f"{cid}_0000.png")

        if extra_tophat:
            th = wire_response(cleaned, ign)
            scale = float(np.quantile(th[~ign], 0.999)) if (~ign).any() else 1.0
            th_u8 = np.clip(np.rint((th / max(scale, 1e-6)) * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(th_u8).save(img_dir / f"{cid}_0001.png")

        Image.fromarray(mask).save(lbl_dir / f"{cid}.png")
        case_ids.append(cid)
        episodes.append(case["episode"])

    channel_names = ["cleaned_gray", "tophat_7px"] if extra_tophat else ["cleaned_gray"]
    label_name = "vessel" if task == "vessels" else "wire"
    actual_splits = min(n_splits, len(set(episodes)))
    write_dataset_files(
        raw_dir,
        pre_dir,
        label_name=label_name,
        channel_names=channel_names,
        case_ids=case_ids,
        episodes=episodes,
        n_splits=actual_splits,
    )
    print(
        f"Exported {len(case_ids)} {task} cases ({len(set(episodes))} episodes) "
        f"to {raw_dir} with {actual_splits}-fold episode splits in {pre_dir}."
    )
    return raw_dir, pre_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("vessels", "wire"), required=True)
    parser.add_argument("--dataset-id", type=int, default=501)
    parser.add_argument("--split-position", type=int, default=0)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--nnunet-raw", default=os.environ.get("nnUNet_raw"))
    parser.add_argument("--nnunet-preprocessed", default=os.environ.get("nnUNet_preprocessed"))
    parser.add_argument("--mask-dir", default=None)
    parser.add_argument("--marks-csv", default=None)
    parser.add_argument("--pseudo-labels", action="store_true")
    parser.add_argument("--vessel-threshold", type=float, default=0.15)
    parser.add_argument("--wire-radius", type=int, default=2)
    parser.add_argument("--extra-tophat", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if not args.data_dir or not args.nnunet_raw or not args.nnunet_preprocessed:
        parser.error("DATA_DIR, nnUNet_raw, and nnUNet_preprocessed must be set")

    export_split(
        data_dir=args.data_dir,
        split_position=args.split_position,
        task=args.task,
        dataset_id=args.dataset_id,
        nnunet_raw=args.nnunet_raw,
        nnunet_preprocessed=args.nnunet_preprocessed,
        mask_dir=args.mask_dir,
        marks_csv=args.marks_csv,
        pseudo_labels=args.pseudo_labels,
        vessel_threshold=args.vessel_threshold,
        wire_radius=args.wire_radius,
        extra_tophat=args.extra_tophat,
        limit=args.limit,
        n_splits=args.n_splits,
        device=args.device,
    )


if __name__ == "__main__":
    main()
