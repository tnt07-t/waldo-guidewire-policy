"""Aggregate evaluation of 2D nnU-Net vessel and wire predictions.

Computes Dice, IoU, centerline overlap (clDice within a pixel tolerance),
connected-component fragmentation, and optional goal-hit vs. chance area.
Outputs aggregate metrics only (no case identifiers or images).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def dice_iou(pred, target):
    """Binary Dice and IoU for boolean/0-1 arrays of the same shape."""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    inter = int((p & t).sum())
    union = int((p | t).sum())
    denom = int(p.sum()) + int(t.sum())
    dice = 1.0 if denom == 0 else (2.0 * inter) / denom
    iou = 1.0 if union == 0 else inter / union
    return float(dice), float(iou)


def _skeleton(mask):
    """1-px skeleton of a binary mask (uses scikit-image if installed, else distance ridge)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    try:
        from skimage.morphology import skeletonize

        return skeletonize(m)
    except ImportError:
        dist = ndimage.distance_transform_edt(m)
        local_max = dist == ndimage.maximum_filter(dist, size=3)
        return m & local_max


def centerline_overlap(pred, target, *, tolerance=3):
    """Centerline precision, recall, and clDice with a ``tolerance``-px disk."""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    sp, st = _skeleton(p), _skeleton(t)
    if not sp.any() and not st.any():
        return {"precision": 1.0, "recall": 1.0, "cldice": 1.0}
    if not sp.any() or not st.any():
        return {"precision": 0.0, "recall": 0.0, "cldice": 0.0}

    yy, xx = np.ogrid[-tolerance : tolerance + 1, -tolerance : tolerance + 1]
    disk = (xx * xx + yy * yy) <= tolerance * tolerance
    t_dil = ndimage.binary_dilation(t, structure=disk)
    p_dil = ndimage.binary_dilation(p, structure=disk)

    tprec = float((sp & t_dil).sum() / sp.sum())
    tsens = float((st & p_dil).sum() / st.sum())
    cldice = 0.0 if (tprec + tsens) == 0 else (2.0 * tprec * tsens) / (tprec + tsens)
    return {"precision": tprec, "recall": tsens, "cldice": float(cldice)}


def goal_hit_and_chance(mask, goal_xy, *, radius=10):
    """Return ``(hit: bool, chance: float)`` for ``goal_xy`` within ``radius`` px of ``mask``."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return False, 0.0
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = (xx * xx + yy * yy) <= radius * radius
    near = ndimage.binary_dilation(m, structure=disk)
    gx, gy = int(round(goal_xy[0])), int(round(goal_xy[1]))
    hit = bool(0 <= gy < m.shape[0] and 0 <= gx < m.shape[1] and near[gy, gx])
    return hit, float(near.mean())


def connected_components_count(mask):
    """Number of 8-connected foreground components."""
    _, count = ndimage.label(np.asarray(mask, dtype=bool), structure=np.ones((3, 3), dtype=bool))
    return int(count)


def evaluate_directories(pred_dir, target_dir, *, tolerance=3):
    """Evaluate matching PNG masks in ``pred_dir`` against ``target_dir``."""
    pred_dir, target_dir = Path(pred_dir), Path(target_dir)
    dices, ious, cldices, precs, recs, comps, areas = [], [], [], [], [], [], []
    for pred_path in sorted(pred_dir.glob("*.png")):
        tgt_path = target_dir / pred_path.name
        if not tgt_path.is_file():
            continue
        p = np.asarray(Image.open(pred_path).convert("L")) > 0
        t = np.asarray(Image.open(tgt_path).convert("L")) > 0
        d, j = dice_iou(p, t)
        cl = centerline_overlap(p, t, tolerance=tolerance)
        dices.append(d)
        ious.append(j)
        cldices.append(cl["cldice"])
        precs.append(cl["precision"])
        recs.append(cl["recall"])
        comps.append(connected_components_count(p))
        areas.append(float(p.mean()))

    if not dices:
        raise FileNotFoundError(f"no matching PNG masks between {pred_dir} and {target_dir}")

    return {
        "n_cases": len(dices),
        "dice_mean": float(np.mean(dices)),
        "dice_median": float(np.median(dices)),
        "iou_mean": float(np.mean(ious)),
        "cldice_mean": float(np.mean(cldices)),
        "cl_precision_mean": float(np.mean(precs)),
        "cl_recall_mean": float(np.mean(recs)),
        "components_mean": float(np.mean(comps)),
        "mask_area_mean": float(np.mean(areas)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tolerance", type=int, default=3)
    args = parser.parse_args(argv)

    metrics = evaluate_directories(args.pred_dir, args.target_dir, tolerance=args.tolerance)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    lines = [
        "# nnU-Net 2D evaluation (aggregates only)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cases | {metrics['n_cases']} |",
        f"| Dice (mean / median) | {metrics['dice_mean']:.3f} / {metrics['dice_median']:.3f} |",
        f"| IoU (mean) | {metrics['iou_mean']:.3f} |",
        f"| clDice (mean) | {metrics['cldice_mean']:.3f} |",
        f"| Centerline precision / recall | {metrics['cl_precision_mean']:.3f} / {metrics['cl_recall_mean']:.3f} |",
        f"| Connected components (mean) | {metrics['components_mean']:.1f} |",
        f"| Mask area (mean) | {metrics['mask_area_mean']:.2%} |",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
