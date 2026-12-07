"""Report aggregate goal-crop coverage from the Phase 2 hand marks."""

import argparse
import math
import os
from pathlib import Path

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.preprocessing import check_crop_size
from guidewire.diagnostics.review_checks import wilson_interval
from guidewire.diagnostics.structure_explorations import choose_marking, read_marks


def tip_in_goal_crop(goal_xy, tip_xy, image_size_wh, size, margin, *, keep_in_frame):
    """Return whether the marked tip meets the margin in a goal-only crop."""
    width, height = image_size_wh
    gx, gy = (math.floor(value + 0.5) for value in goal_xy)
    if not (0 <= gx < width and 0 <= gy < height):
        raise ValueError("goal must be inside the source image")
    tip_x, tip_y = tip_xy
    if not (0 <= tip_x < width and 0 <= tip_y < height):
        raise ValueError("marked tip must be inside the source image")

    left, top = gx - size // 2, gy - size // 2
    if keep_in_frame:
        if size > min(width, height):
            raise ValueError("shifted crop must fit inside the source image")
        left = min(max(left, 0), width - size)
        top = min(max(top, 0), height - size)
    right, bottom = left + size, top + size
    return (left + margin <= tip_x < right and right - tip_x >= margin
            and top + margin <= tip_y < bottom and bottom - tip_y >= margin)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("DATA_DIR"))
    parser.add_argument("--marks-csv", type=Path, required=True)
    parser.add_argument("--role", choices=("tune", "holdout"), default="tune")
    parser.add_argument("--crop-sizes", nargs="+", type=int, default=(512, 768))
    parser.add_argument("--margin", type=int, default=32)
    args = parser.parse_args(argv)
    if args.data_dir is None:
        parser.error("set DATA_DIR or pass --data-dir")
    if not args.marks_csv.is_file():
        parser.error("the annotation CSV does not exist")
    try:
        for size in args.crop_sizes:
            check_crop_size(size)
            if args.margin < 0 or 2 * args.margin >= size:
                raise ValueError("margin must be nonnegative and less than half the crop size")
    except ValueError as exc:
        parser.error(str(exc))

    # Marks store split-0 training positions, rather than manifest row indices.
    dataset = GuidewireDataset(args.data_dir, split_position=0, partition="train")
    records = [dataset.records[index] for index in dataset.indices]
    planned = choose_marking([record["episode"] for record in records])
    marks = read_marks(args.marks_csv)
    if any(planned.get(position) != mark["role"] for position, mark in marks.items()):
        parser.error("saved marks do not match the Phase 2 split-0 sample and roles")

    selected = [position for position, role in planned.items() if role == args.role]
    marked = [position for position in selected if position in marks]
    visible = [position for position in marked if marks[position]["points"]]
    print(f"{args.role}: {len(marked)}/{len(selected)} marked, {len(visible)} visible, "
          f"{len(marked) - len(visible)} marked no visible wire")
    print(f"Minimum margin: {args.margin} px. Intervals: 95% Wilson.")
    print("geometry\tsize_px\tlabel\theld\tvisible\tcoverage_pct\tlower_pct\tupper_pct")
    for keep_in_frame, geometry in ((False, "centered"), (True, "shifted in frame")):
        for size in args.crop_sizes:
            results = []
            for position in visible:
                record = records[position]
                held = tip_in_goal_crop(
                    record["goal_xy"], marks[position]["points"][0], record["image_size_wh"],
                    size, args.margin, keep_in_frame=keep_in_frame,
                )
                results.append((record["label"], held))
            for label, name in ((None, "all"), (0, "RETRACT"), (1, "ADVANCE")):
                group = [held for actual, held in results if label is None or actual == label]
                held, count = sum(group), len(group)
                percentages = "NA\tNA\tNA"
                if count:
                    low, high = wilson_interval(held, count)
                    percentages = f"{held / count:.1%}\t{low:.1%}\t{high:.1%}"
                print(f"{geometry}\t{size}\t{name}\t{held}\t{count}\t{percentages}")


if __name__ == "__main__":
    main()
