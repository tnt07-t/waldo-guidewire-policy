"""Render single-frame panels from split-0 training for review on Perlmutter."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from guidewire.data.dataset import GuidewireDataset
from guidewire.diagnostics.single_frame_geometry import analyze_frame


WIRE_COLOR = "#39d8ff"
ROUTE_COLOR = "#7af052"
GOAL_COLOR = "#ff507e"
CONNECTOR_COLOR = "#f4be68"


def _gray_image(array):
    return Image.fromarray(np.rint(255 * array).astype(np.uint8)).convert("RGB")


def _marker(draw, point, color, radius):
    x, y = point
    box = x - radius, y - radius, x + radius, y + radius
    draw.ellipse(box, outline="black", width=5)
    draw.ellipse(box, outline=color, width=3)


def _arrow(draw, point, direction, color):
    start = np.asarray(point)
    end = start + 30 * direction
    cross = np.array([-direction[1], direction[0]])
    base = end - 8 * direction
    draw.line([tuple(start), tuple(end)], fill=color, width=3)
    draw.polygon([tuple(end), tuple(base + 4 * cross), tuple(base - 4 * cross)], fill=color)


def _connector(draw, first, second):
    start = np.asarray(first)
    delta = np.asarray(second) - start
    length = np.linalg.norm(delta)
    for offset in np.arange(0, length, 5):
        begin = start + offset / length * delta
        end = start + min(offset + 2, length) / length * delta
        draw.line([tuple(begin), tuple(end)], fill=CONNECTOR_COLOR, width=2)


def review_panel(f6, geometry):
    """Show raw f6, cleanup, continuous vessel response, and the combined overlay."""
    cleaned = _gray_image(geometry.cleaned)
    response = _gray_image(geometry.vessel_response)
    overlay = np.array(cleaned)
    overlay[geometry.wire_mask] = (57, 216, 255)
    overlay = Image.fromarray(overlay)
    draw = ImageDraw.Draw(overlay)
    route = [tuple(point) for point in geometry.route_xy]
    tip = geometry.tip_xy
    goal = geometry.goal_xy
    if route:
        draw.line(route, fill=ROUTE_COLOR, width=3)
        _connector(draw, tip, route[0])
        _connector(draw, route[-1], goal)
        if geometry.route_direction is not None:
            _arrow(draw, route[0], geometry.route_direction, ROUTE_COLOR)
        _marker(draw, route[0], ROUTE_COLOR, 4)
    if tip is not None:
        _marker(draw, tip, WIRE_COLOR, 7)
        if geometry.wire_direction is not None:
            _arrow(draw, tip, geometry.wire_direction, WIRE_COLOR)
    _marker(draw, goal, GOAL_COLOR, 8)
    for image in (cleaned, response):
        _marker(ImageDraw.Draw(image), goal, GOAL_COLOR, 8)

    angle = geometry.angle_degrees
    angle_text = "Angle unavailable" if angle is None else f"Angle {angle:.1f}°"
    side = f"{angle_text} | Cyan wire and tip | Green route | Pink goal | Gold snap gaps"
    captions = ("Native f6", "Cleaned f6 | Pink target from goal_xy",
                "Frangi response | Brighter means stronger vessel response", side)
    flags = geometry.flags or ("No automatic flags. Check the overlay visually.",)
    width, height = f6.size
    title_height = 32
    font = ImageFont.load_default(size=16)
    panel = Image.new("RGB", (2 * width, 2 * (height + title_height) + 25 * len(flags)), "#181818")
    panel_draw = ImageDraw.Draw(panel)
    for index, (image, caption) in enumerate(zip((f6, cleaned, response, overlay), captions)):
        left = index % 2 * width
        top = index // 2 * (height + title_height)
        panel.paste(image.convert("RGB"), (left, top + title_height))
        panel_draw.text((left + 8, top + 7), caption, fill="white", font=font)
    for index, flag in enumerate(flags):
        top = 2 * (height + title_height) + 25 * index
        panel_draw.text((8, top + 3), flag, fill=CONNECTOR_COLOR, font=font)
    return panel


def _sample_positions(dataset, count):
    """Choose distinct episodes in split order before inspecting any image."""
    seen, positions = set(), []
    for position, row in enumerate(dataset.indices):
        episode = dataset.records[row]["episode"]
        if episode not in seen:
            seen.add(episode)
            positions.append(position)
            if len(positions) == count:
                return positions
    raise ValueError(f"Requested {count} cases but training has only {len(positions)} distinct episodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--count", type=int, default=6,
                           help="One case per distinct training episode (default: 6)")
    selection.add_argument("--all-training", action="store_true",
                           help="One panel per training case in split order")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Frangi filter device")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    scratch_path = os.environ.get("PSCRATCH")
    if not scratch_path:
        parser.error("PSCRATCH must point to your Perlmutter scratch directory")
    scratch = Path(scratch_path)
    data_root = args.data_dir or scratch / "CS5470_FinalProject" / "shorthorizon2"
    dataset = GuidewireDataset(data_root, split_position=0, partition="train")
    positions = range(len(dataset)) if args.all_training else _sample_positions(dataset, args.count)
    output = Path(tempfile.mkdtemp(prefix="waldo-single-frame-", dir=scratch))
    print(f"Review panels on Perlmutter: {output}", flush=True)
    for completed, position in enumerate(positions, start=1):
        frame, goal = dataset.read_latest(position)
        geometry = analyze_frame(frame, goal, device=args.device)
        review_panel(frame, geometry).save(output / f"train-{position + 1:03d}.png")
        if completed % 25 == 0:
            print(f"Rendered {completed}/{len(positions)} panels.", flush=True)
    print(f"Wrote {len(positions)} split-0 training panels.", flush=True)


if __name__ == "__main__":
    main()
