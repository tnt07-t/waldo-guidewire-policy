"""Compare maps and routes at one fixed tip per split-0 training case."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.diagnostics import single_frame_geometry as geo
from guidewire.diagnostics import vessel_maps as vessels
from guidewire.diagnostics.review_single_frame import _geometry_overlay, _gray_image


def metrics(g):
    path = g.route_xy
    result = dict(angle=g.angle_degrees, flags=g.flags, connected=bool(len(path)))
    if len(path):
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        chord = float(np.linalg.norm(path[0] - path[-1]))
        result.update(length_px=length, tortuosity=length / chord if chord else None,
                      tip_gap=float(np.linalg.norm(path[0] - g.tip_xy)),
                      goal_gap=float(np.linalg.norm(path[-1] - g.goal_xy)),
                      entrance=g.route_direction.tolist() if g.route_direction is not None else None)
    return result


def compare(frames, goal, mode, bend=0):
    w, h = frames[-1].size
    if not (0 <= goal[0] <= w-1 and 0 <= goal[1] <= h-1):
        raise ValueError("Goal outside f6")
    start = perf_counter()
    prepared = [geo._prepare_frame(frame) for frame in frames]
    clean_time = perf_counter()
    fixed = vessels.fixed_tip(prepared, mode)
    tip_time = perf_counter()
    maps, history = vessels.maps(prepared)
    map_time = perf_counter()
    routes = {name: vessels.route(prepared, fixed, response, goal, bend=bend)
              for name, response in maps.items()}
    elapsed = np.diff([start, clean_time, tip_time, map_time, perf_counter()])
    record = dict(bend=bend, tip_mode=mode, tip=fixed[1], status=fixed[3], goal=goal, history=history,
                  seconds=elapsed.tolist(), routes={k: metrics(g) for k, g in routes.items()})

    panel = Image.new("RGB", (2*w, 2*(h+68)+38), "#161b24")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=19)

    def tile(col, row, image, title, subtitle):
        x, y = col*w, 38 + row*(h+68)
        draw.text((x+8, y+6), title, fill="white", font=font)
        draw.text((x+8, y+34), subtitle, fill="#becfe1", font=font)
        panel.paste(image, (x, y+68))

    draw.text((8, 5), f"Fixed tip ({mode}) | {fixed[3]} | Cyan wire   Green route   Pink goal   Gold gaps",
              fill="#79daff", font=font)
    reference = history["frame"]
    context = (f"Aligned f{reference} added" if reference else "No clearer aligned frame")
    labels = ["Frangi on cleaned f6", f"Flattened, narrow lines reduced | {context}"]
    for col, ((name, response), label) in enumerate(zip(maps.items(), labels)):
        tile(col, 0, _gray_image(response), name, label)
    background = _gray_image(prepared[-1][0])
    for col, (name, g) in enumerate(routes.items()):
        stats = record["routes"][name]
        angle = "angle unavailable" if g.angle_degrees is None else f"{g.angle_degrees:.0f} deg"
        info = (f"{stats['length_px']:.0f}px | {angle} | gaps {stats['tip_gap']:.1f}, {stats['goal_gap']:.1f}px"
                if stats["connected"] else "No route")
        tile(col, 1, _geometry_overlay(background, g), f"{name} | {info}",
             " | ".join(g.flags) or "Check branch choice and crossings")
    return panel, record


def render(dataset, output, mode, bend, index):
    torch.set_num_threads(1)
    frames, goal = dataset.read_recent(index, 6)
    panel, record = compare(frames, goal, mode, bend)
    stem = output / f"train-{index+1:03d}"
    panel.save(stem.with_suffix(".png"), compress_level=1)
    stem.with_suffix(".json").write_text(json.dumps(record, allow_nan=False))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tip", choices=["single", "baseline", "appearance", "combined"], default="appearance")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--turn-cost", action="store_true", help="Penalize turns on both maps")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all-training", action="store_true")
    group.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    scratch = Path(os.environ["PSCRATCH"])
    data = GuidewireDataset(Path(os.getenv("DATA_DIR") or scratch / "CS5470_FinalProject/shorthorizon2"),
                            split_position=0, partition="train")
    count = len(data) if args.all_training else args.count
    if args.workers < 1 or not 1 <= count <= len(data):
        parser.error("Invalid worker or case count")
    output = Path(tempfile.mkdtemp(prefix="waldo-vessels-", dir=scratch))
    print("Gallery", output, flush=True)
    start = perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(partial(render, data, output, args.tip, 18 if args.turn_cost else 0), range(count)):
            records.append(record)
            if len(records) % 20 == 0:
                print(f"{len(records)}/{count} panels", flush=True)
    print("Panels", count, "with tip", sum(r["tip"] is not None for r in records),
          "history accepted", sum(r["history"]["frame"] is not None for r in records))
    for name in records[0]["routes"]:
        print(name, "connected", sum(r["routes"][name]["connected"] for r in records))
    print("Median and p95 seconds (cleanup, tip, maps, both routes)",
          np.round(np.percentile([r["seconds"] for r in records], [50, 95], axis=0), 3))
    print("Wall seconds", round(perf_counter()-start, 1))


if __name__ == "__main__":
    main()
