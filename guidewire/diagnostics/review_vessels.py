"""Cache a matched C/P1/P2/P3 visual review of split 0 training cases."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import subprocess
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.wire_localization import fit_static_mask
from guidewire.diagnostics import single_frame_geometry as geo, vessel_maps, vessel_routes
from guidewire.pipeline.detect import detection_heading, heuristic_detection
from guidewire.pipeline.features import ROUTE_FEATURE_NAMES, route_feature_values
from guidewire.pipeline.p1 import route_details


def select_cases(train, other_train, count, seed):
    other_episodes = {other_train.records[row]["episode"] for row in other_train.indices}
    positions = list(range(len(train)))
    random.Random(seed).shuffle(positions)
    episode = lambda pos: train.records[train.indices[pos]]["episode"]
    positions.sort(key=lambda pos: episode(pos) not in other_episodes)
    distinct, repeats, seen = [], [], set()
    for pos in positions:
        key = episode(pos)
        (repeats if key in seen else distinct).append(pos)
        seen.add(key)
    return (distinct + repeats)[:count]


def compare(case, static_mask):
    timings = {}
    start = perf_counter()
    frames = case["history"]
    width, height = frames[-1].size
    goal = tuple(map(float, case["goal_xy"]))
    if not (0 <= goal[0] <= width-1 and 0 <= goal[1] <= height-1):
        raise ValueError("goal_xy must be inside f6")
    detection = heuristic_detection(frames, case["depth_relative_mm"], static_mask=static_mask)
    tip = None if detection.missing_tip else detection.tip_xy
    heading = detection_heading(detection, (height, width))
    timings["detection"] = perf_counter() - start

    start = perf_counter()
    prepared = [geo._prepare_frame(frame) for frame in frames]
    clean, ignore, _ = prepared[-1]
    timings["preparation"] = perf_counter() - start
    start = perf_counter()
    standard = vessel_maps.response(clean, ignore)
    timings["standard_map"] = perf_counter() - start
    start = perf_counter()
    faded, keep, prior = vessel_maps.layered_maps(prepared)
    timings["layered_and_control_maps"] = perf_counter() - start

    routes = {}
    for name, response in (("C", standard), ("P1", faded), ("keep", keep)):
        start = perf_counter()
        grid = vessel_routes.RouteGrid(response, ignore)
        routes[name], disconnected = vessel_routes.strict(grid, ignore, tip, goal, heading)
        timings[f"strict_{name}"] = perf_counter() - start
        if name == "P1":
            layered_grid, split_search = grid, disconnected
    start = perf_counter()
    routes["closest"] = vessel_routes.closest_reachable(
        layered_grid, routes["P1"], split_search, goal, heading
    )
    timings["closest_reachable"] = perf_counter() - start
    start = perf_counter()
    routes["P2"] = vessel_routes.repair_gap(layered_grid, ignore, routes["P1"], split_search, heading)
    timings["gap_check"] = perf_counter() - start
    start = perf_counter()
    branch = vessel_routes.branch_check(
        layered_grid, ignore, tip, heading, goal, routes["P2"], routes["C"], routes["keep"]
    )
    timings["branch_check"] = perf_counter() - start
    routes["P3"] = routes["P2"]
    details = dict(tip=tip, goal=goal, heading=heading, detector_flags=detection.flags,
                   detector_tip_kind=detection.tip_kind, detector_mask_area=float(detection.mask.mean()),
                   branch=branch, prior=prior, seconds=timings)
    return routes, details, (standard, faded, keep), detection.mask, prepared


def _line(draw, points, color, width=2):
    if len(points) > 1:
        draw.line([tuple(point) for point in points], fill=color, width=width, joint="curve")


def _dashed(draw, start, stop, color, *, dash=4, spacing=3, width=2):
    start, stop = np.asarray(start), np.asarray(stop)
    length = np.linalg.norm(stop - start)
    if length:
        direction = (stop - start) / length
        for offset in np.arange(0, length, dash + spacing):
            _line(draw, [start + offset * direction,
                         start + min(offset + dash, length) * direction], color, width)


def _ring(draw, xy, radius, color):
    x, y = xy
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=2)


def _cross(draw, xy):
    x, y = xy
    _line(draw, [(x-7, y), (x+7, y)], "#ff82cb")
    _line(draw, [(x, y-7), (x, y+7)], "#ff82cb")


def overlay(base, details, route, branch=None):
    image = base.copy()
    draw = ImageDraw.Draw(image)
    tip, goal, heading = (details[key] for key in ("tip", "goal", "heading"))
    path = route.path
    if route.repair and route.repair["accepted"]:
        first, stop = route.repair["path_slice"]
        _line(draw, path[:first+1], "#4aff75", 3)
        _dashed(draw, path[first], path[stop-1], "#ffab4d", dash=2, spacing=2, width=3)
        _line(draw, path[stop-1:], "#4aff75", 3)
    else:
        _line(draw, path, "#4aff75", 3)
    for point, snap, label in ((tip, route.snap_tip, "T"), (goal, route.snap_goal, "G")):
        if point is not None and snap is not None:
            _dashed(draw, point, snap, "#eadc89", dash=2, spacing=1)
            x, y = snap
            draw.rectangle((x-2, y-2, x+2, y+2), outline="#eadc89")
            draw.text((x+5, y+4), label, fill="#eadc89", stroke_width=1, stroke_fill="black")
    if route.status == "partial":
        end = route.path[-1]
        _ring(draw, end, 5, "white")
        residual = np.linalg.norm(end - goal)
        draw.text(tuple(end + [6, 5]), f"{residual:.1f}px to goal", fill="white",
                  stroke_width=1, stroke_fill="black")
    _cross(draw, goal)
    if tip is not None:
        _ring(draw, tip, 6, "#43e8ff")
    if heading is not None:
        end = tip + 24 * heading
        normal = np.array([-heading[1], heading[0]])
        _line(draw, [tip, end], "#43e8ff")
        _line(draw, [end-6*heading+3*normal, end, end-6*heading-3*normal], "#43e8ff")
    if branch and tip is not None:
        x, y = branch["tip_cell_xy"]
        draw.rectangle((x-3, y-3, x+3, y+3), outline="white")
        if branch["entries"]:
            _dashed(draw, tip, tip + 24*heading, "white", dash=1, spacing=2, width=1)
        for i, entry in enumerate(branch["entries"], 1):
            _ring(draw, entry["xy"], 5, "white")
            x, y = entry["xy"]
            draw.text((x+5, y-12), str(i), fill="white", stroke_width=1, stroke_fill="black")
        if "reverse_path" in branch:
            for start, stop in zip(branch["reverse_path"], branch["reverse_path"][1:]):
                # Offset the highlight so the actual route and bridge stay legible.
                _dashed(draw, start + [0, -5], stop + [0, -5], "white", width=1)
            x, y = branch["reverse_path"][-1]
            draw.text((x+4, y-18), "<- reverse", fill="white", stroke_width=1, stroke_fill="black")
    return image


def _save(image, directory, name, tip=None):
    image.save(directory / f"{name}.png", compress_level=1)
    if tip is not None:
        x, y = tip
        image.crop((x-84, y-84, x+85, y+85)).save(directory / f"{name}-zoom.png", compress_level=1)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save_json(path, value):
    path.write_text(json.dumps(value, default=_json_value, allow_nan=False, indent=2) + "\n")


def _route_record(route, tip, goal):
    return dict(asdict(route),
                tip_offset=None if tip is None or route.snap_tip is None else
                float(np.linalg.norm(route.snap_tip - tip)),
                goal_offset=None if route.snap_goal is None else
                float(np.linalg.norm(route.snap_goal - goal)))


def render_case(item):
    number, pos = item
    try:
        return _render_case(*_WORKER_INPUTS, number, pos)
    except Exception as exc:
        raise RuntimeError(f"Could not render review case {number}") from exc


def _render_case(dataset, static_mask, output, number, pos):
    start = perf_counter()
    case = dataset.read_window(pos, 6, marked_goal=False)
    decoded = perf_counter() - start
    routes, details, responses, wire, prepared = compare(case, static_mask)
    start = perf_counter()
    directory = output / f"case-{number:02d}"
    directory.mkdir()
    tip, goal = details["tip"], details["goal"]
    reference = case["goal_raw"].convert("RGB")
    _save(reference, directory, "reference-raw")
    _cross(ImageDraw.Draw(reference), goal)
    _save(reference, directory, "reference")
    for index, frame in enumerate(case["history"], 1):
        _save(frame, directory, f"f{index}", tip if index == 6 else None)
    prior = details["prior"]["frame"]
    if prior is not None:
        shift = details["prior"]["shift_yx"]
        aligned = ndimage.shift(np.asarray(case["history"][prior-1].convert("RGB")),
                                (*shift, 0), order=0)
        _save(Image.fromarray(aligned), directory, "aligned-prior")
    base = case["history"][-1].convert("RGB")
    base.paste("#43e8ff", (0, 0, *base.size),
               Image.fromarray(wire & ~ndimage.binary_erosion(wire)).convert("L"))
    for name, route in routes.items():
        _save(overlay(base, details, route, details["branch"] if name == "P3" else None),
              directory, name, tip)
    for name, response in zip(("C", "P1", "keep"), responses):
        image = Image.fromarray(np.rint(255*np.clip(response, 0, 1)).astype(np.uint8))
        _save(image, directory, f"map-{name}", tip)
    _save(Image.fromarray(prepared[-1][1]).convert("L"), directory, "ignore")
    details["seconds"].update(decode=decoded, render=perf_counter()-start)
    route_features = {
        name: route_feature_values(route.status == "success", route.length, route.angle, base.size)
        for name, route in routes.items()
    }
    details["path_measurements"] = {}
    for name in ("P1", "closest"):
        route = routes[name]
        _, residual, gain, bend, gain_valid, bend_valid = route_details(route, goal, base.size)
        diagonal = np.hypot(*base.size)
        details["path_measurements"][name] = {
            "remaining_px": residual * diagonal if len(route.path) else None,
            "initial_gain_px": gain * diagonal if gain_valid else None,
            "bend_degrees": bend * 180 if bend_valid else None,
        }
    details.update(number=number, row_index=case["row_index"], episode=case["episode"],
                   frame_size=base.size, route_feature_names=ROUTE_FEATURE_NAMES,
                   route_feature_values=route_features,
                   depth=case["depth_relative_mm"], time=case["history_offsets_s"],
                   routes={name: _route_record(route, tip, goal) for name, route in routes.items()})
    save_json(directory / "details.json", details)
    c, p1, p2 = (routes[key].status == "success" for key in ("C", "P1", "P2"))
    repair = routes["P2"].repair
    branch = details["branch"]
    filters = {
        "P1 gained a path": p1 and not c, "P1 lost a path": c and not p1,
        "P2 bridged": bool(repair and repair["accepted"]), "Still no path": not p2,
        "P3 possible wrong branch": branch["status"] == "possible wrong branch",
        "P3 possible entry": branch["status"] == "possible entry",
        "Uncertain": bool(branch["uncertain"]) or branch["status"] in (
            "direction unavailable", "branch unresolved"
        ),
    }
    return dict(number=number, filters=[key for key, active in filters.items() if active],
                statuses={key: route.status for key, route in routes.items()},
                angles={key: route.angle is not None for key, route in routes.items()},
                prior_used=prior is not None, attempted=repair is not None,
                route_features_changed_vs_c={
                    name: values != route_features["C"] for name, values in route_features.items()
                }, seconds=details["seconds"])


def worker_init(dataset, static_mask, output):
    global _WORKER_INPUTS
    _WORKER_INPUTS = dataset, static_mask, output
    torch.set_num_threads(1)


def summarize(rows, selection_seconds):
    stages = rows[0]["seconds"]
    variants = rows[0]["statuses"]
    return dict(
        cases=len(rows),
        counts={name: dict(Counter(row["statuses"][name] for row in rows)) for name in variants},
        measurable_angles={name: sum(row["angles"][name] for row in rows) for name in variants},
        route_feature_rows_changed_vs_c={
            name: sum(row["route_features_changed_vs_c"][name] for row in rows)
            for name in variants if name != "C"
        },
        filters=dict(Counter(label for row in rows for label in row["filters"])),
        prior_used=sum(row["prior_used"] for row in rows),
        bridges_attempted=sum(row["attempted"] for row in rows),
        bridges_accepted=sum("P2 bridged" in row["filters"] for row in rows),
        mask_fit_seconds=selection_seconds,
        seconds={key: dict(zip(("median", "p95"),
                              np.percentile([row["seconds"][key] for row in rows], [50, 95]).tolist()))
                 for key in stages},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8,
                        help="CPU workers, capped by allocated CPUs and case count (default: 8)")
    args = parser.parse_args()
    scratch = os.environ.get("PSCRATCH")
    if not scratch or args.count < 1 or args.workers < 1:
        parser.error("Set PSCRATCH and use positive --count and --workers")
    data_dir = args.data_dir or Path(scratch) / "CS5470_FinalProject/shorthorizon2"
    train = GuidewireDataset(data_dir, split_position=0, partition="train")
    other = GuidewireDataset(data_dir, split_position=1, partition="train")
    selected = select_cases(train, other, args.count, args.seed)
    if len(selected) != args.count:
        parser.error("Requested more cases than available in split 0 training")
    start = perf_counter()
    static_mask = fit_static_mask(train)
    mask_seconds = perf_counter() - start
    allocated = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                 else os.cpu_count() or 1)
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        allocated = min(allocated, int(os.environ["SLURM_CPUS_PER_TASK"]))
    workers = min(args.workers, allocated, len(selected))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    output = Path(tempfile.mkdtemp(prefix="waldo-vessel-review-", dir=scratch))
    print(f"Caching {len(selected)} training cases with {workers} CPU worker(s) in {output}", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=worker_init, initargs=(train, static_mask, output)) as pool:
        rows = list(pool.map(render_case, enumerate(selected, 1)))
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    root = Path(__file__).resolve().parents[2]
    sources = [*sorted((root / "guidewire").rglob("*.py")),
               root / "notebooks/vessel_routing_review.ipynb"]
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.relative_to(root).as_posix().encode() + b"\0")
        digest.update(source.read_bytes())
    save_json(output / "index.json", dict(cases=rows, split=0, partition="train", seed=args.seed,
                                        source_head=head.stdout.strip() or None, source_sha256=digest.hexdigest(),
                                        workers=workers,
                                        device="cpu", torch=str(torch.__version__),
                                        settings={**vessel_routes.SETTINGS, **vessel_maps.SETTINGS}))
    save_json(output / "summary.json", summarize(rows, mask_seconds))
    template = Path(__file__).resolve().parents[2] / "notebooks/vessel_routing_review.ipynb"
    notebook = output / "vessel_routing_review.ipynb"
    contents = json.loads(template.read_text())
    contents["cells"][1]["source"] = ["from pathlib import Path\n", f"CACHE = Path({str(output)!r})\n"]
    save_json(notebook, contents)
    print(f"Open in SSH-connected VS Code and run all cells: {notebook}")


if __name__ == "__main__":
    main()
