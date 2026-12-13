"""Render single-frame panels from split-0 training for review on Perlmutter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import perf_counter
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.image_filters import torch_ops
from guidewire.data.image_filters.vessel_enhancement import relative_contrast
from guidewire.diagnostics.anchored_wire import anchored_wire
from guidewire.diagnostics.device_trace import follow_device
from guidewire.diagnostics.single_frame_geometry import (
    VESSEL_MIN, VESSEL_STRONG, _prepare_frame, _wire_geometry, analyze_frame, wire_stage,
)
from guidewire.diagnostics.temporal_wire import track_wire, layered_wire, recover_tip
from guidewire.nnunet.export import fit_static_mask, write_image_channels


WIRE_COLOR = "#39d8ff"
ROUTE_COLOR = "#7af052"
GOAL_COLOR = "#ff507e"
CONNECTOR_COLOR = "#f4be68"
CATHETER_COLOR = "#ff9b28"
# Display only. Pieces at or above ``low`` are linked across short gaps by the cheapest
# path, where each pixel costs 1 - response / low, or less where an optional darkness
# guide says the pixel is darker than its surroundings. A linked group stays when it holds
# a ``high`` seed and ``min_pixels`` pixels. Kept vessels are white over dimmed response.
VESSEL_MAP = {"low": VESSEL_MIN / 2, "high": VESSEL_STRONG, "min_piece": 40, "min_pixels": 400,
              "max_gap": 24, "background": 0.25, "floor": 0.55, "gamma": 0.6}
# Gap pixels this many local-texture units darker than their surroundings (after a light
# blur against single-pixel noise) are free to bridge; brighter ones cost proportionally more.
# Guided bridges are cheaper per pixel, so the search reaches ``reach`` times ``max_gap``.
DARKNESS = {"full": 1.5, "blur": 2.0, "reach": 3}


def _gray_image(array):
    return Image.fromarray(np.rint(255 * array).astype(np.uint8)).convert("RGB")


def _gap_graph(cost, reach):
    """Undirected 8-neighbour graph over ``reach`` pixels, weighted by mean pixel cost."""
    height, width = reach.shape
    ids = np.full(reach.shape, -1)
    ids[reach] = np.arange(reach.sum())
    starts, stops, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        left, right = max(0, -dx), width - max(0, dx)
        first = np.s_[:height - dy, left:right]
        second = np.s_[dy:, left + dx:right + dx]
        usable = reach[first] & reach[second]
        starts.append(ids[first][usable])
        stops.append(ids[second][usable])
        weights.append(np.hypot(dy, dx) * (cost[first][usable] + cost[second][usable]) / 2)
    return np.concatenate(starts), np.concatenate(stops), np.concatenate(weights)


def _bridge(shape, path, radius):
    """Pixels within ``radius`` of a path given as (row, col) points."""
    top, left = np.maximum(path.min(axis=0) - radius, 0)
    bottom, right = np.minimum(path.max(axis=0) + radius + 1, shape)
    local = np.zeros((bottom - top, right - left), dtype=bool)
    local[path[:, 0] - top, path[:, 1] - left] = True
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    local = ndimage.binary_dilation(local, structure=xx ** 2 + yy ** 2 <= radius ** 2)
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom, left:right] = local
    return mask


def connected_vessels(response, guide=None, *, low=VESSEL_MAP["low"], high=VESSEL_MAP["high"],
                      min_piece=VESSEL_MAP["min_piece"], min_pixels=VESSEL_MAP["min_pixels"],
                      max_gap=VESSEL_MAP["max_gap"]):
    """Return kept vessel pixels and the response to display, with bridged gaps filled in.

    ``guide`` (0-1, optional) marks pixels that look like vessel by plain relative darkness.
    Bridges then follow faint dark valleys that Frangi misses, not straight lines.
    """
    display = response.astype(np.float32, copy=True)
    labels, count = ndimage.label(response >= low, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    pieces = sizes[labels] >= min_piece
    if not pieces.any():
        return pieces, display

    # Geodesic Voronoi regions of all pieces; neighbouring regions meet at the cheapest link.
    radius = max_gap if guide is None else DARKNESS["reach"] * max_gap
    reach = ndimage.distance_transform_edt(~pieces) <= radius
    cost = 1 - response / low
    if guide is not None:
        cost = np.minimum(cost, 1 - guide)
    cost = np.maximum(cost, 0.01)
    starts, stops, weights = _gap_graph(cost, reach)
    nodes = int(reach.sum())
    graph = csr_matrix((weights, (starts, stops)), shape=(nodes, nodes))
    distance, previous, source = dijkstra(graph, directed=False, return_predecessors=True,
                                          indices=np.flatnonzero(pieces[reach]), min_only=True)
    # Unreached pixels have a negative source and belong to no piece (label 0).
    region = np.where(source >= 0, labels[reach][np.maximum(source, 0)], 0)
    first, second = region[starts], region[stops]
    total = distance[starts] + weights + distance[stops]
    candidates = np.flatnonzero((first > 0) & (second > 0) & (first != second) & (total <= max_gap))

    # Kruskal: join pieces by their cheapest links and keep one bridge per join.
    root = np.arange(count + 1)

    def find(label):
        while root[label] != label:
            root[label] = root[root[label]]
            label = root[label]
        return label

    coords = np.argwhere(reach)
    width = ndimage.maximum_filter(ndimage.distance_transform_edt(pieces), size=9)
    nearby = ndimage.maximum_filter(display, size=9)
    bridges = []
    for edge in candidates[np.argsort(total[candidates], kind="stable")]:
        a, b = find(first[edge]), find(second[edge])
        if a == b:
            continue
        root[a] = b
        path = []
        for end in (starts[edge], stops[edge]):
            walk = [end]
            while previous[walk[-1]] >= 0:
                walk.append(previous[walk[-1]])
            path.append(walk)
        path = coords[path[0][::-1] + path[1]]
        ends = tuple(path[[0, -1]].T)
        radius = int(np.clip(np.rint(width[ends].min()), 1, 10))
        bridges.append((first[edge], path, radius, nearby[ends].min()))

    groups = root
    while (groups != groups[groups]).any():
        groups = groups[groups]
    seeded = np.zeros(count + 1, dtype=bool)
    seeded[groups[labels[pieces & (response >= high)]]] = True
    total_pixels = np.bincount(groups, weights=sizes, minlength=count + 1)
    keep = seeded & (total_pixels >= min_pixels)
    kept = pieces & keep[groups[labels]]
    for label, path, radius, value in bridges:
        if keep[groups[label]]:
            mask = _bridge(response.shape, path, radius)
            kept |= mask
            display[mask] = np.maximum(display[mask], value)
    return kept, display


def vessel_map(response, guide=None):
    """Connected vessels in white over the dimmed remaining response."""
    kept, display = connected_vessels(response, guide)
    image = VESSEL_MAP["background"] * response
    low, floor = VESSEL_MAP["low"], VESSEL_MAP["floor"]
    level = np.clip((display[kept] - low) / (1 - low), 0, 1) ** VESSEL_MAP["gamma"]
    image[kept] = floor + (1 - floor) * level
    return _gray_image(np.clip(image, 0, 1))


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


def _geometry_overlay(background, geometry):
    overlay = np.array(background.convert("RGB"))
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
    return overlay


def review_panel(f6, geometry, *, guided=False):
    """Show raw f6, cleanup, the highlighted vessel map, and the combined overlay.

    ``guided`` bridges map gaps along relative-contrast dark valleys.
    """
    cleaned = _gray_image(geometry.cleaned)
    guide = darkness(relative_detail(geometry)) if guided else None
    response = vessel_map(geometry.vessel_response, guide)
    overlay = _geometry_overlay(cleaned, geometry)
    for image in (cleaned, response):
        _marker(ImageDraw.Draw(image), geometry.goal_xy, GOAL_COLOR, 8)

    angle = geometry.angle_degrees
    angle_text = "Angle unavailable" if angle is None else f"Angle {angle:.1f}°"
    side = f"{angle_text} | Cyan wire and tip | Green route | Pink goal | Gold snap gaps"
    captions = ("Native f6", "Cleaned f6 | Pink target from goal_xy",
                "Vessel map | White: connected Frangi vessels | Dim gray: weak or isolated response", side)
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


def relative_detail(geometry):
    """Log-intensity detail in local-texture units, as numpy; vessels negative, 0 if ignored."""
    with torch.inference_mode(), torch_ops.exact_float32():
        detail = relative_contrast(torch.from_numpy(geometry.cleaned)[None, None],
                                   torch.from_numpy(geometry.ignored)[None, None])[0, 0].numpy()
    return np.where(geometry.ignored, 0, detail)


def darkness(detail):
    """0-1 gap guide: how much darker than its surroundings each pixel is."""
    smooth = ndimage.gaussian_filter(detail, DARKNESS["blur"], mode="nearest")
    return np.clip(-smooth / DARKNESS["full"], 0, 1)


def contrast_view(detail):
    """Relative contrast in X-ray polarity: vessels dark, one texture unit per 0.1."""
    return _gray_image(np.clip(0.5 + 0.1 * detail, 0, 1))


def comparison_panel(f6, frangi, contrast):
    """Inputs on top; global-c Frangi and local-contrast maps and routes below."""
    detail = relative_detail(contrast)
    guides = {"Frangi": None, "Local contrast": darkness(detail)}
    images = [("Native f6", f6), ("Cleaned f6 | Pink target from goal_xy", _gray_image(frangi.cleaned)),
              ("Relative contrast | Darker than local surroundings", contrast_view(detail)),
              ("Local-contrast response | Brighter means stronger", _gray_image(contrast.vessel_response))]
    for name, geometry in (("Frangi", frangi), ("Local contrast", contrast)):
        angle = geometry.angle_degrees
        angle_text = "angle unavailable" if angle is None else f"angle {angle:.1f}°"
        caption = "White: connected vessels" + (" | Gaps follow dark valleys" if guides[name] is not None else "")
        images += [(f"{name} vessel map | {caption}", vessel_map(geometry.vessel_response, guides[name])),
                   (f"{name} route | {angle_text}", _geometry_overlay(_gray_image(geometry.cleaned), geometry))]
    for _, image in images[1:]:
        _marker(ImageDraw.Draw(image), frangi.goal_xy, GOAL_COLOR, 8)
    flags = [f"{name}: {flag}" for name, geometry in (("Frangi", frangi), ("Local contrast", contrast))
             for flag in geometry.flags] or ["No automatic flags. Check the overlays visually."]
    width, height = f6.size
    title_height = 32
    font = ImageFont.load_default(size=16)
    panel = Image.new("RGB", (4 * width, 2 * (height + title_height) + 25 * len(flags)), "#181818")
    draw = ImageDraw.Draw(panel)
    for index, (caption, image) in enumerate(images):
        left = index % 4 * width
        top = index // 4 * (height + title_height)
        panel.paste(image.convert("RGB"), (left, top + title_height))
        draw.text((left + 8, top + 7), caption, fill="white", font=font)
    for index, flag in enumerate(flags):
        draw.text((8, 2 * (height + title_height) + 25 * index + 3), flag, fill=CONNECTOR_COLOR, font=font)
    return panel


def _wire_overlay(clean, goal, mask, tip, direction, catheter=None, anchor=None, path=()):
    overlay = np.array(_gray_image(clean))
    if catheter is not None:
        overlay[catheter] = (0.55 * overlay[catheter] + 0.45 * np.array((255, 155, 40))).astype(np.uint8)
    overlay[mask] = (57, 216, 255)
    image = Image.fromarray(overlay)
    draw = ImageDraw.Draw(image)
    if len(path) > 1:
        draw.line([tuple(map(float, point)) for point in path], fill=CONNECTOR_COLOR, width=1)
    if anchor is not None:
        _marker(draw, anchor, CATHETER_COLOR, 6)
    if tip is not None:
        _marker(draw, tip, WIRE_COLOR, 7)
        if direction is not None:
            _arrow(draw, tip, direction, WIRE_COLOR)
    _marker(draw, goal, GOAL_COLOR, 8)
    return image


def anchored_panel(f6, goal):
    """Native f6, relative-contrast response, current heuristic and catheter-anchored wire.

    Returns (panel, seconds spent in the anchored detector).
    """
    clean, ignore, margin = _prepare_frame(f6)
    flags = []
    mask, tip, direction = _wire_geometry(clean, ignore, margin, flags)
    start = perf_counter()
    result = anchored_wire(clean, ignore, goal, margin=margin)
    elapsed = perf_counter() - start
    response = np.array(_gray_image(np.clip(result.response / max(result.top, 1e-6), 0, 1)))
    response[result.catheter & (response.max(axis=2) < 60)] = (90, 50, 10)
    response = Image.fromarray(response)
    _marker(ImageDraw.Draw(response), goal, GOAL_COLOR, 8)
    images = [
        ("Native f6", f6.convert("RGB")),
        ("Relative top-hat 1 - I/closing | Brown: catheter", response),
        ("Current heuristic | Cyan wire and tip", _wire_overlay(clean, goal, mask, tip, direction)),
        ("Catheter-anchored | Orange catheter and end | Gold path",
         _wire_overlay(clean, goal, result.wire_mask, result.tip_xy, result.tangent,
                       result.catheter, result.catheter_tip, result.path_xy)),
    ]
    lines = ["Current: " + ("; ".join(flags) or "no flags"), "Anchored: " + result.status]
    width, height = f6.size
    title_height = 32
    font = ImageFont.load_default(size=16)
    panel = Image.new("RGB", (4 * width, height + title_height + 25 * len(lines)), "#181818")
    draw = ImageDraw.Draw(panel)
    for index, (caption, image) in enumerate(images):
        panel.paste(image, (index * width, title_height))
        draw.text((index * width + 8, 7), caption, fill="white", font=font)
    for index, line in enumerate(lines):
        draw.text((8, height + title_height + 25 * index + 3), line, fill=CONNECTOR_COLOR, font=font)
    return panel, elapsed


def traced_panel(f6, goal):
    """Native f6, relative top-hat with both device traces, current heuristic and device-traced tip.

    Returns (panel, seconds spent following the device).
    """
    clean, ignore, margin = _prepare_frame(f6)
    flags = []
    mask, tip, direction = _wire_geometry(clean, ignore, margin, flags)
    result, elapsed = None, 0.0
    traced, status = (mask, None, None), "No thin wire candidate to follow"
    response = _gray_image(np.zeros(clean.shape))
    if tip is not None:
        start = perf_counter()
        result = follow_device(clean, ignore, margin, mask, tip)
        elapsed = perf_counter() - start
        traced = result.wire_mask, result.tip_xy, (result.tangent if result.moved else direction)
        status = result.status
        top = np.quantile(result.response[~ignore], 0.999) if (~ignore).any() else 1.0
        response = _gray_image(np.clip(result.response / max(top, 1e-6), 0, 1))
    traced_image = _wire_overlay(clean, goal, *traced)
    if result is not None:
        for image in (response, traced_image):
            draw = ImageDraw.Draw(image)
            for path, reached in zip(result.paths, result.reached):
                if len(path) > 1:
                    draw.line([tuple(map(float, point)) for point in path], fill=CONNECTOR_COLOR, width=2)
                if reached:
                    _marker(draw, path[-1], CATHETER_COLOR, 6)
    _marker(ImageDraw.Draw(response), goal, GOAL_COLOR, 8)
    images = [
        ("Native f6", f6.convert("RGB")),
        ("Relative top-hat 1 - I/closing | Gold: device traces, orange: border end", response),
        ("Current heuristic | Cyan wire and tip", _wire_overlay(clean, goal, mask, tip, direction)),
        ("Device-traced | Cyan wire and tip | Gold traces", traced_image),
    ]
    lines = ["Current: " + ("; ".join(flags) or "no flags"), "Traced: " + status]
    width, height = f6.size
    title_height = 32
    font = ImageFont.load_default(size=16)
    panel = Image.new("RGB", (4 * width, height + title_height + 25 * len(lines)), "#181818")
    draw = ImageDraw.Draw(panel)
    for index, (caption, image) in enumerate(images):
        panel.paste(image, (index * width, title_height))
        draw.text((index * width + 8, 7), caption, fill="white", font=font)
    for index, line in enumerate(lines):
        draw.text((8, height + title_height + 25 * index + 3), line, fill=CONNECTOR_COLOR, font=font)
    return panel, elapsed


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


def _mask_name(dataset, position):
    return f"case_{dataset.records[dataset.indices[position]]['case_id']}"


def _mask_stems(dataset, position, count):
    stem = _mask_name(dataset, position)
    return tuple(f"{stem}_f{number}" for number in range(7 - count, 6)) + (stem,)


def _read_frames(dataset, position, count):
    if count == 1:
        frame, goal = dataset.read_latest(position)
        return (frame,), goal
    return dataset.read_recent(position, count)


def _predict_masks(dataset, positions, model_folder, output, count):
    print(f"Preparing nnU-Net channels for {len(positions) * count} training frames.", flush=True)
    with tempfile.TemporaryDirectory(prefix="waldo-nnunet-input-", dir=output.parent) as temporary:
        inputs = Path(temporary)
        static = fit_static_mask(dataset)
        for position in positions:
            frames, _ = _read_frames(dataset, position, count)
            for frame, stem in zip(frames, _mask_stems(dataset, position, count)):
                write_image_channels(frame, static, inputs, stem, extra_tophat=True)
        print("Running Dataset 503 fold-0 inference.", flush=True)
        subprocess.run([
            "nnUNetv2_predict_from_modelfolder", "-i", str(inputs), "-o", str(output),
            "-m", str(model_folder), "-f", "0", "-chk", "checkpoint_best.pth",
        ], check=True)


def _mask_panel(frame, goal, mask, geometry=None):
    width, height = frame.size
    images = [("Native f6", frame)]
    if geometry is not None:
        images.append(("Current heuristic | Wire, tip and vessel route",
                       _geometry_overlay(frame, geometry)))
    overlay = np.array(frame.convert("RGB"))
    overlay[mask] = (57, 216, 255)
    learned = Image.fromarray(overlay)
    _marker(ImageDraw.Draw(learned), goal, GOAL_COLOR, 8)
    label = "nnU-Net | Cyan wire mask | Pink goal" if mask.any() else "nnU-Net | Empty wire mask"
    images.append((label, learned))
    panel = Image.new("RGB", (len(images) * width, height + 32), "#181818")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=16)
    for column, (caption, image) in enumerate(images):
        panel.paste(image, (column * width, 32))
        draw.text((column * width + 8, 7), caption, fill="white", font=font)
    return panel


def _temporal_panel(frames, goal, detectors, cleaned=None):
    width, height = frames[-1].size
    row_height = height + 32
    compact = len(detectors) >= 3
    size = (len(detectors) * width, 2 * row_height) if compact else (
        (len(frames) + 2) * width, len(detectors) * row_height)
    panel = Image.new("RGB", size, "#181818")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=16)
    if compact:
        for col, frame in enumerate(frames):
            panel.paste(frame, (col * width, 32))
            draw.text((col * width + 8, 7), f"Original f{7-len(frames)+col}", fill="white", font=font)
    for row, (name, track) in enumerate(detectors):
        panels = []
        for number, (frame, candidates, selected) in enumerate(
            zip(frames, track.candidates, track.selected), start=7 - len(frames)
        ):
            if compact and number != 6:
                continue
            base = frame.convert("RGB") if cleaned is None else _gray_image(cleaned[number - (7 - len(frames))])
            overlay = np.array(base)
            overlay[candidates] = (134, 112, 177)
            overlay[selected] = (57, 216, 255)
            if number == 6 and track.recovered is not None:
                overlay[track.recovered] = (255, 155, 40)
            panels.append((f"{name} f{number} | Candidates and matched wire", Image.fromarray(overlay)))
        latest = panels[-1][1].copy()
        marks = ImageDraw.Draw(latest)
        _marker(marks, goal, GOAL_COLOR, 8)
        if track.tips is not None:
            points = [tuple(point) for point in track.tips]
            if len(points) > 1:
                marks.line(points, fill=CONNECTOR_COLOR, width=3)
            for point in points:
                _marker(marks, point, CONNECTOR_COLOR, 4)
            _marker(marks, points[-1], WIRE_COLOR, 7)
            if track.tangent is not None:
                _arrow(marks, points[-1], track.tangent, WIRE_COLOR)
        label = name if cleaned is None else name + " (cleaned f6)"
        panels.append((label + " | " + track.status, latest))
        if compact:
            panel.paste(latest, (row * width, row_height + 32))
            draw.text((row * width + 8, row_height + 7), panels[-1][0], fill="white", font=font)
            continue
        support = np.array(frames[-1].convert("RGB"))
        support[track.support == 1] = (134, 112, 177)
        support[track.support >= 2] = (57, 216, 255)
        panels.append(("Prior detector support | One or two frames", Image.fromarray(support)))
        for column, (caption, image) in enumerate(panels):
            x, y = column * width, row * row_height
            panel.paste(image, (x, y + 32))
            draw.text((x + 8, y + 7), caption, fill="white", font=font)
    return panel


def _read_masks(directory, stems, frames):
    masks = []
    for stem, frame in zip(stems, frames):
        with Image.open(directory / f"{stem}.png") as image:
            if image.size != frame.size:
                raise ValueError("Mask and frame dimensions differ")
            masks.append(np.asarray(image.convert("L")) > 0)
    return tuple(masks)


def _render_case(dataset, args, mask_dir, output, position):
    frames, goal = _read_frames(dataset, position, args.frames)
    masks = None
    if mask_dir:
        try:
            masks = _read_masks(mask_dir, _mask_stems(dataset, position, args.frames), frames)
        except ValueError as exc:
            raise ValueError(f"Training position {position + 1}: {exc}") from exc
    start = perf_counter()
    frame = frames[-1]
    elapsed = None
    if args.wire_detector == "anchored":
        panel, elapsed = anchored_panel(frame, goal)
    elif args.wire_detector == "traced":
        panel, elapsed = traced_panel(frame, goal)
    elif args.frames > 1:
        detectors = []
        if args.wire_mode != "nnunet":
            stages = [wire_stage(image) for image in frames]
            if args.layers in ("baseline", "compare"):
                detectors.append(("Baseline", track_wire(
                    tuple(s["thin"] for s in stages), tuple(s["response"] for s in stages))))
            if args.layers != "baseline":
                appearance = layered_wire(stages, recover=False)
                if args.layers != "combined":
                    detectors.append(("Appearance", appearance))
                if args.layers != "appearance":
                    detectors.append(("Combined", recover_tip(appearance, stages[-1])))
        if masks is not None:
            detectors.append(("nnU-Net", track_wire(masks, masks)))
        elapsed = perf_counter() - start
        cleaned = None if args.wire_mode == "nnunet" else [s["clean"] for s in stages]
        panel = _temporal_panel(frames, goal, detectors, cleaned)
    elif masks is not None:
        vessels = "contrast" if args.vessels == "contrast" else "frangi"
        geometry = (analyze_frame(frame, goal, device=args.device, vessels=vessels)
                    if args.wire_mode == "compare" else None)
        panel = _mask_panel(frame, goal, masks[0], geometry)
    elif args.vessels == "compare":
        panel = comparison_panel(frame, *(analyze_frame(frame, goal, device=args.device, vessels=name)
                                          for name in ("frangi", "contrast")))
    else:
        panel = review_panel(frame, analyze_frame(frame, goal, device=args.device, vessels=args.vessels),
                             guided=args.vessels == "contrast")
    panel.save(output / f"train-{position + 1:03d}.png", compress_level=1)
    return elapsed


def _report(results, total):
    times = []
    for completed, elapsed in enumerate(results, 1):
        if elapsed is not None:
            times.append(elapsed)
        if completed % 25 == 0:
            print(f"Rendered {completed}/{total} panels.", flush=True)
    if times:
        median, p95 = np.percentile(times, [50, 95])
        print(f"Wire processing excluding I/O, inference and rendering: median {median:.3f}s, p95 {p95:.3f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--count", type=int, default=6,
                           help="One case per distinct training episode (default: 6)")
    selection.add_argument("--all-training", action="store_true",
                           help="One panel per training case in split order")
    selection.add_argument("--positions", type=int, nargs="+",
                           help="One-based training positions, as numbered in train-NNN.png")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Frangi filter device")
    parser.add_argument("--vessels", choices=("frangi", "contrast", "compare"), default="compare",
                        help="Single-frame vessel filter: global-c Frangi, local contrast, or both side by side")
    parser.add_argument("--wire-mode", choices=("heuristic", "nnunet", "compare"), default="heuristic")
    parser.add_argument("--frames", type=int, choices=(1, 2, 3), default=1,
                        help="Use the latest one, two or three history frames")
    parser.add_argument("--wire-detector", choices=("heuristic", "anchored", "traced"), default="heuristic",
                        help="anchored or traced: compare the current f6 wire with that detector")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--layers", choices=("baseline", "appearance", "combined", "compare"),
                        default="baseline", help="Temporal heuristic variants")
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument("--nnunet-masks", type=Path, help="Existing native-resolution case_<id>.png predictions")
    masks.add_argument("--nnunet-model", type=Path, help="Dataset 503 trained model folder containing fold_0")
    args = parser.parse_args()
    if args.layers != "baseline" and (args.frames == 1 or args.wire_mode == "nnunet"):
        parser.error("--layers requires temporal heuristic frames")
    if args.wire_detector != "heuristic" and (args.frames > 1 or args.wire_mode != "heuristic"):
        parser.error(f"--wire-detector {args.wire_detector} is a single-frame review without nnU-Net masks")
    if args.workers < 1 or (args.workers > 1 and args.frames == 1 and args.wire_detector == "heuristic"):
        parser.error("Use positive workers, and temporal frames or the anchored or traced detector for parallel rendering")
    if args.count < 1:
        parser.error("--count must be positive")
    uses_masks = args.wire_mode != "heuristic"
    if uses_masks != bool(args.nnunet_masks or args.nnunet_model):
        parser.error("Provide --nnunet-masks or --nnunet-model for nnunet and compare modes only")
    if args.nnunet_model and not (args.nnunet_model / "fold_0" / "checkpoint_best.pth").is_file():
        parser.error("--nnunet-model must contain an accessible fold_0/checkpoint_best.pth")
    if args.nnunet_model and not shutil.which("nnUNetv2_predict_from_modelfolder"):
        parser.error("Activate the existing nnU-Net environment before running checkpoint inference")
    scratch_path = os.environ.get("PSCRATCH")
    if not scratch_path:
        parser.error("PSCRATCH must point to your Perlmutter scratch directory")
    scratch = Path(scratch_path)
    data_root = args.data_dir or scratch / "CS5470_FinalProject" / "shorthorizon2"
    dataset = GuidewireDataset(data_root, split_position=0, partition="train")
    if args.positions:
        invalid = [number for number in args.positions if not 1 <= number <= len(dataset)]
        if invalid:
            parser.error(f"--positions must lie in 1-{len(dataset)}: {invalid}")
        positions = sorted({number - 1 for number in args.positions})
    elif args.all_training:
        positions = range(len(dataset))
    else:
        positions = _sample_positions(dataset, args.count)
    output = Path(tempfile.mkdtemp(prefix="waldo-single-frame-", dir=scratch))
    print(f"Review panels on Perlmutter: {output}", flush=True)
    mask_dir = args.nnunet_masks
    if args.nnunet_model:
        mask_dir = output / "nnunet-masks"
        _predict_masks(dataset, positions, args.nnunet_model, mask_dir, args.frames)
    if mask_dir:
        missing = sum(not (mask_dir / f"{stem}.png").is_file()
                      for pos in positions for stem in _mask_stems(dataset, pos, args.frames))
        if missing:
            parser.error(f"Missing {missing}/{len(positions) * args.frames} requested masks in {mask_dir}")
    render = partial(_render_case, dataset, args, mask_dir, output)
    if args.workers == 1:
        _report(map(render, positions), len(positions))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            _report(pool.map(render, positions), len(positions))
    print(f"Wrote {len(positions)} split-0 training panels.", flush=True)


if __name__ == "__main__":
    main()
