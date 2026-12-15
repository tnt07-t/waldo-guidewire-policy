"""Shared crop, geometry, and metadata features for the detector comparison."""

from concurrent.futures import Future
import threading
import time

import numpy as np

from guidewire.data.preprocessing import DINOv2Preprocessor, check_history
from guidewire.geometry.descriptors import SERIES, case_geometry, case_series
from guidewire.geometry.model import series_features
from guidewire.pipeline.detect import case_wire_masks, geometry_from_detection


BASE_GEOMETRY_NAMES = (
    "missing_tip",
    "tip_x",
    "tip_y",
    "centroid_x",
    "centroid_y",
    "centroid_found",
    "mask_area",
    "tip_goal_dx",
    "tip_goal_dy",
    "centroid_goal_dx",
    "centroid_goal_dy",
    "route_found",
    "route_length",
    "angle_degrees",
    "angle_missing",
)
SERIES_GEOMETRY_NAMES = tuple(f"series_{name}" for name in (
    "route_latest", "wire_goal_latest", "route_gained", "route_last_gained",
    "wire_goal_gained", "depth_advance", "depth_last_advance",
    "route_per_mm", "route_last_per_mm", "on_vessel_latest", "wire_found_mean",
))
GEOMETRY_NAMES = BASE_GEOMETRY_NAMES + SERIES_GEOMETRY_NAMES
METADATA_NAMES = tuple(f"depth_{i}" for i in range(6)) + tuple(f"time_{i}" for i in range(6))


def build_crop_preprocessor(train_dataset, device="cpu", *, wire_detector="heuristic",
                            wire_mask_provider=None):
    """Wire-localized 512 crop, then the existing 518 RGB preparation.

    ``heuristic`` keeps the notebook 08 recurring-piece crop. ``nnunet`` places
    the same crop from the supplied nnU-Net mask.
    """
    prepare = DINOv2Preprocessor(
        size=518, wire_localization=True, crop_size=512, filter_device=device,
        wire_detector=wire_detector, wire_mask_provider=wire_mask_provider,
    )
    prepare.fit_static_mask(train_dataset)
    return prepare


def nnunet_crop_preprocessor(train_dataset, latest_masks, device="cpu"):
    """Crop preprocessor whose wire box follows each case's newest nnU-Net mask."""
    from guidewire.pipeline.nnunet_infer import case_stem

    def provider(_history, case_id):
        return latest_masks[case_stem(case_id)]

    return build_crop_preprocessor(
        train_dataset, device=device, wire_detector="nnunet", wire_mask_provider=provider
    )


def metadata_vector(case):
    return np.asarray(case["depth_relative_mm"] + case["history_offsets_s"], dtype=np.float64)


def geometry_vector(geometry):
    width, height = geometry["frame_size"]
    scale = np.array([max(width - 1, 1), max(height - 1, 1)], dtype=np.float64)
    goal = np.asarray(geometry["goal_xy"], dtype=np.float64)
    tip = np.asarray(geometry["resolved_xy"], dtype=np.float64)
    if geometry["centroid_xy"] is None:
        centroid = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        centroid_found = 0.0
    else:
        centroid = np.asarray(geometry["centroid_xy"], dtype=np.float64)
        centroid_found = 1.0
    angle = geometry["angle_degrees"]
    values = np.array([
        float(geometry["missing_tip"]),
        *(tip / scale),
        *(centroid / scale),
        centroid_found,
        float(geometry["mask_area"]),
        *((tip - goal) / scale),
        *((centroid - goal) / scale),
        float(geometry["route_found"]),
        float(geometry["route_length"]) / float(np.hypot(width, height)),
        0.0 if angle is None else float(angle) / 180.0,
        float(angle is None),
    ], dtype=np.float64)
    if values.shape != (len(BASE_GEOMETRY_NAMES),) or not np.isfinite(values).all():
        raise ValueError("Geometry feature vector is incomplete")
    return values


def derived_series(series):
    """The route quantities ``series_features`` derives from one case's [6, 6] frame series."""
    import torch

    derived = series_features(torch.from_numpy(series).unsqueeze(0), "full")[0, 12:].numpy()
    if derived.shape != (11,) or not np.isfinite(derived).all():
        raise ValueError("Geometry-transformer series features are incomplete")
    return derived.astype(np.float64)


def transformer_series(case, history_masks, *, static_mask=None, device="cpu"):
    """Derived geometry-transformer series from the selected detector's history masks."""
    goal = case["goal_raw"]
    masks = case_wire_masks(history_masks, (goal.height, goal.width))
    return derived_series(case_series(
        [goal, *case["history"]],
        case["goal_xy"],
        case["depth_relative_mm"],
        case["history_offsets_s"],
        static_mask=static_mask,
        device=device,
        wire_masks=masks,
    ))


def _combined_vector(geometry, series):
    vector = np.concatenate([geometry_vector(geometry), series])
    if vector.shape != (len(GEOMETRY_NAMES),):
        raise ValueError("Combined geometry feature vector is incomplete")
    return vector


def case_geometry_features(case, detection, *, history_masks, static_mask=None, device="cpu"):
    geometry = geometry_from_detection(
        case["history"][-1], case["goal_xy"], detection, device=device
    )
    series = transformer_series(case, history_masks, static_mask=static_mask, device=device)
    return geometry, _combined_vector(geometry, series)


class StageClock:
    """Wall milliseconds per named stage of ``decision_features``.

    The device is drained at every stage boundary, so queued GPU work is
    charged to the stage that issued it. That waiting makes a clocked run a
    little slower than an unclocked one.
    """

    def __init__(self, device):
        self.device = str(device)
        self.stages = {}
        self._last = None

    def _now(self):
        import torch

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    def start(self):
        self._last = self._now()

    def lap(self, name):
        now = self._now()
        self.stages[name] = self.stages.get(name, 0.0) + (now - self._last) * 1000.0
        self._last = now


class StageTimeline:
    """When each named stage of an overlapped ``decision_features`` finished, in ms after ``start``.

    Unlike ``StageClock`` it leaves the stages overlapped and drains the
    device only at ``start``, so it times the decision as it really runs.
    ``wire_filters`` and ``vessels`` end on a copy to the host, so they are
    stamped once their device work is done; ``refill`` once its last read of
    the device returns, and every host stage when it returns.
    """

    overlaps = True

    def __init__(self, device):
        self.device = str(device)
        self.stages = {}
        self._start = None
        self._lock = threading.Lock()

    def start(self):
        import torch

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self._start = time.perf_counter()

    def lap(self, name):
        now = (time.perf_counter() - self._start) * 1000.0
        with self._lock:
            self.stages[name] = now


def _run_now(function, *arguments):
    """``Executor.submit`` on the calling thread: the returned future is finished."""
    future = Future()
    try:
        future.set_result(function(*arguments))
    except Exception as error:
        future.set_exception(error)
    return future


def _settle(future, function):
    """Give ``future`` the result of ``function()``, or its error, so nothing waits on it for ever."""
    try:
        future.set_result(function())
    except BaseException as error:
        future.set_exception(error)
        raise


def decision_features(case, prepare, encoder, device="cpu", *, wire_detector=None, clock=None):
    """Everything one decision reads from a raw case, with each shared stage computed once.

    Returns ``goal`` and ``latest`` crop embeddings, the geometry ``vector``,
    the single-frame ``geometry`` and the ``detection``. They are what
    heuristic detection, ``case_geometry_features`` and ``encode_crop_case``
    return when called one after another, float rounding aside: those calls
    scan and refill the history frames three times, the newest frame a fourth
    time and filter its vessels twice. Here every frame is scanned once, all
    of them are refilled and vessel-filtered in one batch on ``device``, and
    the wire stages serve the detection, the history masks and the crop box.

    ``wire_detector(case)`` returns ``(detection, history_masks)`` from another
    detector (nnU-Net); the wire stages then only place the crop.

    The host stages overlap the device ones on ``stage_pool`` threads, each
    starting as soon as what it reads exists. The wire pieces are extracted
    while their response comes off the device and the vessels are filtered.
    The crop, the history masks and the single-frame route start once the
    wire piece is chosen, and the along-vessel search from the goal once the
    vessels are filtered, whichever comes first. Every stage computes what it
    does on its own, so the features do not depend on the overlap. ``clock``
    is a started ``StageClock``; a clocked decision runs its stages one after
    another, so each stage's time is its own and their sum exceeds an
    unclocked decision. A started ``StageTimeline`` keeps them overlapped.
    """
    import torch

    from guidewire.data import wire_localization as wire
    from guidewire.data.batch_preparation import prepare_images, scan_frames, stage_pool, worker_pool
    from guidewire.data.image_filters import torch_ops, vessel_enhancement
    from guidewire.diagnostics.single_frame_geometry import _fixed_overlays
    from guidewire.geometry import descriptors
    from guidewire.geometry.descriptors import mask_maps, route_series
    from guidewire.pipeline.detect import heuristic_detection, heuristic_history_masks

    def lap(name):
        if clock is not None:
            clock.lap(name)

    # Clocked stages run one after another; a timeline leaves them overlapped.
    in_turn = clock is not None and not getattr(clock, "overlaps", False)
    start = _run_now if in_turn else stage_pool().submit
    check_history(case)
    history, goal_raw = case["history"], case["goal_raw"]
    depths = case["depth_relative_mm"]
    frames = [goal_raw, *history]
    if len({frame.size for frame in frames}) != 1:
        raise ValueError("All frames of a case must share one size")
    pool = worker_pool()

    def crop_pixels(chosen):
        if getattr(prepare, "wire_detector", "heuristic") == "nnunet":
            box = prepare.localize_crop_box(history, depths, case.get("case_id"))
        else:
            box = wire.chosen_crop_box(chosen, crop_size=prepare.crop_size) if prepare.wire_localization else None
        images = prepare.filter_images([case["goal"], history[-1]])
        if torch.device(device).type != "cpu":
            # Cropped on the host, resized and normalized on the device with Pillow's arithmetic.
            pixels = prepare_images(prepare, images, [box] * len(images), device=device)
        else:
            if box is not None:
                images = [image.crop(box) for image in images]
            pixels = torch.stack(list(pool.map(lambda image: prepare.prepare_image(image)["tensor"], images)))
        lap("crop_resize")
        return pixels

    def history_masks(stages):
        masks = heuristic_history_masks(history, stages=stages, pool=pool)
        lap("history_masks")
        return masks

    def wire_pieces(codes, crests, responses):
        # On a GPU the pieces and their recurrence are found there, else on the host with scipy.
        stages = wire.coded_stages(codes, crests, faint=False, pool=pool, lap=lambda: lap("wire_pieces"))
        lap("wire_recurrence")
        # The crop centers on the heuristic wire piece whichever detector steers the geometry.
        chosen = wire.select_wire(wire.response_stages(stages, responses.result()), depths)
        detection = heuristic_detection(history, depths, chosen=chosen) if wire_detector is None else None
        lap("detection")
        # Image filters and another detector set the device's float mode themselves, so they wait
        # for the vessel filters on the calling thread.
        crop = None if prepare.image_filters else start(crop_pixels, chosen)
        return chosen, crop, detection, None if detection is None else start(history_masks, stages)

    def goal_route():
        found = descriptors.goal_route(vessel, case["goal_xy"])
        lap("goal_route")
        return found

    with torch.inference_mode(), torch_ops.exact_float32():
        # Frames: goal, f1 to f6, then f6 again under the route mask. The single-frame route masks
        # the newest frame by the hand-marked boxes, not the fitted overlays.
        levels, ignore, _host_ignore = scan_frames(
            frames, [prepare.static_mask, _fixed_overlays(history[-1].size)],
            [(frame, 0) for frame in range(7)] + [(6, 1)], device, pool)
        # The route reads its mask and response on the device, where it is searched.
        route_ignore = ignore[7, 0]
        lap("scan")
        # The 8-bit levels become floats through a numpy table, so they equal ``gray_array``.
        table = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0).to(device)
        gray = table[levels.long()][:, None]
        clean = torch_ops.smooth_fill(torch.cat((gray, gray[-1:])), ignore)
        lap("refill")
        response, codes = wire.wire_codes(clean[1:7], ignore[1:7])
        crests = wire.code_crests(codes)
        if codes.device.type == "cpu":
            crests, codes = crests.numpy(), codes.numpy()
        # The pieces need no response, so they are extracted while it comes off the device;
        # on a GPU they are found there (``wire.coded_stages``).
        responses = Future()
        if not in_turn:
            pieces = start(wire_pieces, codes, crests, responses)
        _settle(responses, lambda: response[:, 0].cpu().numpy())
        lap("wire_filters")
        if in_turn:
            pieces = start(wire_pieces, codes, crests, responses)
        response = vessel_enhancement.cleaned_vesselness(clean, ignore)
        vessel = vessel_enhancement.levels(response[:7]).float() / 255
        route_response = response[7, 0]
        lap("vessels")

    # The search from the goal reads the vessels alone, so it does not wait for the wire.
    route = start(goal_route)
    chosen, crop, detection, masks = pieces.result()
    end_distances = chosen["end_distances"]
    if detection is None:
        detection, found = wire_detector(case)
        masks, end_distances = _run_now(lambda: found), None
        lap("detection")

    def route_geometry():
        geometry = geometry_from_detection(history[-1], case["goal_xy"], detection, device=device,
                                           vessel=(route_ignore, route_response), end_distances=end_distances,
                                           pool=pool)
        lap("route")
        return geometry

    def wire_series():
        # What the series reads of the wire alone, while the search from the goal is still running.
        wire_maps, recurring = mask_maps(case_wire_masks(masks.result(), (goal_raw.height, goal_raw.width)),
                                         tuple(vessel.shape), vessel.device)
        with torch.inference_mode():
            parts = descriptors.wire_series(wire_maps, vessel.amax(0), recurring,
                                            np.asarray(case["goal_xy"], dtype=np.float64))
        lap("wire_series")
        return wire_maps, recurring, parts

    geometry, wire_parts = start(route_geometry), start(wire_series)
    pixels = crop_pixels(chosen) if crop is None else crop.result()
    with torch.inference_mode():
        goal, latest = encoder(pixels.to(device)).cpu().numpy()
    lap("encoder")
    wire_maps, recurring, parts = wire_parts.result()
    series = derived_series(route_series(wire_maps, vessel, recurring, case["goal_xy"], depths,
                                         case["history_offsets_s"], route=route.result(), parts=parts))
    lap("series")
    geometry = geometry.result()
    vector = _combined_vector(geometry, series)
    return {"goal": goal, "latest": latest, "vector": vector, "geometry": geometry, "detection": detection}


def encode_crop_batch(cases, prepare, encoder, device):
    """``encode_crop_case`` for several cases: one batched crop pass and two encoder calls.

    ``prepare_batch`` builds the same crop boxes and model inputs as
    ``prepare_case``; batched encoder calls can differ in the last float digits.
    """
    import torch

    prepared = prepare.prepare_batch([case["goal"] for case in cases],
                                     [case["history"] for case in cases], model_history="latest",
                                     case_ids=[case.get("case_id") for case in cases])
    with torch.inference_mode():
        goal = encoder(prepared["goal"].to(device))
        latest = encoder(prepared["history"][:, -1].to(device))
    return goal.cpu().numpy(), latest.cpu().numpy()


def encode_crop_case(case, prepare, encoder, device):
    """Frozen latest-frame and goal embeddings after the shared wire crop."""
    import torch

    prepared = prepare.prepare_case(case)
    with torch.inference_mode():
        goal = encoder(prepared["goal"].unsqueeze(0).to(device))[0]
        latest = encoder(prepared["history"][-1].unsqueeze(0).to(device))[0]
    return goal.cpu().numpy(), latest.cpu().numpy()

def transformer_inputs(case, history_masks, static_mask, device, *, preserve_wire_response=False):
    """Pack the selected detector's geometry tensors before visual encoding."""
    import torch

    goal = case["goal_raw"]
    masks = None if history_masks is None else case_wire_masks(history_masks, (goal.height, goal.width))
    geometry = case_geometry(
        [goal, *case["history"]],
        case["goal_xy"], case["depth_relative_mm"], case["history_offsets_s"],
        static_mask=static_mask, device=device,
        wire_masks=masks, preserve_wire_response=preserve_wire_response,
    )
    return {
        "geometry": torch.from_numpy(geometry["patch"]),
        "pair": torch.from_numpy(geometry["pair"]).half(),
        "positions": torch.from_numpy(geometry["positions"]).long(),
        "series": torch.from_numpy(geometry["series"]),
    }
