"""Shared crop, geometry, and metadata features for the detector comparison."""

from contextlib import nullcontext

import numpy as np

from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.data.wire_localization import localize_wire_crop
from guidewire.encoders.crop import CropEncoder, encode_pair
from guidewire.encoders.vit import DINOv2Encoder
from guidewire.geometry.descriptors import GOAL_FACTOR, case_geometry, frame_maps, frame_series
from guidewire.geometry.fields import GoalField, coarse_cost
from guidewire.geometry.model import route_features
from guidewire.pipeline.detect import case_wire_masks, geometry_from_detection


ROUTE_FEATURE_NAMES = ("route_found", "route_length", "angle_degrees", "angle_missing")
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
    *ROUTE_FEATURE_NAMES,
)
SERIES_GEOMETRY_NAMES = tuple(f"series_{name}" for name in (
    "route_latest", "wire_goal_latest", "route_gained", "route_last_gained",
    "wire_goal_gained", "depth_advance", "depth_last_advance",
    "route_per_mm", "route_last_per_mm", "on_vessel_latest", "wire_found_mean",
))
GEOMETRY_NAMES = BASE_GEOMETRY_NAMES + SERIES_GEOMETRY_NAMES
METADATA_NAMES = tuple(f"depth_{i}" for i in range(6)) + tuple(f"time_{i}" for i in range(6))


def build_crop_preprocessor(train_dataset, device="cpu", *, resize_device=None):
    """Notebook-08 wire crop, then the existing 518 RGB preparation.

    ``resize_device`` prepares crops there with bitwise-equal Pillow arithmetic.
    """
    prepare = DINOv2Preprocessor(
        size=518, wire_localization=True, crop_size=512, filter_device=device,
        resize_device=resize_device,
    )
    prepare.fit_static_mask(train_dataset)
    return prepare


def metadata_vector(case):
    return np.asarray(case["depth_relative_mm"] + case["history_offsets_s"], dtype=np.float64)


def route_feature_values(route_found, route_length, angle_degrees, frame_size):
    """Encode the four latest-frame route inputs in classifier order."""
    return (
        float(route_found),
        float(route_length) / float(np.hypot(*frame_size)),
        0.0 if angle_degrees is None else float(angle_degrees) / 180.0,
        float(angle_degrees is None),
    )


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
    values = np.array([
        float(geometry["missing_tip"]),
        *(tip / scale),
        *(centroid / scale),
        centroid_found,
        float(geometry["mask_area"]),
        *((tip - goal) / scale),
        *((centroid - goal) / scale),
        *route_feature_values(geometry["route_found"], geometry["route_length"],
                              geometry["angle_degrees"], (width, height)),
    ], dtype=np.float64)
    if values.shape != (len(BASE_GEOMETRY_NAMES),) or not np.isfinite(values).all():
        raise ValueError("Geometry feature vector is incomplete")
    return values


def window_series(case, history_masks, *, static_mask=None, device="cpu"):
    """Compute the route summaries without constructing unused transformer patches."""
    import torch

    goal = case["goal_raw"]
    masks = case_wire_masks(history_masks, (goal.height, goal.width), frames=len(case["history"]))
    goal_xy = np.asarray(case["goal_xy"], dtype=np.float64)
    with torch.inference_mode():
        wire, vessel, _, recurring = frame_maps(
            [goal, *case["history"]], static_mask, device, wire_masks=masks
        )
        roadmap = vessel.amax(0)
        # Searched only as far as the wire pixels need; equal to the full field's minima.
        field = GoalField(coarse_cost(roadmap, GOAL_FACTOR), goal_xy, GOAL_FACTOR)
        series = frame_series(wire, roadmap, recurring, field, goal_xy,
                              case["depth_relative_mm"], case["history_offsets_s"])
        derived = route_features(torch.from_numpy(series).unsqueeze(0))[0].numpy()
    if derived.shape != (11,) or not np.isfinite(derived).all():
        raise ValueError("Geometry-transformer series features are incomplete")
    return derived.astype(np.float64)


def case_geometry_features(case, detection, *, history_masks, static_mask=None, device="cpu"):
    geometry = geometry_from_detection(
        case["history"][-1], case["goal_xy"], detection, device=device
    )
    series = window_series(
        case, history_masks, static_mask=static_mask, device=device
    )
    vector = np.concatenate([geometry_vector(geometry), series])
    if vector.shape != (len(GEOMETRY_NAMES),):
        raise ValueError("Combined geometry feature vector is incomplete")
    return geometry, vector


def build_crop_encoder(name, device, **speed):
    """Frozen crop encoder; ``speed`` options (see ``CropEncoder``) wrap it, none keeps it as is."""
    if name == "dinov2":
        encoder = DINOv2Encoder(device=device)
    elif name == "resnet18":
        from guidewire.encoders.cnn import FrameEncoder

        encoder = FrameEncoder().to(device).eval()
    else:
        raise ValueError(f"Unknown crop encoder: {name}")
    return CropEncoder(encoder, device, **speed) if speed else encoder


def prepare_crops(case, prepare, crop_history, *, lock=None):
    """Locate the wire and prepare the marked goal and latest image together.

    ``lock`` serializes the device work with other threads: the filters
    switch global cuDNN precision flags, and an encoder may be capturing a
    CUDA graph. Pillow crops stay outside it.
    """
    if crop_history not in (3, 4, 6) or crop_history > len(case["history"]):
        raise ValueError("Crop localization requires 3, 4 or 6 available frames")
    box, fallback = localize_wire_crop(
        case["history"][-crop_history:], case["depth_relative_mm"][-crop_history:],
        static_mask=prepare.static_mask, crop_size=prepare.crop_size,
        device=prepare.filter_device, return_fallback=True, lock=lock,
    )
    with lock or nullcontext():
        images = prepare.filter_images([case["goal"], case["history"][-1]])
    with nullcontext() if lock is None or prepare.resize_device is None else lock:
        goal, latest = prepare.prepare_crops(images, box)
    return goal, latest, box, fallback


def encode_crops(goal, latest, encoder, device):
    import torch

    with torch.inference_mode():
        goal, latest = encode_pair(encoder, goal, latest, device)
        # One download for both embeddings.
        pair = torch.stack((goal, latest)).cpu().numpy()
    return pair[0], pair[1]


def encode_crop_case(case, prepare, encoder, device, *, crop_history=6, diagnostics=False):
    goal, latest, box, fallback = prepare_crops(case, prepare, crop_history)
    pair = encode_crops(goal, latest, encoder, device)
    if diagnostics:
        x, y = case["goal_xy"]
        inside = box[0] <= x < box[2] and box[1] <= y < box[3]
        return (*pair, fallback, inside)
    return pair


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
