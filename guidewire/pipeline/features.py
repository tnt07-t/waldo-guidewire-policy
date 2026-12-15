"""Shared crop, geometry, and metadata features for the detector comparison."""

import numpy as np

from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.geometry.descriptors import SERIES, case_geometry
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


def transformer_series(case, history_masks, *, static_mask=None, device="cpu"):
    """Geometry-transformer series from the selected detector's history masks."""
    import torch

    goal = case["goal_raw"]
    masks = case_wire_masks(history_masks, (goal.height, goal.width))
    geometry = case_geometry(
        [goal, *case["history"]],
        case["goal_xy"],
        case["depth_relative_mm"],
        case["history_offsets_s"],
        static_mask=static_mask,
        device=device,
        wire_masks=masks,
    )
    series = torch.from_numpy(geometry["series"]).unsqueeze(0)
    derived = series_features(series, "full")[0, 12:].numpy()
    if derived.shape != (11,) or not np.isfinite(derived).all():
        raise ValueError("Geometry-transformer series features are incomplete")
    return geometry, derived.astype(np.float64)


def case_geometry_features(case, detection, *, history_masks, static_mask=None, device="cpu"):
    geometry = geometry_from_detection(
        case["history"][-1], case["goal_xy"], detection, device=device
    )
    _transformer, series = transformer_series(
        case, history_masks, static_mask=static_mask, device=device
    )
    vector = np.concatenate([geometry_vector(geometry), series])
    if vector.shape != (len(GEOMETRY_NAMES),):
        raise ValueError("Combined geometry feature vector is incomplete")
    return geometry, vector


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
