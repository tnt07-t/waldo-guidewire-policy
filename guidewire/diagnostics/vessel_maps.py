"""Fixed-tip 2D vessel comparisons. All history comes from the same case."""

import numpy as np
from scipy import ndimage, signal
import torch

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops
from guidewire.data.image_filters.background_flattening import SIGMA
from guidewire.data.image_filters.vessel_enhancement import cleaned_vesselness
from guidewire.diagnostics import frame_structures as fs
from guidewire.diagnostics import single_frame_geometry as geo
from guidewire.diagnostics.temporal_wire import layered_wire, track_wire


SETTINGS = {
    "frangi_sigmas_px": fs.VESSEL_SIGMAS, "background_sigma_px": SIGMA,
    "thin_line_window_px": 7, "thin_line_attenuation": .7,
    "history_rank_threshold": .15, "history_max_shift_px": 16,
    "history_min_correlation": .55, "history_min_peak_margin": .05,
    "history_fusion_weight": .75, "history_min_current_response": .08,
    "history_neighbor_radius_px": 5,
}


def rank_history(prepared):
    """Notebook 10 area measure, with shared sensitivity estimated within this case."""
    frames, scales = [], []
    for clean, ignored, _ in prepared:
        small = fs.block_reduce(clean, 2, np.mean)
        valid = ~fs.block_reduce(ignored, 2, np.any)
        eigen = [fs.hessian_eigenvalues(small, s / 2) for s in fs.VESSEL_SIGMAS]
        frames.append((eigen, valid))
        scales.append(fs.hessian_scale(eigen, valid))
    c = float(np.median(scales))
    return [float(np.mean(fs.vesselness(e, c=c)[valid] >= .15)) if valid.any() else 0.
            for e, valid in frames]


def _texture(clean, ignored, _):
    # Use broad background landmarks to reduce sensitivity to the moving wire.
    band = wire.gaussian(clean, 3) - wire.gaussian(clean, 18)
    band[wire.dilate(ignored, 6)] = 0
    return fs.block_reduce(band, 2, np.mean)


def alignment(reference, earlier):
    """Accept a small translation only with strong, unambiguous correlation."""
    norm = np.linalg.norm(reference) * np.linalg.norm(earlier)
    if norm < 1e-6:
        return None
    scores = signal.correlate(reference, earlier, mode="full", method="fft") / norm
    peak = np.unravel_index(scores.argmax(), scores.shape)
    offset = 2 * (np.array(peak) - np.array(earlier.shape) + 1)
    best = scores[peak]
    if np.max(np.abs(offset)) > 16 or best < .55:
        return None
    y, x = peak
    scores[max(y-4, 0):y+5, max(x-4, 0):x+5] = -1
    return tuple(map(int, offset)) if best - scores.max() >= .05 else None


def fuse(current, prior, shift, ignored, prior_ignored):
    """Keep f6 evidence. Only reinforce weak ridges or short gaps with nearby support."""
    moved = ndimage.shift(prior, shift, order=0, cval=0)
    invalid = ndimage.shift(prior_ignored, shift, order=0, cval=True) | ignored
    nearby = ndimage.maximum_filter(np.where(invalid, 0, current), size=11)
    usable = ~invalid & ((current >= .08) | (nearby >= geo.VESSEL_MIN))
    return np.where(usable, np.maximum(current, .75 * moved), current)


def response(clean, ignored, device="cpu"):
    with torch.inference_mode(), torch_ops.exact_float32():
        return cleaned_vesselness(torch.as_tensor(clean, device=device)[None, None],
                                  torch.as_tensor(ignored, device=device)[None, None])[0, 0].cpu().numpy()


def _flatten(clean):
    # Keep filled pixels smooth through the Hessian computation. Mask afterwards.
    return np.clip(.5 * clean / np.maximum(wire.gaussian(clean, SIGMA), 1e-3), 0, 1)


def _fade(flat, ignored):
    return np.minimum(1, flat + .7 * wire.wire_response(flat, ignored, window=7))


def _processed(clean, ignored, device, keep_thin_lines):
    flat = _flatten(clean)
    if not keep_thin_lines:
        flat = _fade(flat, ignored)
    return response(flat, ignored, device)


def _aligned_prior(prepared):
    scores = rank_history(prepared)
    reference = _texture(*prepared[-1])
    details = {"area": scores, "frame": None, "shift_yx": None}
    for i in sorted(range(len(scores) - 1), key=lambda i: -scores[i]):
        if scores[i] <= scores[-1]:
            break
        shift = alignment(reference, _texture(*prepared[i]))
        if shift is not None:
            details.update(frame=i + 1, shift_yx=shift)
            break
    return details


def layered_map(prepared, keep_thin_lines, device="cpu"):
    """Build only the map needed by a single decision."""
    clean, ignored, _ = prepared[-1]
    current = _processed(clean, ignored, device, keep_thin_lines)
    details = _aligned_prior(prepared)
    if details["frame"] is not None:
        earlier, exclude, _ = prepared[details["frame"] - 1]
        prior = _processed(earlier, exclude, device, keep_thin_lines)
        current = fuse(current, prior, details["shift_yx"], ignored, exclude)
    return current


def _paired_responses(clean, ignored, device):
    flat = _flatten(clean)
    faded = _fade(flat, ignored)
    return response(faded, ignored, device), response(flat, ignored, device)


def layered_maps(prepared, device="cpu"):
    """Share prior selection, alignment and flattening between Fade and Keep."""
    clean, ignored, _ = prepared[-1]
    faded, keep = _paired_responses(clean, ignored, device)
    details = _aligned_prior(prepared)
    if details["frame"] is not None:
        earlier, exclude, _ = prepared[details["frame"] - 1]
        prior_faded, prior_keep = _paired_responses(earlier, exclude, device)
        shift = details["shift_yx"]
        faded = fuse(faded, prior_faded, shift, ignored, exclude)
        keep = fuse(keep, prior_keep, shift, ignored, exclude)
    return faded, keep, details


# The fixed-tip route comparison read by guidewire.diagnostics.evaluate_wire_endpoints.


def _response(clean, ignored):
    with torch.inference_mode(), torch_ops.exact_float32():
        return cleaned_vesselness(torch.from_numpy(clean)[None, None],
                                  torch.from_numpy(ignored)[None, None])[0, 0].numpy()


def _attenuated(flat, ignored):
    # Partially reverse narrow dark depressions, independent of tracked tip/mask.
    return _response(np.minimum(1, flat + .7 * wire.wire_response(flat, ignored)), ignored)


def maps(prepared):
    clean, ignored, _ = prepared[-1]
    flat = _flatten(clean)
    current = _attenuated(flat, ignored)
    result = {"Baseline": _response(clean, ignored), "Layered": current}
    scores = rank_history(prepared)
    reference = _texture(*prepared[-1])
    details = {"area": scores, "frame": None, "shift_yx": None}
    for i in sorted(range(len(scores)-1), key=lambda i: -scores[i]):
        if scores[i] <= scores[-1]:
            break
        shift = alignment(reference, _texture(*prepared[i]))
        if shift is not None:
            earlier, exclude, _ = prepared[i]
            prior = _attenuated(_flatten(earlier), exclude)
            result["Layered"] = fuse(current, prior, shift, ignored, exclude)
            details.update(frame=i+1, shift_yx=shift)
            break
    return result, details


def fixed_tip(prepared, mode):
    clean, ignored, margin = prepared[-1]
    if mode == "single":
        flags = []
        mask, tip, tangent = geo._wire_geometry(clean, ignored, margin, flags)
        return mask, tip, tangent, " | ".join(flags) or "Single frame"
    stages = []
    for image, exclude, _ in prepared[-3:]:
        stage, = wire.relative_stages([image], [exclude])
        stage["clean"] = image
        stages.append(stage)
    if mode == "baseline":
        track = track_wire(tuple(s["thin"] for s in stages), tuple(s["response"] for s in stages))
    else:
        track = layered_wire(stages, recover=mode == "combined")
    mask = track.selected[-1].copy()
    if track.recovered is not None:
        mask |= track.recovered
    tip = None if track.tips is None else tuple(map(int, track.tips[-1]))
    return mask, tip, track.tangent, track.status


def route(prepared, fixed, response, goal, bend=0):
    clean, ignored, _ = prepared[-1]
    mask, tip, tangent, status = fixed
    flags = []
    path, direction, angle = np.empty((0, 2)), None, None
    if tip is None:
        flags.append("No fixed tip")
    elif any(ignored[round(y), round(x)] for x, y in (tip, goal)):
        flags.append("Masked endpoint")
    else:
        path, direction = geo._find_route(response, ignored, tip, goal, flags, bend=bend)
        if direction is not None and tangent is not None:
            angle = geo._angle(tangent, direction)
        if len(path):
            x, y = np.rint(path).astype(int).T
            if wire.dilate(mask, 3)[y[2:9], x[2:9]].sum() >= 4:
                flags.append("Entrance follows wire")
    return geo.Geometry(clean, ignored, mask, response, goal, tip, tangent, path,
                        direction, angle, tuple(flags))
