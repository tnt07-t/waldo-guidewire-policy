"""Device versions of the C and P1 vessel maps used for fitting and decisions.

Each step follows the CPU gallery reference in ``diagnostics.vessel_maps``
and ``single_frame_geometry._prepare_frame``. Only the cursor scan, the
small alignment correlation and routing stay on the CPU.

Fitting and single-recipe decisions call these functions with the same tensor
shapes. Cleaning, flattening, fading and filtering run on one frame at a time,
so computing fewer maps for one recipe cannot change another recipe's values.
"""

import numpy as np
import torch
import torch.nn.functional as F

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops
from guidewire.data.image_filters.background_flattening import SIGMA
from guidewire.data.image_filters.vessel_enhancement import (
    cleaned_vesselness, hessian_eigenvalues, vesselness,
)
from guidewire.diagnostics import frame_structures as fs
from guidewire.diagnostics import single_frame_geometry as geo
from guidewire.diagnostics import vessel_maps
from guidewire.pipeline import _filters


class RouteFrames:
    """Cleaned history frames on ``device`` with the manual-overlay route masks."""

    def __init__(self, frames, device):
        scans = [_filters.scan(frame, _filters._fixed(frame.size)) for frame in frames]
        levels, masks = map(np.stack, zip(*scans))
        self.ignore_np = masks
        self.device = torch.device(device)
        self.gray = torch.from_numpy(levels).to(self.device)[:, None].float() / 255
        self.ignore = torch.from_numpy(masks).to(self.device)[:, None]
        self._clean = {}

    def clean(self, index):
        """One refilled frame, [1,1,H,W]. Each frame is filled on its own."""
        index %= len(self.gray)
        if index not in self._clean:
            self._clean[index] = torch_ops.smooth_fill(self.gray[index:index+1],
                                                       self.ignore[index:index+1])
        return self._clean[index]

    def all_clean(self):
        return torch.cat([self.clean(i) for i in range(len(self.gray))])


def latest_response(frames):
    """Model C: Frangi response of the refilled f6."""
    return cleaned_vesselness(frames.clean(-1), frames.ignore[-1:])[0, 0]


def _block_mean(x):
    height, width = (size // 2 * 2 for size in x.shape[-2:])
    return F.avg_pool2d(x[..., :height, :width], 2)


def _block_any(mask):
    height, width = (size // 2 * 2 for size in mask.shape[-2:])
    return F.max_pool2d(mask[..., :height, :width].float(), 2) > 0


def _grow(mask, pixels):
    # Out-of-frame padding never wins a max, matching the reflected SciPy filter.
    return F.max_pool2d(mask.float(), 2 * pixels + 1, stride=1, padding=pixels) > 0


def rank_history(clean, ignore):
    """Share of half-resolution pixels at or above 0.15 Frangi response, one c per case."""
    small, valid = _block_mean(clean), ~_block_any(ignore)
    eigen = [hessian_eigenvalues(small, sigma / 2) for sigma in fs.VESSEL_SIGMAS]
    norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigen]).amax(0)
    largest = norm.masked_fill(~valid, 0).flatten(1).amax(1)
    c = float(np.median(0.5 * largest.cpu().numpy()))
    if not c > 0:
        return [0.] * len(clean)
    response = vesselness(eigen, c=torch.tensor(c, dtype=torch.float32, device=clean.device))
    counts = valid.flatten(1).sum(1)
    hits = ((response >= .15) & valid).flatten(1).sum(1)
    shares = torch.where(counts > 0, hits / counts.clamp_min(1), torch.zeros_like(counts, dtype=torch.float32))
    return shares.cpu().tolist()


def texture(clean, ignore):
    """Broad background landmarks at half resolution, downloaded for alignment."""
    band = torch_ops.gaussian(clean, 3) - torch_ops.gaussian(clean, 18)
    band = band.masked_fill(_grow(ignore, 6), 0)
    return _block_mean(band)[:, 0].cpu().numpy()


def aligned_prior(frames):
    """Choose the strongest earlier frame that aligns with f6, as in the gallery."""
    clean = frames.all_clean()
    scores = rank_history(clean, frames.ignore)
    bands = texture(clean, frames.ignore)
    details = {"area": scores, "frame": None, "shift_yx": None}
    for i in sorted(range(len(scores) - 1), key=lambda i: -scores[i]):
        if scores[i] <= scores[-1]:
            break
        shift = vessel_maps.alignment(bands[-1], bands[i])
        if shift is not None:
            details.update(frame=i + 1, shift_yx=shift)
            break
    return details


def flatten(clean):
    return (.5 * clean / torch_ops.gaussian(clean, SIGMA).clamp_min(1e-3)).clamp(0, 1)


def fade(flat, ignore):
    blurred = torch_ops.gaussian(flat, wire.WIRE_BLUR)
    response = torch_ops.black_tophat(blurred, 7).masked_fill(ignore, 0)
    return (flat + .7 * response).clamp_max(1)


def _translate(x, shift, fill):
    dy, dx = shift
    height, width = x.shape[-2:]
    out = torch.full_like(x, fill)
    out[..., max(dy, 0):height + min(dy, 0), max(dx, 0):width + min(dx, 0)] = \
        x[..., max(-dy, 0):height - max(dy, 0), max(-dx, 0):width - max(dx, 0)]
    return out


def fuse(current, prior, shift, ignored, prior_ignored):
    """Keep f6 evidence. Only reinforce weak ridges or short gaps with nearby support."""
    moved = _translate(prior, shift, 0)
    invalid = _translate(prior_ignored, shift, True) | ignored
    nearby = F.max_pool2d(current.masked_fill(invalid, 0), 11, stride=1, padding=5)
    usable = ~invalid & ((current >= .08) | (nearby >= geo.VESSEL_MIN))
    return torch.where(usable, torch.maximum(current, .75 * moved), current)


def _responses(frames, index, kinds):
    index %= len(frames.gray)
    ignore = frames.ignore[index:index+1]
    flat = flatten(frames.clean(index))
    inputs = {"keep": flat}
    if "fade" in kinds:
        inputs["fade"] = fade(flat, ignore)
    return {kind: cleaned_vesselness(inputs[kind], ignore) for kind in kinds}


def layered_maps(frames, kinds):
    """``kinds`` from ("fade", "keep"); CPU float32 [H,W] maps and the prior details."""
    current = _responses(frames, -1, kinds)
    details = aligned_prior(frames)
    if details["frame"] is not None:
        index = details["frame"] - 1
        prior = _responses(frames, index, kinds)
        for kind in kinds:
            current[kind] = fuse(current[kind], prior[kind], details["shift_yx"],
                                 frames.ignore[-1:], frames.ignore[index:index+1])
    return {kind: value[0, 0].cpu().numpy() for kind, value in current.items()}, details
