"""Realistic image edits and the phase-1 probe tests.

Shown in ``notebooks/preprocessing_phase_1.ipynb``; ``tests/test_realistic_edits.py``
checks this module on invented inputs. Real images stay on Perlmutter.

Edits follow three rules:

- Removed regions are refilled by blending the surrounding pixels and adding
  matching local noise (``frame_structures.realistic_fill``), not with the
  flat grey closing.
- An edit is computed in gray and applied as a gray change to every band
  (``apply_gray_delta``), so the marked goal keeps its coloured marking and
  gray frames stay gray. Compare an edit with its original in the same mode.
- Wire edits apply to the goal frame as well as the six history frames,
  with the target marking guarded.

Probe tests: the wire of another case from the same episode transplanted
into all seven images; the target marking moved along a dyed vessel;
soft-edged, noise-matched occlusion patches over all seven images at once;
and a crop centre as far from the wire as the goal (a distance-matched
control in place of a random point).
"""

import math
import random

import numpy as np
from scipy import ndimage

from guidewire.diagnostics import frame_structures as fs
from guidewire.diagnostics.image_probes import (
    dilate, gray_array, image_array, move_annotation, nearest_mask_point, to_image,
)

WIRE_EDIT_MODES = ("fade", "darken")
MARKING_GUARD = 3


def round_half_up(value):
    return int(math.floor(value + 0.5))


def apply_gray_delta(image, delta):
    """``image`` with ``delta`` (0-1 gray units, [H, W]) added to every band; mode kept.

    Adding one change to R, G and B moves the gray level by that change and
    keeps colour: a red marking stays red and gray pixels stay gray.
    """
    array = image_array(image)
    delta = np.asarray(delta, dtype=np.float32)
    if delta.shape != array.shape[:2]:
        raise ValueError("delta size must match the image")
    out = array + (delta if array.ndim == 2 else delta[..., None])
    return to_image(np.clip(out, 0.0, 1.0))


# --- Wire edits ---------------------------------------------------------------

def wire_edit_gray(gray, wire, mode, rng, *, strength=1.0, ignore=None):
    """Gray array with the wire under ``wire`` edited.

    - fade: move ``strength`` of the way to a realistic refill; 1 removes the
      wire, 0.5 halves its darkness.
    - darken: add its darkness below the smooth refill ``strength`` more
      times; 1 doubles its contrast.

    ``rng`` is a ``numpy.random.Generator`` for the refill noise.
    """
    if mode not in WIRE_EDIT_MODES:
        raise ValueError("mode must be one of {}".format(WIRE_EDIT_MODES))
    if not (math.isfinite(strength) and strength >= 0):
        raise ValueError("strength must be finite and non-negative")
    gray = np.asarray(gray, dtype=np.float32)
    wire = np.asarray(wire, dtype=bool)
    if ignore is not None:
        wire = wire & ~ignore
    if not wire.any():
        return gray.copy()
    if mode == "fade":
        target = fs.realistic_fill(gray, wire, rng, ignore=ignore)
        out = gray + strength * (target - gray)
    else:
        source = wire if ignore is None else wire | ignore
        darkness = np.maximum(fs.smooth_fill(gray, source) - gray, 0.0)
        out = gray - strength * darkness
    return np.clip(np.where(wire, out, gray), 0.0, 1.0).astype(np.float32)


def goal_guard(structures, guard=MARKING_GUARD):
    """The target marking grown by ``guard`` px: goal edits leave it untouched."""
    return dilate(structures["marking"], guard)


def edit_case_wire(case, structures, mode, *, strength=1.0, seed=0, guard=MARKING_GUARD):
    """Copy of ``case`` with the wire edited in all six history frames and the goal frame.

    ``structures`` is ``frame_structures.case_structures(case)``. History
    frame k uses its own wire mask; the goal uses the unmarked goal's wire
    mask minus the marking grown by ``guard`` px, and the one gray change is
    applied to both the marked and the unmarked goal. Noise is seeded per
    image from ``seed``.
    """
    edited = dict(case)
    history = []
    for index, image in enumerate(case["history"]):
        gray = structures["history_gray"][index]
        new = wire_edit_gray(gray, structures["history_wire"][index]["wire"], mode,
                             np.random.default_rng([seed, index]), strength=strength,
                             ignore=structures["history_ignore"][index])
        history.append(apply_gray_delta(image, new - gray))
    edited["history"] = history
    gray = structures["goal_gray"]
    wire = structures["goal_wire"]["wire"] & ~goal_guard(structures, guard)
    new = wire_edit_gray(gray, wire, mode, np.random.default_rng([seed, 6]), strength=strength,
                         ignore=structures["goal_ignore"])
    edited["goal_raw"] = apply_gray_delta(case["goal_raw"], new - gray)
    edited["goal"] = apply_gray_delta(case["goal"], new - gray)
    return edited


# --- Same-episode wire transplant ---------------------------------------------

def same_episode_donors(episodes, labels=None, seed=0):
    """For each case, a seeded other case from the same episode, or None if it has none.

    With ``labels``, a donor with a different label is preferred, so the
    transplanted wire carries the other decision.
    """
    episodes = list(episodes)
    if labels is not None and len(labels) != len(episodes):
        raise ValueError("labels must match episodes")
    rng = random.Random(seed)
    donors = []
    for index, episode in enumerate(episodes):
        same = [other for other, name in enumerate(episodes) if name == episode and other != index]
        if labels is not None:
            same = [other for other in same if labels[other] != labels[index]] or same
        donors.append(rng.choice(same) if same else None)
    return donors


def transplant_gray(gray, wire, donor_gray, donor_wire, rng, *, ignore=None, donor_ignore=None,
                    keep=None):
    """``gray`` with its own wire removed and the donor's wire darkness added.

    The darkness is the donor's smooth refill minus its pixels under
    ``donor_wire``, so the wire sits on this frame's background level. It is
    laid onto a lightly smoothed copy of the cleaned frame there, so the
    noise is not doubled. Pixels in ``ignore`` and ``keep`` stay unchanged.
    """
    gray = np.asarray(gray, dtype=np.float32)
    donor_gray = np.asarray(donor_gray, dtype=np.float32)
    if donor_gray.shape != gray.shape:
        raise ValueError("frames must share one size (one view)")
    donor_wire = np.asarray(donor_wire, dtype=bool)
    if donor_ignore is not None:
        donor_wire = donor_wire & ~donor_ignore
        source = donor_wire | donor_ignore
    else:
        source = donor_wire
    clean = fs.realistic_fill(gray, wire, rng, ignore=ignore)
    darkness = np.where(donor_wire,
                        np.maximum(fs.smooth_fill(donor_gray, source) - donor_gray, 0.0), 0.0)
    base = np.where(donor_wire, fs.gaussian(clean, 1.0), clean)
    out = np.clip(base - darkness, 0.0, 1.0)
    for unchanged in (ignore, keep):
        if unchanged is not None:
            out = np.where(unchanged, gray, out)
    return out.astype(np.float32)


def transplant_case_wire(case, structures, donor, donor_structures, *, seed=0,
                         guard=MARKING_GUARD):
    """``case``'s anatomy carrying ``donor``'s wire in all seven images.

    History frame k gets the wire of the donor's frame k; the goal frame
    (marked and unmarked) gets the wire of the donor's goal, with this case's
    marking guarded. Use a donor from the same episode so the view matches.
    Labels and metadata stay this case's; compare predictions with the
    donor's label.
    """
    if donor["goal_raw"].size != case["goal_raw"].size:
        raise ValueError("case and donor must share one image size")
    edited = dict(case)
    history = []
    for index, image in enumerate(case["history"]):
        gray = structures["history_gray"][index]
        new = transplant_gray(gray, structures["history_wire"][index]["wire"],
                              donor_structures["history_gray"][index],
                              donor_structures["history_wire"][index]["wire"],
                              np.random.default_rng([seed, index]),
                              ignore=structures["history_ignore"][index],
                              donor_ignore=donor_structures["history_ignore"][index])
        history.append(apply_gray_delta(image, new - gray))
    edited["history"] = history
    gray = structures["goal_gray"]
    new = transplant_gray(gray, structures["goal_wire"]["wire"], donor_structures["goal_gray"],
                          donor_structures["goal_wire"]["wire"], np.random.default_rng([seed, 6]),
                          ignore=structures["goal_ignore"],
                          donor_ignore=donor_structures["goal_ignore"],
                          keep=goal_guard(structures, guard))
    edited["goal_raw"] = apply_gray_delta(case["goal_raw"], new - gray)
    edited["goal"] = apply_gray_delta(case["goal"], new - gray)
    return edited


# --- Target marking moved along a dyed vessel ---------------------------------

def vessel_path_targets(vessels, start_xy, distance, *, tolerance=0.1, snap=24):
    """Vessel centreline pixels about ``distance`` px along the vessel from ``start_xy``.

    The path starts at the vessel pixel nearest ``start_xy`` (at most
    ``snap`` px away) and runs inside ``vessels``. Targets are centreline
    pixels (local maxima of the distance to the vessel edge) whose path
    length is within ``tolerance`` x ``distance`` of ``distance``.
    Returns (start (x, y) or None, [(x, y), ...]).
    """
    vessels = np.asarray(vessels, dtype=bool)
    start = nearest_mask_point(vessels, start_xy)
    if start is None or math.hypot(start[0] - start_xy[0], start[1] - start_xy[1]) > snap:
        return None, []
    seed = np.zeros(vessels.shape, dtype=bool)
    seed[start[1], start[0]] = True
    along = fs.geodesic_distance(vessels, seed)
    depth = ndimage.distance_transform_edt(vessels)
    centre = vessels & (depth >= ndimage.maximum_filter(depth, size=3))
    ys, xs = np.nonzero(centre & (np.abs(along - distance) <= tolerance * distance))
    return start, list(zip(xs.tolist(), ys.tolist()))


def move_marking_along_vessel(case, vessels, distance, rng, *, tolerance=0.1, snap=24, tries=50):
    """Copy of ``case`` with the marking and ``goal_xy`` moved about ``distance`` px along a vessel.

    ``vessels`` is the dyed-vessel mask of the unmarked goal; ``rng`` is a
    ``random.Random`` that picks among the targets. The moved target stays
    on plausible anatomy, unlike a move in a random direction.
    Returns (edited case, {"start", "target", "offset"}) or (None, reason).
    """
    start, targets = vessel_path_targets(vessels, case["goal_xy"], distance,
                                         tolerance=tolerance, snap=snap)
    if start is None:
        return None, "goal_xy is not within {} px of a vessel".format(snap)
    if not targets:
        return None, "no vessel point {} px along the vessel".format(distance)
    rng.shuffle(targets)
    goal_x, goal_y = case["goal_xy"]
    for x, y in targets[:tries]:
        dx, dy = round_half_up(x - goal_x), round_half_up(y - goal_y)
        try:
            moved = move_annotation(case["goal"], case["goal_raw"], dx, dy)
        except ValueError:
            return None, "the marked goal has no marking"
        if moved is not None:
            edited = dict(case, goal=moved, goal_xy=[goal_x + dx, goal_y + dy])
            return edited, {"start": start, "target": (x, y), "offset": (dx, dy)}
    return None, "every tried move takes the marking outside the image"


# --- Occlusion ----------------------------------------------------------------

def occlusion_boxes(size, patch, stride):
    """Boxes (left, top, right, bottom) covering a ``size`` (w, h) image completely.

    Starts step by ``stride``; the last row and column are aligned with the
    far edge, so no strip is missed. ``stride == patch`` tiles the image;
    ``stride = patch / 2`` (for example 48 for 96) covers each pixel about
    four times.
    """
    width, height = size
    if not (0 < patch <= min(width, height)):
        raise ValueError("patch must be positive and fit the image")
    if not 0 < stride <= patch:
        raise ValueError("stride must be positive and at most patch, or pixels are missed")

    def starts(extent):
        values = list(range(0, extent - patch + 1, stride))
        if values[-1] != extent - patch:
            values.append(extent - patch)
        return values

    return [(left, top, left + patch, top + patch)
            for top in starts(height) for left in starts(width)]


def centered_box(size, center, patch):
    """A ``patch`` box centred on ``center`` (x, y), shifted to lie inside the image."""
    width, height = size
    if not (0 < patch <= min(width, height)):
        raise ValueError("patch must be positive and fit the image")
    left = min(max(round_half_up(center[0]) - patch // 2, 0), width - patch)
    top = min(max(round_half_up(center[1]) - patch // 2, 0), height - patch)
    return left, top, left + patch, top + patch


def soft_window(height, width, feather):
    """[height, width] weights: 1 inside, a raised-cosine fall to 0 over ``feather`` px at the edge."""
    if feather <= 0:
        return np.ones((height, width), dtype=np.float32)

    def ramp(count):
        edge = np.minimum(np.arange(count) + 0.5, count - np.arange(count) - 0.5)
        return 0.5 - 0.5 * np.cos(np.pi * np.clip(edge / feather, 0.0, 1.0))

    return np.outer(ramp(height), ramp(width)).astype(np.float32)


def occlude(image, box, rng, *, sigma=None, feather=16.0, grain_sigma=1.0, reference=None):
    """``image`` with ``box`` replaced by a noise-matched local blur, blended in with soft edges.

    The fill is a Gaussian blur of the gray (default sigma: patch / 6), which
    keeps the local brightness but erases thin structures, plus noise
    matching the fine grain in a ring around the box. Every band blends
    toward that gray fill through ``soft_window``, so the box hides colour
    (the marking) as well as structure. ``reference`` (the unmarked goal)
    supplies the gray when ``image`` is the marked goal. ``rng`` is a
    ``numpy.random.Generator``.
    """
    left, top, right, bottom = box
    width, height = image.size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("box must be non-empty and inside the image")
    source = image if reference is None else reference
    if source.size != image.size:
        raise ValueError("reference size must match the image")
    sigma = (right - left) / 6.0 if sigma is None else sigma
    pad = int(math.ceil(3 * sigma)) + 2
    outer = (max(0, left - pad), max(0, top - pad), min(width, right + pad), min(height, bottom + pad))
    region = gray_array(source.crop(outer))
    inner = (slice(top - outer[1], bottom - outer[1]), slice(left - outer[0], right - outer[0]))
    fine = fs.grain(region, grain_sigma)
    ring = np.ones(region.shape, dtype=bool)
    ring[inner] = False
    sample = fine[ring] if ring.any() else fine.ravel()
    level = 1.4826 * float(np.median(np.abs(sample - np.median(sample))))
    white = rng.standard_normal((bottom - top, right - left)).astype(np.float32)
    gain = float(np.std(white - fs.gaussian(white, grain_sigma))) or 1.0
    fill = fs.gaussian(region, sigma)[inner] + white * (level / gain)
    alpha = soft_window(bottom - top, right - left, feather)
    array = image_array(image).copy()
    patch = array[top:bottom, left:right]
    if patch.ndim == 2:
        array[top:bottom, left:right] = (1 - alpha) * patch + alpha * fill
    else:
        array[top:bottom, left:right] = ((1 - alpha)[..., None] * patch
                                         + (alpha * fill)[..., None])
    return to_image(np.clip(array, 0.0, 1.0))


def occlude_case(case, box, *, seed=0, **options):
    """Copy of ``case`` with ``box`` occluded in all seven images at once.

    Each history frame gets its own noise draw, like independent real
    frames; the marked and unmarked goal share one, so they stay one frame.
    ``options`` go to ``occlude``.
    """
    edited = dict(case)
    edited["goal_raw"] = occlude(case["goal_raw"], box, np.random.default_rng([seed, 6]), **options)
    edited["goal"] = occlude(case["goal"], box, np.random.default_rng([seed, 6]),
                             reference=case["goal_raw"], **options)
    edited["history"] = [occlude(image, box, np.random.default_rng([seed, index]), **options)
                         for index, image in enumerate(case["history"])]
    return edited


# --- Distance-matched control -------------------------------------------------

def distance_matched_center(wire, goal_xy, rng, *, min_separation, tolerance=8.0, ignore=None,
                            border=0):
    """A crop centre as far from the wire as ``goal_xy`` is, away from the goal.

    The centre's distance to the nearest ``wire`` pixel is within
    ``tolerance`` px of the goal's, it is at least ``min_separation`` px from
    the goal, outside ``ignore``, and at least ``border`` px from the image
    edge. ``rng`` is a ``random.Random``. Returns ((x, y) or None, the goal's
    distance to the wire).
    """
    wire = np.asarray(wire, dtype=bool)
    if not wire.any():
        raise ValueError("distance_matched_center needs a wire mask")
    height, width = wire.shape
    goal_x, goal_y = (round_half_up(value) for value in goal_xy)
    if not (0 <= goal_x < width and 0 <= goal_y < height):
        raise ValueError("goal_xy is outside the image")
    if type(border) is not int or border < 0 or 2 * border >= min(height, width):
        raise ValueError("border must be a non-negative integer that leaves some image")
    distance = ndimage.distance_transform_edt(~wire)
    target = float(distance[goal_y, goal_x])
    allowed = np.abs(distance - target) <= tolerance
    if ignore is not None:
        allowed &= ~ignore
    if border:
        allowed &= ~fs.edge_mask(wire.shape, border)
    ys, xs = np.nonzero(allowed)
    far = np.hypot(xs - goal_x, ys - goal_y) >= min_separation
    xs, ys = xs[far], ys[far]
    if xs.size == 0:
        return None, target
    index = rng.randrange(xs.size)
    return (int(xs[index]), int(ys[index])), target
