"""Image preprocessing techniques shown in ``notebooks/preprocessing.ipynb``.

Pure image operations on raw cases, with no model involved: grayscale
structure masks, wire and vessel edits with matched controls, region and
contrast edits, goal-marker edits, and case-consistent augmentation.

Masks come from morphological black top-hats (Zana and Klein 2001), not
ground truth, so the notebook shows them for a visual check. Removed
structures are filled with the grey closing, a plausible local background,
instead of a constant patch, so edits stay close to real images (Fong and
Vedaldi 2017). A matched control applies the same per-pixel change away from
the structure.

Real images and masks stay on Perlmutter; ``tests/test_image_probes.py``
checks this module on invented inputs.
"""

import math
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy import ndimage

from guidewire.data.preprocessing import CONTEXT_FILL

# Top-hat window spanning the 3-4 px wire (the W1 check in data_inspect.ipynb).
WIRE_WINDOW = 11
# Wider window for contrast-filled vessels; tune it with the notebook's visual check.
VESSEL_WINDOW = 41
WIRE_EDITS = ("remove", "darken", "invert", "red")


# --- Pixel arrays -------------------------------------------------------------

def gray_array(image):
    """Pillow image -> float32 [H, W] grayscale in 0-1 (Pillow "L" weights)."""
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def rgb_array(image):
    """Pillow image -> float32 [H, W, 3] RGB in 0-1."""
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def image_array(image):
    """0-1 float array in the image's own layout: [H, W] for "L", else [H, W, 3]."""
    return gray_array(image) if image.mode == "L" else rgb_array(image)


def to_image(array):
    """0-1 float [H, W] or [H, W, 3] array -> Pillow "L" or "RGB" image."""
    array = np.asarray(array, dtype=np.float32)
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] != 3):
        raise ValueError("Expected an array [H, W] or [H, W, 3]")
    return Image.fromarray(np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8))


def fill_value(image, gray):
    """A Pillow fill color for ``image``'s mode from a 0-255 gray level."""
    return gray if image.mode == "L" else (gray,) * len(image.getbands())


# --- Structure masks ----------------------------------------------------------

def check_window(window):
    if type(window) is not int or window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer of at least 3")


def grey_closing(gray, window):
    """Square grey closing: dark structures narrower than ``window`` filled in."""
    check_window(window)
    return ndimage.grey_closing(gray, size=(window, window), mode="nearest")


def black_tophat(gray, window):
    """closing - image: non-negative, large on dark structures narrower than ``window``."""
    return np.maximum(grey_closing(gray, window) - gray, 0.0)


def dilate(mask, pixels):
    """Grow a boolean mask by ``pixels`` in every direction (square neighborhood)."""
    if pixels <= 0:
        return mask.copy()
    return ndimage.maximum_filter(mask.astype(np.uint8), size=2 * pixels + 1) > 0


def drop_small_components(mask, min_pixels):
    """Keep 8-connected components with at least ``min_pixels`` pixels."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return np.zeros(mask.shape, dtype=bool)
    keep = np.bincount(labels.ravel()) >= min_pixels
    keep[0] = False
    return keep[labels]


def threshold_mask(response, *, quantile, min_contrast, min_pixels):
    """Pixels at or above both the per-image ``quantile`` and ``min_contrast``, minus specks.

    ``min_contrast`` must be positive so a flat image gives an empty mask.
    """
    if not min_contrast > 0:
        raise ValueError("min_contrast must be positive")
    threshold = max(float(np.quantile(response, quantile)), float(min_contrast))
    return drop_small_components(response >= threshold, min_pixels)


def wire_mask(gray, *, window=WIRE_WINDOW, quantile=0.99, min_contrast=0.04, min_pixels=40):
    """Candidate wire pixels: thin dark structures, by black top-hat response.

    ``min_contrast`` is in 0-1 gray units. Heuristic: anatomy edges, text and
    catheters can pass, so check the mask visually before using it.
    """
    return threshold_mask(black_tophat(gray, window), quantile=quantile,
                          min_contrast=min_contrast, min_pixels=min_pixels)


def vessel_mask(gray, *, window=VESSEL_WINDOW, wire_window=WIRE_WINDOW, quantile=0.95,
                min_contrast=0.03, min_pixels=300, exclude=None):
    """Candidate vessel pixels: dark structures wider than the wire, narrower than ``window``.

    The response is the wide top-hat minus the wire-scale top-hat, so the
    thin wire adds little. ``exclude`` (for example a dilated wire mask) is
    removed. Vessels are dark only where contrast fills them; without visible
    vessels the mask is empty or noise, which the visual check must catch.
    """
    if window <= wire_window:
        raise ValueError("window must be wider than wire_window")
    response = black_tophat(gray, window) - black_tophat(gray, wire_window)
    mask = threshold_mask(response, quantile=quantile, min_contrast=min_contrast,
                          min_pixels=min_pixels)
    if exclude is not None:
        mask &= ~exclude
    return mask


def nearest_mask_point(mask, xy):
    """The mask pixel (x, y) nearest ``xy``, or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    index = int(np.argmin((xs - xy[0]) ** 2 + (ys - xy[1]) ** 2))
    return int(xs[index]), int(ys[index])


def remove_masked(gray, mask, window):
    """Gray array with masked pixels replaced by the grey closing at ``window``."""
    return np.where(mask, grey_closing(gray, window), gray)


# --- Wire and vessel edits ----------------------------------------------------

def edit_structure(image, mask, mode, *, window=WIRE_WINDOW, strength=1.0):
    """RGB 0-1 array with the dark structure under ``mask`` changed.

    The structure's darkness is ``depth = closing - gray`` at ``window``.

    - remove: add ``strength * depth``; 1 fills it with background, 0.5 fades it.
    - darken: subtract ``strength * depth``; 1 doubles its contrast.
    - invert: background plus ``strength * depth``; a bright structure.
    - red: blend toward pure red by ``strength`` (0-1); a colored structure.

    Pixels outside ``mask`` are unchanged.
    """
    if mode not in WIRE_EDITS:
        raise ValueError("mode must be one of {}".format(WIRE_EDITS))
    if not (math.isfinite(strength) and strength >= 0):
        raise ValueError("strength must be finite and non-negative")
    if mode == "red" and strength > 1:
        raise ValueError("red strength must be at most 1")
    rgb = rgb_array(image)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("mask size must match the image")
    out = rgb.copy()
    if mode == "red":
        red = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        out[mask] = (1 - strength) * rgb[mask] + strength * red
        return out
    gray = gray_array(image)
    background = grey_closing(gray, window)
    depth = np.maximum(background - gray, 0.0)
    if mode == "remove":
        new = gray + strength * depth
    elif mode == "darken":
        new = gray - strength * depth
    else:
        new = background + strength * depth
    out[mask] = new[mask][:, None]
    return np.clip(out, 0.0, 1.0)


def shift(array, dy, dx):
    """``array`` moved by (dy, dx) rows/columns; vacated pixels are zero."""
    out = np.zeros_like(array)
    height, width = array.shape[:2]
    if abs(dy) >= height or abs(dx) >= width:
        return out
    source = array[max(0, -dy):height - max(0, dy), max(0, -dx):width - max(0, dx)]
    out[max(0, dy):max(0, dy) + source.shape[0],
        max(0, dx):max(0, dx) + source.shape[1]] = source
    return out


def control_offsets(mask, rng, *, count, avoid=None, margin=16, tries=1000):
    """Up to ``count`` distinct (dy, dx) moves of ``mask`` for matched controls.

    A moved mask stays inside the image and may not touch ``avoid`` (default
    the mask itself) grown by ``margin`` pixels, so a control never edits the
    structure. ``rng`` is a ``random.Random``.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    height, width = mask.shape
    forbidden = dilate(mask if avoid is None else avoid, margin)
    offsets = []
    for _ in range(tries):
        dy = rng.randint(-int(ys.min()), height - 1 - int(ys.max()))
        dx = rng.randint(-int(xs.min()), width - 1 - int(xs.max()))
        if (dy, dx) == (0, 0) or (dy, dx) in offsets:
            continue
        if forbidden[ys + dy, xs + dx].any():
            continue
        offsets.append((dy, dx))
        if len(offsets) == count:
            break
    return offsets


def matched_controls(original, edited, offsets):
    """The edit's per-pixel change (edited - original) applied at each offset instead.

    Each control has the same shape and total change as the edit but sits
    away from the structure, so feature or prediction changes compare like
    for like.
    """
    if original.shape != edited.shape:
        raise ValueError("original and edited arrays must match")
    delta = edited - original
    return [np.clip(original + shift(delta, dy, dx), 0.0, 1.0) for dy, dx in offsets]


def transplant_wire(source, destination, *, window=WIRE_WINDOW, grow=1, mask_options=None):
    """Destination frame with its own wire removed and the source wire's darkness added.

    Both are Pillow frames of one size; returns a gray 0-1 array. The wire is
    moved as darkness (closing - gray), so it sits on the destination's
    background level rather than pasting the source's absolute intensities.
    """
    options = dict(mask_options or {}, window=window)
    src, dst = gray_array(source), gray_array(destination)
    if src.shape != dst.shape:
        raise ValueError("source and destination frames must have one size")
    src_mask = dilate(wire_mask(src, **options), grow)
    dst_mask = dilate(wire_mask(dst, **options), grow)
    clean = remove_masked(dst, dst_mask, window)
    depth = black_tophat(src, window)
    return np.clip(np.where(src_mask, clean - depth, clean), 0.0, 1.0)


# --- Region edits -------------------------------------------------------------

def keep_window(image, center, half_size, gray=CONTEXT_FILL):
    """Image with everything outside a square of ``half_size`` around ``center`` filled flat."""
    out = Image.new(image.mode, image.size, fill_value(image, gray))
    cx, cy = (math.floor(value + 0.5) for value in center)
    box = (max(0, cx - half_size), max(0, cy - half_size),
           min(image.width, cx + half_size), min(image.height, cy + half_size))
    if box[0] < box[2] and box[1] < box[3]:
        out.paste(image.crop(box), box[:2])
    return out


def keep_mask(image, mask, gray=CONTEXT_FILL):
    """Image with pixels outside ``mask`` filled flat (a segmentation-only view)."""
    array = image_array(image)
    if mask.shape != array.shape[:2]:
        raise ValueError("mask size must match the image")
    keep = mask if array.ndim == 2 else mask[..., None]
    return to_image(np.where(keep, array, gray / 255.0))


def blur_box(image, box, sigma=8.0):
    """Image with ``box`` (left, top, right, bottom) replaced by a Gaussian blur of itself.

    The blur keeps the local brightness but removes thin structures, a
    plausible occluder; only a margin around the box is filtered.
    """
    left, top, right, bottom = box
    pad = int(math.ceil(3 * sigma))
    outer = (max(0, left - pad), max(0, top - pad),
             min(image.width, right + pad), min(image.height, bottom + pad))
    region = image_array(image.crop(outer))
    sigmas = (sigma, sigma) if region.ndim == 2 else (sigma, sigma, 0)
    blurred = to_image(ndimage.gaussian_filter(region, sigmas, mode="nearest"))
    inner = (left - outer[0], top - outer[1], right - outer[0], bottom - outer[1])
    out = image.copy()
    out.paste(blurred.crop(inner), (left, top))
    return out


def grid_boxes(size, patch, stride):
    """Boxes (left, top, right, bottom) of a ``patch`` grid over an image ``size`` (w, h)."""
    width, height = size
    if patch <= 0 or stride <= 0 or patch > min(width, height):
        raise ValueError("patch and stride must be positive and patch must fit the image")
    return [(left, top, left + patch, top + patch)
            for top in range(0, height - patch + 1, stride)
            for left in range(0, width - patch + 1, stride)]


# --- Contrast edits -----------------------------------------------------------

def per_band(image, function):
    """Apply a 0-1 -> 0-1 function to every band through a lookup table."""
    lut = [int(np.clip(round(function(value / 255.0) * 255), 0, 255)) for value in range(256)]
    return image.point(lut * len(image.getbands()))


def adjust_contrast(image, factor):
    """Scale contrast about the mean gray (Pillow); below 1 lowers it, above 1 raises it."""
    return ImageEnhance.Contrast(image).enhance(factor)


def adjust_gamma(image, gamma):
    """v -> v ** gamma; above 1 darkens midtones, below 1 brightens them."""
    if not (math.isfinite(gamma) and gamma > 0):
        raise ValueError("gamma must be finite and positive")
    return per_band(image, lambda value: value ** gamma)


def equalize(image):
    """Global histogram equalization (Pillow, per band)."""
    return ImageOps.equalize(image)


def autocontrast(image, cutoff=1.0):
    """Stretch so the darkest and brightest ``cutoff`` percent saturate (Pillow, per band)."""
    return ImageOps.autocontrast(image, cutoff=cutoff)


def flatten_background(image, sigma=60.0):
    """Divide out slow illumination: each band / its Gaussian blur, rescaled to mean 0.5.

    A local contrast normalization: thin structures keep their relative
    darkness while large-scale brightness differences between frames vanish.
    """
    array = image_array(image).astype(np.float64)
    sigmas = (sigma, sigma) if array.ndim == 2 else (sigma, sigma, 0)
    smooth = ndimage.gaussian_filter(array, sigmas, mode="nearest")
    return to_image(0.5 * array / np.maximum(smooth, 1e-3))


def clahe(image, clip_limit=0.01):
    """Contrast-limited adaptive histogram equalization; needs scikit-image."""
    from skimage import exposure

    array = image_array(image)
    if array.ndim == 2:
        return to_image(exposure.equalize_adapthist(array, clip_limit=clip_limit))
    return to_image(np.stack([exposure.equalize_adapthist(array[..., band], clip_limit=clip_limit)
                              for band in range(3)], axis=-1))


# --- Case edits ---------------------------------------------------------------

def edit_images(case, edit, *, goal=True, history=True):
    """Shallow copy of a raw case with ``edit(image, role, index)`` applied.

    Roles are "goal", "goal_raw" and "history"; ``index`` is 0-5 (oldest
    first) for history and None for the goals. Metadata is shared with the
    input case, not copied, so edits must not mutate it.
    """
    edited = dict(case)
    if goal:
        edited["goal"] = edit(case["goal"], "goal", None)
        edited["goal_raw"] = edit(case["goal_raw"], "goal_raw", None)
    if history:
        edited["history"] = [edit(image, "history", index)
                             for index, image in enumerate(case["history"])]
    return edited


def annotation_mask(goal, goal_raw, *, tolerance=8):
    """Pixels where the marked goal differs from the unmarked frame (the target marking)."""
    if goal.size != goal_raw.size:
        raise ValueError("marked and unmarked goals must have one size")
    difference = np.abs(rgb_array(goal) - rgb_array(goal_raw)).max(axis=-1)
    return difference > tolerance / 255.0


def move_annotation(goal, goal_raw, dx, dy):
    """Marked goal with its marking moved by (dx, dy) onto the unmarked frame.

    Returns None when the moved marking would leave the image. ``dx = dy = 0``
    reproduces the marked goal, apart from the ``annotation_mask`` tolerance.
    """
    mask = annotation_mask(goal, goal_raw)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("the marked goal has no annotation pixels")
    height, width = mask.shape
    if (ys.min() + dy < 0 or ys.max() + dy >= height
            or xs.min() + dx < 0 or xs.max() + dx >= width):
        return None
    marked, out = rgb_array(goal), rgb_array(goal_raw)
    out[ys + dy, xs + dx] = marked[ys, xs]
    return to_image(out)


def cross_episode_donors(episodes, seed=0):
    """For each case, the index of a seeded random case from a different episode."""
    episodes = list(episodes)
    if len(set(episodes)) < 2:
        raise ValueError("need at least two episodes")
    rng = random.Random(seed)
    return [rng.choice([j for j, other in enumerate(episodes) if other != episode])
            for episode in episodes]


def swap_goal(case, donor):
    """Case with the donor's goal, unmarked goal and goal_xy; history and metadata kept."""
    edited = dict(case)
    for key in ("goal", "goal_raw", "goal_xy"):
        edited[key] = donor[key]
    return edited


# --- Augmentation -------------------------------------------------------------

def sample_augmentation(rng, *, geometric=True, photometric=True, wire=False):
    """Random settings shared by all seven images of one case; ``rng`` is random.Random."""
    params = {"flip": False, "angle": 0.0, "shift": (0.0, 0.0), "contrast": 1.0,
              "gamma": 1.0, "brightness": 1.0, "noise": 0.0, "wire_mode": None,
              "wire_strength": 0.0, "noise_seed": rng.randrange(2 ** 31)}
    if geometric:
        params.update(flip=rng.random() < 0.5, angle=rng.uniform(-10.0, 10.0),
                      shift=(rng.uniform(-40.0, 40.0), rng.uniform(-40.0, 40.0)))
    if photometric:
        params.update(contrast=rng.uniform(0.7, 1.4),
                      gamma=math.exp(rng.uniform(math.log(0.8), math.log(1.25))),
                      brightness=rng.uniform(0.9, 1.1), noise=rng.uniform(0.0, 0.02))
    if wire:
        params.update(wire_mode=rng.choice(("remove", "darken")),
                      wire_strength=rng.uniform(0.0, 0.6))
    return params


def affine_matrix(size, *, flip=False, angle=0.0, shift=(0.0, 0.0)):
    """3x3 forward map of continuous image coordinates (pixel i spans [i, i + 1)).

    Horizontal flip, then rotation by ``angle`` degrees about the image
    center, then translation by ``shift`` (dx, dy).
    """
    width, height = size
    flip_matrix = np.array([[-1.0, 0.0, width], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) if flip \
        else np.eye(3)
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    rotate = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    to_center = np.array([[1.0, 0.0, -width / 2], [0.0, 1.0, -height / 2], [0.0, 0.0, 1.0]])
    back = np.array([[1.0, 0.0, width / 2 + shift[0]], [0.0, 1.0, height / 2 + shift[1]],
                     [0.0, 0.0, 1.0]])
    return back @ rotate @ to_center @ flip_matrix


def map_point(matrix, xy):
    """Map a pixel-index coordinate (x, y) through a continuous-coordinate affine."""
    x, y, _ = matrix @ np.array([xy[0] + 0.5, xy[1] + 0.5, 1.0])
    return [float(x - 0.5), float(y - 0.5)]


def affine_image(image, matrix):
    """Resample ``image`` through ``matrix``; uncovered pixels take the image median gray."""
    inverse = np.linalg.inv(matrix)
    gray = int(np.median(np.asarray(image.convert("L"))))
    return image.transform(image.size, Image.Transform.AFFINE, tuple(inverse[:2].ravel()),
                           resample=Image.Resampling.BILINEAR, fillcolor=fill_value(image, gray))


def augment_case(case, params, *, wire_mask_options=None):
    """Copy of a raw case with one augmentation applied consistently to all seven images.

    Order: wire edit (history only, on the original pixels so the mask is not
    confused by rotation borders), geometry, contrast, brightness, gamma,
    then noise drawn independently per image. Geometry moves ``goal_xy`` with
    the images; returns None when the moved goal leaves the image, so callers
    draw new settings. Labels and metadata are unchanged: a mirrored, rotated
    or re-exposed view keeps the operator's action.
    """
    matrix = affine_matrix(case["goal"].size, flip=params["flip"], angle=params["angle"],
                           shift=params["shift"])
    goal_xy = map_point(matrix, case["goal_xy"])
    width, height = case["goal"].size
    if not (0 <= goal_xy[0] <= width - 1 and 0 <= goal_xy[1] <= height - 1):
        return None
    moves = not np.allclose(matrix, np.eye(3))
    noise_rng = np.random.default_rng(params["noise_seed"])
    mask_options = wire_mask_options or {}

    def apply(image, role, index):
        if params["wire_mode"] is not None and role == "history":
            mask = dilate(wire_mask(gray_array(image), **mask_options), 1)
            image = to_image(edit_structure(image, mask, params["wire_mode"],
                                            strength=params["wire_strength"]))
        if moves:
            image = affine_image(image, matrix)
        if params["contrast"] != 1.0:
            image = adjust_contrast(image, params["contrast"])
        if params["brightness"] != 1.0:
            image = ImageEnhance.Brightness(image).enhance(params["brightness"])
        if params["gamma"] != 1.0:
            image = adjust_gamma(image, params["gamma"])
        if params["noise"] > 0:
            array = image_array(image)
            noise = noise_rng.normal(0.0, params["noise"], size=array.shape[:2]).astype(np.float32)
            image = to_image(array + (noise if array.ndim == 2 else noise[..., None]))
        return image

    edited = edit_images(case, apply)
    edited["goal_xy"] = goal_xy
    return edited
