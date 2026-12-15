"""Model-input preparation: DINOv2 full view and goal-centered wire crops.

Real images and previews must stay on Perlmutter. This module downloads no
weights, writes no files, and leaves the raw reader's images unchanged.
"""

from copy import deepcopy
from functools import lru_cache
import math
import random

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from guidewire.data.pillow_resize import _horizontal_first


CHECKPOINT = "vit_small_patch14_dinov2.lvd142m"
# Checkpoint config: https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/blob/main/config.json
# These are also the ImageNet constants torchvision's ResNet weights expect.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Raw images are replaced by prepared tensors; every other key is metadata.
IMAGE_KEYS = ("goal", "goal_raw", "history")
WIRE_CHANNEL_MODES = ("raw", "enhanced")
DIFFERENCE_MODES = ("median", "previous")
# Optional full-frame filters (notebooks 05/06/07/09), applied in this order
# before any wire crop. Each lives in guidewire/data/image_filters/<name>.py.
IMAGE_FILTERS = ("masked_pixel_filling", "background_flattening",
                 "wire_enhancement", "vessel_enhancement", "contrast_vessel_enhancement")
# Context padding: the 8-bit gray nearest the average ImageNet channel mean.
CONTEXT_FILL = round(sum(MEAN) / 3 * 255)


def check_history(case):
    """Require six aligned history images, depths, and time offsets."""
    if any(len(case[key]) != 6 for key in
           ("history", "depth_relative_mm", "history_offsets_s")):
        raise ValueError("Expected six aligned history images, depths, and times")


def assemble_case(case, goal, history, preparation):
    """Combine ``prepare_image`` results with copied case metadata.

    ``preparation`` holds the preprocessor-specific settings; the goal and
    history geometry are added to it here.
    """
    # Copy metadata to keep the raw case independent of prepared outputs.
    prepared = {key: deepcopy(value) for key, value in case.items()
                if key not in IMAGE_KEYS}
    prepared.update({
        "goal": goal["tensor"],
        "history": torch.stack([frame["tensor"] for frame in history]),
        "previews": {
            "goal": goal["preview"],
            "history": [frame["preview"] for frame in history],
        },
        "preparation": {
            **preparation,
            "goal": goal["geometry"],
            "history": [frame["geometry"] for frame in history],
        },
    })
    return prepared


def square_layout(size_wh, size):
    """Where a proportionally resized image sits in a ``size`` square.

    Returns the resized (width, height) and the (left, top) of its centered
    position.
    """
    width, height = size_wh
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    # Fit the longer side to the square; one shared scale preserves shape.
    scale = size / max(width, height)
    resized_size = (max(1, round(width * scale)),
                    max(1, round(height * scale)))
    # Center without cropping. An odd leftover pixel goes right or below.
    return resized_size, ((size - resized_size[0]) // 2, (size - resized_size[1]) // 2)


def fit_square(image, size, fill):
    """Proportional bicubic resize into a ``size`` square on ``fill`` padding.

    Returns the square image and its geometry in Pillow's (width, height)
    convention; padding is L,T,R,B.
    """
    resized_size, (left, top) = square_layout(image.size, size)
    resized = image.resize(resized_size, resample=Image.Resampling.BICUBIC)
    square = Image.new(image.mode, (size, size), fill)
    square.paste(resized, (left, top))
    return square, {
        "original_size_wh": image.size,
        "resized_size_wh": resized_size,
        "padding_ltrb": (left, top, size - resized_size[0] - left,
                         size - resized_size[1] - top),
    }


# Pillow's 8-bit resampling keeps coefficients as 22-bit fixed-point integers.
PIL_PRECISION_BITS = 32 - 8 - 2


def _pil_bicubic(x):
    """bicubic_filter of Pillow's Resample.c (a = -0.5), in the same operation order."""
    a = -0.5
    if x < 0.0:
        x = -x
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


@lru_cache(maxsize=None)
def pil_bicubic_matrix(in_size, out_size):
    """Pillow's fixed-point bicubic weights as a float64 [in_size, out_size] matrix.

    Mirrors precompute_coeffs and normalize_coeffs_8bpc for a whole-image box.
    Every entry is an integer below 2**23 in magnitude, so float64 products and
    sums of up to ``in_size`` uint8 pixels stay exact in any summation order.
    """
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 2.0 * filterscale
    inverse = 1.0 / filterscale
    unit = 1 << PIL_PRECISION_BITS
    matrix = np.zeros((in_size, out_size))
    for xx in range(out_size):
        center = 0.0 + (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        weights = [_pil_bicubic((x + xmin - center + 0.5) * inverse) for x in range(xmax)]
        total = 0.0
        for weight in weights:  # Sequential like C; Python 3.12 sum() compensates.
            total += weight
        for x, weight in enumerate(weights):
            if total != 0.0:
                weight /= total
            matrix[xmin + x, xx] = int(-0.5 + weight * unit) if weight < 0 else int(0.5 + weight * unit)
    return matrix


@lru_cache(maxsize=None)
def _device_matrix(in_size, out_size, device):
    return torch.from_numpy(pil_bicubic_matrix(in_size, out_size)).to(device)


def _pil_pass(pixels, matrix):
    """One Pillow pass: round the fixed-point sum down and clip to 0-255."""
    total = pixels @ matrix
    return torch.floor((total + (1 << (PIL_PRECISION_BITS - 1))) * (1.0 / (1 << PIL_PRECISION_BITS))).clamp_(0, 255)


def pil_bicubic_resize(pixels, size_hw):
    """Bitwise Pillow ``Image.resize(BICUBIC)`` of uint8 [..., H, W] on its device.

    Returns float64 integer levels. Each pass is an exact integer sum (see
    ``pil_bicubic_matrix``) followed by Pillow's shift and clip, and the two
    passes run in Pillow's order with the 8-bit intermediate image.
    """
    height, width = pixels.shape[-2:]
    out_h, out_w = size_hw
    x = pixels.to(torch.float64)
    if (out_w, out_h) == (width, height):
        return x
    # Pillow's pass order depends on its version; ``pillow_resize`` holds the rule.
    horizontal_first = _horizontal_first(width, height, out_w, out_h)

    def horizontal(x):
        if out_w == width:
            return x
        return _pil_pass(x, _device_matrix(width, out_w, x.device))

    def vertical(x):
        if out_h == height:
            return x
        return _pil_pass(x.transpose(-1, -2), _device_matrix(height, out_h, x.device)).transpose(-1, -2)

    return vertical(horizontal(x)) if horizontal_first else horizontal(vertical(x))


class DINOv2Preprocessor:
    """RGB, proportional bicubic resize, centered padding, then normalization.

    ``size`` is the square trial input size, not a training-size decision.
    Padding uses the nearest 8-bit RGB representation of the checkpoint mean,
    so its normalized value is approximately (rather than exactly) zero.
    ``filter_device`` is where batched full-frame filters run, e.g. "cuda".
    ``resize_device`` makes ``prepare_crops`` resize and normalize there with
    exact Pillow integer arithmetic (bitwise equal tensors); None keeps Pillow.
    """

    def __init__(self, size=518, *, wire_localization=False, static_mask=None, crop_size=512,
                 image_filters=(), filter_device="cpu", resize_device=None, wire_detector="heuristic",
                 wire_mask_provider=None):
        if type(size) is not int or size <= 0 or size % 14:
            raise ValueError("size must be a positive integer divisible by 14")
        if type(crop_size) is not int or crop_size <= 0:
            raise ValueError("crop_size must be a positive integer")
        if wire_detector not in ("heuristic", "nnunet"):
            raise ValueError("wire_detector must be heuristic or nnunet")
        self.size = size
        # nnU-Net supplies the wire used to place the crop, so localization stays on.
        self.wire_detector = wire_detector
        self.wire_localization = bool(wire_localization) or wire_detector == "nnunet"
        self.wire_mask_provider = wire_mask_provider
        self.static_mask = static_mask
        self.crop_size = crop_size
        unknown = set(image_filters) - set(IMAGE_FILTERS)
        if unknown:
            raise ValueError(f"Unknown image filters: {sorted(unknown)}")
        if {"vessel_enhancement", "contrast_vessel_enhancement"} <= set(image_filters):
            raise ValueError("vessel_enhancement and contrast_vessel_enhancement are alternatives")
        self.image_filters = tuple(name for name in IMAGE_FILTERS if name in image_filters)
        self.filter_device = filter_device
        self.padding_rgb = tuple(round(value * 255) for value in MEAN)
        self.mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
        self.resize_device = None if resize_device is None else torch.device(resize_device)
        # The same CPU float32 operations as prepare_image, once per 8-bit level.
        levels = torch.arange(256, dtype=torch.uint8).to(torch.float32).div(255).view(1, 1, 256)
        self.level_table = ((levels - self.mean) / self.std).reshape(3, 256)
        self._tables = {}

    def fit_static_mask(self, dataset):
        """Fit the static overlay mask on training episodes for wire localization."""
        from guidewire.data.wire_localization import fit_static_mask
        self.static_mask = fit_static_mask(dataset)
        return self.static_mask

    @property
    def needs_static_mask(self):
        return self.wire_localization or bool(self.image_filters)

    def filter_images(self, images):
        """Apply the enabled full-frame filters to each image; raw images are returned if none.

        Filters with an ``apply_batch`` process all images at once on
        ``filter_device``; the others run image by image on the CPU.
        """
        from importlib import import_module
        images = list(images)
        for name in self.image_filters:
            module = import_module(f"guidewire.data.image_filters.{name}")
            if hasattr(module, "apply_batch"):
                images = module.apply_batch(images, self.static_mask, device=self.filter_device)
            else:
                images = [module.apply(image, self.static_mask) for image in images]
        return images

    def filter_image(self, image):
        """Apply the enabled full-frame filters; the raw image is returned unchanged if none."""
        return self.filter_images([image])[0]

    def localize_crop_box(self, history, depth_relative_mm, case_id=None):
        """Return the wire-localized crop box (left, top, right, bottom).

        The heuristic detector uses notebook 08 recurring pieces. The nnU-Net
        detector uses the mask returned by ``wire_mask_provider``.
        """
        if self.wire_detector == "nnunet":
            from guidewire.data.wire_localization import crop_box_from_wire_mask
            if self.wire_mask_provider is None:
                raise ValueError("nnU-Net wire detection needs a wire mask provider")
            mask = self.wire_mask_provider(history, case_id)
            frame = history[-1]
            shape = getattr(mask, "shape", None)
            if shape is None or tuple(shape) != (frame.height, frame.width):
                raise ValueError("nnU-Net mask shape does not match the newest history frame")
            return crop_box_from_wire_mask(mask, crop_size=self.crop_size)
        from guidewire.data.wire_localization import localize_wire_crop
        return localize_wire_crop(
            history,
            depth_relative_mm,
            static_mask=self.static_mask,
            crop_size=self.crop_size,
            device=self.filter_device,
        )

    def scan(self, image, *, goal=False):
        """CPU half of ``prepare_batch`` for one frame, safe to run on loader threads.

        Computes what the device stages read: the frame's grayscale and ignore
        mask, when a filter or (for history frames) the wire crop needs them.
        With a GPU ``filter_device``, ``prepare_batch`` scans the frames there
        instead, so this only wraps the image.
        """
        from guidewire.data.batch_preparation import scan
        needed = bool(self.image_filters) or (self.wire_localization and not goal)
        return scan(image, self.static_mask, masks=needed and torch.device(self.filter_device).type == "cpu")

    def prepare_batch(self, goals, histories, *, model_history="all", case_ids=None):
        """Batched ``prepare_case`` on ``filter_device``; see ``batch_preparation.prepare_batch``.

        Returns ``goal`` [B,3,H,W], ``history`` [B,T,3,H,W] and ``crop_boxes``
        with the same values as ``prepare_case``, without previews or geometry.
        ``case_ids`` selects each case's nnU-Net mask when that detector places the crop.
        """
        from guidewire.data.batch_preparation import prepare_batch
        return prepare_batch(self, goals, histories, model_history=model_history, case_ids=case_ids)

    def preview_image(self, image):
        """Return the model's RGB preview and geometry before normalization."""
        return fit_square(image.convert("RGB"), self.size, self.padding_rgb)

    def prepare_image(self, image):
        """Return a normalized [3,H,W] tensor, RGB preview, and geometry.

        Preview pixels are exactly those converted to the model tensor. The
        geometry uses Pillow's (width, height) convention; padding is L,T,R,B.
        """
        preview, geometry = self.preview_image(image)
        # A writable byte copy avoids sharing storage with the Pillow image.
        pixels = torch.frombuffer(bytearray(preview.tobytes()), dtype=torch.uint8)
        # Pillow stores [height,width,RGB]; PyTorch expects [RGB,height,width].
        pixels = pixels.reshape(self.size, self.size, 3).permute(2, 0, 1)
        tensor = (pixels.to(torch.float32).div(255) - self.mean) / self.std
        return {"tensor": tensor.contiguous(), "preview": preview, "geometry": geometry}

    @staticmethod
    def crop_pixels(images, box, *, pin=False):
        """uint8 [N,C,h,w] of ``images`` cropped to ``box``; C is 1 if all are "L", else RGB 3."""
        crops = [image.crop(box) for image in images]
        if all(crop.mode == "L" for crop in crops):
            arrays = [np.asarray(crop)[None] for crop in crops]
        else:
            # "L" to RGB repeats the level, like convert("RGB") in prepare_image.
            arrays = [np.asarray(crop.convert("RGB")).transpose(2, 0, 1) for crop in crops]
        pixels = torch.from_numpy(np.ascontiguousarray(np.stack(arrays)))
        return pixels.pin_memory() if pin else pixels

    def prepare_pixels(self, pixels):
        """``prepare_image`` tensors [N,3,S,S] of uint8 crops [N,C,h,w], on their device.

        Bitwise equal to Pillow: an exact integer bicubic resize, the same
        centered padding, and a lookup of the CPU-normalized value of each level.
        """
        height, width = pixels.shape[-2:]
        scale = self.size / max(width, height)
        resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.size - resized_w) // 2, (self.size - resized_h) // 2
        device = pixels.device
        if device not in self._tables:
            channel = torch.arange(3).view(1, 3, 1, 1) * 256
            padding = torch.tensor(self.padding_rgb).view(1, 3, 1, 1)
            self._tables[device] = (self.level_table.to(device), channel.to(device), padding.to(device))
        table, channel, padding = self._tables[device]
        levels = padding.expand(len(pixels), 3, self.size, self.size).clone()
        levels[..., top:top + resized_h, left:left + resized_w] = (
            pil_bicubic_resize(pixels, (resized_h, resized_w)).long())
        return torch.take(table, levels + channel)

    def prepare_crops(self, images, box):
        """``prepare_image`` tensors of ``images`` cropped to ``box``, on ``resize_device`` if set."""
        if self.resize_device is None:
            return [self.prepare_image(image.crop(box))["tensor"] for image in images]
        return self.prepare_pixels(self.crop_pixels(images, box).to(self.resize_device))

    def prepare_case(self, case):
        """Prepare one raw case; goal [3,H,W], history [6,3,H,W].

        Metadata is copied unchanged, not normalized or used as image input.
        Previews and geometry retain separate goal/history roles as well.
        """
        check_history(case)
        crop_box = (
            self.localize_crop_box(
                case["history"], case["depth_relative_mm"], case.get("case_id")
            )
            if self.wire_localization
            else None
        )
        goal_image, *history_images = self.filter_images([case["goal"], *case["history"]])
        if crop_box is not None:
            goal_image = goal_image.crop(crop_box)
            history_images = [frame.crop(crop_box) for frame in history_images]
        goal = self.prepare_image(goal_image)
        history = [self.prepare_image(frame) for frame in history_images]
        preparation = {
            "checkpoint": CHECKPOINT,
            "size": self.size,
            "interpolation": "Pillow bicubic",
            "padding_rgb": self.padding_rgb,
            "mean": MEAN,
            "std": STD,
            "pixel_scale": "uint8 / 255",
        }
        if crop_box is not None:
            preparation.update({
                "wire_localization": True,
                "wire_detector": self.wire_detector,
                "wire_crop_size": self.crop_size,
                "wire_crop_box_ltrb": crop_box,
            })
        if self.image_filters:
            preparation["image_filters"] = self.image_filters
        return assemble_case(case, goal, history, preparation)


def _dilate(x, size):
    """Square max filter on [N,1,H,W] as two 1-D passes; edges replicate."""
    radius = size // 2
    x = F.max_pool2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"),
                     (1, size), stride=1)
    return F.max_pool2d(F.pad(x, (0, 0, radius, radius), mode="replicate"),
                        (size, 1), stride=1)


def black_tophat(image, size):
    """Return closing(image) - image for a ``size`` square window.

    Keeps dark structures narrower than the window (the wire) and removes
    smooth background. ``image`` is a float [H,W] or [N,1,H,W] tensor; the
    result has the same shape, is non-negative, and runs on the input device.
    """
    if type(size) is not int or size < 3 or size % 2 == 0:
        raise ValueError("size must be an odd integer of at least 3")
    if not torch.is_floating_point(image):
        raise ValueError("image must be a floating-point tensor")
    if image.ndim == 2:
        x = image[None, None]
    elif image.ndim == 4 and image.shape[1] == 1:
        x = image
    else:
        raise ValueError("Expected image [H, W] or [N, 1, H, W]")
    # Closing is erosion of the dilation; erosion is a max filter on -x.
    closing = -_dilate(-_dilate(x, size), size)
    # Closing is never below the input, so the difference is non-negative.
    return (closing - x).reshape(image.shape)


def check_crop_size(size):
    """Crops must be a positive multiple of ResNet's total stride of 32."""
    if type(size) is not int or size <= 0 or size % 32:
        raise ValueError("crop size must be a positive multiple of 32")


def _in_frame_crop_origin(image_size, center, size, tip_xy, logo_top_left):
    width, height = image_size
    if size > min(width, height):
        raise ValueError("crop size must fit inside both image dimensions")
    cx, cy = center
    tx, ty = center
    if tip_xy is not None:
        tx, ty = (math.floor(value + 0.5) for value in tip_xy)
        if not (0 <= tx < width and 0 <= ty < height):
            raise ValueError("tip_xy is outside the image")

    min_left = max(0, max(cx, tx) - size + 1)
    max_left = min(width - size, cx, tx)
    min_top = max(0, max(cy, ty) - size + 1)
    max_top = min(height - size, cy, ty)
    if min_left > max_left or min_top > max_top:
        raise ValueError("goal and tip cannot fit together in this crop size")

    limits = [(max_left, max_top)]
    if logo_top_left is not None:
        lx, ly = logo_top_left
        if type(lx) is not int or type(ly) is not int or not (0 <= lx < width and 0 <= ly < height):
            raise ValueError("logo_top_left must be an integer pixel inside the image")
        if not (cx >= lx and cy >= ly):
            # Avoid the bottom-right rectangle by ending left of it or above it.
            limits = [(min(max_left, lx - size), max_top),
                      (max_left, min(max_top, ly - size))]

    centered_left, centered_top = cx - size // 2, cy - size // 2
    candidates = [
        (min(max(centered_left, min_left), left_limit),
         min(max(centered_top, min_top), top_limit))
        for left_limit, top_limit in limits
        if min_left <= left_limit and min_top <= top_limit
    ]
    if not candidates:
        raise ValueError("no in-frame crop at this size can keep the requested points and exclude the logo")
    return min(candidates, key=lambda point:
               (point[0] - centered_left) ** 2 + (point[1] - centered_top) ** 2)


def goal_crop(image, goal_xy, size, *, mode="L", keep_in_frame=False,
              tip_xy=None, logo_top_left=None):
    """Crop a ``size`` square around ``goal_xy`` at 1x scale.

    Returns the crop, converted to Pillow ``mode`` (grayscale by default), and
    its geometry. Box parts outside the image repeat the nearest edge pixel;
    ``padding_ltrb`` counts them per side and ``resized_size_wh`` is the size
    of the content taken from the image. With ``keep_in_frame``, shift the
    centered window inward as needed and require the square to fit the image.
    This mode can also retain ``tip_xy`` and exclude the rectangle from
    ``logo_top_left`` to the lower-right frame edge. A goal inside that
    rectangle takes precedence. Impossible combinations raise ValueError.
    """
    check_crop_size(size)
    converted = image.convert(mode)
    width, height = converted.size
    # Round half up; Python's round() sends .5 to the nearest even pixel.
    cx, cy = (math.floor(value + 0.5) for value in goal_xy)
    if not (0 <= cx < width and 0 <= cy < height):
        raise ValueError("goal_xy is outside the image")
    left, top = cx - size // 2, cy - size // 2
    if keep_in_frame:
        left, top = _in_frame_crop_origin(
            image.size, (cx, cy), size, tip_xy, logo_top_left
        )
    elif tip_xy is not None or logo_top_left is not None:
        raise ValueError("tip_xy and logo_top_left require keep_in_frame=True")
    right, bottom = left + size, top + size
    pad_l, pad_t = max(0, -left), max(0, -top)
    pad_r, pad_b = max(0, right - width), max(0, bottom - height)
    inner = converted.crop((left + pad_l, top + pad_t, right - pad_r, bottom - pad_b))
    inner_w, inner_h = inner.size

    crop = Image.new(mode, (size, size))
    crop.paste(inner, (pad_l, pad_t))
    # Stretch the outermost content column or row over each padding strip.
    # Rows go last and span the full width, so corners take the corner pixel.
    nearest = Image.Resampling.NEAREST
    if pad_l:
        edge = crop.crop((pad_l, pad_t, pad_l + 1, pad_t + inner_h))
        crop.paste(edge.resize((pad_l, inner_h), nearest), (0, pad_t))
    if pad_r:
        edge = crop.crop((size - pad_r - 1, pad_t, size - pad_r, pad_t + inner_h))
        crop.paste(edge.resize((pad_r, inner_h), nearest), (size - pad_r, pad_t))
    if pad_t:
        edge = crop.crop((0, pad_t, size, pad_t + 1))
        crop.paste(edge.resize((size, pad_t), nearest), (0, 0))
    if pad_b:
        edge = crop.crop((0, size - pad_b - 1, size, size - pad_b))
        crop.paste(edge.resize((size, pad_b), nearest), (0, size - pad_b))
    return crop, {
        "original_size_wh": image.size,
        "crop_box_ltrb": (left, top, right, bottom),
        "resized_size_wh": (inner_w, inner_h),
        "padding_ltrb": (pad_l, pad_t, pad_r, pad_b),
    }


def _check_stats(stats):
    mean, std = stats
    if not (math.isfinite(mean) and math.isfinite(std) and std > 0):
        raise ValueError("channel stats must be a finite mean and positive std")
    return (float(mean), float(std))


def _gray_tensor(images, size):
    """Stack ``size`` square Pillow "L" images into floats [N,S,S] in 0-1."""
    # A writable byte copy avoids sharing storage with the Pillow images.
    data = bytearray(b"".join(image.tobytes() for image in images))
    pixels = torch.frombuffer(data, dtype=torch.uint8)
    return pixels.reshape(len(images), size, size).to(torch.float32).div(255)


class WirePreprocessor:
    """Goal-centered native-resolution grayscale crops for the frozen ResNet.

    One crop box around ``goal_xy`` serves the unmarked goal and all six
    history frames, since the view is fixed within a case. ``raw`` repeats
    the grayscale crop to three channels with ImageNet normalization.
    ``enhanced`` uses channels raw, black top-hat, and difference; top-hat
    and difference are in 0-1 pixel units, standardized by the given stats
    (see ``channel_stats``). ``zero_channels`` are zeroed after normalization
    for ablations. ``context_size`` adds a downscaled full view per image.
    ``random_center_seed`` is a control: crops center on a seeded random
    point far from the goal instead of on ``goal_xy``.
    """

    def __init__(self, crop_size=256, channels="raw", *, tophat_size=11,
                 difference="median", tophat_stats=(0.0, 1.0),
                 difference_stats=(0.0, 1.0), zero_channels=(), context_size=None,
                 random_center_seed=None):
        # Kept so with_options can rebuild this configuration with changes.
        self._options = {key: value for key, value in locals().items()
                         if key not in ("self", "__class__")}
        check_crop_size(crop_size)
        if channels not in WIRE_CHANNEL_MODES:
            raise ValueError("channels must be one of {}".format(WIRE_CHANNEL_MODES))
        if type(tophat_size) is not int or tophat_size < 3 or tophat_size % 2 == 0:
            raise ValueError("tophat_size must be an odd integer of at least 3")
        if difference not in DIFFERENCE_MODES:
            raise ValueError("difference must be one of {}".format(DIFFERENCE_MODES))
        if any(type(c) is not int or c not in (0, 1, 2) for c in zero_channels):
            raise ValueError("zero_channels may only contain 0, 1, and 2")
        if context_size is not None:
            check_crop_size(context_size)
        if random_center_seed is not None and type(random_center_seed) is not int:
            raise ValueError("random_center_seed must be an integer or None")
        self.crop_size = crop_size
        self.channels = channels
        self.tophat_size = tophat_size
        self.difference = difference
        self.tophat_stats = _check_stats(tophat_stats)
        self.difference_stats = _check_stats(difference_stats)
        self.zero_channels = tuple(sorted(set(zero_channels)))
        self.context_size = context_size
        self.random_center_seed = random_center_seed
        self.mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)

    def with_options(self, **changes):
        """A new WirePreprocessor with this configuration plus ``changes``."""
        return WirePreprocessor(**{**self._options, **changes})

    def _center(self, case):
        """Crop center: ``goal_xy``, or the random-center control's seeded point.

        The control point is at least ``crop_size / 2`` from the goal and
        inside the image. It is seeded per case, so every call and rerun
        picks the same point for the same case.
        """
        if self.random_center_seed is None:
            return case["goal_xy"]
        width, height = case["goal_raw"].size
        goal_x, goal_y = case["goal_xy"]
        rng = random.Random("{}:{}:{}:{}".format(
            self.random_center_seed, case.get("case_id"), goal_x, goal_y))
        for _ in range(10000):
            x, y = rng.randrange(width), rng.randrange(height)
            if math.hypot(x - goal_x, y - goal_y) >= self.crop_size / 2:
                return [x, y]
        raise ValueError("No point inside the image is crop_size / 2 from goal_xy")

    def _normalize(self, gray, tophat=None, difference=None):
        """Model tensors [N,3,S,S] from 0-1 gray crops and wire channels [N,S,S]."""
        if self.channels == "raw":
            tensor = (gray[:, None].expand(-1, 3, -1, -1) - self.mean) / self.std
        else:
            tensor = torch.stack([
                (gray - MEAN[0]) / STD[0],
                (tophat - self.tophat_stats[0]) / self.tophat_stats[1],
                (difference - self.difference_stats[0]) / self.difference_stats[1],
            ], dim=1)
        for channel in self.zero_channels:
            tensor[:, channel] = 0
        return tensor

    def _crop_case(self, case):
        """Crop goal_raw and history with one box; returns crops, gray [7,S,S], center."""
        check_history(case)
        if len(case["goal_xy"]) != 2:
            raise ValueError("Expected goal_xy to hold two coordinates")
        center = self._center(case)
        crops = [goal_crop(image, center, self.crop_size)
                 for image in [case["goal_raw"], *case["history"]]]
        return crops, _gray_tensor([crop for crop, _ in crops], self.crop_size), center

    def _wire_channels(self, gray):
        """Unnormalized top-hat and difference for gray [goal, *history] crops."""
        tophat = black_tophat(gray[:, None], self.tophat_size)[:, 0]
        history = gray[1:]
        if self.difference == "median":
            # Six frames have two middle values; their mean is the median.
            difference = history - history.sort(dim=0).values[2:4].mean(dim=0)
        else:
            difference = torch.zeros_like(history)
            difference[1:] = history[1:] - history[:-1]
        # The goal has no timeline, so its difference channel is zero.
        return tophat, torch.cat([torch.zeros_like(gray[:1]), difference])

    def _context(self, image):
        """Downscaled full view: normalized [3,C,C] tensor, preview, geometry."""
        preview, geometry = fit_square(image.convert("L"), self.context_size, CONTEXT_FILL)
        gray = _gray_tensor([preview], self.context_size)[0]
        tensor = (gray.expand(3, -1, -1) - self.mean) / self.std
        return {"tensor": tensor.contiguous(), "preview": preview, "geometry": geometry}

    def prepare_image(self, image, goal_xy):
        """Return a normalized [3,S,S] tensor, grayscale preview, and geometry.

        A single image has no timeline, so in ``enhanced`` mode its difference
        channel is zero, as for the goal.
        """
        crop, geometry = goal_crop(image, goal_xy, self.crop_size)
        gray = _gray_tensor([crop], self.crop_size)
        if self.channels == "raw":
            tensor = self._normalize(gray)
        else:
            tophat = black_tophat(gray[:, None], self.tophat_size)[:, 0]
            tensor = self._normalize(gray, tophat, torch.zeros_like(gray))
        return {"tensor": tensor[0].contiguous(), "preview": crop, "geometry": geometry}

    def prepare_case(self, case):
        """Prepare one raw case; goal [3,S,S], history [6,3,S,S].

        The goal comes from ``goal_raw`` so the target marking is not cropped.
        Metadata is copied unchanged, as in ``DINOv2Preprocessor``. With
        ``context_size`` set, ``goal_context`` [3,C,C] and ``history_context``
        [6,3,C,C] are added; ``zero_channels`` does not apply to them.
        """
        crops, gray, center = self._crop_case(case)
        if self.channels == "raw":
            tensors = self._normalize(gray)
        else:
            tensors = self._normalize(gray, *self._wire_channels(gray))
        goal, *history = [
            {"tensor": tensor.clone(), "preview": crop, "geometry": geometry}
            for tensor, (crop, geometry) in zip(tensors, crops)]
        preparation = {
            "preprocessor": type(self).__name__,
            "crop_size": self.crop_size,
            "channels": self.channels,
            "crop_center": "goal_xy rounded half up",
            "outside_fill": "edge replication",
            "resize": None,
            "grayscale": "Pillow L",
            "mean": MEAN,
            "std": STD,
            "pixel_scale": "uint8 / 255",
            "zero_channels": self.zero_channels,
        }
        if self.random_center_seed is not None:
            preparation.update({
                "crop_center": "random-center control: seeded point >= crop_size / 2 "
                               "from goal_xy, rounded half up",
                "random_center_seed": self.random_center_seed,
                "random_center_xy": tuple(center),
            })
        if self.channels == "enhanced":
            preparation.update({
                "channel_order": ("raw", "black_tophat", "difference"),
                "raw_normalization": "ImageNet channel 0",
                "tophat_size": self.tophat_size,
                "difference": self.difference,
                "median": "mean of the two middle history values",
                "goal_difference": "zeros (the goal has no timeline)",
                "wire_pixel_scale": "uint8 / 255, then (value - mean) / std",
                "tophat_stats": self.tophat_stats,
                "difference_stats": self.difference_stats,
            })
        prepared = assemble_case(case, goal, history, preparation)
        if self.context_size is not None:
            goal = self._context(case["goal_raw"])
            history = [self._context(frame) for frame in case["history"]]
            prepared["goal_context"] = goal["tensor"]
            prepared["history_context"] = torch.stack([frame["tensor"] for frame in history])
            prepared["previews"]["goal_context"] = goal["preview"]
            prepared["previews"]["history_context"] = [frame["preview"] for frame in history]
            prepared["preparation"].update({
                "context_size": self.context_size,
                "context": "Pillow L, proportional bicubic resize, centered padding, "
                           "repeated to three channels, ImageNet normalization",
                "context_fill": CONTEXT_FILL,
                "goal_context": goal["geometry"],
                "history_context": [frame["geometry"] for frame in history],
            })
        return prepared


# Wire-only flags, keyed by their WirePreprocessor argument names.
WIRE_FLAGS = {"crop_size": "--crop-size", "channels": "--channels",
              "tophat_size": "--tophat-size", "difference": "--difference",
              "context_size": "--context-size"}


def add_preprocessor_arguments(parser):
    """Add the shared model-input flags; ``build_preprocessor`` reads them.

    Wire defaults are applied there, so flags given for the other
    preprocessor can be rejected instead of silently ignored.
    """
    group = parser.add_argument_group("model input preparation")
    group.add_argument("--preprocessor", choices=("dinov2", "wire"), default="dinov2")
    group.add_argument("--size", type=int, default=None,
                       help="dinov2 input size, a multiple of 14 (default 518)")
    group.add_argument("--crop-size", type=int, default=None,
                       help="wire crop size, a multiple of 32 (default 256)")
    group.add_argument("--channels", choices=WIRE_CHANNEL_MODES, default=None,
                       help="wire channel mode (default raw)")
    group.add_argument("--tophat-size", type=int, default=None,
                       help="enhanced top-hat window, odd (default 11)")
    group.add_argument("--difference", choices=DIFFERENCE_MODES, default=None,
                       help="enhanced difference channel (default median)")
    group.add_argument("--context-size", type=int, default=None,
                       help="wire full-view context size, a multiple of 32 (default off)")


def build_preprocessor(args):
    """Build the preprocessor selected by ``add_preprocessor_arguments`` flags.

    Raises ValueError for flags that do not apply to the selected options.
    """
    given = {name: getattr(args, name) for name in WIRE_FLAGS
             if getattr(args, name) is not None}
    if args.preprocessor == "dinov2":
        if given:
            raise ValueError("{} only apply to --preprocessor wire".format(
                ", ".join(WIRE_FLAGS[name] for name in given)))
        return DINOv2Preprocessor(size=518 if args.size is None else args.size)
    if args.size is not None:
        raise ValueError("--size applies to --preprocessor dinov2; use --crop-size with wire")
    if given.get("channels") != "enhanced":
        unused = [WIRE_FLAGS[name] for name in ("tophat_size", "difference") if name in given]
        if unused:
            raise ValueError("{} only apply to --channels enhanced".format(", ".join(unused)))
    return WirePreprocessor(**given)


def channel_stats(preprocessor, cases):
    """Top-hat and difference (mean, std) over the history crops of ``cases``.

    Call this on TRAINING cases only; validation or test statistics would
    leak into preprocessing. Uses the preprocessor's crop, top-hat, and
    difference settings and ignores its current stats. The goal is excluded
    because its difference channel is zero by design. Returns keyword
    arguments for ``WirePreprocessor``.
    """
    totals = {"tophat": [0.0, 0.0, 0], "difference": [0.0, 0.0, 0]}
    for case in cases:
        _, gray, _ = preprocessor._crop_case(case)
        tophat, difference = preprocessor._wire_channels(gray)
        for name, values in (("tophat", tophat[1:]), ("difference", difference[1:])):
            values = values.double()
            totals[name][0] += values.sum().item()
            totals[name][1] += values.square().sum().item()
            totals[name][2] += values.numel()
    if not totals["tophat"][2]:
        raise ValueError("channel_stats needs at least one case")
    stats = {}
    for name, (total, squares, count) in totals.items():
        mean = total / count
        stats[name + "_stats"] = (mean, math.sqrt(max(squares / count - mean ** 2, 0.0)))
    return stats


def standardize_wire_channels(preprocessor, cases):
    """``preprocessor`` with top-hat/difference stats fitted on ``cases``.

    Like ``channel_stats``, call this on TRAINING cases only. The stats use
    no labels; they are recorded in each ``preparation`` record.
    """
    return preprocessor.with_options(**channel_stats(preprocessor, cases))
