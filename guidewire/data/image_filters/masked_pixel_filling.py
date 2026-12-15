"""Masked-pixel filling from notebooks/results/05_masked_pixel_filling.ipynb.

Port of Technique 5: combine the 15 px frame edge, the fitted static
overlay mask (padded fixed-overlay boxes, including the warning text) and the
per-frame cursor mask into one ignore mask, then refill every ignored pixel by
normalized convolution from sigma = 3, doubling sigma until each masked pixel
has at least 0.05 unmasked support. Unmasked pixels are left untouched and the
cleaned grayscale frame is returned as RGB.

The filtering runs in PyTorch on batches of frames, so it can use the GPU.
It mirrors the notebook's scipy.ndimage arithmetic: the same truncated
Gaussian kernels, edge replication ("nearest"), axis order, and float32
intermediates; tests/test_image_filter_masked_pixel_filling.py keeps the
scipy version as the reference. Only the ignore mask (connected cursor
pieces) is computed on the CPU.
"""

from PIL import Image
import torch

from guidewire.data.image_filters.torch_ops import FILL_SIGMA, exact_float32, frame_batches, smooth_fill


# Every filter refills ignored pixels at this width, so batches share the refilled frames.
SIGMA = FILL_SIGMA
# Frames filtered together; bounds GPU memory at the native frame size.
CHUNK_SIZE = 16


def respond(clean, ignore):
    """[N,1,H,W] refilled float32 gray (``ignore`` is unused) -> [N,H,W] uint8 refilled frames."""
    return torch.round(clean * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def apply_batch(images, static_mask, *, device="cpu", chunk_size=CHUNK_SIZE):
    """Return each image as RGB with edge, overlay and cursor pixels smoothly refilled, in input order.

    Frames of one size are filtered together on ``device`` in groups of
    ``chunk_size``; results do not depend on the grouping.
    """
    images = list(images)
    outputs = [None] * len(images)
    with torch.inference_mode(), exact_float32():
        for group, gray, ignore in frame_batches(images, static_mask, device=device,
                                                 chunk_size=chunk_size):
            for index, frame in zip(group, respond(smooth_fill(gray, ignore, sigma=SIGMA), ignore).cpu().numpy()):
                outputs[index] = Image.fromarray(frame).convert("RGB")
    return outputs


def apply(image, static_mask, *, device="cpu"):
    """Return ``image`` as RGB with edge, overlay and cursor pixels smoothly refilled."""
    return apply_batch([image], static_mask, device=device)[0]
