"""Background flattening from notebooks/results/06_background_flattening.ipynb.

Port of Technique 6: build the ignore mask (15 px frame edge, fitted
static overlay mask and per-frame cursor), refill ignored pixels from their
surroundings (sigma = 3 normalized convolution) so they do not leak into the
background estimate, then divide the cleaned grayscale frame by its sigma = 60
Gaussian blur, scale to mean 0.5 and clip to [0, 1]. Ignored pixels read 0.5.
The flattened channel is mapped back to 8 bits and returned as RGB.

The filtering runs in PyTorch on batches of frames, so it can use the GPU.
It mirrors the notebook's scipy.ndimage arithmetic: the same truncated
Gaussian kernels, edge replication ("nearest"), axis order, and float32
intermediates; tests/test_image_filter_background_flattening.py keeps the
scipy version as the reference. Only the ignore mask (connected cursor
pieces) is computed on the CPU.
"""

from PIL import Image
import torch

from guidewire.data.image_filters.torch_ops import exact_float32, frame_batches, gaussian, smooth_fill


SIGMA = 60.0
# Frames filtered together; bounds GPU memory at the native frame size.
CHUNK_SIZE = 16


def _flatten(gray, ignore):
    """[N,1,H,W] float32 gray and bool ignore -> [N,H,W] uint8 flattened frames."""
    clean = smooth_fill(gray, ignore)
    flat = (0.5 * clean / gaussian(clean, SIGMA).clamp_min(1e-3)).clamp(0.0, 1.0)
    flat = torch.where(ignore, torch.full_like(flat, 0.5), flat)
    return torch.round(flat * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def apply_batch(images, static_mask, *, device="cpu", chunk_size=CHUNK_SIZE):
    """Return each image as RGB with slow brightness variation divided out, in input order.

    Frames of one size are filtered together on ``device`` in groups of
    ``chunk_size``; results do not depend on the grouping.
    """
    images = list(images)
    outputs = [None] * len(images)
    with torch.inference_mode(), exact_float32():
        for group, gray, ignore in frame_batches(images, static_mask, device=device,
                                                 chunk_size=chunk_size):
            for index, frame in zip(group, _flatten(gray, ignore).cpu().numpy()):
                outputs[index] = Image.fromarray(frame).convert("RGB")
    return outputs


def apply(image, static_mask, *, device="cpu"):
    """Return ``image`` as RGB with slow brightness variation divided out."""
    return apply_batch([image], static_mask, device=device)[0]
