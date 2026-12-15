"""Wire enhancement from notebooks/results/07_wire_enhancement.ipynb.

Direct port of Technique 7: refill the frame edge, fixed overlays and cursor
from their surroundings, apply a light Gaussian blur (sigma 0.7) and a 7 px
black top-hat (zero on ignored pixels), and scale the response by its
99.9th percentile over usable pixels, as the notebook's
"7 px black top-hat (sigma = 0.7)" panel shows it. The thin dark wire comes
out bright on a dark background.

The filtering runs in PyTorch on batches of frames, so it can use the GPU.
It mirrors the notebook's scipy.ndimage arithmetic: the same truncated
Gaussian kernels, edge replication ("nearest"), operation order, and float32
intermediates; tests/test_image_filter_wire_enhancement.py keeps the scipy
version as the reference. Only the ignore mask (connected cursor pieces) is
computed on the CPU.
"""

from PIL import Image
import torch

from guidewire.data.image_filters.torch_ops import (
    black_tophat,
    exact_float32,
    frame_batches,
    gaussian,
    masked_quantile,
    smooth_fill,
)


WINDOW = 7
BLUR = 0.7
TOP_QUANTILE = 0.999
# Frames filtered together; bounds GPU memory at the native frame size.
CHUNK_SIZE = 16


def respond(clean, ignore):
    """[N,1,H,W] refilled float32 gray and bool ignore -> [N,H,W] uint8 scaled wire top-hat."""
    response = black_tophat(gaussian(clean, BLUR), WINDOW)
    response = torch.where(ignore, torch.zeros_like(response), response)
    top = [max(value, 1e-6) for value in masked_quantile(response, ~ignore, TOP_QUANTILE)]
    # Built as float32 on the CPU: the reference divides float32 by a float32-cast scalar.
    top = torch.tensor(top, dtype=torch.float32).to(clean.device).view(-1, 1, 1, 1)
    scaled = (response / top).clamp(0.0, 1.0)
    return torch.round(scaled * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def _respond(gray, ignore):
    """[N,1,H,W] float32 gray and bool ignore -> [N,H,W] uint8 scaled wire top-hat, refilled first."""
    return respond(smooth_fill(gray, ignore), ignore)


def apply_batch(images, static_mask, *, device="cpu", chunk_size=CHUNK_SIZE):
    """Return the scaled 7 px wire top-hat of each image as gray RGB, in input order.

    Frames of one size are filtered together on ``device`` in groups of
    ``chunk_size``; results do not depend on the grouping.
    """
    images = list(images)
    outputs = [None] * len(images)
    with torch.inference_mode(), exact_float32():
        for group, gray, ignore in frame_batches(images, static_mask, device=device,
                                                 chunk_size=chunk_size):
            for index, frame in zip(group, respond(smooth_fill(gray, ignore), ignore).cpu().numpy()):
                outputs[index] = Image.fromarray(frame).convert("RGB")
    return outputs


def apply(image, static_mask, *, device="cpu"):
    """Full-frame PIL image -> RGB image of the scaled 7 px wire top-hat, same size."""
    return apply_batch([image], static_mask, device=device)[0]
