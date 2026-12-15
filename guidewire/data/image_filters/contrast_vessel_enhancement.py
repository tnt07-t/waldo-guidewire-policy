"""Local-contrast vessel enhancement from ``review_single_frame --vessels contrast``.

Same cleanup as ``vessel_enhancement`` (edge, static-overlay and cursor ignore mask,
refilled ignored pixels), then ``contrast_vesselness``: multiscale Frangi on the log
intensity relative to the local background and texture, with a noise-based ``c`` and
only two-sided tubes kept. Ignored pixels are zeroed and the continuous 0-1 response is
returned as an 8-bit gray RGB image (``rint(response * 255)``): vessels bright,
background dark.

The review script's connected-vessel step (gap bridging, size pruning) is display only
and is not applied here.
"""

from PIL import Image
import torch

from guidewire.data.image_filters.torch_ops import exact_float32, frame_batches, smooth_fill
from guidewire.data.image_filters.vessel_enhancement import contrast_vesselness


# Frames filtered together; bounds GPU memory at the native frame size.
CHUNK_SIZE = 16


def respond(clean, ignore):
    """[N,1,H,W] refilled float32 gray and bool ignore -> [N,H,W] uint8 local-contrast vessel response."""
    response = contrast_vesselness(clean, ignore)
    return torch.round(response * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def apply_batch(images, static_mask, *, device="cpu", chunk_size=CHUNK_SIZE):
    """Return the local-contrast vessel response of each image as gray RGB, in input order.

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
    """Return the local-contrast vessel response of ``image`` as gray RGB."""
    return apply_batch([image], static_mask, device=device)[0]
