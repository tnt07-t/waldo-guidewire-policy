"""Vessel enhancement from notebooks/results/09_vessel_enhancement.ipynb.

Port of Technique 9 (``frangi_comparison``, finalized ``resp_995``):
build the edge/static-overlay/cursor ignore mask, refill ignored pixels
(``clean_frame``), then apply a multiscale Frangi filter for dark tubes
(sigmas 3, 4.5, 6, 8; beta 0.5) whose sensitivity ``c`` is half the 99.5th
percentile of the per-pixel max-over-scales Hessian norm on usable pixels.
Ignored pixels are zeroed and the continuous 0-1 response is returned as an
8-bit gray RGB image (``rint(response * 255)``): vessels bright, background dark.
The notebook runs this per frame (goal and f6 alike), so no other frame is used.

The filtering runs in PyTorch on batches of frames, so it can use the GPU.
It mirrors the notebook's scipy.ndimage arithmetic: the same truncated
Gaussian (derivative) kernels, edge replication ("nearest"), axis order, and
float32 intermediates; tests/test_image_filter_vessel_enhancement.py keeps
the scipy version as the reference. Only the ignore mask (connected cursor
pieces) is computed on the CPU.
"""

from PIL import Image
import torch

from guidewire.data.image_filters.torch_ops import (
    correlate,
    exact_float32,
    frame_batches,
    gaussian_kernel,
    smooth_fill,
)


VESSEL_SIGMAS = (3.0, 4.5, 6.0, 8.0)
BETA = 0.5
C_QUANTILE = 0.995
# Frames filtered together; bounds GPU memory near 2 GB at the native frame size.
CHUNK_SIZE = 16


def hessian_kernels(sigma):
    smooth, first, second = (gaussian_kernel(sigma, order) for order in (0, 1, 2))
    # Channels are hyy, hxx, hxy: scipy orders (2,0), (0,2), (1,1); rows (H) first.
    return [second, smooth, first], [smooth, second, first]


def hessian_eigenvalues(gray, sigma, *, kernels=None):
    """Scale-normalized Hessian eigenvalues (l1, l2) with |l1| <= |l2|, [N,1,H,W] each."""
    scale = sigma * sigma
    vertical, horizontal = hessian_kernels(sigma) if kernels is None else kernels
    rows = correlate(gray, vertical, 2)
    hyy, hxx, hxy = (correlate(rows, horizontal, 3) * scale).split(1, dim=1)
    half_trace = (hxx + hyy) / 2
    root = torch.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    first, second = half_trace + root, half_trace - root
    swap = first.abs() < second.abs()
    return torch.where(swap, first, second), torch.where(swap, second, first)


def quantile_c(eigenvalues, valid, quantile=C_QUANTILE):
    """Frangi ``c`` per frame: half the ``quantile`` of the max-over-scales Hessian norm on ``valid``."""
    norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues]).amax(0)
    c = torch.zeros(len(norm), 1, 1, 1, dtype=torch.float32, device=norm.device)
    for index in range(len(norm)):
        values = norm[index][valid[index]]
        if values.numel():
            c[index] = 0.5 * torch.quantile(values.double(), quantile).float()
    return c


def vesselness(eigenvalues, *, c, beta=BETA):
    """Frangi vesselness for dark tubes (l2 > 0), maximum over scales, 0-1."""
    out = torch.zeros_like(eigenvalues[0][0])
    for l1, l2 in eigenvalues:
        safe = torch.where(l2 == 0, torch.full_like(l2, 1e-12), l2)
        blobness = (l1 / safe) ** 2
        strength = l1 * l1 + l2 * l2
        value = (torch.exp(-blobness / (2 * beta * beta))
                 * (1 - torch.exp(-strength / (2 * c * c))))
        out = torch.maximum(out, torch.where(l2 > 0, value, torch.zeros_like(value)))
    # A frame without positive c has no usable contrast scale.
    return torch.where(c > 0, out, torch.zeros_like(out))


def cleaned_vesselness(clean, ignore):
    """Continuous [N,1,H,W] vessel response from cleaned grayscale and an ignore mask."""
    eigenvalues = [hessian_eigenvalues(clean, sigma) for sigma in VESSEL_SIGMAS]
    response = vesselness(eigenvalues, c=quantile_c(eigenvalues, ~ignore))
    return torch.where(ignore, torch.zeros_like(response), response)


def _respond(gray, ignore):
    """[N,1,H,W] float32 gray and bool ignore -> [N,H,W] uint8 vessel response."""
    response = cleaned_vesselness(smooth_fill(gray, ignore), ignore)
    return torch.round(response * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def apply_batch(images, static_mask, *, device="cpu", chunk_size=CHUNK_SIZE):
    """Return the vessel response of each image as gray RGB, in input order.

    Frames of one size are filtered together on ``device`` in groups of
    ``chunk_size``; results do not depend on the grouping.
    """
    images = list(images)
    outputs = [None] * len(images)
    with torch.inference_mode(), exact_float32():
        for group, gray, ignore in frame_batches(images, static_mask, device=device,
                                                 chunk_size=chunk_size):
            for index, frame in zip(group, _respond(gray, ignore).cpu().numpy()):
                outputs[index] = Image.fromarray(frame).convert("RGB")
    return outputs


def apply(image, static_mask, *, device="cpu"):
    """Return the 99.5th-percentile-``c`` Frangi dark-vessel response of ``image`` as gray RGB."""
    return apply_batch([image], static_mask, device=device)[0]
