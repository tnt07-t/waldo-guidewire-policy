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
import torch.nn.functional as F

from guidewire.data.image_filters.torch_ops import (
    correlate,
    exact_float32,
    frame_batches,
    gaussian,
    gaussian_kernel,
    masked_quantile,
    smooth_fill,
)


VESSEL_SIGMAS = (3.0, 4.5, 6.0, 8.0)
BETA = 0.5
C_QUANTILE = 0.995
# Frames filtered together; bounds GPU memory near 2 GB at the native frame size.
CHUNK_SIZE = 16
# Local-contrast variant (not part of the notebook port). Darkness is measured in log
# intensity against a sigma = 30 background, in units of the sigma = 40 local texture.
CONTRAST = {"log_floor": 0.02, "background": 30.0, "texture": 40.0, "texture_clip": 0.95,
            "texture_floor": 0.25, "c_median": 2.0, "side": 2.0}


def hessian(gray, sigma):
    """Scale-normalized Hessian (hyy, hxx, hxy), [N,1,H,W] each."""
    scale = sigma * sigma
    smooth, first, second = (gaussian_kernel(sigma, order) for order in (0, 1, 2))
    # Channels are hyy, hxx, hxy: scipy orders (2,0), (0,2), (1,1); rows (H) first.
    rows = correlate(gray, [second, smooth, first], 2)
    return (correlate(rows, [smooth, second, first], 3) * scale).split(1, dim=1)


def _eigenvalues(hyy, hxx, hxy):
    half_trace = (hxx + hyy) / 2
    root = torch.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    first, second = half_trace + root, half_trace - root
    swap = first.abs() < second.abs()
    return torch.where(swap, first, second), torch.where(swap, second, first)


def hessian_eigenvalues(gray, sigma):
    """Scale-normalized Hessian eigenvalues (l1, l2) with |l1| <= |l2|, [N,1,H,W] each."""
    return _eigenvalues(*hessian(gray, sigma))


def quantile_c(eigenvalues, valid, quantile=C_QUANTILE):
    """Frangi ``c`` per frame: half the ``quantile`` of the max-over-scales Hessian norm on ``valid``."""
    norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues]).amax(0)
    c = torch.zeros(len(norm), 1, 1, 1, dtype=torch.float32, device=norm.device)
    for index in range(len(norm)):
        values = norm[index][valid[index]]
        if values.numel():
            c[index] = 0.5 * torch.quantile(values.double(), quantile).float()
    return c


def _frangi(l1, l2, c, beta):
    """Per-scale Frangi value for dark tubes (l2 > 0), 0-1."""
    safe = torch.where(l2 == 0, torch.full_like(l2, 1e-12), l2)
    blobness = (l1 / safe) ** 2
    strength = l1 * l1 + l2 * l2
    value = (torch.exp(-blobness / (2 * beta * beta))
             * (1 - torch.exp(-strength / (2 * c * c))))
    return torch.where(l2 > 0, value, torch.zeros_like(value))


def vesselness(eigenvalues, *, c, beta=BETA):
    """Frangi vesselness for dark tubes (l2 > 0), maximum over scales, 0-1."""
    out = torch.zeros_like(eigenvalues[0][0])
    for l1, l2 in eigenvalues:
        out = torch.maximum(out, _frangi(l1, l2, c, beta))
    # A frame without positive c has no usable contrast scale.
    return torch.where(c > 0, out, torch.zeros_like(out))


def cleaned_vesselness(clean, ignore):
    """Continuous [N,1,H,W] vessel response from cleaned grayscale and an ignore mask."""
    eigenvalues = [hessian_eigenvalues(clean, sigma) for sigma in VESSEL_SIGMAS]
    response = vesselness(eigenvalues, c=quantile_c(eigenvalues, ~ignore))
    return torch.where(ignore, torch.zeros_like(response), response)


def relative_contrast(clean, ignore, *, options=CONTRAST):
    """[N,1,H,W] log-intensity detail in units of local texture; vessels negative.

    X-ray attenuation multiplies, so the same dye darkens a bright region by more gray
    levels than a dark one. In log intensity it is the same step everywhere. Dividing by
    the local texture level (clipped so the catheter does not set it, and floored so flat
    regions do not amplify noise) makes a faint mark in a quiet region read as strongly
    as a dark one in busy surroundings.
    """
    valid = (~ignore).float()
    log = torch.log(clean.clamp_min(options["log_floor"]))
    detail = (log - gaussian(log, options["background"])) * valid
    energy = detail * detail
    cap = masked_quantile(energy, ~ignore, options["texture_clip"])
    energy = torch.minimum(energy, torch.tensor(cap, device=energy.device).view(-1, 1, 1, 1))
    window = options["texture"]
    texture = torch.sqrt(gaussian(energy, window) / gaussian(valid, window).clamp_min(1e-3))
    floor = masked_quantile(texture, ~ignore, options["texture_floor"])
    texture = torch.maximum(texture, torch.tensor(floor, device=texture.device).view(-1, 1, 1, 1))
    return detail / texture.clamp_min(1e-6)


def _sample(image, dx, dy):
    """Bilinear ``image`` at every pixel moved by (dx, dy), [N,1,H,W]; edges replicate."""
    height, width = image.shape[-2:]
    rows = torch.arange(height, device=image.device, dtype=image.dtype)[:, None]
    cols = torch.arange(width, device=image.device, dtype=image.dtype)[None, :]
    x = (cols + dx[:, 0]) * (2 / max(width - 1, 1)) - 1
    y = (rows + dy[:, 0]) * (2 / max(height - 1, 1)) - 1
    return F.grid_sample(image, torch.stack((x, y), dim=-1), mode="bilinear",
                         padding_mode="border", align_corners=True)


def _two_sided(detail, sigma, hyy, hxx, hxy, l2, side):
    """How evenly both sides across the tube are brighter than its centre, 0-1.

    The samples sit ``side * sigma`` away along the l2 eigenvector. Beside a step edge
    only the side towards the edge is brighter, so the ratio of the two rises is near 0.
    """
    ax, ay = hxy, l2 - hxx
    bx, by = l2 - hyy, hxy
    first = ax * ax + ay * ay >= bx * bx + by * by
    vx, vy = torch.where(first, ax, bx), torch.where(first, ay, by)
    length = torch.sqrt(vx * vx + vy * vy).clamp_min(1e-12)
    dx, dy = side * sigma * vx / length, side * sigma * vy / length
    smooth = gaussian(detail, sigma)
    rise = [_sample(smooth, sign * dx, sign * dy) - smooth for sign in (1, -1)]
    return torch.minimum(*rise).clamp_min(0) / torch.maximum(*rise).clamp_min(1e-6)


def contrast_vesselness(clean, ignore, *, options=CONTRAST):
    """Frangi on ``relative_contrast`` with a noise-based ``c``, kept only for two-sided tubes.

    ``c`` is ``c_median`` times the median max-over-scales Hessian norm, so it follows
    the background texture rather than the strongest structures in the frame.
    """
    detail = relative_contrast(clean, ignore, options=options)
    hessians = [hessian(detail, sigma) for sigma in VESSEL_SIGMAS]
    eigenvalues = [_eigenvalues(*h) for h in hessians]
    c = 2 * options["c_median"] * quantile_c(eigenvalues, ~ignore, 0.5)
    out = torch.zeros_like(detail)
    for sigma, h, (l1, l2) in zip(VESSEL_SIGMAS, hessians, eigenvalues):
        value = _frangi(l1, l2, c, BETA) * _two_sided(detail, sigma, *h, l2, options["side"])
        out = torch.maximum(out, value)
    out = torch.where(c > 0, out, torch.zeros_like(out))
    return torch.where(ignore, torch.zeros_like(out), out)


def levels(response):
    """Continuous [N,1,H,W] vessel response -> [N,H,W] uint8 levels."""
    return torch.round(response * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def respond(clean, ignore):
    """[N,1,H,W] refilled float32 gray and bool ignore -> [N,H,W] uint8 vessel response."""
    return levels(cleaned_vesselness(clean, ignore))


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
            for index, frame in zip(group, respond(smooth_fill(gray, ignore), ignore).cpu().numpy()):
                outputs[index] = Image.fromarray(frame).convert("RGB")
    return outputs


def apply(image, static_mask, *, device="cpu"):
    """Return the 99.5th-percentile-``c`` Frangi dark-vessel response of ``image`` as gray RGB."""
    return apply_batch([image], static_mask, device=device)[0]
