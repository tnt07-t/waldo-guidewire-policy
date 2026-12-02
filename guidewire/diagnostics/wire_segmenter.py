"""Small U-Net for the wire and its tip, trained on hand marks only.

An exploration for ``notebooks/preprocessing_explorations.ipynb``, not a
policy model. ``tests/test_wire_segmenter.py`` uses invented inputs. Marks,
inputs and weights stay on Perlmutter; nothing is saved here.
"""

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F


def mark_targets(points, shape, *, wire_width=5, tip_sigma=4.0):
    """(targets [2, H, W], wire_known) from (x, y) points, tip first.

    Channel 0 is the wire polyline, channel 1 a Gaussian at the tip. A single
    point marks the tip only, so the wire channel is then unknown.
    """
    if not points:
        raise ValueError("a mark needs at least the tip")
    height, width = shape
    wire = Image.new("L", (width, height))
    if len(points) > 1:
        ImageDraw.Draw(wire).line([tuple(point) for point in points], fill=255, width=wire_width)
    x, y = points[0]
    yy, xx = np.ogrid[:height, :width]
    tip = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * tip_sigma ** 2))
    wire_array = (np.asarray(wire) > 0).astype(np.float32)
    return np.stack([wire_array, tip.astype(np.float32)]), len(points) > 1


def _block(inputs, outputs):
    layers = []
    for size in (inputs, outputs):
        layers += [nn.Conv2d(size, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.ReLU()]
    return nn.Sequential(*layers)


class WireNet(nn.Module):
    """Four-level U-Net: [N, 3, H, W] -> wire and tip logits [N, 2, H, W], any H and W."""

    def __init__(self, width=16):
        super().__init__()
        sizes = [width, 2 * width, 4 * width, 8 * width]
        self.down = nn.ModuleList(_block(i, o) for i, o in zip([3] + sizes[:-1], sizes))
        self.up = nn.ModuleList(_block(sizes[k + 1] + sizes[k], sizes[k]) for k in (2, 1, 0))
        self.head = nn.Conv2d(width, 2, 1)
        # Start near "no wire, no tip", since almost every pixel is background.
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, images):
        height, width = images.shape[-2:]
        x = F.pad(images, (0, -width % 8, 0, -height % 8), mode="replicate")
        skips = []
        for index, block in enumerate(self.down):
            x = block(x if index == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for block, skip in zip(self.up, skips[-2::-1]):
            x = block(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear",
                                               align_corners=False), skip], dim=1))
        return self.head(x)[..., :height, :width]


def sample_batch(inputs, targets, known, rng, *, patch=256, batch=8):
    """Random patches, half of them holding the tip, with random flips.

    ``inputs`` are [3, H, W] arrays, ``targets`` [2, H, W] and ``known`` one
    bool per case. Returns image, target and wire-known tensors.
    """
    images, labels, flags = [], [], []
    for index in range(batch):
        case = int(rng.integers(len(inputs)))
        height, width = inputs[case].shape[-2:]
        if index % 2 == 0:
            y, x = np.unravel_index(int(np.argmax(targets[case][1])), (height, width))
            top = int(y) - int(rng.integers(patch // 8, patch - patch // 8))
            left = int(x) - int(rng.integers(patch // 8, patch - patch // 8))
        else:
            top = int(rng.integers(height - patch + 1))
            left = int(rng.integers(width - patch + 1))
        top, left = min(max(top, 0), height - patch), min(max(left, 0), width - patch)
        image = inputs[case][:, top:top + patch, left:left + patch]
        label = targets[case][:, top:top + patch, left:left + patch]
        for axis in (1, 2):
            if rng.random() < 0.5:
                image, label = np.flip(image, axis), np.flip(label, axis)
        images.append(image.copy())
        labels.append(label.copy())
        flags.append(float(known[case]))
    return (torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(labels)),
            torch.tensor(flags))


def segmentation_loss(logits, targets, wire_known, *, wire_weight=20.0, tip_weight=50.0):
    """Weighted cross-entropy; the wire channel counts only where the wire was marked."""
    def weighted(channel, weight):
        pixel = F.binary_cross_entropy_with_logits(logits[:, channel], targets[:, channel],
                                                   reduction="none")
        return (pixel * (1 + weight * targets[:, channel])).mean(dim=(1, 2))

    wire = (weighted(0, wire_weight) * wire_known).sum() / wire_known.sum().clamp(min=1)
    return wire + weighted(1, tip_weight).mean()


def train_wire_net(inputs, targets, known, *, steps=1500, device="cuda", seed=0, lr=1e-3,
                   patch=256, batch=8):
    """Train on the given marks for a fixed number of steps; returns (net, losses)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = WireNet().to(device).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    losses = []
    for _ in range(steps):
        images, labels, flags = (value.to(device) for value in sample_batch(
            inputs, targets, known, rng, patch=patch, batch=batch))
        loss = segmentation_loss(net(images), labels, flags)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return net.eval(), losses


def predict(net, array, ignore=None):
    """(wire probability, tip probability, tip (x, y)) for one [3, H, W] array."""
    device = next(net.parameters()).device
    with torch.inference_mode():
        output = torch.sigmoid(net(torch.from_numpy(array)[None].to(device)))[0].cpu().numpy()
    if ignore is not None:
        output = np.where(ignore, 0.0, output)
    y, x = np.unravel_index(int(np.argmax(output[1])), output[1].shape)
    return output[0], output[1], (int(x), int(y))
