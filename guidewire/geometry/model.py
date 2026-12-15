"""Wire-vessel transformer over cached DINOv2 patches and geometry; no dataset access.

Inputs are the extraction cache of ``guidewire.geometry.extract``: K patch
tokens per frame at the same grid positions in all seven frames (goal, then
f1-f6), their geometry descriptors, the pairwise distances between those
positions, and the per-frame series. See docs/grp2/GEOMETRY_TRANSFORMER.md.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from guidewire.geometry.descriptors import CHANNELS, SERIES
from guidewire.geometry.fields import GRID


VISUAL_DIM = 384
BIASES = ("none", "euclidean", "vessel")
FRAME_SETS = ("all", "latest")
SERIES_MODES = ("none", "metadata", "full")
FOURIER_BANDS = 4

# Each preset changes the arms in the comparison table of the design notes.
ARMS = {
    "series_only": dict(visual=False, geometry=False, bias="none", frames="all", series="full"),
    "visual": dict(visual=True, geometry=False, bias="none", frames="all", series="metadata"),
    "geometry": dict(visual=False, geometry=True, bias="vessel", frames="all", series="full"),
    "hybrid": dict(visual=True, geometry=True, bias="none", frames="all", series="full"),
    "hybrid_euclidean": dict(visual=True, geometry=True, bias="euclidean", frames="all", series="full"),
    "hybrid_vessel": dict(visual=True, geometry=True, bias="vessel", frames="all", series="full"),
    "hybrid_latest": dict(visual=True, geometry=True, bias="vessel", frames="latest", series="full"),
}
# Size settings shared by every arm unless a configuration overrides them.
SIZES = dict(width=64, heads=4, layers=1, dropout=0.1)
COMPONENTS = ("visual", "geometry", "bias", "frames", "series", "channels")


def model_config(arm="hybrid_vessel", **overrides):
    """Complete constructor settings: a preset arm, then explicit overrides.

    ``channels`` is a subset of ``CHANNELS`` (all of them when omitted). The
    result is plain data, so it can be saved next to the weights.
    """
    if arm not in ARMS:
        raise ValueError("Unknown arm: " + arm)
    unknown = set(overrides) - set(COMPONENTS) - set(SIZES)
    if unknown:
        raise ValueError("Unknown model settings: {}".format(sorted(unknown)))
    config = dict(ARMS[arm], channels=CHANNELS, **SIZES)
    config.update({key: value for key, value in overrides.items() if value is not None})
    config["channels"] = tuple(config["channels"])
    return config


def build_model(config):
    """``WireVesselTransformer`` from a ``model_config`` result."""
    return WireVesselTransformer(**config)


def save_checkpoint(path, model, config, **extra):
    """Weights (including fitted standardization) with the config that rebuilds them."""
    torch.save({"config": dict(config), "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    """(model in eval mode, checkpoint dict) from ``save_checkpoint``."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def series_features(series, mode):
    """[N, 6, len(SERIES)] raw frame series -> [N, F] model features.

    ``metadata`` is depth and time per frame, as the earlier heads saw them.
    ``full`` adds the route quantities: latest values, changes over the
    window and the last interval, and the transmission ratio (route
    progress gained per millimetre advanced).
    """
    if series.ndim != 3 or series.shape[1:] != (6, len(SERIES)):
        raise ValueError("Expected series [N, 6, {}]".format(len(SERIES)))
    if mode == "none":
        return series.new_zeros(len(series), 0)
    metadata = torch.cat((series[..., SERIES.index("depth_mm")], series[..., SERIES.index("time_s")]), 1)
    if mode == "metadata":
        return metadata
    if mode != "full":
        raise ValueError("Unknown series mode: " + mode)
    return torch.cat((metadata, route_features(series)), 1)


def route_features(series):
    """Eleven summaries over the given history window, including its final interval."""
    column = {name: series[..., i] for i, name in enumerate(SERIES)}
    depth = column["depth_mm"]
    route, near = column["route_progress_px"], column["wire_goal_px"]
    # depth is relative to now, so depth[0] is minus the advance over the window.
    advance, last_advance = depth[:, -1] - depth[:, 0], depth[:, -1] - depth[:, -2]
    gained, last_gained = route[:, 0] - route[:, -1], route[:, -2] - route[:, -1]
    return torch.stack((
        torch.log1p(route[:, -1] / 100), torch.log1p(near[:, -1] / 100),
        gained / 100, last_gained / 100, (near[:, 0] - near[:, -1]) / 100,
        advance, last_advance,
        gained / (advance.abs() + 1.0), last_gained / (last_advance.abs() + 1.0),
        column["on_vessel_fraction"][:, -1], column["wire_found"].mean(1),
    ), 1)


def series_width(mode):
    return series_features(torch.zeros(1, 6, len(SERIES)), mode).shape[1]


def fourier_positions(positions):
    """Long [B, K] patch ids -> [B, K, 4 * FOURIER_BANDS] sin/cos of row and column."""
    grid = torch.stack((positions // GRID, positions % GRID), -1).float() / GRID
    scales = 2 ** torch.arange(FOURIER_BANDS, device=positions.device).float() * math.pi
    angles = grid[..., None] * scales
    return torch.cat((angles.sin(), angles.cos()), -1).flatten(-2)


class BiasedBlock(nn.Module):
    """Pre-norm self-attention with an optional additive [B, heads, L, L] bias, then an MLP."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * width, width))

    def forward(self, x, bias=None):
        batch, length, width = x.shape
        q, k, v = (self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, -1)
                   .permute(2, 0, 3, 1, 4))
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class WireVesselTransformer(nn.Module):
    """Divided spatial/temporal attention over K patch tokens in each frame.

    ``forward(visual, geometry, pair, positions, series)`` takes visual
    [B, 7, K, 384], geometry [B, 7, K, 16], pair [B, K, K, 2] (log
    along-vessel then straight-line distance), positions [B, K] patch ids and
    series [B, 6, 6]; it returns [B, 2] logits (RETRACT, ADVANCE).
    """

    def __init__(self, *, visual=True, geometry=True, bias="vessel", frames="all",
                 series="full", channels=CHANNELS, width=64, heads=4, layers=1, dropout=0.1):
        super().__init__()
        if bias not in BIASES or frames not in FRAME_SETS or series not in SERIES_MODES:
            raise ValueError("Unknown bias, frame set or series mode")
        if width <= 0 or heads <= 0 or width % heads:
            raise ValueError("width must be a positive multiple of heads")
        if layers < 1 or not 0 <= dropout < 1:
            raise ValueError("Need at least one layer and dropout in [0, 1)")
        channels = tuple(channels)
        if not channels or len(set(channels)) != len(channels) or set(channels) - set(CHANNELS):
            raise ValueError("channels must be distinct names from CHANNELS")
        # Selected descriptor channels, kept in their CHANNELS order.
        self.register_buffer("channel_index", torch.tensor(
            [i for i, name in enumerate(CHANNELS) if name in channels], dtype=torch.long),
            persistent=False)
        self.use_visual, self.use_geometry = visual, geometry
        self.bias, self.frames, self.series = bias, frames, series
        self.uses_tokens = visual or geometry
        if not self.uses_tokens and series == "none":
            raise ValueError("The model needs tokens or series")
        series_dim = series_width(series)
        pooled = 0
        if self.uses_tokens:
            if visual:
                self.visual = nn.Sequential(nn.LayerNorm(VISUAL_DIM), nn.Linear(VISUAL_DIM, width))
            if geometry:
                self.geometry = nn.Sequential(nn.Linear(len(self.channel_index), width), nn.GELU(),
                                              nn.Linear(width, width))
            self.position = nn.Linear(4 * FOURIER_BANDS, width)
            self.frame = nn.Parameter(torch.zeros(7, width))
            nn.init.normal_(self.frame, std=0.02)
            if bias != "none":
                inputs = 2 if bias == "vessel" else 1
                self.pair = nn.Sequential(nn.Linear(inputs, 16), nn.GELU(), nn.Linear(16, heads))
            self.spatial = nn.ModuleList(BiasedBlock(width, heads, dropout) for _ in range(layers))
            self.temporal = nn.ModuleList(BiasedBlock(width, heads, dropout) for _ in range(layers))
            self.pool = nn.Linear(width, 1)
            pooled = width
        if series_dim:
            self.series_mlp = nn.Sequential(nn.Linear(series_dim, width), nn.GELU(),
                                            nn.Linear(width, width))
            pooled += width
        self.classifier = nn.Sequential(nn.Linear(pooled, width), nn.GELU(), nn.Dropout(dropout),
                                        nn.Linear(width, 2))
        # Training-partition standardization, fitted once and saved with the weights.
        self.register_buffer("geometry_mean", torch.zeros(len(CHANNELS)))
        self.register_buffer("geometry_scale", torch.ones(len(CHANNELS)))
        self.register_buffer("series_mean", torch.zeros(series_dim))
        self.register_buffer("series_scale", torch.ones(series_dim))

    @torch.no_grad()
    def fit_normalization(self, geometry, series):
        """Standardize geometry channels and series features with TRAINING statistics."""
        def moments(values):
            values = values.double()
            scale = values.std(0, unbiased=False)
            # Do not amplify (nearly) constant inputs.
            return values.mean(0).float(), torch.where(scale <= 1e-6, torch.ones_like(scale), scale).float()

        self.geometry_mean[:], self.geometry_scale[:] = moments(geometry.reshape(-1, len(CHANNELS)))
        features = series_features(series, self.series)
        if features.shape[1]:
            self.series_mean[:], self.series_scale[:] = moments(features)

    def attention_bias(self, pair):
        if self.bias == "none":
            return None
        relation = pair if self.bias == "vessel" else pair[..., 1:]
        return self.pair(relation).permute(0, 3, 1, 2)

    def tokens(self, visual, geometry, pair, positions):
        if self.frames == "latest":
            visual, geometry = visual[:, [0, -1]], geometry[:, [0, -1]]
        frames = [0, 6] if self.frames == "latest" else list(range(7))
        batch, count, k = geometry.shape[:3]
        x = (self.position(fourier_positions(positions))[:, None]
             + self.frame[frames][None, :, None])
        if self.use_visual:
            x = x + self.visual(visual.float())
        if self.use_geometry:
            standard = (geometry - self.geometry_mean) / self.geometry_scale
            x = x + self.geometry(standard[..., self.channel_index])
        bias = self.attention_bias(pair)
        if bias is not None:
            bias = bias.repeat_interleave(count, 0)
        for spatial, temporal in zip(self.spatial, self.temporal):
            x = spatial(x.reshape(batch * count, k, -1), bias).reshape(batch, count, k, -1)
            x = temporal(x.transpose(1, 2).reshape(batch * k, count, -1))
            x = x.reshape(batch, k, count, -1).transpose(1, 2)
        latest = x[:, -1]
        weights = self.pool(latest).softmax(1)
        return (weights * latest).sum(1)

    def forward(self, visual, geometry, pair, positions, series):
        parts = []
        if self.uses_tokens:
            parts.append(self.tokens(visual, geometry, pair, positions))
        if self.series != "none":
            features = series_features(series, self.series)
            parts.append(self.series_mlp((features - self.series_mean) / self.series_scale))
        return self.classifier(torch.cat(parts, -1))
