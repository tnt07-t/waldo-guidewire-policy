"""Triton kernels for ``wire_localization.code_crests`` on CUDA.

Three launches replace the torch reference's per-offset passes: vertical
squared distances, their horizontal lower envelope, then the 3x3 ridge test.
Every step is integer arithmetic over the same window, so the result is
identical to the reference, not just close.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs fall back to the torch reference.
    triton = None


BLOCK_Y, BLOCK_X = 16, 64


def available(codes, reach):
    """Whether the kernels can serve ``codes``: CUDA uint8, with every distance fitting a byte."""
    return (triton is not None and codes.is_cuda and codes.dtype == torch.uint8
            and codes.dim() >= 2 and 4 * (reach + 1) ** 2 < 255)


if triton is not None:
    @triton.jit
    def _columns(codes, columns, height, width, REACH: tl.constexpr, FAR: tl.constexpr,
                 BLOCK_Y: tl.constexpr, BLOCK_X: tl.constexpr):
        """Squared distance to the nearest background pixel of the column within REACH rows, else FAR."""
        plane = tl.program_id(0).to(tl.int64) * height * width
        ys = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)[:, None]
        xs = tl.program_id(2) * BLOCK_X + tl.arange(0, BLOCK_X)[None, :]
        inside = (ys < height) & (xs < width)
        best = tl.full((BLOCK_Y, BLOCK_X), FAR, tl.int32)
        for step in tl.static_range(2 * REACH + 1):
            rows = ys + (step - REACH)
            valid = inside & (rows >= 0) & (rows < height)
            # Rows beyond the frame are not background.
            code = tl.load(codes + plane + rows * width + xs, mask=valid, other=1)
            square = (step - REACH) * (step - REACH)
            best = tl.where(valid & (code == 0) & (best > square), square, best)
        tl.store(columns + plane + ys * width + xs, best.to(tl.uint8), mask=inside)

    @triton.jit
    def _distances(columns, distances, height, width, REACH: tl.constexpr, FAR: tl.constexpr,
                   BLOCK_Y: tl.constexpr, BLOCK_X: tl.constexpr):
        """Squared distance to the nearest background pixel in the window, capped at FAR."""
        plane = tl.program_id(0).to(tl.int64) * height * width
        ys = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)[:, None]
        xs = tl.program_id(2) * BLOCK_X + tl.arange(0, BLOCK_X)[None, :]
        inside = (ys < height) & (xs < width)
        best = tl.full((BLOCK_Y, BLOCK_X), FAR, tl.int32)
        for step in tl.static_range(2 * REACH + 1):
            cols = xs + (step - REACH)
            valid = inside & (cols >= 0) & (cols < width)
            # Columns beyond the frame read FAR, which never wins.
            column = tl.load(columns + plane + ys * width + cols, mask=valid, other=FAR).to(tl.int32)
            best = tl.minimum(best, column + (step - REACH) * (step - REACH))
        tl.store(distances + plane + ys * width + xs, best.to(tl.uint8), mask=inside)

    @triton.jit
    def _crests(codes, distances, crests, height, width, KNOWN: tl.constexpr, UNKNOWN: tl.constexpr,
                BLOCK_Y: tl.constexpr, BLOCK_X: tl.constexpr):
        """Ridge distances of piece pixels, UNKNOWN where the window held no background."""
        plane = tl.program_id(0).to(tl.int64) * height * width
        ys = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)[:, None]
        xs = tl.program_id(2) * BLOCK_X + tl.arange(0, BLOCK_X)[None, :]
        inside = (ys < height) & (xs < width)
        here = tl.load(distances + plane + ys * width + xs, mask=inside, other=0).to(tl.int32)
        piece = tl.load(codes + plane + ys * width + xs, mask=inside, other=0) > 0
        peak = here
        for dy in tl.static_range(3):
            for dx in tl.static_range(3):
                rows = ys + (dy - 1)
                cols = xs + (dx - 1)
                valid = inside & (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
                # Distances are never negative, so 0 beyond the frame matches max-pool padding.
                near = tl.load(distances + plane + rows * width + cols, mask=valid, other=0)
                peak = tl.maximum(peak, near.to(tl.int32))
        crest = tl.where(piece & (here >= peak), here, 0)
        crest = tl.where(piece & (here >= KNOWN), UNKNOWN, crest)
        tl.store(crests + plane + ys * width + xs, crest.to(tl.uint8), mask=inside)


def code_crests(codes, reach, unknown):
    """``wire_localization.code_crests(codes, reach)`` with three kernel launches."""
    codes = codes.contiguous()
    columns, distances, crests = (torch.empty_like(codes) for _ in range(3))
    if not codes.numel():
        return crests
    height, width = codes.shape[-2:]
    planes = codes.numel() // (height * width)
    grid = (planes, triton.cdiv(height, BLOCK_Y), triton.cdiv(width, BLOCK_X))
    far = 4 * (reach + 1) ** 2
    blocks = dict(BLOCK_Y=BLOCK_Y, BLOCK_X=BLOCK_X)
    _columns[grid](codes, columns, height, width, REACH=reach, FAR=far, **blocks)
    _distances[grid](columns, distances, height, width, REACH=reach, FAR=far, **blocks)
    _crests[grid](codes, distances, crests, height, width, KNOWN=(reach + 1) ** 2,
                  UNKNOWN=unknown, **blocks)
    return crests
