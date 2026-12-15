"""Connected wire pieces on the GPU, for whole batches of frames.

``guidewire.data.wire_localization`` finds the wire as connected pieces of
thresholded top-hat responses. Its numpy functions label each frame with
scipy on the host. This module does the same work on the device of the
frames: labelling (CuPy's port of ``scipy.ndimage.label`` on CUDA, scipy on
the CPU), the thin-piece shape test from the ``code_crests`` ridge
distances, the recurrence of pieces across frames, and the strongest piece.

Pieces are numbered as scipy numbers them, in the raster order of their
first pixel, frame after frame, so ties between pieces break the same way.
Sums of a piece's pixels run in another order than numpy's, so a total can
differ in its last digits; tests/test_device_pieces.py compares every step
with the numpy functions.
"""

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


def _on_mps(tensor):
    # MPS has no float64; work on an MPS tensor is done on the CPU and moved back.
    return tensor.device.type == "mps"


# One 8-connected plane per frame: frames of a batch never join.
_FRAME_STRUCTURE = np.zeros((3, 3, 3), dtype=bool)
_FRAME_STRUCTURE[1] = True


def _cupy_label(mask):
    """CuPy ``ndimage.label`` of a uint8 [N, H, W] CUDA tensor with ``_FRAME_STRUCTURE``, on torch's stream."""
    import cupy
    from cupyx.scipy import ndimage as cupy_ndimage

    stream = torch.cuda.current_stream(mask.device)
    # Newer CuPy reads torch's stream through the CUDA stream protocol; older CuPy takes its pointer.
    from_external = getattr(cupy.cuda.Stream, "from_external", None)
    external = (from_external(stream) if from_external is not None and hasattr(stream, "__cuda_stream__")
                else cupy.cuda.ExternalStream(stream.cuda_stream))
    with cupy.cuda.Device(mask.device.index), external:
        labels, _count = cupy_ndimage.label(cupy.from_dlpack(mask.contiguous()),
                                            structure=cupy.asarray(_FRAME_STRUCTURE))
        return torch.from_dlpack(labels)


def label_frames(mask):
    """8-connected pieces of every frame of a bool [N, H, W] mask.

    Returns ``(labels, offsets)``: int64 labels [N, H, W], 0 off the pieces,
    and the [N + 1] cumulative piece counts. Frame ``f`` holds the pieces
    ``offsets[f] + 1`` to ``offsets[f + 1]``, numbered in the raster order of
    their first pixel, as ``scipy.ndimage.label`` numbers them.
    """
    if mask.device.type == "cuda":
        # CuPy numbers pieces in no set order.
        return raster_numbering(_cupy_label(mask.to(torch.uint8)).long())
    labels, offsets = [], [0]
    for frame in mask.cpu().numpy():
        frame_labels, pieces = ndimage.label(frame, structure=np.ones((3, 3), dtype=bool))
        labels.append(np.where(frame_labels > 0, frame_labels + offsets[-1], 0))
        offsets.append(offsets[-1] + pieces)
    return (torch.from_numpy(np.stack(labels).astype(np.int64)).to(mask.device),
            torch.tensor(offsets, device=mask.device))


def raster_numbering(raw):
    """``label_frames`` of int [N, H, W] piece labels in any order, unique across frames, 0 off the pieces.

    The pieces are renumbered 1, 2, ... by their first pixel, frame after frame.
    """
    count, height, width = raw.shape
    flat = raw.reshape(-1)
    pieces = int(flat.max()) if flat.numel() else 0
    position = torch.arange(flat.numel(), device=raw.device)
    first = torch.full((pieces + 1,), flat.numel(), dtype=torch.long, device=raw.device)
    first = first.scatter_reduce(0, flat, position, "amin")
    # Numbers no pixel carries are left at the end and dropped.
    used = first[1:] < flat.numel()
    order = first[1:].argsort()
    rank = torch.zeros(pieces, dtype=torch.long, device=raw.device)
    rank[order] = torch.arange(1, pieces + 1, device=raw.device)
    rank = torch.where(used, rank, torch.zeros_like(rank))
    labels = torch.cat((rank.new_zeros(1), rank))[flat].view(count, height, width)
    frames = torch.bincount(first[1:][used] // (height * width), minlength=count)
    return labels, torch.cat((frames.new_zeros(1), frames.cumsum(0)))


def piece_frames(offsets):
    """[pieces + 1] frame of every piece number; -1 for the background."""
    counts = offsets[1:] - offsets[:-1]
    frames = torch.repeat_interleave(torch.arange(len(counts), device=offsets.device), counts)
    return torch.cat((frames.new_full((1,), -1), frames))


def coded_pieces(code, crest, *, width_range, min_length, min_elongation):
    """Bool [N, H, W] pieces of one threshold-code channel that pass the thin-piece test.

    ``code`` is uint8 [N, H, W] (1: reaches the low level, 2: the high one)
    and ``crest`` its ``code_crests`` channel. A piece is kept when it reaches
    the high level and its width (twice its median ridge distance, less one),
    length (pixels over width) and elongation fit, as in
    ``wire_localization._crest_pieces``. Frames whose crests hold
    ``CREST_UNKNOWN`` are measured on the host with scipy's distance
    transform instead.
    """
    from guidewire.data.wire_localization import CREST_UNKNOWN, _coded_pieces

    if _on_mps(code):
        return coded_pieces(code.cpu(), crest.cpu(), width_range=width_range, min_length=min_length,
                            min_elongation=min_elongation).to(code.device)
    marked = code > 0
    labels, offsets = label_frames(marked)
    pieces = int(offsets[-1])
    flat = labels.reshape(-1)
    strong = torch.zeros(pieces + 1, dtype=torch.bool, device=code.device)
    strong[flat[(code >= 2).reshape(-1)]] = True
    sizes = torch.bincount(flat, minlength=pieces + 1).double()
    ridge = ((crest > 0) & marked).reshape(-1)
    # Squared distances are below 256, so one sorted key orders the ridge pixels by piece, then distance.
    key = (flat[ridge] << 8 | crest.reshape(-1)[ridge].long()).sort().values
    owner, depth = key >> 8, (key & 255).double().sqrt()
    crests = torch.bincount(owner, minlength=pieces + 1)
    first = crests.cumsum(0) - crests
    found = crests > 0
    last = max(len(depth) - 1, 0)
    if len(depth):
        # numpy's median: the middle ridge distance, or the mean of the middle two.
        middle = (depth[(first + (crests - 1).clamp_min(0) // 2).clamp(0, last)]
                  + depth[(first + crests // 2).clamp(0, last)]) / 2
    else:
        middle = torch.zeros(pieces + 1, dtype=torch.float64, device=code.device)
    width = torch.where(found, (2.0 * middle - 1.0).clamp_min(1.0), torch.ones_like(middle))
    length = sizes / width
    keep = (strong & (width_range[0] <= width) & (width <= width_range[1])
            & (length >= min_length) & (length / width >= min_elongation))
    keep[0] = False
    kept = keep[labels]
    unknown = ((crest == CREST_UNKNOWN) & marked).flatten(1).any(1).nonzero().flatten().tolist()
    for frame in unknown:
        mask = _coded_pieces(code[frame].cpu().numpy(), width_range=width_range, min_length=min_length,
                             min_elongation=min_elongation)
        kept[frame] = torch.from_numpy(mask).to(code.device)
    return kept


def dilate(masks, radius):
    """Square ``2 * radius + 1`` dilation of bool [N, H, W] masks, clipped at the frame edge."""
    near = masks[:, None].float()
    if radius > 0:
        size = 2 * radius + 1
        near = F.max_pool2d(near, (1, size), stride=1, padding=(0, radius))
        near = F.max_pool2d(near, (size, 1), stride=1, padding=(radius, 0))
    return near[:, 0] > 0


def recurring(kept, *, radius, min_support):
    """``keep_recurring`` of bool [N, H, W] piece masks, on their device.

    A piece of one frame recurs in another when at least half its pixels lie
    within ``radius`` of that frame's pieces; it is kept when it recurs in at
    least ``min_support`` other frames. Returns ``(mask, labels, offsets)``:
    the kept pieces and the ``label_frames`` of ``kept``.
    """
    if _on_mps(kept):
        return tuple(part.to(kept.device) for part in recurring(kept.cpu(), radius=radius, min_support=min_support))
    labels, offsets = label_frames(kept)
    pieces = int(offsets[-1])
    if not pieces:
        return torch.zeros_like(kept), labels, offsets
    near = dilate(kept, radius)
    frames, ys, xs = kept.nonzero(as_tuple=True)
    piece = labels[frames, ys, xs]
    sizes = torch.bincount(piece, minlength=pieces + 1)
    hits = torch.zeros(len(kept), pieces + 1, dtype=torch.long, device=kept.device)
    hits.index_add_(1, piece, near[:, ys, xs].long())
    own = torch.arange(len(kept), device=kept.device)[:, None] == piece_frames(offsets)[None]
    support = ((2 * hits >= sizes) & ~own).sum(0)
    keep = support >= min_support
    keep[0] = False
    return keep[labels], labels, offsets


def strongest(mask, response, labels, offsets):
    """Bool [N, H, W]: per frame, the piece of ``mask`` with the largest total ``response``; empty if none.

    ``labels`` and ``offsets`` are ``label_frames`` of a mask whose pieces
    include those of ``mask``. The first of equal totals wins, as in
    ``wire_localization.rank_pieces``.
    """
    if _on_mps(mask):
        return strongest(mask.cpu(), response.cpu(), labels.cpu(), offsets.cpu()).to(mask.device)
    pieces = int(offsets[-1])
    flat = torch.where(mask, labels, torch.zeros_like(labels)).reshape(-1)
    totals = torch.zeros(pieces + 1, dtype=torch.float64, device=mask.device)
    totals.index_add_(0, flat, response.reshape(-1).double())
    present = torch.zeros(pieces + 1, dtype=torch.bool, device=mask.device)
    present[flat] = True
    present[0] = False
    totals = torch.where(present, totals, torch.full_like(totals, -float("inf")))
    chosen = torch.zeros(pieces + 1, dtype=torch.bool, device=mask.device)
    bounds = offsets.tolist()
    for frame in range(len(mask)):
        start, stop = bounds[frame] + 1, bounds[frame + 1] + 1
        if stop > start:
            best = start + int(totals[start:stop].argmax())
            chosen[best] = bool(present[best])
    chosen[0] = False
    return chosen[torch.where(mask, labels, torch.zeros_like(labels))]


def piece_pixels(mask, labels, offsets):
    """Per frame, numpy ``(ys, xs, piece)`` of ``mask``'s pixels in raster order, pieces numbered from 1 per frame."""
    frames, ys, xs = mask.nonzero(as_tuple=True)
    piece = labels[frames, ys, xs] - offsets[frames]
    frames, ys, xs, piece = (part.cpu().numpy() for part in (frames, ys, xs, piece))
    starts = np.searchsorted(frames, np.arange(len(mask) + 1))
    return [(ys[a:b].astype(np.intp), xs[a:b].astype(np.intp), piece[a:b].astype(np.int64))
            for a, b in zip(starts[:-1], starts[1:])]
