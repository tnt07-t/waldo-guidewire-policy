"""Batched ``DINOv2Preprocessor`` preparation on the filter device.

``prepare_case`` works image by image: every wire crop and every filter moves
Pillow images to the device and back, and the crop, resize and normalization
run on the CPU. ``prepare_batch`` returns the same tensors for many cases at
once (tests/test_batch_preparation.py keeps ``prepare_case`` as the reference):

- ``scan`` is the CPU half of a frame, its grayscale levels and ignore mask.
  It releases the interpreter lock, so loader threads run it after decoding.
- Every frame is refilled once on the device, in chunks. The wire stages and
  the first image filter read the same refilled frame.
- The connected pieces of each frame and the crop center of each case run on
  worker threads while the device works on the next chunk.
- On a GPU every model input is cropped, resized with Pillow's arithmetic
  (``pillow_resize``) and normalized through a lookup table there, so the
  tensors equal ``prepare_image``'s and no float rounding depends on the
  device. Filter outputs are already on the GPU; unfiltered frames are
  cropped on the host and uploaded as 8-bit pixels (``prepare_images``). On
  a CPU filter device the frames go through ``prepare_image`` on the worker
  threads, where Pillow is the faster resize.

Real images must stay on Perlmutter. This module writes no files.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from importlib import import_module
import os
import threading

import numpy as np
from PIL import Image
import torch

from guidewire.data import device_pieces
from guidewire.data.image_filters.torch_ops import exact_float32, smooth_fill
from guidewire.data.pillow_resize import resize_bicubic
from guidewire.data.preprocessing import square_layout
from guidewire.data.wire_localization import (
    CURSOR, EDGE_MARGIN, RELATIVE_WIRE, _effective_margin, code_crests, cursor_mask, device_crop_box, edge_mask,
    ignore_mask, thin_pieces, wire_codes, wire_crop_box,
)


MODEL_HISTORY = ("all", "latest", "none")
# Frames refilled and filtered together; bounds GPU memory near 2 GB at the native frame size.
CHUNK_SIZE = 16
MAX_WORKERS = 32
# Host stages of one decision that can be under way at once.
STAGE_WORKERS = 6
_POOL = None
_STAGE_POOL = None
_POOL_LOCK = threading.Lock()


def worker_count():
    """Threads for CPU work: the CPUs this process may use, at most ``MAX_WORKERS``."""
    try:
        # A Slurm allocation on a shared node owns fewer CPUs than the node has.
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, min(MAX_WORKERS, available))


def worker_pool():
    """The shared thread pool for decoding, scanning and connected-piece work."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=worker_count(), thread_name_prefix="guidewire-prepare")
        return _POOL


def stage_pool():
    """Threads for whole host stages that run beside device work.

    A stage may hand its own pieces to ``worker_pool``; with a pool of their
    own, stages never wait for a thread that one of them holds.
    """
    global _STAGE_POOL
    with _POOL_LOCK:
        if _STAGE_POOL is None:
            _STAGE_POOL = ThreadPoolExecutor(max_workers=STAGE_WORKERS, thread_name_prefix="guidewire-stage")
        return _STAGE_POOL


def _done(value):
    """A finished ``Future`` holding ``value``, where the host path keeps a pending one."""
    future = Future()
    future.set_result(value)
    return future


class Frame:
    """One decoded frame with the CPU-side inputs of the device stages.

    ``levels`` is the uint8 [H,W] Pillow "L" grayscale and ``ignore`` the bool
    edge, static-overlay and cursor mask. Both are None for a frame scanned
    without masks.
    """

    __slots__ = ("image", "levels", "ignore")

    def __init__(self, image, levels=None, ignore=None):
        self.image = image
        self.levels = levels
        self.ignore = ignore


@lru_cache(maxsize=None)
def _cursor_level():
    """The lowest 8-bit level whose ``gray_array`` value reaches the cursor level; None if none does."""
    # The float32 division matches wire_localization.gray_array.
    reaching = np.flatnonzero(np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0 >= CURSOR["level"])
    return int(reaching[0]) if len(reaching) else None


def _masks(levels, static_mask):
    """Ignore mask of uint8 [H,W] grayscale ``levels``, as the per-image filters build it.

    Gray rises with the level, so the cursor's near-white pixels are found by
    comparing the levels themselves; the frame is not turned into floats.
    """
    margin = _effective_margin(levels.shape, EDGE_MARGIN)
    level = _cursor_level()
    return ignore_mask(levels, static=static_mask, margin=margin,
                       cursor=None if level is None else {**CURSOR, "level": level})


_BASES = {}


def _base(static_mask, shape, device):
    """(array, tensor) of the ignore mask without the cursor: the frame edge and ``static_mask``.

    Both are kept per static mask and device, so a mask must not be edited in
    place once frames were scanned with it. The array is read-only.
    """
    key = (id(static_mask), shape, str(device))
    held = _BASES.get(key)
    if held is None or held[0] is not static_mask:
        array = edge_mask(shape, _effective_margin(shape, EDGE_MARGIN))
        if static_mask is not None:
            if static_mask.shape != shape:
                raise ValueError("static mask size must match the frame")
            array |= static_mask
        # Built outside inference mode, so any later caller may use the kept tensor.
        with torch.inference_mode(False):
            tensor = torch.from_numpy(array).to(device).clone()
        array.setflags(write=False)
        if len(_BASES) >= 8:
            _BASES.clear()
        held = _BASES[key] = (static_mask, array, tensor)
    return held[1], held[2]


def gray_levels(image, device):
    """``np.asarray(image.convert("L"))`` of a Pillow image, as uint8 [H, W] computed on ``device``.

    An RGB frame is uploaded as it is and weighed into gray there with
    Pillow's integer arithmetic (ITU-R 601-2 luma, rounded the same way).
    """
    if image.mode not in ("L", "RGB"):
        image = image.convert("L")
    # A writable copy: Pillow's buffer is read-only.
    pixels = torch.from_numpy(np.array(image)).to(device)
    if image.mode == "L":
        return pixels
    rgb = pixels.int()
    return ((rgb[..., 0] * 19595 + rgb[..., 1] * 38470 + rgb[..., 2] * 7471 + 0x8000) >> 16).to(torch.uint8)


def scan_frames(images, static_masks, rows, device, pool):
    """``scan`` of same-sized frames with the pixel passes on ``device``.

    ``rows`` pairs a position in ``images`` with one in ``static_masks``.
    Returns the uint8 levels [F,H,W] of the images, the bool ignore masks
    [R,1,H,W] of the rows, both on ``device``, and ``host(row)``, which gives
    one row's ignore mask as a read-only numpy array. The masks equal
    ``scan``'s. The edge and the static overlays are kept on the device, and
    the device finds where each frame holds near-white pixels, so the host
    only labels the cursor candidates inside that window.
    """
    if torch.device(device).type == "cpu":
        arrays = list(pool.map(lambda image: np.asarray(image.convert("L")), images))
        levels = torch.from_numpy(np.stack(arrays))

        def window_levels(frame, window):
            return arrays[frame][window]
    else:
        # Gray is computed on the device; only the cursor windows come back to the host.
        levels = torch.stack([gray_levels(image, device) for image in images])

        def window_levels(frame, window):
            return levels[frame][window].cpu().numpy()
    shape = tuple(levels.shape[1:])
    height, width = shape
    bases = [_base(mask, shape, device) for mask in static_masks]
    ignore = torch.stack([bases[base][1] for _, base in rows])
    patches = [None] * len(rows)
    level = _cursor_level()
    if level is not None:
        frames = torch.tensor([frame for frame, _ in rows], device=device)
        candidates = (levels[frames] >= level) & ~ignore
        in_rows, in_cols = candidates.any(2).int(), candidates.any(1).int()
        # Per row: whether it holds candidates, then their first and last row and column.
        found = torch.stack((in_rows.amax(1), in_rows.argmax(1), height - in_rows.flip(1).argmax(1),
                             in_cols.argmax(1), width - in_cols.flip(1).argmax(1)), 1).tolist()
        grow = max(CURSOR["grow"], 0)
        # The cursor and its grown outline stay inside the candidates' bounding box grown by ``grow``.
        windows = {row: (slice(max(top - grow, 0), min(bottom + grow, height)),
                         slice(max(left - grow, 0), min(right + grow, width)))
                   for row, (any_found, top, bottom, left, right) in enumerate(found) if any_found}

        def label(row):
            frame, base = rows[row]
            window = windows[row]
            return cursor_mask(window_levels(frame, window), exclude=bases[base][0][window],
                               **{**CURSOR, "level": level})

        # Each row's labelling reads only its own frame, so the rows are labelled side by side.
        for row, patch in zip(windows, pool.map(label, windows)):
            if patch.any():
                ignore[row][windows[row]] |= torch.from_numpy(patch).to(device)
                patches[row] = (windows[row], patch)

    def host(row):
        array = bases[rows[row][1]][0]
        if patches[row] is not None:
            window, patch = patches[row]
            array = array.copy()
            array[window] |= patch
            array.setflags(write=False)
        return array

    return levels, ignore[:, None], host


def scan(image, static_mask=None, *, masks=True):
    """CPU half of one frame: its grayscale levels and ignore mask (skipped without ``masks``).

    Safe to call from many threads. A ``Frame`` is returned as it is, with its
    masks added if they are missing and wanted.
    """
    frame = image if isinstance(image, Frame) else Frame(image)
    if masks and frame.ignore is None:
        levels = np.asarray(frame.image.convert("L"))
        frame.levels, frame.ignore = levels, _masks(levels, static_mask)
    return frame


class _Entry:
    """One frame's role in a batch and its intermediate results."""

    __slots__ = ("frame", "case", "wire", "model", "newest", "levels", "ignore", "pixels", "thin", "response")

    def __init__(self, frame, case, *, wire=False, model=False, newest=False):
        self.frame, self.case = frame, case
        self.wire, self.model, self.newest = wire, model, newest
        self.levels = self.ignore = self.pixels = self.thin = self.response = None


def _dense_chunks(entries, device):
    """Yield ``(chunk, clean, ignore)`` for same-sized groups of at most ``CHUNK_SIZE`` entries.

    ``clean`` is the refilled float32 gray [N,1,H,W] and ``ignore`` the bool
    mask, both on ``device``. The 8-bit levels become floats through a table
    built by numpy, so they equal ``gray_array`` on any device.
    """
    table = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0).to(device)

    def on_device(array):
        # Frames scanned on the device are tensors there already; host scans are numpy, often
        # read-only views of Pillow buffers, which torch must not wrap.
        if torch.is_tensor(array):
            return array.to(device)
        return torch.from_numpy(array if array.flags.writeable else array.copy()).to(device)

    sizes = {}
    for entry in entries:
        sizes.setdefault(tuple(entry.levels.shape), []).append(entry)
    for group in sizes.values():
        for start in range(0, len(group), CHUNK_SIZE):
            chunk = group[start:start + CHUNK_SIZE]
            levels = torch.stack([on_device(entry.levels) for entry in chunk])
            ignore = torch.stack([on_device(entry.ignore) for entry in chunk])[:, None]
            yield chunk, smooth_fill(table[levels.long()][:, None], ignore), ignore


def _pick(tensors, positions, total):
    """``tensors`` restricted to the chunk ``positions``; unchanged when that is the whole chunk."""
    if len(positions) == total:
        return tensors
    index = torch.tensor(positions, device=tensors[0].device)
    return tuple(tensor[index] for tensor in tensors)


def normalization_table(preprocessor):
    """[3,256] normalized value of every 8-bit level per channel, exactly as ``prepare_image`` computes it."""
    levels = torch.arange(256, dtype=torch.uint8).view(1, 256, 1).expand(3, -1, -1)
    return ((levels.to(torch.float32).div(255) - preprocessor.mean) / preprocessor.std)[:, :, 0].contiguous()


def model_tensors(preprocessor, maps):
    """``prepare_image`` of uint8 gray [N,H,W] or RGB [N,3,H,W] images, on their device.

    Returns normalized float32 [N,3,S,S]: Pillow's bicubic resize into the
    square, the table lookup of the normalization, and the mean-color padding.
    """
    size = preprocessor.size
    (width, height), (left, top) = square_layout((maps.shape[-1], maps.shape[-2]), size)
    table = normalization_table(preprocessor).to(maps.device)
    fill = table[torch.arange(3, device=maps.device), torch.tensor(preprocessor.padding_rgb, device=maps.device)]
    resized = resize_bicubic(maps, (width, height)).long()
    if maps.ndim == 4:
        # Pillow resizes each band of an RGB image with the same arithmetic as a gray one.
        tensors = torch.stack([table[channel][resized[:, channel]] for channel in range(3)], 1)
    else:
        # A gray image has equal channels until each is normalized: [3,N,h,w] -> [N,3,h,w].
        tensors = table[:, resized].movedim(0, 1)
    if (width, height) == (size, size):
        return tensors.contiguous()
    square = fill.view(1, 3, 1, 1).repeat(len(maps), 1, size, size)
    square[:, :, top:top + height, left:left + width] = tensors
    return square


def _pixels(image, box, device):
    """uint8 [H,W] (gray) or [3,H,W] (RGB) of a Pillow image inside ``box``, on ``device``.

    The image is cropped on the host, so only the crop is uploaded. Gray
    stays one channel: Pillow's RGB copy of it has three equal bands.
    """
    if image.mode not in ("L", "RGB"):
        image = image.convert("RGB")
    array = np.asarray(image)
    if box is not None:
        array = array[box[1]:box[3], box[0]:box[2]]
    # A writable contiguous copy of the crop: Pillow's buffer is read-only.
    tensor = torch.from_numpy(np.array(array, copy=True, order="C")).to(device)
    return tensor if tensor.ndim == 2 else tensor.permute(2, 0, 1)


def prepare_images(preprocessor, images, boxes=None, *, device):
    """``prepare_image(image.crop(box))["tensor"]`` of each Pillow image, stacked [N,3,S,S] on ``device``.

    Same-shaped crops are resized together; the values equal Pillow's.
    """
    boxes = [None] * len(images) if boxes is None else list(boxes)
    groups = {}
    for position, (image, box) in enumerate(zip(images, boxes)):
        pixels = _pixels(image, box, device)
        groups.setdefault(tuple(pixels.shape), []).append((position, pixels))
    prepared = torch.empty(len(images), 3, preprocessor.size, preprocessor.size, device=device)
    for group in groups.values():
        positions = torch.tensor([position for position, _ in group], device=device)
        prepared[positions] = model_tensors(preprocessor, torch.stack([pixels for _, pixels in group]))
    return prepared


def prepare_batch(preprocessor, goals, histories, *, model_history="all", case_ids=None):
    """Prepare a batch of cases on ``preprocessor.filter_device``.

    ``goals`` holds one goal frame per case and ``histories`` each case's
    history frames, oldest first; frames are Pillow images or ``scan`` results.
    ``model_history`` selects the history frames that become model inputs:
    ``"all"``, ``"latest"`` or ``"none"``. The wire crop always reads every
    history frame given.

    Returns ``goal`` [B,3,S,S], ``history`` [B,T,3,S,S] (None for ``"none"``)
    and ``crop_boxes`` (one per case, or None without wire localization). The
    tensors equal ``prepare_case``'s. No previews or geometry are made.
    """
    if model_history not in MODEL_HISTORY:
        raise ValueError("model_history must be one of {}".format(MODEL_HISTORY))
    goals, histories = list(goals), [list(history) for history in histories]
    if not goals or len(goals) != len(histories):
        raise ValueError("Expected at least one goal and one history per goal")
    localize = preprocessor.wire_localization
    nnunet_crop = localize and getattr(preprocessor, "wire_detector", "heuristic") == "nnunet"
    if nnunet_crop:
        case_ids = None if case_ids is None else list(case_ids)
        if case_ids is None or len(case_ids) != len(goals):
            raise ValueError("nnU-Net crop batches need one case id per case")
    if (localize or model_history == "latest") and not all(histories):
        raise ValueError("Every case needs at least one history frame")
    if model_history == "all" and (len({len(history) for history in histories}) != 1 or not histories[0]):
        raise ValueError("Every case needs the same number of history frames")
    filters = [import_module("guidewire.data.image_filters." + name) for name in preprocessor.image_filters]
    device = torch.device(preprocessor.filter_device)
    pool = worker_pool()

    entries, goal_entries, history_entries = [], [], []
    for case, (goal, history) in enumerate(zip(goals, histories)):
        goal_entries.append(_Entry(scan(goal, masks=False), case, model=True))
        last = len(history) - 1
        history_entries.append([
            _Entry(scan(frame, masks=False), case, wire=localize and not nnunet_crop, newest=index == last,
                   model=model_history == "all" or (model_history == "latest" and index == last))
            for index, frame in enumerate(history)])
        entries += [goal_entries[-1], *history_entries[-1]]
    # Goals first, then each case's model history: the order of the returned tensors.
    modelled = goal_entries + [entry for history in history_entries for entry in history if entry.model]
    dense = [entry for entry in entries if entry.wire or (entry.model and filters)]
    static_mask = preprocessor.static_mask
    unscanned = [entry for entry in dense if entry.frame.ignore is None]
    if device.type != "cpu":
        # Frames nobody scanned yet are scanned on the device, one call per frame size.
        sizes = {}
        for entry in unscanned:
            sizes.setdefault(entry.frame.image.size, []).append(entry)
        for group in sizes.values():
            levels, ignore, _ = scan_frames([entry.frame.image for entry in group], [static_mask],
                                            [(row, 0) for row in range(len(group))], device, pool)
            for entry, frame_levels, frame_ignore in zip(group, levels, ignore[:, 0]):
                entry.levels, entry.ignore = frame_levels, frame_ignore
    else:
        # Frames the loader threads scanned already do not wait in the pool's queue.
        list(pool.map(lambda entry: scan(entry.frame, static_mask), unscanned))
    for entry in dense:
        if entry.ignore is None:
            entry.levels, entry.ignore = entry.frame.levels, entry.frame.ignore

    with torch.no_grad(), exact_float32():
        for chunk, clean, ignore in _dense_chunks(dense, device):
            wire = [position for position, entry in enumerate(chunk) if entry.wire]
            if wire:
                response, codes, _kinds, _options = wire_codes(*_pick((clean, ignore), wire, len(chunk)))
                crests = code_crests(codes)[:, 0]
                codes = codes[:, 0]
                newest = [position for position, index in enumerate(wire) if chunk[index].newest]
                if device.type != "cpu":
                    # The chunk's pieces are found together on the device and stay there.
                    o = RELATIVE_WIRE
                    thin = device_pieces.coded_pieces(codes, crests, width_range=o["width_range"],
                                                      min_length=o["min_length"],
                                                      min_elongation=o["min_elongation"])
                    for position, index in enumerate(wire):
                        chunk[index].thin = _done(thin[position])
                    responses = response[newest, 0] if newest else ()
                else:
                    crests, codes = crests.numpy(), codes.numpy()
                    responses = response[newest, 0].numpy() if newest else ()
                    for position, index in enumerate(wire):
                        chunk[index].thin = pool.submit(thin_pieces, codes[position], crests[position])
                for position, frame in zip(newest, responses):
                    chunk[wire[position]].response = frame
            model = [position for position, entry in enumerate(chunk) if entry.model and filters]
            if model:
                maps = filters[0].respond(*_pick((clean, ignore), model, len(chunk)))
                for position, pixels in zip(model, maps):
                    chunk[position].pixels = pixels
        # A later filter reads the previous one's output as a new frame, cursor mask included.
        for module in filters[1:]:
            levels = [entry.pixels.cpu().numpy() for entry in modelled]
            for entry, frame, mask in zip(modelled, levels, pool.map(lambda frame: _masks(frame, static_mask), levels)):
                entry.levels, entry.ignore = frame, mask
            for chunk, clean, ignore in _dense_chunks(modelled, device):
                for entry, pixels in zip(chunk, module.respond(clean, ignore)):
                    entry.pixels = pixels

        boxes = None
        if localize and nnunet_crop:
            boxes = []
            for history, case_id in zip(history_entries, case_ids):
                images = [entry.frame.image for entry in history]
                boxes.append(preprocessor.localize_crop_box(images, None, case_id))
        elif localize:
            thin = [[entry.thin.result() for entry in history] for history in history_entries]
            if any(len({tuple(mask.shape) for mask in masks}) != 1 for masks in thin):
                raise ValueError("The history frames of a case must share one size")
            if device.type != "cpu":
                boxes = [device_crop_box(torch.stack(thin[case]), history_entries[case][-1].response,
                                         crop_size=preprocessor.crop_size) for case in range(len(goals))]
            else:
                boxes = list(pool.map(
                    lambda case: wire_crop_box(thin[case], history_entries[case][-1].response,
                                               crop_size=preprocessor.crop_size),
                    range(len(goals))))

        def box(entry):
            return None if boxes is None else boxes[entry.case]

        if filters and device.type != "cpu":
            # One stack per source size; a batch of equal sizes needs no reordering.
            sources = {}
            for position, entry in enumerate(modelled):
                pixels = _crop(entry.pixels, box(entry))
                sources.setdefault(tuple(pixels.shape), []).append((position, pixels))
            stacks = [(torch.tensor([position for position, _ in group], device=device),
                       torch.stack([pixels for _, pixels in group])) for group in sources.values()]
            if len(stacks) == 1:
                prepared = model_tensors(preprocessor, stacks[0][1])
            else:
                prepared = torch.empty(len(modelled), 3, preprocessor.size, preprocessor.size, device=device)
                for positions, pixels in stacks:
                    prepared[positions] = model_tensors(preprocessor, pixels)
        elif device.type != "cpu":
            # Unfiltered frames: crops go to the device and are resized there.
            prepared = prepare_images(preprocessor, [entry.frame.image for entry in modelled],
                                      [box(entry) for entry in modelled], device=device)
        else:
            prepared = torch.stack(list(pool.map(
                lambda entry: preprocessor.prepare_image(_image(entry, box(entry)))["tensor"], modelled)))

    history = None
    if model_history != "none":
        history = prepared[len(goals):].reshape(len(goals), -1, *prepared.shape[1:])
    return {"goal": prepared[:len(goals)], "history": history, "crop_boxes": boxes}


def _crop(pixels, box):
    """[..., H, W] ``pixels`` inside the (left, top, right, bottom) ``box``; all of them without one."""
    return pixels if box is None else pixels[..., box[1]:box[3], box[0]:box[2]]


def _image(entry, box):
    """The Pillow image ``prepare_image`` reads for ``entry``: its filter output as gray RGB, or the frame, cropped."""
    image = entry.frame.image
    if entry.pixels is not None:
        image = Image.fromarray(entry.pixels.numpy()).convert("RGB")
    return image if box is None else image.crop(box)
