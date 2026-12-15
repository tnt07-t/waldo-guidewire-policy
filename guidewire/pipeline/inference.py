"""Batch-one heuristic MLP inference. All scratch data live for one decision.

The main thread owns CUDA. Separate coordinators schedule independent CPU work
(route cleanup and component extraction) on a bounded pool. A leaf never
waits for work from its own pool, even with one worker.

Every CUDA launch happens on the main thread, so the global cuDNN TF32 switch
that ``exact_float32`` flips is always the one the reference path used. The
host waits for the device only at these points of ``_finish_case``:

1. ``wire_download``: one event for codes, crests and responses (CPU components).
2. ``cost_download``: the coarse vessel cost for the CPU goal search.
3. ``route_download``: the strict f6 response, computed on a side stream.
4. The final action read in ``_finish``.

Functions owned by other stages may add their own. Uploads use page-locked
staging and do not block. CUDA graphs were not adopted: the refill schedule,
route launch and component work are data dependent and run between device
segments, so no fixed-shape segment long enough to amortize a replay remains
once these waits are removed.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

import numpy as np
import torch

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops
from guidewire.encoders.crop import encode_pair
from guidewire.geometry import fields
from guidewire.geometry.descriptors import GOAL_FACTOR, frame_series, wire_maps, wire_route
from guidewire.geometry.model import route_features
from guidewire.pipeline import _filters, _wire
from guidewire.pipeline.detect import (
    Detection, geometry_from_response, heuristic_detection, heuristic_history_masks,
)
from guidewire.pipeline.features import (
    case_geometry_features, encode_crops, geometry_vector, metadata_vector, prepare_crops,
)


@dataclass
class Decision:
    action: bool | None
    logits: torch.Tensor | None
    inputs: torch.Tensor
    geometry: dict
    detection: Detection
    masks: list
    box: tuple | None
    fallback: bool | None
    crops: tuple | None
    # Float64 geometry, series and metadata before the float32 classifier input.
    numeric: np.ndarray | None = None


class Timeline:
    """Host spans in milliseconds, including exposed waits.

    By default there are no device barriers. ``sync`` names a CUDA device to
    synchronize around every span, which attributes queued device work to the
    stage that launched it at the cost of all overlap. Use it to compare
    stages, never to report latency.
    """

    def __init__(self, enabled, sync=None):
        self.enabled = enabled
        sync = None if sync is None else torch.device(sync)
        self.sync = sync if sync is not None and sync.type == "cuda" else None
        self.start = time.perf_counter()
        self.spans = {}

    def run(self, name, function, *args, **kwargs):
        if not self.enabled:
            return function(*args, **kwargs)
        if self.sync is not None:
            torch.cuda.synchronize(self.sync)
        start = time.perf_counter()
        result = function(*args, **kwargs)
        if self.sync is not None:
            torch.cuda.synchronize(self.sync)
        stop = time.perf_counter()
        self.spans[name] = (1000 * (start - self.start), 1000 * (stop - start))
        return result

    def join(self, name, task):
        return self.run("wait_" + name, task.result)


# Stage spans by pipeline step, for comparing attributed (synchronized) profiles.
# Groups ending in _cpu run beside the main thread; the rest are main-thread
# spans and exposed waits, which add up to the decision.
STAGE_GROUPS = {
    "scan": ("scan", "upload"),
    "refill": ("wire_refill", "vessel_refill", "refill"),
    "wire": ("wire", "crests", "wire_download", "wait_wire"),
    "wire_cpu": ("wire_cpu",),
    "vesselness": ("vessels", "cost_download"),
    "route_cleanup": ("wait_route_cleanup",),
    "route_cleanup_cpu": ("route_cleanup",),
    "route_filter": ("route_filter", "route_download"),
    "route_search": ("wait_goal", "wait_route"),
    "route_search_cpu": ("goal_search", "route_search"),
    "crop": ("crop",),
    "encoder": ("encoder",),
    "series": ("mask_upload", "series"),
    "head": ("head",),
    "reference": ("detect", "history", "geometry"),
}


def _finish(head, inputs, geometry, detection, masks, box, fallback, crops, numeric=None):
    """The one required device read: the CPU-visible action. No head returns features only."""
    if head is None:
        return Decision(None, None, inputs, geometry, detection, masks, box, fallback, crops, numeric)
    logits = head(inputs[None])
    action = (logits.softmax(-1)[0, 1] >= 0.5).item()
    return Decision(action, logits, inputs, geometry, detection, masks, box, fallback, crops, numeric)


def _staged(arrays, device):
    """Stack host arrays and upload them. On CUDA, stage in page-locked memory without blocking.

    Returns (device tensor, host numpy stack). The host stack stays valid
    after the copy; the caching host allocator keeps its block until the
    copy has finished.
    """
    device = torch.device(device)
    first = np.asarray(arrays[0])
    if device.type != "cuda":
        host = np.stack(arrays)
        return torch.from_numpy(host).to(device), host
    dtype = torch.from_numpy(np.empty(0, first.dtype)).dtype
    staging = torch.empty((len(arrays), *first.shape), dtype=dtype, pin_memory=True)
    host = staging.numpy()
    np.stack(arrays, out=host)
    return staging.to(device, non_blocking=True), host


def _download(tensors):
    """Copy device tensors to host numpy arrays with a single wait on the current stream."""
    if tensors[0].device.type != "cuda":
        return [tensor.cpu().numpy() for tensor in tensors]
    hosts = [torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True) for tensor in tensors]
    for host, tensor in zip(hosts, tensors):
        host.copy_(tensor, non_blocking=True)
    done = torch.cuda.Event()
    done.record()
    done.synchronize()
    return [host.numpy() for host in hosts]


@torch.inference_mode()
def reference(case, prepare, encoder, head, device, crop_history, timeline=None):
    """Original latency.py pipeline without intermediate timing barriers."""
    trace = timeline or Timeline(False)
    history = case["history"]
    options = dict(static_mask=prepare.static_mask, device=device)
    detection = trace.run("detect", heuristic_detection, history, case["depth_relative_mm"], **options)
    masks = trace.run("history", heuristic_history_masks, history, **options)
    geometry, vector = trace.run("geometry", case_geometry_features, case, detection,
                                 history_masks=masks, **options)
    inputs = [vector, metadata_vector(case)]
    numeric = np.concatenate(inputs)
    crops = box = fallback = None
    if encoder is not None:
        goal, latest, box, fallback = trace.run("crop", prepare_crops, case, prepare, crop_history)
        crops = (goal, latest)
        goal, latest = trace.run("encoder", encode_crops, goal, latest, encoder, device)
        inputs = [latest, goal, *inputs]
    features = torch.tensor(np.concatenate(inputs), dtype=torch.float32, device=device)
    return trace.run("head", _finish, head, features, geometry, detection, masks, box, fallback, crops,
                     numeric)


def _goal_field(cost, goal, pixels):
    """Search from the goal only as far as the series needs; ``frame_series`` reuses it."""
    field = fields.GoalField(cost, goal, GOAL_FACTOR)
    wire_route(field, pixels)
    return field


def _wire_inputs(case, prepare, encoded, crop_history, codes, crests, responses, pool, trace):
    count = len(codes)
    frames = trace.run("components", lambda: list(pool.map(_wire.pieces, codes, crests)))

    def choose(i):
        return _wire.strongest(i, frames, responses[i], thin_fallback=True)

    # An empty recurrence gives a center crop and a missing tip. Only the
    # history series may substitute the strongest non-recurring thin piece.
    selected = trace.run("select", _wire.strongest, count - 1, frames, responses[-1],
                         thin_fallback=False)
    detection = pool.submit(trace.run, "tip", _wire.detect, selected)
    masks = [pool.submit(choose, i) for i in range(count - 1)]
    newest = selected if selected.any() else choose(count - 1)
    detection, heading, center = detection.result()
    crops = box = fallback = None
    if encoded:
        if crop_history != count:
            selected = _wire.strongest(crop_history - 1, frames[-crop_history:],
                                       responses[-1], thin_fallback=False)
            _, _, center = _wire.detect(selected)
        fallback = not bool(selected.any())
        box = wire.clamped_crop_box(center, *selected.shape[::-1], prepare.crop_size)

        def resize(image):
            with torch.inference_mode():
                return prepare.prepare_image(image.crop(box))["tensor"]

        images = [case["goal"], case["history"][-1]]
        if prepare.resize_device is None:
            crops = trace.run("crop", lambda: tuple(pool.map(resize, images)))
        else:
            # Only the main thread touches CUDA: it resizes these uint8 crops in _encode.
            crops = trace.run("crop", prepare.crop_pixels, images, box,
                              pin=prepare.resize_device.type == "cuda")
    history_masks = [task.result() for task in masks] + [newest]
    pixels = [np.divmod(np.flatnonzero(mask), mask.shape[1]) for mask in history_masks]
    return detection, heading, history_masks, pixels, crops, box, fallback


class Inference:
    """Reuse workers and frozen modules. Call decide serially for independent cases.

    ``head=None`` returns the classifier inputs without an action, for feature caching.
    """

    def __init__(self, prepare, encoder, head, device, *, workers, crop_history=None,
                 conservative=True):
        if prepare.image_filters:
            raise ValueError("Only the unfiltered heuristic crop pipeline is supported")
        if getattr(head, "training", False) or getattr(encoder, "training", False):
            raise ValueError("Use eval mode for inference")
        self.prepare, self.encoder, self.head = prepare, encoder, head
        self.device, self.crop_history = torch.device(device), crop_history
        self.conservative = conservative
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="inference")
        self.stages = ThreadPoolExecutor(3, thread_name_prefix="inference-stage")
        self.levels = torch.from_numpy(np.arange(256, dtype=np.float32) / 255).to(self.device)
        # The strict f6 filter overlaps temporal filtering on its own stream.
        self.route_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stages.shutdown()
        self.pool.shutdown()

    def _scan(self, case):
        images = [case["goal_raw"], *case["history"]]
        return list(self.pool.map(lambda im: _filters.scan(im, self.prepare.static_mask), images))

    def _upload(self, scans):
        levels, masks = zip(*scans)
        levels, _ = _staged(levels, self.device)
        ignore, _ = _staged(masks, self.device)
        return self.levels[levels.long()][:, None], ignore[:, None]

    def _encode(self, crops):
        """(embeddings (latest, goal) on the device, prepared crops). Keeps the embeddings resident."""
        if self.prepare.resize_device is not None:
            crops = tuple(self.prepare.prepare_pixels(
                crops.to(self.prepare.resize_device, non_blocking=True)))
        goal, latest = encode_pair(self.encoder, *crops, self.device)
        return (latest, goal), crops

    def _route_filter(self, cleaned, route_mask):
        """Launch the continuous f6 response. Returns a callable that waits for it on the host."""
        if self.route_stream is None:
            route_clean = torch.from_numpy(cleaned).to(self.device)[None, None]
            route_ignore = torch.from_numpy(route_mask).to(self.device)[None, None]
            route_response = _filters.vesselness(route_clean, route_ignore)
            return lambda: route_response[0, 0].cpu().numpy()
        # Inputs come from the host and the constant kernels were uploaded
        # synchronously, so this stream need not wait for the main stream.
        with torch.cuda.stream(self.route_stream):
            route_clean, _ = _staged([cleaned], self.device)
            route_ignore, _ = _staged([route_mask], self.device)
            route_response = _filters.vesselness(route_clean[:, None], route_ignore[:, None])
            host = torch.empty(route_response.shape[-2:], dtype=route_response.dtype, pin_memory=True)
            host.copy_(route_response[0, 0], non_blocking=True)
            done = torch.cuda.Event()
            done.record(self.route_stream)

        def wait():
            done.synchronize()
            return host.numpy()
        return wait

    def _start(self, case, trace):
        history = case["history"]
        n = len(history)
        crop_history = n if self.crop_history is None else self.crop_history
        if n not in (3, 4, 6) or any(len(case[k]) != n for k in ("depth_relative_mm", "history_offsets_s")):
            raise ValueError("Expected three, four or six aligned frames, depths and times")
        if self.encoder is not None and (crop_history not in (3, 4, 6) or crop_history > n):
            raise ValueError("Invalid crop history")
        # f6 uses different overlays and SciPy arithmetic for the strict route.
        route_frame = self.stages.submit(trace.run, "route_cleanup", _filters.route_frame,
                                         history[-1], self.pool, self.device)
        scans = trace.run("scan", self._scan, case)
        return case, crop_history, scans, route_frame

    def decide(self, case, timeline=None):
        trace = timeline or Timeline(False)
        return self._finish_case(*self._start(case, trace), trace)

    def stream(self, requests, read, *, overlap):
        """Yield (decision, admission-to-action seconds) in order. At most two in flight.

        Only the CPU preparation of the next request may run ahead. The caller
        retains exclusive ownership of the CUDA stream and precision settings.
        """
        if not overlap:
            for request in requests:
                start = time.perf_counter()
                result = self.decide(read(request))
                yield result, time.perf_counter() - start
            return

        trace = Timeline(False)
        requests = iter(requests)
        with ThreadPoolExecutor(1, thread_name_prefix="prefetch") as producer:
            def enqueue():
                request = next(requests, None)
                if request is None:
                    return None
                return time.perf_counter(), producer.submit(lambda: self._start(read(request), trace))

            pending = enqueue()
            while pending is not None:
                start, task = pending
                current = task.result()
                pending = enqueue()
                result = self._finish_case(*current, trace)
                yield result, time.perf_counter() - start

    @torch.inference_mode()
    def _finish_case(self, case, crop_history, scans, route_frame, trace):
        filtered = []

        def launch_route(block):
            # On CUDA, start the f6 filter once its cleanup is ready. Discarded when detection abstains.
            if not filtered and (block or (self.route_stream is not None and route_frame.done())):
                cleaned, route_mask = trace.join("route_cleanup", route_frame)
                filtered.append(trace.run("route_filter", self._route_filter, cleaned, route_mask))

        with torch_ops.exact_float32():
            gray, ignore = trace.run("upload", self._upload, scans)
            # The exact fill computes each pixel alone, so one batch serves both
            # the wire and vessel inputs without changing either.
            shared_fill = torch_ops.fill_impl(self.device) == "exact"
            if shared_fill:
                clean = trace.run("refill", torch_ops.smooth_fill, gray, ignore)
                clean_history = clean[1:]
            elif self.conservative:
                # Preserve the original convolution shapes if a backend's
                # kernels round differently when the batch or halo changes.
                clean_history = trace.run("wire_refill", torch_ops.smooth_fill, gray[1:], ignore[1:])
            else:
                clean = trace.run("refill", _filters.refill, gray, ignore)
                clean_history = clean[1:]
            response, codes, _, _ = trace.run("wire", wire.wire_codes, clean_history, ignore[1:])
            crests = trace.run("crests", _wire.code_crests, codes)
            cpu_codes, cpu_crests, responses = trace.run(
                "wire_download", _download, [codes[:, 0], crests[:, 0], response[:, 0]])
            pieces = self.stages.submit(trace.run, "wire_cpu", _wire_inputs, case, self.prepare,
                                        self.encoder is not None, crop_history, cpu_codes, cpu_crests,
                                        responses, self.pool, trace)
            launch_route(block=False)
            if self.conservative and not shared_fill:
                clean = trace.run("vessel_refill", torch_ops.smooth_fill, gray, ignore)
            vessel = trace.run("vessels", _filters.vesselness, clean, ignore)
            # The temporal field uses 8-bit responses. The strict route below
            # reads the full continuous f6 response.
            # Rounding to uint8 is monotone. Reduce before quantizing to read
            # and write one map instead of converting the whole stack.
            peak = vessel[:, 0].amax(0)
            roadmap = torch.round(peak * 255).clamp(0, 255).to(torch.uint8).float() / 255
            launch_route(block=False)
            cost = trace.run("cost_download", fields.coarse_cost, roadmap, GOAL_FACTOR)
            launch_route(block=False)
            detection, heading, masks, pixels, crops, box, fallback = trace.join("wire", pieces)
            # The bounded goal search needs the wire pixels.
            field = self.pool.submit(trace.run, "goal_search", _goal_field, cost, case["goal_xy"], pixels)
            route_response = None
            if not detection.missing_tip:
                launch_route(block=True)
                route_response = trace.run("route_download", filtered[0])
            route_mask = (route_frame.result() if filtered else trace.join("route_cleanup", route_frame))[1]
        route = self.pool.submit(trace.run, "route_search", geometry_from_response, case["goal_xy"],
                                 detection, route_mask, route_response, heading)
        embeddings, crops = ((), None) if crops is None else trace.run("encoder", self._encode, crops)
        maps = trace.run("mask_upload", wire_maps, pixels, masks[0].shape, self.device)
        series = trace.run("series", frame_series, maps, roadmap, None, trace.join("goal", field),
                           np.asarray(case["goal_xy"], dtype=np.float64), case["depth_relative_mm"],
                           case["history_offsets_s"], pixels=pixels)
        derived = route_features(torch.from_numpy(series)[None])[0].numpy()
        geometry = trace.join("route", route)
        numeric = np.concatenate([geometry_vector(geometry), derived, metadata_vector(case)])
        # Same float64 to float32 rounding as torch.tensor(numeric, dtype=float32).
        features, _ = _staged([numeric.astype(np.float32)], self.device)
        features = features[0]
        if embeddings:
            features = torch.cat((*embeddings, features))
        return trace.run("head", _finish, self.head, features, geometry, detection, masks, box, fallback, crops,
                         numeric)
