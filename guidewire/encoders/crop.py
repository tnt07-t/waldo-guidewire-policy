"""Goal and latest crop embeddings for the heuristic MLP.

``encode_pair`` and ``encode_images`` keep the original batch-one forward
passes of a plain module (ResNet-18) or ``DINOv2Encoder``. ``CropEncoder``
adds batching, channels_last, cuDNN autotuning, reduced precision,
torch.compile and CUDA-graph replay. Only its defaults keep the original
numerics; ``graph=True`` replays the same batch-one kernels.
"""

from contextlib import ExitStack, contextmanager
import copy

import torch

from guidewire.encoders.vit import DINOv2Encoder


PRECISIONS = ("default", "tf32", "bfloat16", "float16")


def _forward(encoder, images):
    """[N,3,S,S] on the encoder's device -> [N,D], without validation reads."""
    if isinstance(encoder, DINOv2Encoder):
        tokens = encoder.backbone.forward_features(images)
        return encoder.backbone.forward_head(tokens, pre_logits=True)
    return encoder(images)


@contextmanager
def _flags(benchmark, tf32):
    """Scope cuDNN autotuning and TF32 to the encoder; restore the caller's flags."""
    saved = (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
             torch.backends.cuda.matmul.allow_tf32)
    if benchmark:
        torch.backends.cudnn.benchmark = True
    if tf32:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
         torch.backends.cuda.matmul.allow_tf32) = saved


class CropEncoder:
    """A frozen crop encoder with opt-in speed settings. Call from the thread that owns CUDA.

    ``batch`` images share one forward pass (1 keeps the batch-one kernels).
    ``channels_last`` stores ResNet weights and inputs as NHWC. ``benchmark``
    autotunes cuDNN for the fixed shape. ``precision`` "tf32" allows TF32
    matmuls (ViT), "bfloat16"/"float16" autocast; features return as float32.
    ``graph`` captures one CUDA graph per image count and replays it.
    ``compile`` wraps the forward pass in torch.compile before any capture.
    Every setting except ``graph`` can change features at rounding level.
    """

    def __init__(self, encoder, device, *, batch=1, channels_last=False, benchmark=False,
                 precision="default", graph=False, compile=False):
        if type(batch) is not int or batch <= 0:
            raise ValueError("batch must be a positive integer")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        self.encoder, self.device = encoder, torch.device(device)
        self.batch, self.benchmark, self.precision = batch, benchmark, precision
        self.channels_last = channels_last and not isinstance(encoder, DINOv2Encoder)
        self.feature_dim = 384 if isinstance(encoder, DINOv2Encoder) else getattr(encoder, "feature_dim", None)
        self.training = False
        if self.channels_last:
            # A private NHWC copy leaves the caller's module unchanged.
            encoder = copy.deepcopy(encoder).to(memory_format=torch.channels_last)
            self.encoder = encoder
        self.forward = lambda images: _forward(encoder, images)
        if compile:
            self.forward = torch.compile(self.forward, mode="max-autotune-no-cudagraphs", dynamic=False)
        self.graph = graph and self.device.type == "cuda"
        self._graphs = {}

    def _run(self, images):
        if self.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        with ExitStack() as stack:
            stack.enter_context(torch.inference_mode())
            stack.enter_context(_flags(self.benchmark, self.precision == "tf32"))
            if self.precision in ("bfloat16", "float16"):
                # The autocast weight cache must stay off inside graph capture.
                stack.enter_context(torch.autocast(self.device.type, getattr(torch, self.precision),
                                                   cache_enabled=False))
            parts = [self.forward(chunk) for chunk in images.split(self.batch)]
        return (parts[0] if len(parts) == 1 else torch.cat(parts)).float()

    def _capture(self, count, like):
        static = torch.zeros((count, *like.shape[1:]), dtype=like.dtype, device=self.device)
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):  # Lazy initialization and autotuning stay outside the graph.
                self._run(static)
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            features = self._run(static)
        return static, graph, features

    @torch.inference_mode()
    def __call__(self, images):
        """[N,3,S,S] (any device) -> [N,D] float32 on ``device``."""
        images = images.to(self.device, non_blocking=True)
        if not self.graph:
            return self._run(images)
        if len(images) not in self._graphs:
            self._graphs[len(images)] = self._capture(len(images), images)
        static, graph, features = self._graphs[len(images)]
        static.copy_(images)
        graph.replay()
        return features.clone()

    def pair(self, goal, latest):
        features = self(torch.stack((goal, latest)))
        return features[0], features[1]


def encode_pair(encoder, goal, latest, device):
    """(goal, latest) embeddings on ``device`` from [3,S,S] crops."""
    if isinstance(encoder, CropEncoder):
        return encoder.pair(goal, latest)
    if isinstance(encoder, DINOv2Encoder):
        pair = encoder.encode_latest(goal, latest)
        return pair["goal_features"].to(device), pair["history_features"][0].to(device)
    # Preserve each batch-one convolution.
    return encoder(goal.unsqueeze(0).to(device))[0], encoder(latest.unsqueeze(0).to(device))[0]


def encode_images(encoder, images, device):
    """[N,D] embeddings on ``device`` with the same per-image numerics as ``encode_pair``.

    The original modules still see one image per forward pass, but nothing
    is read back until the caller downloads the whole batch.
    """
    if isinstance(encoder, CropEncoder):
        return encoder(images)
    with torch.inference_mode():
        if isinstance(encoder, DINOv2Encoder):
            encoder.backbone.eval()
            images = images.to(encoder.device)
        else:
            images = images.to(device)
        features = torch.cat([_forward(encoder, image[None]) for image in images])
        if isinstance(encoder, DINOv2Encoder) and not torch.isfinite(features).all():
            raise ValueError("Encoder returned non-finite features")
    return features
