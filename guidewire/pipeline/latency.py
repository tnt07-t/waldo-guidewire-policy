"""Batch-one decision timing from decoded validation frames, with no feature cache reads."""

import time

import numpy as np
import torch

from guidewire.pipeline.detect import heuristic_detection, heuristic_history_masks
from guidewire.pipeline.features import (
    case_geometry_features, encode_crops, metadata_vector, prepare_crops,
)


def benchmark_decisions(cases, prepare, encoder, head, expected, device, *, crop_history):
    """Replay up to 16 cases with the validation-selected head and two warmups."""
    indices = np.linspace(0, len(cases) - 1, min(16, len(cases)), dtype=int)
    head.eval()

    def stamp():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def decide(case):
        history = case["history"]
        start = stamp()
        detection = heuristic_detection(
            history, case["depth_relative_mm"], static_mask=prepare.static_mask, device=device
        )
        masks = heuristic_history_masks(history, static_mask=prepare.static_mask, device=device)
        detected = stamp()
        _, vector = case_geometry_features(
            case, detection, history_masks=masks, static_mask=prepare.static_mask, device=device
        )
        inputs = [vector, metadata_vector(case)]
        geometry = stamp()
        cropped = encoded = geometry
        if encoder is not None:
            goal, latest, _, _ = prepare_crops(case, prepare, crop_history)
            cropped = stamp()
            goal, latest = encode_crops(goal, latest, encoder, device)
            inputs = [latest, goal, *inputs]
            encoded = stamp()
        with torch.inference_mode():
            features = torch.tensor(np.concatenate(inputs), dtype=torch.float32, device=device)
            advance = (head(features[None]).softmax(-1)[0, 1] >= 0.5).item()
        end = stamp()
        return advance, {
            "detection": detected - start, "geometry": geometry - detected,
            "crop": cropped - geometry, "encoder": encoded - cropped,
            "classifier": end - encoded, "total": end - start,
        }

    for i in range(2):
        decide(cases[indices[i % len(indices)]])
    samples = []
    mismatches = 0
    for i in indices:
        advance, seconds = decide(cases[i])
        mismatches += int(advance != (expected[i] >= 0.5))
        samples.append(seconds)

    def stats(key):
        ms = np.array([row[key] for row in samples]) * 1000
        return {"milliseconds_median": float(np.median(ms)),
                "milliseconds_p95": float(np.percentile(ms, 95))}

    return {
        "scope": "Decoded validation frames to one action, excluding file I/O, model loading and fitting",
        "cases": len(indices), "warmup_cases": 2, "batch_size": 1,
        "device": torch.cuda.get_device_name() if device == "cuda" else str(device),
        "cached_prediction_mismatches": mismatches,
        **stats("total"),
        "stages": {key: stats(key) for key in samples[0] if key != "total"},
    }
