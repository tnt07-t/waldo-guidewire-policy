"""Matched crop, crop+geometry and geometry-only ADVANCE/RETRACT evaluation.

Crop-only uses the shared wire-localized crop and frozen ResNet-18 or DINOv2
latest+goal embeddings. Geometry arms keep that crop, the feature
definitions, and metadata fixed; only the wire detector changes.
Validation balanced accuracy is the selection metric. Latency is recorded
separately and is not used to drop nnU-Net.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from guidewire.data.dataset import GuidewireDataset, decode_workers
from guidewire.encoders.crop import encode_images
from guidewire.evaluation.probes import check_partitions, episode_interval, metrics
from guidewire.nnunet.export import read_wire_marks
from guidewire.geometry.extract import summarize
from guidewire.geometry.model import build_model, model_config
from guidewire.geometry.train import run_arm
from guidewire.pipeline.detect import (
    TIP_RULE,
    heuristic_detection,
    heuristic_history_masks,
    localization_against_marks,
    nnunet_detection,
)
from guidewire.pipeline.features import (
    GEOMETRY_NAMES,
    METADATA_NAMES,
    build_crop_encoder,
    build_crop_preprocessor,
    case_geometry_features,
    encode_crop_case,
    metadata_vector,
    prepare_crops,
    transformer_inputs,
)
from guidewire.pipeline.inference import Inference
from guidewire.pipeline.latency import benchmark_decisions, default_workers
from guidewire.pipeline.nnunet_infer import (
    available_folds,
    cached_or_predict,
    case_stem,
    fold_for_episode,
    load_splits,
    map_segmenter_cases,
    predict_masks,
    resolve_model_folder,
    segmenter_episodes,
)
from guidewire.temporal.evaluation import fit
from guidewire.temporal.models import FeatureHead


def make_head(feature_dim, extra_dim, width=64, dropout=0.1):
    """Use the same two-layer classifier with or without image embeddings."""
    if feature_dim:
        # Preserve the original crop head's seeded initialization order.
        base = FeatureHead("latest_goal_mlp", feature_dim=feature_dim, width=width, dropout=dropout)
        if not extra_dim:
            return base.classifier
    return nn.Sequential(
        nn.Linear(2 * feature_dim + extra_dim, width),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(width, 2),
    )


def _scratch_root():
    scratch = os.environ.get("PSCRATCH")
    if not scratch:
        raise SystemExit("PSCRATCH must be set; real outputs stay on Perlmutter")
    return Path(scratch).resolve()


def _require_scratch(path, root, label):
    resolved = Path(path).resolve()
    if root not in resolved.parents and resolved != root:
        raise SystemExit(f"{label} must stay under PSCRATCH")
    return resolved


def _load_partition(dataset, args):
    """Decode every distinct frame once, concurrently. Overlapping windows share frames."""
    indices = range(len(dataset))[:args.limit]
    return dataset.read_windows(indices, args.history_frames, marked_goal=args.crop_encoder != "none",
                                workers=getattr(args, "workers", None) or decode_workers())


def _marks_by_case(marks_csv, dataset):
    if not marks_csv:
        return {}
    marks = read_wire_marks(marks_csv)
    mapped = {}
    for position, row in marks.items():
        if position < 0 or position >= len(dataset) or not row["points"]:
            continue
        record = dataset.records[dataset.indices[position]]
        mapped[str(record["case_id"])] = row["points"]
    return mapped


def _cache_path(cache_dir, name):
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / name


def crop_embeddings(cases, prepare, encoder, device, *, crop_history=6, workers=8, batch_cases=64):
    """Yield (case, goal, latest, fallback, goal_inside) in case order, like ``encode_crop_case``.

    ``workers`` threads localize and crop upcoming cases while the encoder
    runs. One lock serializes all device filters and the encoder, because
    they switch global cuDNN precision flags. Embeddings of ``batch_cases``
    cases are downloaded together. The encoder still sees one image per
    forward pass unless it is a batched ``CropEncoder``, so the features
    match per-case extraction.
    """
    if workers < 1 or batch_cases < 1:
        raise ValueError("workers and batch_cases must be positive")
    lock = threading.Lock()
    pending, rows = deque(), []
    upcoming = iter(cases)

    def flush():
        images = torch.stack([crop for case, (goal, latest, box, fallback) in rows for crop in (goal, latest)])
        with lock:
            features = encode_images(encoder, images, device).cpu().numpy()
        for (case, (_, _, box, fallback)), pair in zip(rows, features.reshape(len(rows), 2, -1)):
            x, y = case["goal_xy"]
            yield case, pair[0], pair[1], fallback, box[0] <= x < box[2] and box[1] <= y < box[3]
        rows.clear()

    with ThreadPoolExecutor(workers, thread_name_prefix="crops") as pool:
        while True:
            while len(pending) < 2 * batch_cases:
                case = next(upcoming, None)
                if case is None:
                    break
                pending.append((case, pool.submit(prepare_crops, case, prepare, crop_history, lock=lock)))
            if not pending:
                break
            case, task = pending.popleft()
            rows.append((case, task.result()))
            if len(rows) == batch_cases or not pending:
                yield from flush()


def extract_crop_features(cases, prepare, encoder, device, cache_file, *, crop_history=6,
                          workers=8, batch_cases=64):
    expected = np.asarray([str(case["case_id"]) for case in cases])
    if cache_file.is_file():
        payload = np.load(cache_file, allow_pickle=False)
        cached = {key: payload[key] for key in payload.files}
        if list(cached["case_id"].astype(str)) != list(expected):
            raise ValueError(f"Cache {cache_file} does not match the current case list")
        return cached
    goals, latests, labels, episodes, case_ids, metadata = [], [], [], [], [], []
    fallbacks, goals_inside = [], []
    start = time.perf_counter()
    for case, goal, latest, fallback, inside in crop_embeddings(
            cases, prepare, encoder, device, crop_history=crop_history,
            workers=workers, batch_cases=batch_cases):
        fallbacks.append(fallback)
        goals_inside.append(inside)
        goals.append(goal)
        latests.append(latest)
        labels.append(case["label"])
        episodes.append(str(case["episode"]))
        case_ids.append(str(case["case_id"]))
        metadata.append(metadata_vector(case))
    payload = {
        "goal": np.asarray(goals, dtype=np.float32),
        "latest": np.asarray(latests, dtype=np.float32),
        "crop_fallback": np.asarray(fallbacks, dtype=bool),
        "goal_inside": np.asarray(goals_inside, dtype=bool),
        "y": np.asarray(labels, dtype=np.int64),
        "episode": np.asarray(episodes),
        "case_id": np.asarray(case_ids),
        "metadata": np.asarray(metadata, dtype=np.float32),
        "extract_seconds": np.asarray([time.perf_counter() - start], dtype=np.float64),
    }
    np.savez_compressed(cache_file, **payload)
    return payload


def _reference_geometry(case, static_mask, device):
    detection = heuristic_detection(
        case["history"], case["depth_relative_mm"], static_mask=static_mask, device=device
    )
    history_masks = heuristic_history_masks(
        case["history"], static_mask=static_mask, device=device
    )
    _geometry, vector = case_geometry_features(
        case, detection, history_masks=history_masks, static_mask=static_mask, device=device
    )
    return detection, vector


def _cached_row(detection, vector):
    """Exactly the values one geometry cache row stores."""
    return (np.asarray(vector, dtype=np.float32), detection.missing_tip,
            (-1, -1) if detection.tip_xy is None else tuple(detection.tip_xy),
            (-1.0, -1.0) if detection.centroid_xy is None else tuple(np.float32(detection.centroid_xy)))


def _engine_geometry(cases, prepare, device, workers, verify):
    """The overlapped Inference path, prefetching the next case's CPU scans.

    The first ``verify`` cases also run the reference path, and every stored
    value must match exactly before the cache is written.
    """
    workers = workers or default_workers(device, len(cases[0]["history"]))
    with Inference(prepare, None, None, device, workers=workers) as engine:
        rows = engine.stream(range(len(cases)), cases.__getitem__, overlap=True)
        for i, (decision, _) in enumerate(rows):
            vector = decision.numeric[:len(GEOMETRY_NAMES)]
            if i < verify:
                expected = _cached_row(*_reference_geometry(cases[i], prepare.static_mask, device))
                actual = _cached_row(decision.detection, vector)
                if not (np.array_equal(expected[0], actual[0]) and expected[1:] == actual[1:]):
                    raise RuntimeError(f"Inference geometry differs from the reference for case {i}. "
                                       "Rerun with --geometry-impl reference")
            yield decision.detection, vector


def extract_heuristic_geometry(cases, static_mask, device, cache_file, *, prepare=None, workers=None,
                               verify=2):
    """Heuristic geometry cache. ``prepare`` selects the overlapped Inference path.

    Without it, or with image filters, each case runs the serial reference.
    """
    expected = [str(case["case_id"]) for case in cases]
    if cache_file.is_file():
        payload = np.load(cache_file, allow_pickle=False)
        cached = {key: payload[key] for key in payload.files}
        if list(cached["case_id"].astype(str)) != expected:
            raise ValueError(f"Cache {cache_file} does not match the current case list")
        return cached
    features, missing, tips, centroids = [], [], [], []
    start = time.perf_counter()
    detections = []
    if prepare is not None and not prepare.image_filters and cases:
        if prepare.static_mask is not static_mask:
            raise ValueError("Use the preprocessor's static mask")
        rows = _engine_geometry(cases, prepare, device, workers, verify)
    else:
        rows = (_reference_geometry(case, static_mask, device) for case in cases)
    for detection, vector in rows:
        features.append(vector)
        missing.append(detection.missing_tip)
        tips.append((-1, -1) if detection.tip_xy is None else detection.tip_xy)
        centroids.append((-1.0, -1.0) if detection.centroid_xy is None else detection.centroid_xy)
        detections.append(detection)
    payload = {
        "geometry": np.asarray(features, dtype=np.float32),
        "missing_tip": np.asarray(missing, dtype=np.bool_),
        "tip_xy": np.asarray(tips, dtype=np.int32),
        "centroid_xy": np.asarray(centroids, dtype=np.float32),
        "case_id": np.asarray([str(case["case_id"]) for case in cases]),
        "extract_seconds": np.asarray([time.perf_counter() - start], dtype=np.float64),
    }
    np.savez_compressed(cache_file, **payload)
    payload["_detections"] = detections
    return payload


def _nnunet_fold_plan(cases, splits, case_episodes, folds):
    seen = segmenter_episodes(splits, case_episodes)
    plan = {}
    unseen = []
    blocked = []
    for case in cases:
        episode = str(case["episode"])
        fold = fold_for_episode(episode, splits, case_episodes, folds)
        if fold is None and episode in seen:
            blocked.append(str(case["case_id"]))
            continue
        if fold is None:
            # Episode was not in the segmenter split; any available fold is leakage-free.
            fold = min(folds)
            unseen.append(str(case["case_id"]))
        plan.setdefault(fold, []).append(case)
    if blocked:
        raise RuntimeError(
            "Out-of-fold masks are unavailable for segmenter-training episodes: "
            + ", ".join(blocked[:8])
            + ". Provide every fold_*/checkpoint_best.pth used by splits_final.json."
        )
    return plan, unseen


def extract_nnunet_geometry(cases, model_folder, splits, case_episodes, cache_dir, static_mask, device):
    folds = available_folds(model_folder)
    if not folds:
        raise FileNotFoundError(
            f"No fold_*/checkpoint_best.pth under {model_folder}"
        )
    plan, unseen = _nnunet_fold_plan(cases, splits, case_episodes, folds)
    detections = {}
    start = time.perf_counter()
    for fold, fold_cases in plan.items():
        masks = cached_or_predict(
            fold_cases, model_folder, fold, cache_dir / "nnunet_masks", static_mask, history=True
        )
        for case in fold_cases:
            history_masks = masks[case_stem(case["case_id"])]
            detections[str(case["case_id"])] = (
                nnunet_detection(history_masks[-1]), history_masks
            )
    features, missing, tips, centroids, case_ids = [], [], [], [], []
    ordered = []
    for case in cases:
        detection, history_masks = detections[str(case["case_id"])]
        _geometry, vector = case_geometry_features(
            case, detection, history_masks=history_masks, static_mask=static_mask, device=device
        )
        features.append(vector)
        missing.append(detection.missing_tip)
        tips.append((-1, -1) if detection.tip_xy is None else detection.tip_xy)
        centroids.append((-1.0, -1.0) if detection.centroid_xy is None else detection.centroid_xy)
        case_ids.append(str(case["case_id"]))
        ordered.append(detection)
    payload = {
        "geometry": np.asarray(features, dtype=np.float32),
        "missing_tip": np.asarray(missing, dtype=np.bool_),
        "tip_xy": np.asarray(tips, dtype=np.int32),
        "centroid_xy": np.asarray(centroids, dtype=np.float32),
        "case_id": np.asarray(case_ids),
        "extract_seconds": np.asarray([time.perf_counter() - start], dtype=np.float64),
        "folds_used": np.asarray(sorted(plan), dtype=np.int32),
        "episodes_outside_segmenter": np.asarray(unseen),
    }
    np.savez_compressed(cache_dir / "nnunet_geometry.npz", **payload)
    payload["_detections"] = ordered
    return payload


def _tensors(crop, geometry, device, use_geometry):
    inputs = [crop["latest"], crop["goal"]] if "goal" in crop else []
    if use_geometry:
        inputs.extend([geometry["geometry"], crop["metadata"]])
    return (
        torch.tensor(np.concatenate(inputs, axis=1), dtype=torch.float32, device=device),
        torch.tensor(crop["y"], dtype=torch.long, device=device),
    )


def _probabilities(head, data):
    head.eval()
    with torch.no_grad():
        return head(*data[:-1]).softmax(-1)[:, 1].cpu().numpy()


TRAIN_IMPLS = ("fast", "reference", "batched")


def _all_finite(tensors):
    return torch.cat([tensor.detach().reshape(-1) for tensor in tensors]).isfinite().all()


def _class_counts(labels):
    counts = torch.bincount(labels, minlength=2).tolist()
    if 0 in counts[:2]:
        raise ValueError("Both classes required for comparable metrics")
    return counts[:2]


def _recalled(logits, labels):
    """[..., 2] correct RETRACT and ADVANCE counts at the fixed 0.5 cutoff, on the device."""
    predicted = logits.softmax(-1)[..., 1] >= 0.5
    return torch.stack(((~predicted & (labels == 0)).sum(-1), (predicted & (labels == 1)).sum(-1)), -1)


def _balanced_accuracy(correct, counts):
    # Same float64 recalls and mean as sklearn's recall_score(...).mean().
    return (correct[0] / counts[0] + correct[1] / counts[1]) / 2


def _fit_fast(head, train, validation, *, epochs=100, patience=15, batch_size=32, lr=0.001,
              weight_decay=0.001, seed=0):
    """temporal.fit without per-step host reads, unused metrics or the training-set pass.

    The seeded order, dropout draws, kernels and checkpoint rule are unchanged,
    so the selected weights, best epoch and epochs run are bitwise identical.
    Validation balanced accuracy comes from the same full-batch logits. One
    host read per epoch carries it and a device flag for a non-finite loss,
    gradient or weight, which raises at the end of that epoch instead of at
    its step.
    """
    if min(epochs, patience, batch_size) < 1 or lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid training budget")
    labels = train[-1]
    counts = torch.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise ValueError("Both training labels required")
    validation_counts = _class_counts(validation[-1])
    loss_fn = nn.CrossEntropyLoss(weight=len(labels) / (2 * counts.float()))
    params = list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    finite = torch.ones((), dtype=torch.bool, device=labels.device)
    best_score, best_epoch, best_state = -1., 0, None
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(labels), generator=generator).to(labels.device)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = head(*(x[indices] for x in train[:-1]))
            loss = loss_fn(logits, labels[indices])
            loss.backward()
            if any(p.grad is None for p in params):
                raise RuntimeError("Missing/non-finite gradient")
            with torch.no_grad():
                finite &= loss.isfinite() & _all_finite([p.grad for p in params])
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            with torch.no_grad():
                finite &= _all_finite(params)
        head.eval()
        with torch.no_grad():
            correct = _recalled(head(*validation[:-1]), validation[-1])
        *correct, ok = torch.cat((correct, finite[None].long())).tolist()
        if not ok:
            raise RuntimeError("Non-finite loss, gradient or weights")
        score = _balanced_accuracy(correct, validation_counts)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().clone() for key, value in head.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
    head.load_state_dict(best_state)
    head.eval()
    return {"best_epoch": best_epoch, "epochs_run": epoch}


def _stacked_mlp(heads):
    """Stacked [seeds, ...] copies of identical Linear-ReLU-Dropout-Linear heads."""
    for head in heads:
        if not (isinstance(head, nn.Sequential) and len(head) == 4 and isinstance(head[0], nn.Linear)
                and isinstance(head[1], nn.ReLU) and isinstance(head[2], nn.Dropout)
                and isinstance(head[3], nn.Linear)):
            raise ValueError("Batched seeds require the make_head MLP")
    names = ("0.weight", "0.bias", "3.weight", "3.bias")
    return [torch.stack([head.state_dict()[name] for head in heads]).detach().clone().requires_grad_()
            for name in names], heads[0][2].p


def _fit_batched(heads, seeds, train, validation, *, epochs=100, patience=15, batch_size=32, lr=0.001,
                 weight_decay=0.001):
    """Train one head per seed together with batched matrix products.

    Each seed keeps its own initial weights, minibatch order, class weights,
    gradient clipping, AdamW state and checkpoint rule. Dropout masks come
    from one stream and batched products round differently, so results are
    statistically equivalent to ``_fit_fast``, not bitwise equal, and depend
    on the seed list. Selected weights are written back into ``heads``.
    """
    if min(epochs, patience, batch_size) < 1 or lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid training budget")
    labels = train[-1]
    counts = torch.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise ValueError("Both training labels required")
    validation_counts = _class_counts(validation[-1])
    class_weights = len(labels) / (2 * counts.float())
    params, dropout = _stacked_mlp(heads)
    w1, b1, w2, b2 = params
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    count = len(seeds)
    torch.manual_seed(seeds[0])

    def forward(x, training):
        hidden = torch.baddbmm(b1[:, None], x, w1.transpose(1, 2)).relu()
        hidden = nn.functional.dropout(hidden, dropout, training=training)
        return torch.baddbmm(b2[:, None], hidden, w2.transpose(1, 2))

    finite = torch.ones((), dtype=torch.bool, device=labels.device)
    best = [param.detach().clone() for param in params]
    best_score, best_epoch, stopped = [-1.] * count, [0] * count, [None] * count
    inputs = train[0]
    for epoch in range(1, epochs + 1):
        orders = torch.stack([torch.randperm(len(labels), generator=g) for g in generators]).to(labels.device)
        for indices in orders.split(batch_size, dim=1):
            optimizer.zero_grad(set_to_none=True)
            target = labels[indices]
            logits = forward(inputs[indices], True)
            nll = nn.functional.cross_entropy(logits.reshape(-1, 2), target.reshape(-1), weight=class_weights,
                                              reduction="none").view(count, -1)
            # Per seed, CrossEntropyLoss(weight) averages by the summed target weights.
            loss = nll.sum(1) / class_weights[target].sum(1)
            loss.sum().backward()
            with torch.no_grad():
                grads = [param.grad for param in params]
                finite &= loss.isfinite().all() & _all_finite(grads)
                norm = torch.stack([g.flatten(1).pow(2).sum(1) for g in grads]).sum(0).sqrt()
                scale = (1.0 / (norm + 1e-6)).clamp(max=1.0)
                for g in grads:
                    g.mul_(scale.view(-1, *[1] * (g.dim() - 1)))
            optimizer.step()
            with torch.no_grad():
                finite &= _all_finite(params)
        with torch.no_grad():
            x = validation[0].expand(count, -1, -1)
            correct = _recalled(forward(x, False), validation[-1])
        rows = torch.cat((correct.flatten(), finite[None].long())).tolist()
        if not rows[-1]:
            raise RuntimeError("Non-finite loss, gradient or weights")
        for s in range(count):
            if stopped[s] is not None:
                continue
            score = _balanced_accuracy(rows[2 * s:2 * s + 2], validation_counts)
            if score > best_score[s]:
                best_score[s], best_epoch[s] = score, epoch
                with torch.no_grad():
                    for kept, param in zip(best, params):
                        kept[s].copy_(param[s])
            if epoch - best_epoch[s] >= patience:
                stopped[s] = epoch
        if all(stop is not None for stop in stopped):
            break
    names = ("0.weight", "0.bias", "3.weight", "3.bias")
    results = []
    for s, head in enumerate(heads):
        head.load_state_dict({name: kept[s] for name, kept in zip(names, best)})
        head.eval()
        results.append({"best_epoch": best_epoch[s], "epochs_run": stopped[s] or epoch})
    return results


def _seeded_head(train, feature_dim, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return make_head(feature_dim, train[0].shape[1] - 2 * feature_dim).to(device)


def fit_arm(train, validation, *, feature_dim, seed, epochs, patience, device, impl="fast"):
    """One seeded head. ``fast`` reproduces temporal.fit bitwise; ``reference`` runs it."""
    if impl not in ("fast", "reference"):
        raise ValueError("fit_arm trains one seed; use evaluate_arm for batched seeds")
    head = _seeded_head(train, feature_dim, seed, device)
    # temporal.fit indexes labels as data[-1] and inputs as data[:-1].
    trainer = fit if impl == "reference" else _fit_fast
    result = trainer(head, train, validation, epochs=epochs, patience=patience, seed=seed)
    return _seed_run(head, seed, result, train, validation)


def _seed_run(head, seed, result, train, validation):
    probability = _probabilities(head, validation)
    train_probability = _probabilities(head, train)
    y_val = validation[-1].cpu().numpy()
    y_train = train[-1].cpu().numpy()
    return {
        "seed": seed,
        "best_epoch": result["best_epoch"],
        "epochs_run": result["epochs_run"],
        "train": metrics(y_train, train_probability),
        "validation": metrics(y_val, probability),
        "validation_probability": probability,
        "head": head,
    }


def _localization_report(detections, cases, marks):
    errors, wrong, scored, missing = [], 0, 0, 0
    for case, detection in zip(cases, detections):
        points = marks.get(str(case["case_id"]))
        if not points:
            continue
        row = localization_against_marks(detection, points)
        scored += 1
        if row["missing_tip"]:
            missing += 1
            continue
        errors.append(row["localization_error_px"])
        wrong += int(row["wrong_end"])
    if scored == 0:
        return {"hand_marks": 0, "note": "No hand marks matched these cases"}
    return {
        "hand_marks": scored,
        "missing_tip_among_marks": missing,
        "localization_error_px_mean": float(np.mean(errors)) if errors else None,
        "localization_error_px_median": float(np.median(errors)) if errors else None,
        "wrong_end_count": wrong,
        "tip_rule": TIP_RULE,
        "marked_tip": "last polyline point",
        "marked_other_end": "first polyline point",
    }


def _filter_validation(crop, geometry, keep):
    keep = np.asarray(keep, dtype=bool)
    crop_f = {key: value[keep] if getattr(value, "shape", ())[:1] == keep.shape else value
              for key, value in crop.items()}
    geo_f = None
    if geometry is not None:
        geo_f = {key: value[keep] if getattr(value, "shape", ())[:1] == keep.shape else value
                 for key, value in geometry.items()}
    return crop_f, geo_f


def advance_diagnostics(train_crop, val_crop, val_geo, runs):
    """Descriptive validation checks only. Keep all cutoffs and predictions fixed."""
    scores = np.stack([run["validation_probability"] for run in runs])
    advance = val_crop["y"] == 1
    misses = scores < 0.5
    counts = np.bincount(train_crop["y"], minlength=2)
    n = val_crop["metadata"].shape[1] // 2
    depth_change = val_crop["metadata"][:, n - 1] - val_crop["metadata"][:, n - 2]
    groups = {
        "Last depth increased": depth_change > 0,
        "Last depth unchanged": depth_change == 0,
        "Last depth decreased": depth_change < 0,
    }
    if val_geo is not None:
        for field in ("missing_tip", "route_found"):
            flag = val_geo["geometry"][:, GEOMETRY_NAMES.index(field)].astype(bool)
            groups[field + " yes"] = flag
            groups[field + " no"] = ~flag
    if "goal_inside" in val_crop:
        groups["Target inside crop"] = val_crop["goal_inside"]
        groups["Target outside crop"] = ~val_crop["goal_inside"]
    breakdown = {}
    for name, group in groups.items():
        selected = advance & group
        if selected.any():
            breakdown[name] = {"cases": int(selected.sum()),
                               "mean_recall": float((~misses[:, selected]).mean())}
    return {
        "retract_to_advance_loss_weight": float(counts[1] / counts[0]),
        "advance_cases": int(advance.sum()),
        "mean_missed": float(misses[:, advance].sum(1).mean()),
        "mean_missed_score_040_to_050": float(((scores[:, advance] >= 0.4)
                                               & misses[:, advance]).sum(1).mean()),
        "missed_by_all_seeds": int(misses[:, advance].all(0).sum()),
        "groups": breakdown,
    }


def evaluate_arm(name, train_crop, val_crop, train_geo, val_geo, *, seeds, epochs, patience, device,
                 impl="fast", test_crop=None, test_geo=None):
    """One arm over ``seeds``; the seed with the best validation BA is selected.

    With ``test_crop`` every seed is also scored once on the test partition;
    test scores never choose between seeds. ``_fitted`` holds the selected
    head and its probabilities on the scored partition (test when given).
    """
    use_geometry = name != "crop_only"
    feature_dim = train_crop["goal"].shape[1] if "goal" in train_crop else 0
    train = _tensors(train_crop, train_geo, device, use_geometry)
    validation = _tensors(val_crop, val_geo, device, use_geometry)
    test = None if test_crop is None else _tensors(test_crop, test_geo, device, use_geometry)
    if impl == "batched":
        heads = [_seeded_head(train, feature_dim, seed, device) for seed in seeds]
        results = _fit_batched(heads, list(seeds), train, validation, epochs=epochs, patience=patience)
        runs = [_seed_run(head, seed, result, train, validation)
                for head, seed, result in zip(heads, seeds, results)]
    else:
        runs = [fit_arm(train, validation, feature_dim=feature_dim, seed=seed, epochs=epochs,
                        patience=patience, device=device, impl=impl) for seed in seeds]
    if test is not None:
        for run in runs:
            run["test_probability"] = _probabilities(run["head"], test)
            run["test"] = metrics(test[-1].cpu().numpy(), run["test_probability"])
    scores = [run["validation"]["balanced_accuracy"] for run in runs]
    best = max(runs, key=lambda run: run["validation"]["balanced_accuracy"])
    report = {
        "arm": name,
        "linear_inputs": train[0].shape[1],
        "advance_diagnostics": advance_diagnostics(train_crop, val_crop, val_geo, runs),
        "seeds": list(seeds),
        "validation_balanced_accuracy_mean": float(np.mean(scores)),
        "validation_balanced_accuracy_std": float(np.std(scores)),
        "runs": [
            {key: value for key, value in run.items()
             if key not in ("validation_probability", "test_probability", "head")}
            for run in runs
        ],
        "_fitted": (best["head"], best["validation_probability"] if test is None else best["test_probability"]),
        "selected_seed": best["seed"],
        "validation": best["validation"],
        "episode_interval": episode_interval(
            val_crop["y"], best["validation_probability"], val_crop["episode"], seed=best["seed"]
        ),
    }
    if test is not None:
        test_scores = [run["test"]["balanced_accuracy"] for run in runs]
        report.update(
            test_balanced_accuracy_mean=float(np.mean(test_scores)),
            test_balanced_accuracy_std=float(np.std(test_scores)),
            test=best["test"],
            test_episode_interval=episode_interval(
                test_crop["y"], best["test_probability"], test_crop["episode"], seed=best["seed"]
            ),
        )
    return report


def decide_case(case, prepare, encoder, detection_fn, head, device, *, crop_history=6):
    """One decision with another detector's masks: ``(action, geometry)``, action 1 for ADVANCE."""
    detection, history_masks = detection_fn(case)
    geometry, vector = case_geometry_features(
        case, detection, history_masks=history_masks, static_mask=prepare.static_mask, device=device
    )
    inputs = [vector, metadata_vector(case)]
    if encoder is not None:
        goal, latest = encode_crop_case(case, prepare, encoder, device, crop_history=crop_history)
        inputs = [latest, goal, *inputs]
    with torch.inference_mode():
        features = torch.tensor(np.concatenate(inputs), dtype=torch.float32, device=device)
        return int(head(features[None]).argmax(-1).item()), geometry


def time_inference(case, prepare, encoder, detection_fn, head, device, repeats=5, *, crop_history=6):
    """Batch-one latency; disk IO excluded after the case is in memory."""
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def once():
        sync()
        start = time.perf_counter()
        action, geometry = decide_case(case, prepare, encoder, detection_fn, head, device,
                                       crop_history=crop_history)
        sync()
        return (time.perf_counter() - start) * 1000.0, action, geometry

    for _ in range(2):
        once()
    values = [once()[0] for _ in range(repeats)]
    _ms, action, geometry = once()
    return {
        "repeats": repeats,
        "milliseconds_median": float(np.median(values)),
        "milliseconds_p95": float(np.percentile(values, 95)),
        "action": "ADVANCE" if action == 1 else "RETRACT",
        "missing_tip": bool(geometry["missing_tip"]),
        "note": "Latency is contextual only; no one-second cutoff is applied",
    }


def _transformer_cache(cases, history_masks, prepare, encoder, static_mask, device):
    entries = []
    identity = {"label": [], "episode": [], "case_id": [], "row_index": []}
    for case, masks in zip(cases, history_masks):
        images = [case["goal_raw"], *case["history"]]
        entry = transformer_inputs(case, masks, static_mask, device)
        pixels = torch.stack([prepare.prepare_image(image)["tensor"] for image in images])
        patches = encoder.encode_patches(pixels)
        positions = entry["positions"].to(patches.device)
        entry["visual"] = patches[:, positions].half().cpu()
        entries.append(entry)
        for key in identity:
            identity[key].append(case[key])
    cache = {key: torch.stack([entry[key] for entry in entries]) for key in entries[0]}
    cache["label"] = torch.tensor(identity["label"], dtype=torch.long)
    cache["row_index"] = torch.tensor(identity["row_index"], dtype=torch.long)
    cache["episode"], cache["case_id"] = identity["episode"], identity["case_id"]
    return cache


def train_geometry_transformer(name, train_cases, val_cases, train_masks, val_masks, *,
                               static_mask, device, seeds, epochs, patience, cache_dir,
                               test_cases=None, test_masks=None):
    """``(report, selected)`` for the two geometry-transformer arms on one detector's masks.

    With ``test_cases`` every seed is also scored on the test partition.
    ``selected`` maps each arm to the seed with the best validation BA: the
    loaded model and its probabilities on the scored partition.
    """
    from guidewire.data.preprocessing import DINOv2Preprocessor
    from guidewire.encoders.vit import DINOv2Encoder
    from guidewire.geometry.model import load_checkpoint
    from guidewire.geometry.train import load
    from guidewire.temporal.evaluation import probabilities

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    partitions = {"train": (train_cases, train_masks), "validation": (val_cases, val_masks)}
    if test_cases is not None:
        partitions["test"] = (test_cases, test_masks)
    missing = {part: value for part, value in partitions.items() if not (cache_dir / f"{part}.pt").is_file()}
    if missing:
        encoder = DINOv2Encoder(device=device)
        prepare = DINOv2Preprocessor()
        for part, (cases, masks) in missing.items():
            torch.save(_transformer_cache(cases, masks, prepare, encoder, static_mask, device),
                       cache_dir / f"{part}.pt")
    train = load(cache_dir / "train.pt", device)
    validation = load(cache_dir / "validation.pt", device)
    test = None if test_cases is None else load(cache_dir / "test.pt", device)
    training = dict(epochs=epochs, patience=patience, batch_size=32, lr=1e-3, weight_decay=1e-2)
    arms = {
        "geometry": model_config("geometry"),
        "geometry_metadata_series": model_config("geometry", series="metadata"),
    }
    results, selected = {}, {}
    for arm_name, config in arms.items():
        build_model(config)
        runs = [
            run_arm(config, train, validation, seed=seed, training=training,
                    checkpoint=cache_dir / f"{arm_name}_seed{seed}.pt", test=test)
            for seed in seeds
        ]
        scores = [run["validation"]["balanced_accuracy"] for run in runs]
        best = int(np.argmax(scores))
        results[arm_name] = {
            "validation_balanced_accuracy_mean": float(np.mean(scores)),
            "validation_balanced_accuracy_std": float(np.std(scores)),
            "selected_seed": runs[best]["seed"],
            "validation": runs[best]["validation"],
            "runs": runs,
        }
        if test is not None:
            test_scores = [run["test"]["balanced_accuracy"] for run in runs]
            results[arm_name].update(
                test_balanced_accuracy_mean=float(np.mean(test_scores)),
                test_balanced_accuracy_std=float(np.std(test_scores)),
                test=runs[best]["test"],
            )
        model = load_checkpoint(cache_dir / f"{arm_name}_seed{runs[best]['seed']}.pt", device)[0]
        selected[arm_name] = {"model": model,
                              "probability": probabilities(model, validation if test is None else test)}
    return {
        "detector": name,
        "cache": summarize({
            "label": train[-1].cpu(),
            "series": train[4].cpu(),
            "geometry": train[1].cpu(),
            "pair": train[2].cpu(),
        }),
        "arms": results,
    }, selected


def decide_transformer(case, model, masks_for, static_mask, device):
    """One geometry-transformer decision from an in-memory case: wire masks, geometry, model.

    These arms read no DINOv2 tokens, so no image is encoded.
    """
    from guidewire.pipeline.geometry_vote import batch_inputs

    if model.use_visual:
        raise ValueError("Timing covers the geometry-only transformer arms")
    row = transformer_inputs(case, masks_for(case), static_mask, device)
    with torch.inference_mode():
        return int(model(*batch_inputs([row], device)).argmax(-1).item())


def time_decisions(cases, decide_one, device, *, repeats=3, warmups=2):
    """Batch-one latency of ``decide_one(case) -> action`` over decoded in-memory cases."""
    def once(case):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        action = decide_one(case)
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000.0, action

    for _ in range(warmups):
        once(cases[0])
    runs = [[once(case) for _ in range(repeats)] for case in cases]
    values = np.asarray([[run[0] for run in case_runs] for case_runs in runs])
    return {
        "cases": len(cases), "repeats": repeats, "warmups": warmups,
        "milliseconds_median": float(np.median(values)),
        "milliseconds_p95": float(np.percentile(values, 95)),
        "milliseconds_max": float(values.max()),
        "case_actions": [case_runs[0][1] for case_runs in runs],
    }


def benchmark_positions(length, count=16):
    """Up to ``count`` positions spread evenly over ``range(length)``, the first one included."""
    return np.linspace(0, length - 1, min(count, length), dtype=int)


def matched_timing(timing, probability, positions, partition):
    """``timing`` with its per-case actions replaced by how many equal the scored predictions."""
    expected = np.asarray(probability)[positions] >= 0.5
    actions = timing.pop("case_actions")
    timing["partition"] = partition
    timing["decisions_matching_scored_predictions"] = int(sum(
        bool(action) == bool(want) for action, want in zip(actions, expected)))
    return timing


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--split-position", type=int, default=0)
    parser.add_argument("--wire-detector", choices=("heuristic", "nnunet"), default="heuristic")
    parser.add_argument("--history-frames", type=int, choices=(3, 4, 6), default=6,
                        help="Newest frames for localization, geometry, depth and time")
    parser.add_argument("--crop-history", type=int, choices=(3, 4, 6),
                        help="Optionally shorten localization alone within the history window")
    parser.add_argument("--crop-encoder", choices=("resnet18", "dinov2", "none"), default="resnet18",
                        help="Use none to skip crops and train on geometry, depth and time alone")
    parser.add_argument("--also-no-encoder", action="store_true",
                        help="Fit a second head on the same geometry and metadata without image features")

    parser.add_argument("--compare", action="store_true",
                        help="Fit crop-only and heuristic crop+geometry, plus nnU-Net crop+geometry "
                             "when --nnunet-model is given")
    parser.add_argument("--nnunet-model", type=Path, default=None,
                        help="Dataset 503 trainer folder containing fold_*/checkpoint_best.pth")
    parser.add_argument("--nnunet-splits", type=Path, default=None,
                        help="splits_final.json or its directory; defaults to --nnunet-model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--marks-csv", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=None,
                        help="CPU workers for frame decoding and the geometry cache (default: allocation)")
    parser.add_argument("--train-impl", choices=TRAIN_IMPLS, default="fast",
                        help="fast reproduces the reference fit bitwise; batched trains all seeds "
                             "together with different dropout draws")
    parser.add_argument("--geometry-impl", choices=("inference", "reference"), default="inference",
                        help="Heuristic geometry cache path; inference is checked against the reference")
    parser.add_argument("--limit", type=int, default=None, help="Debug only; not a reported comparison")
    parser.add_argument("--benchmark", action=argparse.BooleanOptionalAction, default=None,
                        help="Time decoded-frame decisions (default on for heuristic MLP runs)")
    parser.add_argument("--geometry-transformer", action="store_true",
                        help="Also train the geometry-transformer arms on detector wire masks")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Score each validation-selected model once on the test partition; "
                             "--benchmark then times the trained models on test cases")
    args = parser.parse_args(argv)
    if args.crop_encoder == "none" and args.crop_history is not None:
        parser.error("--crop-history has no effect without a crop encoder")
    args.crop_history = args.crop_history or args.history_frames
    if args.crop_history > args.history_frames:
        parser.error("--crop-history cannot exceed --history-frames")
    if args.also_no_encoder and args.crop_encoder == "none":
        parser.error("--also-no-encoder requires an image encoder for comparison")
    if (args.history_frames != 6 or args.crop_encoder == "none" or args.also_no_encoder) and (
            args.compare or args.geometry_transformer or args.wire_detector != "heuristic"):
        parser.error("Short histories and encoder removal apply to the heuristic MLP only")
    if args.benchmark is None:
        args.benchmark = args.wire_detector == "heuristic" and not args.compare
    return args


def main(argv=None, *, replay=None):
    args = parse_args(argv)
    root = _scratch_root()
    if not args.data_dir:
        raise SystemExit("DATA_DIR or --data-dir is required")
    data_dir = _require_scratch(args.data_dir, root, "DATA_DIR")
    output_dir = _require_scratch(args.output_dir, root, "--output-dir")
    cache_dir = _require_scratch(
        args.cache_dir or (root / "waldo-pipeline-cache" / f"split{args.split_position}"),
        root, "--cache-dir",
    )
    if output_dir.exists():
        raise SystemExit("Output directory already exists; choose a new run directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")

    datasets = {
        name: GuidewireDataset(data_dir, split_position=args.split_position, partition=name)
        for name in ("train", "validation", "test")
    }
    check_partitions(datasets)
    if replay:
        # The paired launcher checked all caches. Only validation needs fresh pixels.
        train_cases = [datasets["train"].records[i] for i in datasets["train"].indices]
    else:
        train_cases = _load_partition(datasets["train"], args)
    val_cases = _load_partition(datasets["validation"], args)
    test_cases = None
    if args.evaluate_test:
        test_cases = _load_partition(datasets["test"], args)
        if len({case["label"] for case in test_cases}) < 2:
            raise SystemExit("Both action classes are required in the test partition")

    need_nnunet = args.wire_detector == "nnunet" or (args.compare and args.nnunet_model is not None)
    model_folder = None
    splits = None
    case_episodes = {}
    segmenter_eps = set()
    if need_nnunet:
        if args.nnunet_model is None:
            raise SystemExit("--nnunet-model is required for --wire-detector nnunet")
        model_folder = resolve_model_folder(_require_scratch(args.nnunet_model, root, "--nnunet-model"))
        split_path = args.nnunet_splits or model_folder
        if args.nnunet_splits is not None:
            split_path = _require_scratch(args.nnunet_splits, root, "--nnunet-splits")
        splits = load_splits(split_path)
        case_episodes, missing_cases = map_segmenter_cases(datasets["train"], splits)
        if missing_cases:
            raise SystemExit(
                "Segmenter split case IDs were not found in the steering training partition: "
                + ", ".join(missing_cases[:8])
            )
        segmenter_eps = segmenter_episodes(splits, case_episodes)
        leaked = [case for case in val_cases if str(case["episode"]) in segmenter_eps]
        if leaked:
            val_cases = [case for case in val_cases if str(case["episode"]) not in segmenter_eps]
        if len({case["label"] for case in val_cases}) < 2 or len({case["label"] for case in train_cases}) < 2:
            raise SystemExit("Both action classes are required after leakage filtering")
        if test_cases and any(str(case["episode"]) in segmenter_eps for case in test_cases):
            # The segmenter trains on steering-training episodes only, so this means the splits disagree.
            raise SystemExit("A test episode was used to train the segmenter")

    prepare = build_crop_preprocessor(datasets["train"], device=args.device)
    encoder = None if args.crop_encoder == "none" else build_crop_encoder(args.crop_encoder, args.device)
    if args.history_frames != 6:
        cache_dir = cache_dir / f"history{args.history_frames}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def crop_features(cases, partition):
        if encoder is None:
            return {
                "metadata": np.asarray([metadata_vector(case) for case in cases], dtype=np.float32),
                "y": np.asarray([case["label"] for case in cases], dtype=np.int64),
                "episode": np.asarray([str(case["episode"]) for case in cases]),
            }
        filename = f"crop_{args.crop_encoder}_last{args.crop_history}_{partition}.npz"
        return extract_crop_features(
            cases, prepare, encoder, args.device, _cache_path(cache_dir, filename),
            crop_history=args.crop_history,
        )

    train_crop = crop_features(train_cases, "train")
    val_crop = crop_features(val_cases, "validation")
    test_crop = None if test_cases is None else crop_features(test_cases, "test")

    engine = dict(prepare=prepare if args.geometry_impl == "inference" else None, workers=args.workers)
    train_heur = extract_heuristic_geometry(
        train_cases, prepare.static_mask, args.device, _cache_path(cache_dir, "heuristic_train_v2.npz"),
        **engine,
    )
    val_heur = extract_heuristic_geometry(
        val_cases, prepare.static_mask, args.device, _cache_path(cache_dir, "heuristic_validation_v2.npz"),
        **engine,
    )
    test_heur = None if test_cases is None else extract_heuristic_geometry(
        test_cases, prepare.static_mask, args.device, _cache_path(cache_dir, "heuristic_test_v2.npz"),
        **engine,
    )

    train_nn = val_nn = test_nn = None
    if need_nnunet:
        train_nn = extract_nnunet_geometry(
            train_cases, model_folder, splits, case_episodes, cache_dir / "train",
            prepare.static_mask, args.device,
        )
        val_nn = extract_nnunet_geometry(
            val_cases, model_folder, splits, case_episodes, cache_dir / "validation",
            prepare.static_mask, args.device,
        )
        if test_cases is not None:
            test_nn = extract_nnunet_geometry(
                test_cases, model_folder, splits, case_episodes, cache_dir / "test",
                prepare.static_mask, args.device,
            )

    marks_train = _marks_by_case(args.marks_csv, datasets["train"]) if args.marks_csv else {}
    marks_val = _marks_by_case(args.marks_csv, datasets["validation"]) if args.marks_csv else {}

    arms = {}
    fit_options = dict(seeds=args.seeds, epochs=args.epochs, patience=args.patience, device=args.device,
                       impl=args.train_impl)
    if args.compare:
        arms["crop_only"] = evaluate_arm(
            "crop_only", train_crop, val_crop, None, None, test_crop=test_crop, **fit_options,
        )
        arms["heuristic_crop_geometry"] = evaluate_arm(
            "heuristic_crop_geometry", train_crop, val_crop, train_heur, val_heur,
            test_crop=test_crop, test_geo=test_heur, **fit_options,
        )
        if need_nnunet:
            arms["nnunet_crop_geometry"] = evaluate_arm(
                "nnunet_crop_geometry", train_crop, val_crop, train_nn, val_nn,
                test_crop=test_crop, test_geo=test_nn, **fit_options,
            )
    else:
        heuristic = args.wire_detector == "heuristic"
        geometry_train = train_heur if heuristic else train_nn
        geometry_val = val_heur if heuristic else val_nn
        geometry_test = test_heur if heuristic else test_nn
        arm_name = (f"{args.wire_detector}_crop_geometry" if encoder is not None
                    else "heuristic_geometry_metadata")
        arms[arm_name] = evaluate_arm(
            arm_name, train_crop, val_crop, geometry_train, geometry_val,
            test_crop=test_crop, test_geo=geometry_test, **fit_options,
        )
        if args.also_no_encoder:
            def numeric_only(crop):
                return None if crop is None else {key: crop[key] for key in ("metadata", "y", "episode")}

            arms["heuristic_geometry_metadata"] = evaluate_arm(
                "heuristic_geometry_metadata", numeric_only(train_crop), numeric_only(val_crop),
                geometry_train, geometry_val, test_crop=numeric_only(test_crop), test_geo=geometry_test,
                **fit_options,
            )

    fitted = {name: arm.pop("_fitted") for name, arm in arms.items()}
    replay_check = None
    if replay:
        original = json.loads((replay / f"frames{args.history_frames}" / "metrics.json").read_text())
        replay_check = {
            name: (arm["selected_seed"] == original["arms"][name]["selected_seed"]
                   and arm["validation"]["confusion_matrix"] ==
                   original["arms"][name]["validation"]["confusion_matrix"])
            for name, arm in arms.items()
        }
    # Timed cases come from the scored partition: test with --evaluate-test, else validation.
    scored_part = "test" if test_cases is not None else "validation"
    scored_cases = test_cases if test_cases is not None else val_cases
    positions = benchmark_positions(len(scored_cases)) if scored_cases else []
    timed_cases = [scored_cases[int(position)] for position in positions]
    # Every timed nnU-Net decision predicts its masks afresh with the kept in-process predictor;
    # the first fold serves every case outside the segmenter's episodes.
    fold = available_folds(model_folder)[0] if need_nnunet else None

    def nnunet_now(case):
        return predict_masks(case["history"], model_folder, fold, prepare.static_mask, device=args.device)

    timing = None
    if args.benchmark and scored_cases:
        timing = {}
        for name, (head, expected) in fitted.items():
            if not name.startswith("heuristic_"):
                continue
            print(f"Timing {name}, {args.history_frames} frames", flush=True)
            result = benchmark_decisions(
                scored_cases, prepare, encoder if name == "heuristic_crop_geometry" else None,
                head, expected, args.device, crop_history=args.crop_history,
            )
            timing[name] = dict(result, selected_seed=arms[name]["selected_seed"], partition=scored_part)
        if need_nnunet and "nnunet_crop_geometry" in fitted:
            head, expected = fitted["nnunet_crop_geometry"]

            def detect_nn(case):
                history_masks = nnunet_now(case)
                return nnunet_detection(history_masks[-1]), history_masks

            def decide_nn(case):
                return decide_case(case, prepare, encoder, detect_nn, head, args.device,
                                   crop_history=args.crop_history)[0]

            result = time_decisions(timed_cases, decide_nn, args.device)
            result["scope"] = ("decoded frames; nnU-Net history masks predicted per decision, geometry, "
                               "crop, encoder and the trained head")
            timing["nnunet_crop_geometry"] = matched_timing(result, expected, positions, scored_part)

    transformer = None
    if args.geometry_transformer:
        def heuristic_masks(cases):
            return [
                heuristic_history_masks(
                    case["history"], static_mask=prepare.static_mask, device=args.device
                )
                for case in cases
            ]

        def nnunet_masks(cases, partition_cache):
            folds = available_folds(model_folder)
            plan, _unseen = _nnunet_fold_plan(cases, splits, case_episodes, folds)
            loaded = {}
            for fold, fold_cases in plan.items():
                masks = cached_or_predict(
                    fold_cases, model_folder, fold, partition_cache / "nnunet_masks",
                    prepare.static_mask, history=True,
                )
                loaded.update(masks)
            return [loaded[case_stem(case["case_id"])] for case in cases]

        detectors = {"heuristic": lambda cases, part: heuristic_masks(cases)}
        if need_nnunet:
            detectors["nnunet"] = lambda cases, part: nnunet_masks(cases, cache_dir / part)
        transformer, transformer_selected = {}, {}
        for detector, masks_of in detectors.items():
            transformer[detector], transformer_selected[detector] = train_geometry_transformer(
                detector, train_cases, val_cases,
                masks_of(train_cases, "train"), masks_of(val_cases, "validation"),
                static_mask=prepare.static_mask, device=args.device, seeds=args.seeds,
                epochs=args.epochs, patience=args.patience,
                cache_dir=cache_dir / "geometry_transformer" / detector,
                test_cases=test_cases, test_masks=None if test_cases is None else masks_of(test_cases, "test"),
            )
        if args.benchmark and timed_cases:
            timing = timing or {}

            def heuristic_now(case):
                return heuristic_history_masks(case["history"], static_mask=prepare.static_mask,
                                               device=args.device)

            for detector, arm_models in transformer_selected.items():
                masks_for = heuristic_now if detector == "heuristic" else nnunet_now
                for arm_name, chosen in arm_models.items():
                    result = time_decisions(
                        timed_cases,
                        lambda case: decide_transformer(case, chosen["model"], masks_for, prepare.static_mask,
                                                        args.device),
                        args.device)
                    result["scope"] = (f"decoded frames; {detector} history masks, geometry and the selected "
                                       f"{arm_name} transformer")
                    timing[f"{detector}_transformer_{arm_name}"] = matched_timing(
                        result, chosen["probability"], positions, scored_part)

    report = {
        "purpose": ("validation-selected models, each scored once on the test partition"
                    if test_cases is not None else
                    "development validation; no test predictions; no measured gain until a Perlmutter run"),
        "test_cases": None if test_cases is None else len(test_cases),
        "split_position": args.split_position,
        "replay_selected_seed_and_confusion_match": replay_check,
        "wire_detector_default": "heuristic",
        "requested_wire_detector": args.wire_detector,
        "compare": bool(args.compare),
        "tip_rule": TIP_RULE,
        "crop": "wire midpoint, 512, frame-center fallback, then 518 RGB" if encoder else None,
        "crop_encoder": args.crop_encoder,
        "also_no_encoder": args.also_no_encoder,
        "crop_history": args.crop_history if encoder else None,
        "geometry_history": args.history_frames,
        "validation_crop_fallback_rate": float(val_crop["crop_fallback"].mean()) if encoder else None,
        "validation_goal_in_crop_rate": float(val_crop["goal_inside"].mean()) if encoder else None,
        "classifier": ("geometry + metadata MLP" if encoder is None
                       else "latest + goal MLP with optional geometry and metadata"),
        "seeds": args.seeds,
        "train_impl": args.train_impl,
        "geometry_impl": args.geometry_impl,
        "selection": "validation balanced accuracy; earliest epoch on ties via temporal fit",
        "geometry_features": list(GEOMETRY_NAMES),
        "metadata_features": [name for i, name in enumerate(METADATA_NAMES)
                              if i % 6 >= 6 - args.history_frames],
        "train_cases": len(train_cases),
        "validation_cases": len(val_cases),
        "segmenter_episodes_excluded_from_validation": sorted(segmenter_eps),
        "missing_tip_rate": {
            "heuristic_train": float(train_heur["missing_tip"].mean()),
            "heuristic_validation": float(val_heur["missing_tip"].mean()),
            **({} if test_heur is None else {"heuristic_test": float(test_heur["missing_tip"].mean())}),
        },
        "localization": {
            "heuristic_validation": _localization_report(
                val_heur.get("_detections") or [
                    heuristic_detection(case["history"], case["depth_relative_mm"],
                                        static_mask=prepare.static_mask, device=args.device)
                    for case in val_cases if marks_val or marks_train
                ],
                val_cases, marks_val or marks_train,
            )
        },
        "arms": arms,
        "geometry_transformer": transformer,
        "timing": timing,
        "limitations": [
            "65.1% to 69.0% is not recorded in git; this run does not recreate that unpublished recipe",
            "No measured improvement is claimed until this command finishes on Perlmutter",
            "Latency is reported separately and is not a rejection rule",
        ],
    }
    if train_nn is not None:
        report["missing_tip_rate"]["nnunet_train"] = float(train_nn["missing_tip"].mean())
        report["missing_tip_rate"]["nnunet_validation"] = float(val_nn["missing_tip"].mean())
        report["localization"]["nnunet_validation"] = _localization_report(
            val_nn.get("_detections") or [], val_cases, marks_val or marks_train
        )
        report["nnunet_folds"] = available_folds(model_folder)
        if len(report["nnunet_folds"]) < 2:
            report["limitations"].append(
                "Only one segmenter fold is available; steering-training episodes seen by that fold cannot receive out-of-fold masks"
            )

    output_dir.mkdir(parents=True, mode=0o700)
    # Model C uses the original route, six frames and no crop embeddings.
    numeric = "heuristic_geometry_metadata"
    if numeric in fitted and args.history_frames == 6:
        head, probabilities = fitted[numeric]
        torch.save(head.state_dict(), output_dir / "base38.pt")
        np.save(output_dir / f"base38-{scored_part}-probability.npy", probabilities)
        arms[numeric]["checkpoint"] = "base38.pt"
        arms[numeric]["features"] = GEOMETRY_NAMES + METADATA_NAMES
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=float) + "\n"
    )
    lines = [
        "# Detector pipeline validation",
        "",
        ("Validation selects every seed; the test section scores the selected seeds once."
         if test_cases is not None else "Development validation only. Test cases stay reserved."),
        "",
        "| Arm | Mean val BA | Std | Retract recall | Advance recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, arm in arms.items():
        lines.append(
            "| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
                name,
                arm["validation_balanced_accuracy_mean"],
                arm["validation_balanced_accuracy_std"],
                np.mean([run["validation"]["retract_recall"] for run in arm["runs"]]),
                np.mean([run["validation"]["advance_recall"] for run in arm["runs"]]),
            )
        )
    if test_cases is not None:
        lines.extend([
            "", "## Test partition", "",
            "Seeds were selected on validation; the selected seed was then scored once on test.", "",
            "| Arm | Mean test BA | Selected test BA | Test accuracy | Retract recall | Advance recall |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        scored_arms = dict(arms)
        for detector, block in (transformer or {}).items():
            scored_arms.update({f"{detector}_transformer_{name}": arm for name, arm in block["arms"].items()})
        for name, arm in scored_arms.items():
            test = arm["test"]
            lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
                name, arm["test_balanced_accuracy_mean"], test["balanced_accuracy"], test["accuracy"],
                test["retract_recall"], test["advance_recall"]))
    if replay_check is not None:
        lines.extend(["", "Classifiers were refitted from saved features."])
        for name, match in replay_check.items():
            lines.append(f"- {name} selected seed and confusion matrix match original run **{match}**")
    for name, arm in arms.items():
        diag = arm["advance_diagnostics"]
        lines.extend([
            "", f"## ADVANCE errors for {name}", "",
            f"Mean misses per seed **{diag['mean_missed']:.1f} of {diag['advance_cases']}**. "
            f"Of those, {diag['mean_missed_score_040_to_050']:.1f} scored from 0.40 up to but below 0.50. "
            f"All seeds missed {diag['missed_by_all_seeds']} of the same cases. "
            f"RETRACT loss weight relative to ADVANCE was {diag['retract_to_advance_loss_weight']:.2f}×.",
            "", "| Validation group | ADVANCE cases | Mean ADVANCE recall |", "|---|---:|---:|",
        ])
        for group, row in diag["groups"].items():
            lines.append(f"| {group} | {row['cases']} | {row['mean_recall']:.1%} |")
    if timing:
        for name, result in timing.items():
            if "stages" not in result:
                continue
            lines.extend([
                "", f"## Decision latency for {name}", "",
                f"History of {args.history_frames} frames, selected seed {result['selected_seed']}, "
                f"{result['cases']} {result.get('partition', 'validation')} cases, {result['warmup_cases']} warmups. "
                f"{result['scope']}. Device {result['device']}.",
                "", "| Stage | Median (ms) | p95 (ms) |", "|---|---:|---:|",
            ])
            for stage, row in {**result["stages"], "Total": result}.items():
                lines.append(f"| {stage} | {row['milliseconds_median']:.2f} | {row['milliseconds_p95']:.2f} |")
            lines.extend(["", f"Decisions differing from cached validation predictions "
                          f"**{result['cached_prediction_mismatches']}**"])
            print(f"{args.history_frames} frames {name} | median {result['milliseconds_median']:.1f} ms "
                  f"| p95 {result['milliseconds_p95']:.1f} ms "
                  f"| mismatches {result['cached_prediction_mismatches']}", flush=True)
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({name: arm["validation_balanced_accuracy_mean"] for name, arm in arms.items()}))
