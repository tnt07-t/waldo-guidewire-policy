"""Matched crop / crop+geometry ADVANCE/RETRACT evaluation.

Crop-only uses the shared wire-localized crop and frozen ResNet-18
latest+goal embeddings. Geometry arms keep that crop, the feature
definitions, and metadata fixed; only the wire detector changes.
Validation balanced accuracy is the selection metric. Latency is recorded
separately and is not used to drop nnU-Net.

``--evaluate-test`` scores each validation-selected model once on the test
partition, and ``--benchmark`` then times each trained model on test cases.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from guidewire.data.batch_preparation import prepare_images, worker_count
from guidewire.data.dataset import GuidewireDataset
from guidewire.evaluation.probes import check_partitions, episode_interval, metrics
from guidewire.nnunet.export import read_wire_marks
from guidewire.geometry.extract import summarize
from guidewire.geometry.model import build_model, load_checkpoint, model_config
from guidewire.geometry.train import run_arm
from guidewire.pipeline.detect import (
    TIP_RULE,
    heuristic_detection,
    heuristic_history_masks,
    history_stages,
    localization_against_marks,
    nnunet_detection,
)
from guidewire.pipeline.features import (
    GEOMETRY_NAMES,
    METADATA_NAMES,
    StageClock,
    StageTimeline,
    build_crop_preprocessor,
    case_geometry_features,
    nnunet_crop_preprocessor,
    encode_crop_case,
    decision_features,
    encode_crop_batch,
    metadata_vector,
    transformer_inputs,
)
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


ARMS = ("crop_only", "heuristic_crop_geometry", "nnunet_crop_geometry")


class GeometryHead(nn.Module):
    """latest_goal_mlp fusion, optionally concatenated with geometry and metadata."""

    def __init__(self, feature_dim=512, extra_dim=0, width=64, dropout=0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.extra_dim = extra_dim
        self.base = FeatureHead("latest_goal_mlp", feature_dim=feature_dim, width=width, dropout=dropout)
        if extra_dim:
            fused = 2 * feature_dim + extra_dim
            self.base.classifier = nn.Sequential(
                nn.Linear(fused, width),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(width, 2),
            )

    def forward(self, history, goal, metadata, extra=None):
        if extra is None or self.extra_dim == 0:
            return self.base(history, goal, metadata)
        latest = history[:, -1]
        fused = torch.cat((latest, goal, extra), -1)
        return self.base.classifier(fused)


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


def _load_partition(data_dir, split_position, partition, limit=None):
    dataset = GuidewireDataset(data_dir, split_position=split_position, partition=partition)
    indices = list(range(len(dataset)))
    if limit is not None:
        indices = indices[:limit]
    cases = [dataset[i] for i in indices]
    return dataset, cases


def _marks_by_case(marks_csv, dataset):
    if not marks_csv:
        return {}
    marks = read_wire_marks(marks_csv)
    mapped = {}
    for position, row in marks.items():
        if position < 0 or position >= len(dataset) or not row["points"]:
            continue
        case = dataset[position]
        mapped[str(case["case_id"])] = row["points"]
    return mapped


def _cache_path(cache_dir, name):
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / name


def _geometry_inputs(case):
    """The fields geometry extraction reads; the marked goal image stays in this process."""
    return {key: case[key] for key in
            ("history", "goal_raw", "goal_xy", "depth_relative_mm", "history_offsets_s")}


# Spawned case workers, shared by every partition until ``stop_case_workers``.
_POOL = None


def _warm_worker(device):
    """Import this module and set up ``device`` in a worker, so its first case starts at once."""
    torch.zeros(1, device=device)


def start_case_workers(workers, device):
    """Start ``workers`` spawned processes now and keep them for every later ``map_cases``.

    A worker's start (importing torch and this package, then a CUDA context)
    took about 45 s on Perlmutter, mostly file-system waits. Starting early
    overlaps it with case loading and crop extraction; reuse pays it once.
    Each worker gets an equal share of this process's CPUs for its threads.
    """
    global _POOL
    if workers <= 1 or _POOL is not None:
        return
    _POOL = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                initializer=torch.set_num_threads,
                                initargs=(max(1, worker_count() // workers),))
    for _ in range(workers):
        _POOL.submit(_warm_worker, device)


def stop_case_workers():
    global _POOL
    if _POOL is not None:
        _POOL.shutdown()
        _POOL = None


def map_cases(function, cases, *, static_mask, device, workers):
    """``[function(case, static_mask=..., device=...) for case in cases]``, in case order.

    With ``workers`` > 1 the cases are spread over the shared spawned workers,
    started here if ``start_case_workers`` has not run. Cases are independent,
    so the results equal the serial loop's.
    """
    inputs = [_geometry_inputs(case) for case in cases]
    task = partial(function, static_mask=static_mask, device=device)
    if workers <= 1 or len(inputs) <= 1:
        return [task(case) for case in inputs]
    start_case_workers(workers, device)
    return list(_POOL.map(task, inputs))


def _heuristic_case(case, *, static_mask, device):
    """Detection and geometry vector of one case; the wire stages are computed once."""
    stages = history_stages(case["history"], static_mask=static_mask, device=device)
    detection = heuristic_detection(case["history"], case["depth_relative_mm"], stages=stages)
    history_masks = heuristic_history_masks(case["history"], stages=stages)
    _geometry, vector = case_geometry_features(
        case, detection, history_masks=history_masks, static_mask=static_mask, device=device
    )
    return vector, detection


def _heuristic_detection_case(case, *, static_mask, device):
    return heuristic_detection(case["history"], case["depth_relative_mm"], static_mask=static_mask, device=device)


def _heuristic_masks_case(case, *, static_mask, device):
    return heuristic_history_masks(case["history"], static_mask=static_mask, device=device)


def extract_crop_features(cases, prepare, encoder, device, cache_file, *, batch_size=16):
    expected = np.asarray([str(case["case_id"]) for case in cases])
    if cache_file.is_file():
        payload = np.load(cache_file, allow_pickle=False)
        cached = {key: payload[key] for key in payload.files}
        if list(cached["case_id"].astype(str)) != list(expected):
            raise ValueError(f"Cache {cache_file} does not match the current case list")
        return cached
    goals, latests, labels, episodes, case_ids, metadata = [], [], [], [], [], []
    start = time.perf_counter()
    for first in range(0, len(cases), batch_size):
        goal, latest = encode_crop_batch(cases[first:first + batch_size], prepare, encoder, device)
        goals.extend(goal)
        latests.extend(latest)
    for case in cases:
        labels.append(case["label"])
        episodes.append(str(case["episode"]))
        case_ids.append(str(case["case_id"]))
        metadata.append(metadata_vector(case))
    payload = {
        "goal": np.asarray(goals, dtype=np.float32),
        "latest": np.asarray(latests, dtype=np.float32),
        "y": np.asarray(labels, dtype=np.int64),
        "episode": np.asarray(episodes),
        "case_id": np.asarray(case_ids),
        "metadata": np.asarray(metadata, dtype=np.float32),
        "extract_seconds": np.asarray([time.perf_counter() - start], dtype=np.float64),
    }
    np.savez_compressed(cache_file, **payload)
    return payload


def extract_heuristic_geometry(cases, static_mask, device, cache_file, *, workers=1):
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
    results = map_cases(_heuristic_case, cases, static_mask=static_mask, device=device, workers=workers)
    for vector, detection in results:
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
    payload["_latest_masks"] = {
        case_stem(case["case_id"]): detections[str(case["case_id"])][1][-1]
        for case in cases
    }
    return payload


def _tensors(crop, geometry, device, use_geometry):
    history = np.repeat(crop["latest"][:, None, :], 6, axis=1)
    extra = None
    if use_geometry:
        extra = np.concatenate([geometry["geometry"], crop["metadata"]], axis=1)
    data = (
        torch.tensor(history, dtype=torch.float32, device=device),
        torch.tensor(crop["goal"], dtype=torch.float32, device=device),
        torch.tensor(
            np.stack((crop["metadata"][:, :6], crop["metadata"][:, 6:]), -1),
            dtype=torch.float32,
            device=device,
        ),
        torch.tensor(crop["y"], dtype=torch.long, device=device),
    )
    if extra is not None:
        data = data[:3] + (torch.tensor(extra, dtype=torch.float32, device=device), data[3])
    return data


def _probabilities(head, data):
    head.eval()
    with torch.no_grad():
        return head(*data[:-1]).softmax(-1)[:, 1].cpu().numpy()


# Run entries that are kept in memory for later stages but not written to the report.
_PRIVATE_RUN_KEYS = ("validation_probability", "test_probability", "head")


def fit_arm(train, validation, *, extra_dim, seed, epochs, patience, device, test=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = GeometryHead(extra_dim=extra_dim).to(device)
    # temporal.fit indexes labels as data[-1] and inputs as data[:-1].
    result = fit(head, train, validation, epochs=epochs, patience=patience, seed=seed)
    probability = _probabilities(head, validation)
    train_probability = _probabilities(head, train)
    y_val = validation[-1].cpu().numpy()
    y_train = train[-1].cpu().numpy()
    run = {
        "seed": seed,
        "best_epoch": result["best_epoch"],
        "epochs_run": result["epochs_run"],
        "train": metrics(y_train, train_probability),
        "validation": metrics(y_val, probability),
        "validation_probability": probability,
        "head": head.eval(),
    }
    if test is not None:
        run["test_probability"] = _probabilities(head, test)
        run["test"] = metrics(test[-1].cpu().numpy(), run["test_probability"])
    return run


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


def evaluate_arm(name, train_crop, val_crop, train_geo, val_geo, *, seeds, epochs, patience, device,
                 test_crop=None, test_geo=None):
    """``(report, selected)``: the arm's metrics, and the run of the seed with the best validation BA.

    With ``test_crop`` every seed is also scored on the test partition; only
    validation selects the seed. ``selected`` keeps the head and its
    probabilities for timing; they are not part of the report.
    """
    use_geometry = name != "crop_only"
    extra_dim = 0 if not use_geometry else train_geo["geometry"].shape[1] + train_crop["metadata"].shape[1]
    train = _tensors(train_crop, train_geo, device, use_geometry)
    validation = _tensors(val_crop, val_geo, device, use_geometry)
    test = None if test_crop is None else _tensors(test_crop, test_geo, device, use_geometry)
    runs = []
    for seed in seeds:
        runs.append(fit_arm(train, validation, extra_dim=extra_dim, seed=seed,
                            epochs=epochs, patience=patience, device=device, test=test))
    scores = [run["validation"]["balanced_accuracy"] for run in runs]
    best = max(runs, key=lambda run: run["validation"]["balanced_accuracy"])
    report = {
        "arm": name,
        "seeds": list(seeds),
        "validation_balanced_accuracy_mean": float(np.mean(scores)),
        "validation_balanced_accuracy_std": float(np.std(scores)),
        "runs": [
            {key: value for key, value in run.items() if key not in _PRIVATE_RUN_KEYS}
            for run in runs
        ],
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
    return report, best


def _head_action(head, case, goal, latest, vector, device):
    """The head's action for one case's crop embeddings and geometry ``vector``; 1 for ADVANCE."""
    metadata_values = metadata_vector(case)
    history = torch.tensor(latest, dtype=torch.float32, device=device).view(1, 1, -1).expand(1, 6, -1)
    goal = torch.tensor(goal, dtype=torch.float32, device=device).view(1, -1)
    meta = torch.tensor(metadata_values, dtype=torch.float32, device=device)
    metadata = torch.stack((meta[:6], meta[6:]), -1).view(1, 6, 2)
    extra = None
    if head.extra_dim:
        extra = torch.tensor(
            np.concatenate([vector, metadata_values]),
            dtype=torch.float32, device=device,
        ).view(1, -1)
    with torch.inference_mode():
        return int(head(history, goal, metadata, extra).argmax(-1).item())


def decide(case, prepare, encoder, head, device, *, wire_detector=None, clock=None):
    """One batch-one decision from an in-memory case: ``(action, features)``, action 1 for ADVANCE."""
    features = decision_features(case, prepare, encoder, device, wire_detector=wire_detector, clock=clock)
    action = _head_action(head, case, features["goal"], features["latest"], features["vector"], device)
    if clock is not None:
        clock.lap("head")
    return action, features


def decide_crop_only(case, prepare, encoder, head, device):
    """One crop-only decision: the wire crop, two encoder calls and the head; no geometry is computed."""
    goal, latest = encode_crop_batch([case], prepare, encoder, device)
    return _head_action(head, case, goal[0], latest[0], None, device)


def time_inference(cases, prepare, encoder, head, device, *, wire_detector=None, repeats=3, warmups=2):
    """Batch-one latency over ``cases``; disk IO excluded, each case being in memory.

    Every case is decided ``repeats`` times after ``warmups`` untimed
    decisions. The slowest decision bounds what this run observed, and one
    more clocked decision of that case splits its time by stage. The clocked
    decision runs its stages in turn, while a timed one overlaps the host
    stages with the device ones, so the stage times add up to more than it.
    The case whose median is the median one is decided ``repeats`` more times
    with a ``StageTimeline``; per stage, the median time it finished at shows
    which chain the overlapped decision waits for.
    """
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def once(case):
        sync()
        start = time.perf_counter()
        action, features = decide(case, prepare, encoder, head, device, wire_detector=wire_detector)
        sync()
        return (time.perf_counter() - start) * 1000.0, action, features

    for _ in range(warmups):
        once(cases[0])
    runs = [[once(case) for _ in range(repeats)] for case in cases]
    values = np.asarray([[run[0] for run in case_runs] for case_runs in runs])
    slowest = int(values.max(1).argmax())
    clock = StageClock(device)
    clock.start()
    decide(cases[slowest], prepare, encoder, head, device, wire_detector=wire_detector, clock=clock)
    middle = int(np.argsort(np.median(values, 1))[len(cases) // 2])
    finished = []
    for _ in range(repeats):
        timeline = StageTimeline(device)
        timeline.start()
        decide(cases[middle], prepare, encoder, head, device, wire_detector=wire_detector, clock=timeline)
        finished.append(timeline.stages)
    _ms, action, features = once(cases[0])
    return {
        "cases": len(cases),
        "repeats": repeats,
        "warmups": warmups,
        "milliseconds_median": float(np.median(values)),
        "milliseconds_p95": float(np.percentile(values, 95)),
        "milliseconds_max": float(values.max()),
        "case_milliseconds_median": [float(value) for value in np.median(values, 1)],
        "slowest_case_position": slowest,
        "slowest_case_stage_milliseconds": {name: round(value, 2) for name, value in clock.stages.items()},
        "median_case_position": middle,
        "median_case_finished_milliseconds": {
            name: round(float(np.median([stages[name] for stages in finished])), 2) for name in finished[0]},
        "action": "ADVANCE" if action == 1 else "RETRACT",
        "missing_tip": bool(features["geometry"]["missing_tip"]),
        # Each case's first timed action, 1 for ADVANCE; callers compare and drop it.
        "case_actions": [case_runs[0][1] for case_runs in runs],
        "note": "Latency is contextual only; no one-second cutoff is applied",
    }


def time_decisions(cases, decide_one, device, *, repeats=3, warmups=2):
    """Batch-one latency of ``decide_one(case) -> action`` over in-memory cases; disk IO excluded.

    The same protocol as ``time_inference`` without its stage splits, for
    models whose decision is not ``decide``.
    """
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
        "cases": len(cases),
        "repeats": repeats,
        "warmups": warmups,
        "milliseconds_median": float(np.median(values)),
        "milliseconds_p95": float(np.percentile(values, 95)),
        "milliseconds_max": float(values.max()),
        "case_milliseconds_median": [float(value) for value in np.median(values, 1)],
        "case_actions": [case_runs[0][1] for case_runs in runs],
    }


def benchmark_positions(length, count=16):
    """Up to ``count`` positions spread evenly over ``range(length)``, the first one included."""
    return np.linspace(0, length - 1, min(count, length), dtype=int)


def benchmark_cases(cases, count=16):
    """Up to ``count`` cases spread evenly over ``cases``, the first one included."""
    return [cases[int(index)] for index in benchmark_positions(len(cases), count)]


def matched_timing(timing, probability, positions, partition):
    """``timing`` with its per-case actions replaced by how many equal the scored predictions."""
    expected = np.asarray(probability)[positions] >= 0.5
    actions = timing.pop("case_actions")
    timing["partition"] = partition
    timing["decisions_matching_scored_predictions"] = int(sum(
        bool(action) == bool(want) for action, want in zip(actions, expected)))
    return timing


def fresh_nnunet_masks(case, model_folder, fold, static_mask):
    """All six history masks of one case, predicted now by the kept predictor; no mask cache is read."""
    return predict_masks(case["history"], model_folder, fold, static_mask)


def _transformer_cache(cases, history_masks, prepare, encoder, static_mask, device):
    entries = []
    identity = {"label": [], "episode": [], "case_id": [], "row_index": []}
    for case, masks in zip(cases, history_masks):
        images = [case["goal_raw"], *case["history"]]
        entry = transformer_inputs(case, masks, static_mask, device)
        patches = encoder.encode_patches(prepare_images(prepare, images, device=encoder.device))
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

    ``selected`` maps each arm to its seed with the best validation BA: the
    loaded model in eval mode and its probabilities on the scored partition
    (test when ``test_cases`` are given, else validation).
    """
    from guidewire.data.preprocessing import DINOv2Preprocessor
    from guidewire.encoders.vit import DINOv2Encoder
    from guidewire.geometry.train import load
    from guidewire.temporal.evaluation import assess, probabilities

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
        runs, models = [], []
        for seed in seeds:
            checkpoint = cache_dir / f"{arm_name}_seed{seed}.pt"
            runs.append(run_arm(config, train, validation, seed=seed, training=training, checkpoint=checkpoint))
            models.append(load_checkpoint(checkpoint, device)[0])
            if test is not None:
                runs[-1]["test"] = assess(models[-1], test)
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
        selected[arm_name] = {"model": models[best],
                              "probability": probabilities(models[best], validation if test is None else test)}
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--split-position", type=int, default=0)
    parser.add_argument("--wire-detector", choices=("heuristic", "nnunet"), default="heuristic")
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
    parser.add_argument("--limit", type=int, default=None, help="Debug only; not a reported comparison")
    parser.add_argument("--workers", type=int, default=8,
                        help="Processes for per-case heuristic geometry; 1 runs it in this process")
    parser.add_argument("--benchmark", action="store_true",
                        help="Time each trained model on up to 16 cases of the scored partition")
    parser.add_argument("--geometry-transformer", action="store_true",
                        help="Also train the geometry-transformer arms on detector wire masks")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Score each validation-selected model once on the test partition")
    return parser.parse_args(argv)


def main(argv=None):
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
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    # Worker start-up overlaps case loading and crop extraction.
    start_case_workers(args.workers, args.device)

    datasets = {
        name: GuidewireDataset(data_dir, split_position=args.split_position, partition=name)
        for name in ("train", "validation", "test")
    }
    check_partitions(datasets)
    _train_ds, train_cases = _load_partition(data_dir, args.split_position, "train", args.limit)
    _val_ds, val_cases = _load_partition(data_dir, args.split_position, "validation", args.limit)
    test_cases = None
    if args.evaluate_test:
        _test_ds, test_cases = _load_partition(data_dir, args.split_position, "test", args.limit)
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
    from guidewire.encoders.cnn import FrameEncoder

    encoder = FrameEncoder().to(args.device).eval()
    cache_dir.mkdir(parents=True, exist_ok=True)

    partitions = {"train": train_cases, "validation": val_cases}
    if test_cases is not None:
        partitions["test"] = test_cases
    crop = {
        part: extract_crop_features(cases, prepare, encoder, args.device, _cache_path(cache_dir, f"crop_{part}.npz"))
        for part, cases in partitions.items()
    }
    heur = {
        part: extract_heuristic_geometry(
            cases, prepare.static_mask, args.device, _cache_path(cache_dir, f"heuristic_{part}_v2.npz"),
            workers=args.workers,
        )
        for part, cases in partitions.items()
    }
    train_crop, val_crop, test_crop = crop["train"], crop["validation"], crop.get("test")
    train_heur, val_heur, test_heur = heur["train"], heur["validation"], heur.get("test")

    nn_geo = nn_crop = None
    nn_prepare = prepare
    if need_nnunet:
        nn_geo = {
            part: extract_nnunet_geometry(
                cases, model_folder, splits, case_episodes, cache_dir / part, prepare.static_mask, args.device,
            )
            for part, cases in partitions.items()
        }
        latest_masks = {}
        for payload in nn_geo.values():
            latest_masks.update(payload["_latest_masks"])
        nn_prepare = nnunet_crop_preprocessor(datasets["train"], latest_masks, device=args.device)
        nn_crop = {
            part: extract_crop_features(
                cases, nn_prepare, encoder, args.device, _cache_path(cache_dir, f"nnunet_crop_{part}.npz"),
            )
            for part, cases in partitions.items()
        }

    marks_train = _marks_by_case(args.marks_csv, datasets["train"]) if args.marks_csv else {}
    marks_val = _marks_by_case(args.marks_csv, datasets["validation"]) if args.marks_csv else {}

    # Each arm: (crop features, geometry features) per partition; crop-only reads no geometry.
    if args.compare:
        arm_inputs = {"crop_only": (crop, None), "heuristic_crop_geometry": (crop, heur)}
        if need_nnunet:
            arm_inputs["nnunet_crop_geometry"] = (nn_crop, nn_geo)
    elif args.wire_detector == "heuristic":
        arm_inputs = {"heuristic_crop_geometry": (crop, heur)}
    else:
        arm_inputs = {"nnunet_crop_geometry": (nn_crop, nn_geo)}
    arms, selected = {}, {}
    for name, (arm_crop, arm_geo) in arm_inputs.items():
        arms[name], selected[name] = evaluate_arm(
            name, arm_crop["train"], arm_crop["validation"],
            None if arm_geo is None else arm_geo["train"], None if arm_geo is None else arm_geo["validation"],
            seeds=args.seeds, epochs=args.epochs, patience=args.patience, device=args.device,
            test_crop=arm_crop.get("test"), test_geo=None if arm_geo is None else arm_geo.get("test"),
        )

    def heuristic_masks(cases):
        return map_cases(_heuristic_masks_case, cases, static_mask=prepare.static_mask,
                         device=args.device, workers=args.workers)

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

    transformer = None
    transformer_selected = {}
    if args.geometry_transformer:
        transformer = {}
        detectors = {"heuristic": heuristic_masks}
        if need_nnunet:
            detectors["nnunet"] = lambda cases, part: nnunet_masks(cases, cache_dir / part)
        for detector, masks_of in detectors.items():
            def masks(part, masks_of=masks_of, detector=detector):
                cases = partitions[part]
                return masks_of(cases) if detector == "heuristic" else masks_of(cases, part)

            transformer[detector], transformer_selected[detector] = train_geometry_transformer(
                detector, train_cases, val_cases, masks("train"), masks("validation"),
                static_mask=prepare.static_mask, device=args.device, seeds=args.seeds,
                epochs=args.epochs, patience=args.patience,
                cache_dir=cache_dir / "geometry_transformer" / detector,
                test_cases=test_cases, test_masks=None if test_cases is None else masks("test"),
            )

    timing = None
    scored_part = "test" if test_cases is not None else "validation"
    scored_cases = partitions[scored_part]
    if args.benchmark and scored_cases:
        positions = benchmark_positions(len(scored_cases))
        timed_cases = [scored_cases[int(position)] for position in positions]
        # Every timed nnU-Net decision predicts its masks afresh; this one fold serves every test case.
        fold = available_folds(model_folder)[0] if need_nnunet else None

        def nnunet_now(case):
            return fresh_nnunet_masks(case, model_folder, fold, prepare.static_mask)

        def detect_nn(case):
            history_masks = nnunet_now(case)
            return nnunet_detection(history_masks[-1]), history_masks

        def heuristic_now(case):
            return heuristic_history_masks(case["history"], static_mask=prepare.static_mask, device=args.device)

        timing = {}
        for name, run in selected.items():
            probability = run[f"{scored_part}_probability"]
            if name == "crop_only":
                result = time_decisions(
                    timed_cases, lambda case: decide_crop_only(case, prepare, encoder, run["head"], args.device),
                    args.device)
                result["scope"] = "decoded frames; heuristic wire crop, two encoder calls and the trained head"
            elif name == "heuristic_crop_geometry":
                result = time_inference(timed_cases, prepare, encoder, run["head"], args.device)
                result["scope"] = "decoded frames; heuristic wire, geometry, crop, encoder and the trained head"
            else:
                result = time_inference(timed_cases, nn_prepare, encoder, run["head"], args.device,
                                        wire_detector=detect_nn)
                result["scope"] = ("decoded frames; nnU-Net history masks predicted per decision, geometry, "
                                   "crop, encoder and the trained head")
            timing[name] = matched_timing(result, probability, positions, scored_part)
        for detector, arm_models in transformer_selected.items():
            masks_for = heuristic_now if detector == "heuristic" else nnunet_now
            for arm_name, chosen in arm_models.items():
                result = time_decisions(
                    timed_cases,
                    lambda case: decide_transformer(case, chosen["model"], masks_for, prepare.static_mask, args.device),
                    args.device)
                result["scope"] = (f"decoded frames; {detector} history masks, geometry and the selected "
                                   f"{arm_name} transformer")
                timing[f"{detector}_transformer_{arm_name}"] = matched_timing(
                    result, chosen["probability"], positions, scored_part)

    validation_marks = marks_val or marks_train
    validation_detections = val_heur.get("_detections")
    if validation_detections is None:
        # A cached partition keeps no detections; recompute them only when hand marks can score them.
        validation_detections = map_cases(
            _heuristic_detection_case, val_cases, static_mask=prepare.static_mask,
            device=args.device, workers=args.workers,
        ) if validation_marks else []
    report = {
        "purpose": ("validation-selected models, each scored once on the test partition"
                    if test_cases is not None else
                    "development validation; no test predictions"),
        "split_position": args.split_position,
        "wire_detector_default": "heuristic",
        "requested_wire_detector": args.wire_detector,
        "compare": bool(args.compare),
        "tip_rule": TIP_RULE,
        "crop": "heuristic localize_wire_crop midpoint, or nnU-Net mask midpoint, 512, frame-center fallback, then 518 RGB",
        "classifier": "latest_goal_mlp-style head; geometry arms add geometry + metadata",
        "seeds": args.seeds,
        "selection": "validation balanced accuracy; earliest epoch on ties via temporal fit",
        "geometry_features": list(GEOMETRY_NAMES),
        "metadata_features": list(METADATA_NAMES),
        "train_cases": len(train_cases),
        "validation_cases": len(val_cases),
        "test_cases": None if test_cases is None else len(test_cases),
        "segmenter_episodes_excluded_from_validation": sorted(segmenter_eps),
        "missing_tip_rate": {
            f"heuristic_{part}": float(payload["missing_tip"].mean()) for part, payload in heur.items()
        },
        "localization": {
            "heuristic_validation": _localization_report(validation_detections, val_cases, validation_marks)
        },
        "arms": arms,
        "geometry_transformer": transformer,
        "timing": timing,
        "limitations": [
            "65.1% to 69.0% is not recorded in git; this run does not recreate that unpublished recipe",
            "Latency is reported separately and is not a rejection rule",
        ],
    }
    if test_cases is None:
        report["limitations"].insert(1, "No measured improvement is claimed until this command finishes on Perlmutter")
    if nn_geo is not None:
        for part, payload in nn_geo.items():
            report["missing_tip_rate"][f"nnunet_{part}"] = float(payload["missing_tip"].mean())
        report["localization"]["nnunet_validation"] = _localization_report(
            nn_geo["validation"].get("_detections") or [], val_cases, marks_val or marks_train
        )
        report["nnunet_folds"] = available_folds(model_folder)
        if len(report["nnunet_folds"]) < 2:
            report["limitations"].append(
                "Only one segmenter fold is available; steering-training episodes seen by that fold cannot receive out-of-fold masks"
            )

    stop_case_workers()
    output_dir.mkdir(parents=True, mode=0o700)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=float) + "\n"
    )
    (output_dir / "summary.md").write_text("\n".join(summary_lines(report)) + "\n")
    print(json.dumps({name: arm["validation_balanced_accuracy_mean"] for name, arm in arms.items()}))
    if timing:
        print(json.dumps({"timing": timing}))


def summary_lines(report):
    """Markdown table of every arm: selected-seed scores and, when timed, decision latency."""
    timing = report["timing"] or {}
    scored = report["test_cases"] is not None
    rows = [(name, arm) for name, arm in report["arms"].items()]
    for detector, block in (report["geometry_transformer"] or {}).items():
        rows += [(f"{detector}_transformer_{name}", arm) for name, arm in block["arms"].items()]
    lines = [
        "# Detector pipeline " + ("test scores" if scored else "validation"),
        "",
        ("Seeds are selected on validation; the selected seed is then scored once on test. "
         "Recalls are of the scored partition." if scored else
         "Development validation only. Test cases stay reserved."),
        "",
        "| Arm | Mean val BA | Selected val BA | " + ("Mean test BA | Test BA | Test accuracy | " if scored else "")
        + "Retract recall | Advance recall | Median ms | p95 ms |",
        "|---|" + "---:|" * (8 if scored else 5),
    ]
    for name, arm in rows:
        scores = arm["test"] if scored else arm["validation"]
        time = timing.get(name)
        cells = [name, "{:.3f}".format(arm["validation_balanced_accuracy_mean"]),
                 "{:.3f}".format(arm["validation"]["balanced_accuracy"])]
        if scored:
            cells += ["{:.3f}".format(arm["test_balanced_accuracy_mean"]),
                      "{:.3f}".format(scores["balanced_accuracy"]), "{:.3f}".format(scores["accuracy"])]
        cells += ["{:.3f}".format(scores["retract_recall"]), "{:.3f}".format(scores["advance_recall"])]
        cells += ["—", "—"] if time is None else [
            "{:.1f}".format(time["milliseconds_median"]), "{:.1f}".format(time["milliseconds_p95"])]
        lines.append("| " + " | ".join(cells) + " |")
    return lines
