"""Matched crop / crop+geometry ADVANCE/RETRACT evaluation.

Crop-only uses the shared wire-localized crop and frozen ResNet-18
latest+goal embeddings. Geometry arms keep that crop, the feature
definitions, and metadata fixed; only the wire detector changes.
Validation balanced accuracy is the selection metric. Latency is recorded
separately and is not used to drop nnU-Net.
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

from guidewire.data.batch_preparation import worker_count
from guidewire.data.dataset import GuidewireDataset
from guidewire.evaluation.probes import check_partitions, episode_interval, metrics
from guidewire.nnunet.export import read_wire_marks
from guidewire.geometry.extract import summarize
from guidewire.geometry.model import build_model, model_config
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


def fit_arm(train, validation, *, extra_dim, seed, epochs, patience, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = GeometryHead(extra_dim=extra_dim).to(device)
    # temporal.fit indexes labels as data[-1] and inputs as data[:-1].
    result = fit(head, train, validation, epochs=epochs, patience=patience, seed=seed)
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


def evaluate_arm(name, train_crop, val_crop, train_geo, val_geo, *, seeds, epochs, patience, device):
    use_geometry = name != "crop_only"
    extra_dim = 0 if not use_geometry else train_geo["geometry"].shape[1] + train_crop["metadata"].shape[1]
    train = _tensors(train_crop, train_geo, device, use_geometry)
    validation = _tensors(val_crop, val_geo, device, use_geometry)
    runs = []
    for seed in seeds:
        runs.append(fit_arm(train, validation, extra_dim=extra_dim, seed=seed,
                            epochs=epochs, patience=patience, device=device))
    scores = [run["validation"]["balanced_accuracy"] for run in runs]
    best = max(runs, key=lambda run: run["validation"]["balanced_accuracy"])
    return {
        "arm": name,
        "seeds": list(seeds),
        "validation_balanced_accuracy_mean": float(np.mean(scores)),
        "validation_balanced_accuracy_std": float(np.std(scores)),
        "runs": [
            {key: value for key, value in run.items() if key != "validation_probability"}
            for run in runs
        ],
        "selected_seed": best["seed"],
        "validation": best["validation"],
        "episode_interval": episode_interval(
            val_crop["y"], best["validation_probability"], val_crop["episode"], seed=best["seed"]
        ),
    }


def decide(case, prepare, encoder, head, device, *, wire_detector=None, clock=None):
    """One batch-one decision from an in-memory case: ``(action, features)``, action 1 for ADVANCE."""
    features = decision_features(case, prepare, encoder, device, wire_detector=wire_detector, clock=clock)
    metadata_values = metadata_vector(case)
    history = torch.tensor(features["latest"], dtype=torch.float32, device=device).view(1, 1, -1).expand(1, 6, -1)
    goal = torch.tensor(features["goal"], dtype=torch.float32, device=device).view(1, -1)
    meta = torch.tensor(metadata_values, dtype=torch.float32, device=device)
    metadata = torch.stack((meta[:6], meta[6:]), -1).view(1, 6, 2)
    extra = None
    if head.extra_dim:
        extra = torch.tensor(
            np.concatenate([features["vector"], metadata_values]),
            dtype=torch.float32, device=device,
        ).view(1, -1)
    with torch.inference_mode():
        action = int(head(history, goal, metadata, extra).argmax(-1).item())
    if clock is not None:
        clock.lap("head")
    return action, features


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
    values = np.asarray([[once(case)[0] for _ in range(repeats)] for case in cases])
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
        "note": "Latency is contextual only; no one-second cutoff is applied",
    }


def benchmark_cases(cases, count=16):
    """Up to ``count`` cases spread evenly over ``cases``, the first one included."""
    return [cases[int(index)] for index in np.linspace(0, len(cases) - 1, min(count, len(cases)), dtype=int)]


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
                               static_mask, device, seeds, epochs, patience, cache_dir):
    from guidewire.data.preprocessing import DINOv2Preprocessor
    from guidewire.encoders.vit import DINOv2Encoder
    from guidewire.geometry.train import load

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_path, val_path = cache_dir / "train.pt", cache_dir / "validation.pt"
    if not train_path.is_file() or not val_path.is_file():
        encoder = DINOv2Encoder(device=device)
        prepare = DINOv2Preprocessor()
        torch.save(_transformer_cache(train_cases, train_masks, prepare, encoder, static_mask, device), train_path)
        torch.save(_transformer_cache(val_cases, val_masks, prepare, encoder, static_mask, device), val_path)
    train = load(train_path, device)
    validation = load(val_path, device)
    training = dict(epochs=epochs, patience=patience, batch_size=32, lr=1e-3, weight_decay=1e-2)
    arms = {
        "geometry": model_config("geometry"),
        "geometry_metadata_series": model_config("geometry", series="metadata"),
    }
    results = {}
    for arm_name, config in arms.items():
        build_model(config)
        runs = [
            run_arm(config, train, validation, seed=seed, training=training)
            for seed in seeds
        ]
        scores = [run["validation"]["balanced_accuracy"] for run in runs]
        results[arm_name] = {
            "validation_balanced_accuracy_mean": float(np.mean(scores)),
            "validation_balanced_accuracy_std": float(np.std(scores)),
            "runs": runs,
        }
    return {
        "detector": name,
        "cache": summarize({
            "label": train[-1].cpu(),
            "series": train[4].cpu(),
            "geometry": train[1].cpu(),
            "pair": train[2].cpu(),
        }),
        "arms": results,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--split-position", type=int, default=0)
    parser.add_argument("--wire-detector", choices=("heuristic", "nnunet"), default="heuristic")
    parser.add_argument("--compare", action="store_true",
                        help="Fit crop-only, heuristic crop+geometry, and nnU-Net crop+geometry")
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
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--geometry-transformer", action="store_true",
                        help="Also train the geometry-transformer arms on detector wire masks")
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

    need_nnunet = args.compare or args.wire_detector == "nnunet"
    model_folder = None
    splits = None
    case_episodes = {}
    segmenter_eps = set()
    if need_nnunet:
        if args.nnunet_model is None:
            raise SystemExit("--nnunet-model is required for nnunet or --compare")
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

    prepare = build_crop_preprocessor(datasets["train"], device=args.device)
    from guidewire.encoders.cnn import FrameEncoder

    encoder = FrameEncoder().to(args.device).eval()
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_crop = extract_crop_features(
        train_cases, prepare, encoder, args.device, _cache_path(cache_dir, "crop_train.npz")
    )
    val_crop = extract_crop_features(
        val_cases, prepare, encoder, args.device, _cache_path(cache_dir, "crop_validation.npz")
    )

    train_heur = extract_heuristic_geometry(
        train_cases, prepare.static_mask, args.device, _cache_path(cache_dir, "heuristic_train_v2.npz"),
        workers=args.workers,
    )
    val_heur = extract_heuristic_geometry(
        val_cases, prepare.static_mask, args.device, _cache_path(cache_dir, "heuristic_validation_v2.npz"),
        workers=args.workers,
    )

    train_nn = val_nn = None
    train_nn_crop = val_nn_crop = None
    nn_prepare = prepare
    if need_nnunet:
        train_nn = extract_nnunet_geometry(
            train_cases, model_folder, splits, case_episodes, cache_dir / "train",
            prepare.static_mask, args.device,
        )
        val_nn = extract_nnunet_geometry(
            val_cases, model_folder, splits, case_episodes, cache_dir / "validation",
            prepare.static_mask, args.device,
        )
        nn_prepare = nnunet_crop_preprocessor(
            datasets["train"], {**train_nn["_latest_masks"], **val_nn["_latest_masks"]},
            device=args.device,
        )
        train_nn_crop = extract_crop_features(
            train_cases, nn_prepare, encoder, args.device,
            _cache_path(cache_dir, "nnunet_crop_train.npz"),
        )
        val_nn_crop = extract_crop_features(
            val_cases, nn_prepare, encoder, args.device,
            _cache_path(cache_dir, "nnunet_crop_validation.npz"),
        )

    marks_train = _marks_by_case(args.marks_csv, datasets["train"]) if args.marks_csv else {}
    marks_val = _marks_by_case(args.marks_csv, datasets["validation"]) if args.marks_csv else {}

    arms = {}
    if args.compare:
        arms["crop_only"] = evaluate_arm(
            "crop_only", train_crop, val_crop, None, None,
            seeds=args.seeds, epochs=args.epochs, patience=args.patience, device=args.device,
        )
        arms["heuristic_crop_geometry"] = evaluate_arm(
            "heuristic_crop_geometry", train_crop, val_crop, train_heur, val_heur,
            seeds=args.seeds, epochs=args.epochs, patience=args.patience, device=args.device,
        )
        arms["nnunet_crop_geometry"] = evaluate_arm(
            "nnunet_crop_geometry", train_nn_crop, val_nn_crop, train_nn, val_nn,
            seeds=args.seeds, epochs=args.epochs, patience=args.patience, device=args.device,
        )
    else:
        geometry_train = train_heur if args.wire_detector == "heuristic" else train_nn
        geometry_val = val_heur if args.wire_detector == "heuristic" else val_nn
        crop_train = train_crop if args.wire_detector == "heuristic" else train_nn_crop
        crop_val = val_crop if args.wire_detector == "heuristic" else val_nn_crop
        arm_name = f"{args.wire_detector}_crop_geometry"
        arms[arm_name] = evaluate_arm(
            arm_name, crop_train, crop_val, geometry_train, geometry_val,
            seeds=args.seeds, epochs=args.epochs, patience=args.patience, device=args.device,
        )

    timing = None
    if args.benchmark and val_cases:
        head = GeometryHead(extra_dim=len(GEOMETRY_NAMES) + len(METADATA_NAMES)).to(args.device).eval()
        timed_cases = benchmark_cases(val_cases)
        if args.wire_detector == "nnunet" or args.compare:
            folds = available_folds(model_folder)
            fold = folds[0]
            def detect_nn(case):
                masks = cached_or_predict(
                    [case], model_folder, fold, cache_dir / "benchmark", prepare.static_mask,
                    history=True,
                )
                history_masks = masks[case_stem(case["case_id"])]
                return nnunet_detection(history_masks[-1]), history_masks
            timing = {"nnunet": time_inference(timed_cases, nn_prepare, encoder, head, args.device,
                                               wire_detector=detect_nn)}
        if args.wire_detector == "heuristic" or args.compare:
            timing = timing or {}
            timing["heuristic"] = time_inference(timed_cases, prepare, encoder, head, args.device)

    transformer = None
    if args.geometry_transformer:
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

        transformer = {
            "heuristic": train_geometry_transformer(
                "heuristic", train_cases, val_cases,
                heuristic_masks(train_cases), heuristic_masks(val_cases),
                static_mask=prepare.static_mask, device=args.device, seeds=args.seeds,
                epochs=args.epochs, patience=args.patience,
                cache_dir=cache_dir / "geometry_transformer" / "heuristic",
            )
        }
        if need_nnunet:
            transformer["nnunet"] = train_geometry_transformer(
                "nnunet", train_cases, val_cases,
                nnunet_masks(train_cases, cache_dir / "train"),
                nnunet_masks(val_cases, cache_dir / "validation"),
                static_mask=prepare.static_mask, device=args.device, seeds=args.seeds,
                epochs=args.epochs, patience=args.patience,
                cache_dir=cache_dir / "geometry_transformer" / "nnunet",
            )

    validation_marks = marks_val or marks_train
    validation_detections = val_heur.get("_detections")
    if validation_detections is None:
        # A cached partition keeps no detections; recompute them only when hand marks can score them.
        validation_detections = map_cases(
            _heuristic_detection_case, val_cases, static_mask=prepare.static_mask,
            device=args.device, workers=args.workers,
        ) if validation_marks else []
    report = {
        "purpose": "development validation; no test predictions; no measured gain until a Perlmutter run",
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
        "segmenter_episodes_excluded_from_validation": sorted(segmenter_eps),
        "missing_tip_rate": {
            "heuristic_train": float(train_heur["missing_tip"].mean()),
            "heuristic_validation": float(val_heur["missing_tip"].mean()),
        },
        "localization": {
            "heuristic_validation": _localization_report(validation_detections, val_cases, validation_marks)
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

    stop_case_workers()
    output_dir.mkdir(parents=True, mode=0o700)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=float) + "\n"
    )
    lines = [
        "# Detector pipeline validation",
        "",
        "Development validation only. Test cases stay reserved.",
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
                arm["validation"]["retract_recall"],
                arm["validation"]["advance_recall"],
            )
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({name: arm["validation_balanced_accuracy_mean"] for name, arm in arms.items()}))
    if timing:
        print(json.dumps({"timing": timing}))
