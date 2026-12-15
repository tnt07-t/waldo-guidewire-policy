"""Development comparison on frozen features. Real data stays on Perlmutter.

No test predictions. Features live in RAM only; reports/checkpoints stay in a
new private scratch directory. Existing evaluation/probes.py remains unchanged.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch
from torch import nn

from guidewire.data.preprocessing import IMAGE_FILTERS
from guidewire.data.batch_preparation import worker_pool
from guidewire.evaluation.probes import check_partitions, metrics, episode_interval
from guidewire.temporal.models import FeatureHead


def metadata_scale(metadata):
    """Population channel std over TRAINING steps; preserve zero and sign."""
    if metadata.ndim != 3 or metadata.shape[1:] != (6, 2) or not torch.isfinite(metadata).all():
        raise ValueError("Expected finite metadata [N,6,2]")
    scale = metadata.double().reshape(-1, 2).std(0, unbiased=False).float()
    return torch.where(scale == 0, torch.ones_like(scale), scale)


def tensors(features, device):
    # Existing collect stores [depth1..6, time1..6]. Restore aligned channels.
    meta = torch.tensor(features["metadata"], dtype=torch.float32)
    meta = torch.stack((meta[:, :6], meta[:, 6:]), -1)
    return (torch.tensor(features["history"], dtype=torch.float32, device=device),
            torch.tensor(features["goal"], dtype=torch.float32, device=device),
            meta.to(device), torch.tensor(features["y"], dtype=torch.long, device=device))


def collect_images(dataset, prepare, encoder, name, model_history, *, batch_size=32, crop_features=None):
    """Decode, prepare and encode the goal and the ``model_history`` frames of every case.

    ``model_history`` is "none", "latest" or "all"; frames no stage reads are
    not decoded. Rows go in batches of ``batch_size``. Worker threads decode
    and scan the next batch while ``prepare.prepare_batch`` crops, filters and
    resizes the current one on the filter device and the encoder reads it.
    ``crop_features`` keeps the older crop-and-geometry extraction path: it
    receives each case's history images and record, and the returned geometry
    is stored as ``wire_geometry``.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    goals, histories = [], []
    shared = {k: [] for k in ('metadata','y','episode','case_id','row_index')}
    use_localization = getattr(prepare, 'wire_localization', False)
    if crop_features is not None:
        if not use_localization:
            raise ValueError("Crop features require wire localization")
        if model_history == 'all':
            raise ValueError("Crop features extract the goal and latest frame")
        shared["wire_geometry"] = []
    every_frame = model_history == 'all' or use_localization or crop_features is not None

    def load(row):
        record = dataset.records[row]
        if len(record['paths']) != 7 or len(record['depth_relative_mm']) != 6 or len(record['history_offsets_s']) != 6:
            raise ValueError('Expected goal plus six history paths and aligned metadata')
        if crop_features is not None:
            goal = dataset._read_image(record['paths'][0], row)
            history_images = [dataset._read_image(path, row) for path in record['paths'][1:]]
            crop_box, geometry = crop_features(history_images, record)
            latest = history_images[-1] if model_history != 'none' else None
            return record, goal, latest, crop_box, geometry
        paths = record['paths'][1:] if every_frame else record['paths'][-1:] if model_history == 'latest' else []
        return (record, prepare.scan(dataset._read_image(record['paths'][0], row), goal=True),
                [prepare.scan(dataset._read_image(path, row)) for path in paths])

    def encode(images):
        with torch.inference_mode():
            encoded = torch.cat([encoder._encode_images(chunk, len(chunk)) if name=='dinov2' else
                                 encoder(chunk.to(next(encoder.parameters()).device))
                                 for chunk in images.split(2 * batch_size)])
        if encoded.shape[:1] != (len(images),) or encoded.ndim != 2 or not torch.isfinite(encoded).all():
            raise ValueError('Expected one finite image feature vector per image')
        return encoded.cpu().numpy()

    pool = worker_pool()
    batches = [dataset.indices[start:start + batch_size] for start in range(0, len(dataset.indices), batch_size)]
    pending = [pool.submit(load, row) for row in batches[0]] if batches else []
    for number, rows in enumerate(batches):
        loaded = [future.result() for future in pending]
        following = batches[number + 1] if number + 1 < len(batches) else ()
        pending = [pool.submit(load, row) for row in following]
        if crop_features is None:
            prepared = prepare.prepare_batch(
                [goal for _, goal, _ in loaded], [history for *_, history in loaded],
                model_history=model_history,
                case_ids=[record.get('case_id') for record, *_ in loaded],
            )
            images = prepared['goal']
            if model_history != 'none':
                images = torch.cat([images, prepared['history'].flatten(0, 1)])
            encoded = encode(images)
            goals.extend(encoded[:len(rows)])
            if model_history != 'none':
                histories.extend(encoded[len(rows):].reshape(len(rows), -1, encoded.shape[1]))
        else:
            images = [goal for _, goal, _, _, _ in loaded]
            if model_history != 'none':
                images += [frame for _, _, frame, _, _ in loaded]
            images = prepare.filter_images(images)
            boxes = [crop_box for *_, crop_box, _ in loaded]
            if model_history != 'none':
                boxes += boxes
            encoded = encode([image if box is None else image.crop(box) for image, box in zip(images, boxes)])
            goals.extend(encoded[:len(rows)])
            if model_history != 'none':
                histories.extend(encoded[len(rows):])
        for row, (record, *rest) in zip(rows, loaded):
            if crop_features is not None:
                shared["wire_geometry"].append(rest[-1])
            shared['metadata'].append(record['depth_relative_mm'] + record['history_offsets_s'])
            for key, source in (('y','label'),('episode','episode'),('case_id','case_id')):
                shared[key].append(record[source])
            shared['row_index'].append(row)
    shared = {k: np.asarray(v) for k,v in shared.items()}
    g = np.asarray(goals)
    history = np.zeros((len(g),6,g.shape[1]),dtype=g.dtype)
    if model_history != 'none':
        # "latest" fills the final step only; the earlier steps stay zero.
        frames = np.asarray(histories)
        history[:,6 - frames.shape[1]:] = frames
    return shared, {name: dict(shared, goal=g, history=history)}


def collect_static_images(dataset, prepare, encoder, name, include_latest, *, batch_size=32, crop_features=None):
    """``collect_images`` of the goal and optionally the latest frame."""
    return collect_images(dataset, prepare, encoder, name, 'latest' if include_latest else 'none',
                          batch_size=batch_size, crop_features=crop_features)


def probabilities(head, data):
    head.eval()
    with torch.no_grad():
        return head(*data[:-1]).softmax(-1)[:, 1].cpu().numpy()


def assess(head, data):
    """Full-partition eval-mode metrics; no updates or dropout sampling."""
    head.eval()
    with torch.no_grad():
        logits = head(*data[:-1])
        probability = logits.softmax(-1)[:, 1].cpu().numpy()
        result = metrics(data[-1].cpu().numpy(), probability)
        result["loss"] = nn.functional.cross_entropy(logits, data[-1]).item()
        predicted = probability >= .5
        result["prediction_counts"] = {"retract": int((~predicted).sum()),
                                       "advance": int(predicted.sum())}
        result["mean_advance_probability"] = float(probability.mean())
    return result


def fit(head, train, validation, *, epochs=100, patience=15, batch_size=32,
        lr=0.001, weight_decay=0.001, seed=0, epoch_callback=None,
        final_checkpoint_callback=None):
    """Train-only weighted loss; select checkpoint by validation BA, ties earliest.

    ``train`` and ``validation`` are tuples of model inputs followed by labels.
    """
    if min(epochs, patience, batch_size) < 1 or lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid training budget")
    counts = torch.bincount(train[-1], minlength=2)
    if (counts == 0).any():
        raise ValueError("Both training labels required")
    weights = len(train[-1]) / (2 * counts.float())
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    best_score, best_epoch, best_state = -1., 0, None
    history = []
    initial_metrics = {"train": assess(head, train), "validation": assess(head, validation)}
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(train[-1]), generator=generator)
        total = 0.
        for indices in order.split(batch_size):
            indices = indices.to(train[-1].device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(*(x[indices] for x in train[:-1]))
            loss = loss_fn(logits, train[-1][indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
                raise RuntimeError("Missing/non-finite gradient")
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in head.parameters()):
                raise RuntimeError("Non-finite weights")
            total += loss.item() * len(indices)
        train_metrics, val_metrics = assess(head, train), assess(head, validation)
        score = val_metrics["balanced_accuracy"]
        history.append({"epoch": epoch, "batch_weighted_loss_mean": total / len(train[-1]),
                        "validation_balanced_accuracy": score, "train": train_metrics,
                        "validation": val_metrics})
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(head.state_dict())
        if epoch_callback is not None:
            epoch_callback(history)
        if epoch - best_epoch >= patience:
            break
    final_metrics = {"train": history[-1]["train"], "validation": history[-1]["validation"]}
    if final_checkpoint_callback is not None:
        final_checkpoint_callback(head.state_dict(), epoch)
    head.load_state_dict(best_state)
    head.eval()
    return {"best_epoch": best_epoch, "epochs_run": epoch, "history": history,
            "initial_metrics": initial_metrics,
            "final_epoch_metrics": final_metrics,
            "training_seconds": time.perf_counter() - start}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_learning_reports(directory, results):
    """Aggregate histories only: readable selected/final comparison and CSV."""
    lines = ['# Learning diagnostics', '',
             'Full-partition evaluation mode; train and validation loss are unweighted cross-entropy.', '',
             '| Model | Best epoch | Epochs | Selected train BA | Selected validation BA | Final train BA | Final validation BA |',
             '|---|---:|---:|---:|---:|---:|---:|']
    with (directory/'learning_curves.csv').open('w',newline='',encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['model','epoch','partition','loss','balanced_accuracy','retract_recall','advance_recall','predicted_retract','predicted_advance'])
        for name,r in results.items():
            if 'history' not in r:
                continue
            final = r['final_epoch_metrics']
            lines.append('| {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |'.format(
                name,r['best_epoch'],r['epochs_run'],r['train']['balanced_accuracy'],r['validation']['balanced_accuracy'],
                final['train']['balanced_accuracy'],final['validation']['balanced_accuracy']))
            for row in r['history']:
                for partition in ('train','validation'):
                    m=row[partition]
                    writer.writerow([name,row['epoch'],partition,m['loss'],m['balanced_accuracy'],m['retract_recall'],
                                     m['advance_recall'],m['prediction_counts']['retract'],m['prediction_counts']['advance']])
    (directory/'learning_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def _model_history(kind):
    return ('none' if kind == 'goal_metadata_mlp' else
            'latest' if kind in ('latest_mlp', 'latest_goal_mlp') else 'all')


def _decision_timer(prepare, encoder, head, scale, device):
    """``once(case)``: one batch-one decision from a raw in-memory case.

    Returns preparation, model and total milliseconds and whether the head
    chose ADVANCE. Only the frames the head or the wire crop reads are prepared.
    """
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    model_history = _model_history(head.kind)
    every_frame = model_history == 'all' or getattr(prepare, 'wire_localization', False)

    def once(case):
        history = (case["history"] if every_frame else
                   case["history"][-1:] if model_history == 'latest' else [])
        sync()
        start = time.perf_counter()
        prepared = prepare.prepare_batch(
            [case["goal"]], [history], model_history=model_history,
            case_ids=[case.get("case_id")],
        )
        goal = prepared["goal"][0]
        frames = prepared["history"][0] if model_history != 'none' else None
        meta = torch.tensor(list(zip(case["depth_relative_mm"], case["history_offsets_s"])),
                            dtype=torch.float32, device=device).unsqueeze(0) / scale
        sync()
        boundary = time.perf_counter()
        with torch.no_grad():
            if hasattr(encoder, "encode"):
                g = encoder._encode_images(goal.unsqueeze(0), 1)
                h = encoder._encode_images(frames, 1).unsqueeze(0) if frames is not None else g.new_zeros(1,6,g.shape[-1])
            else:
                g = encoder(goal.unsqueeze(0).to(device))
                h = (torch.cat([encoder(f.unsqueeze(0).to(device)) for f in frames]).unsqueeze(0)
                     if frames is not None else g.new_zeros(1,6,g.shape[-1]))
            if head.kind in ("latest_mlp",'latest_goal_mlp'):
                # Only the final entry is consumed by this head.
                h = h.expand(-1, 6, -1)
            advance = bool(head(h, g, meta).softmax(-1)[0, 1] >= .5)
        sync()
        end = time.perf_counter()
        return (boundary - start) * 1000, (end - boundary) * 1000, (end - start) * 1000, advance

    return once


def _image_count(kind):
    return 1 if kind == 'goal_metadata_mlp' else 2 if kind in ('latest_mlp','latest_goal_mlp') else 7


def benchmark(case, prepare, encoder, head, scale, device, *, warmup=5, repeats=20):
    """Batch-one raw in-memory case -> logits; disk IO excluded, no feature reuse."""
    once = _decision_timer(prepare, encoder, head, scale, device)
    head.eval()
    for _ in range(warmup):
        once(case)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    values = np.asarray([once(case)[:3] for _ in range(repeats)])
    return {"scope": "same in-memory training case; batch one; preparation + transfer + encoder + head; excludes disk IO; no feature reuse",
            "images": _image_count(head.kind),
            "warmup": warmup, "repeats": repeats,
            "milliseconds": {k: {"median": float(np.median(values[:, i])),
                                  "p95": float(np.percentile(values[:, i], 95))}
                             for i, k in enumerate(("preprocessing", "model", "total"))},
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None}


def benchmark_cases(cases, prepare, encoder, head, scale, device, *, warmup=2, repeats=3):
    """Batch-one latency of the trained head over several raw in-memory cases.

    Each case is decided ``repeats`` times after ``warmup`` untimed decisions
    of the first case. ``case_actions`` holds each case's first decision, 1 for
    ADVANCE, so the caller can check it against the scored predictions.
    """
    once = _decision_timer(prepare, encoder, head, scale, device)
    head.eval()
    for _ in range(warmup):
        once(cases[0])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    runs = [[once(case) for _ in range(repeats)] for case in cases]
    values = np.asarray([[run[:3] for run in case_runs] for case_runs in runs]).reshape(-1, 3)
    return {"scope": "decoded in-memory cases; batch one; preparation + transfer + encoder + trained head; "
                     "excludes disk IO; no feature reuse",
            "cases": len(cases), "images": _image_count(head.kind),
            "warmup": warmup, "repeats": repeats,
            "milliseconds": {k: {"median": float(np.median(values[:, i])),
                                  "p95": float(np.percentile(values[:, i], 95)),
                                  "max": float(values[:, i].max())}
                             for i, k in enumerate(("preprocessing", "model", "total"))},
            "case_actions": [int(case_runs[0][3]) for case_runs in runs],
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None}


def experiment_variants(args):
    """Predeclared sweep: baseline once each, six attention configurations."""
    if args.attention_sweep:
        variants = [dict(name=k, kind=k, width=64, classifier_width=64,
                         position_embeddings=False) for k in ("latest_mlp", "mean_mlp")]
        for width in (32, 64, 128):
            for position in (True, False):
                variants.append(dict(name="attention-w{}-pos{}".format(width, int(position)),
                                     kind="attention", width=width, classifier_width=64,
                                     position_embeddings=position))
        return variants
    return [dict(name=k, kind=k, width=args.width,
                 classifier_width=args.classifier_width or args.width,
                 position_embeddings=not args.no_position_embeddings) for k in args.models]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("DATA_DIR"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-position", type=int, required=True)
    parser.add_argument("--encoder", choices=("resnet18", "dinov2"), default="resnet18")
    parser.add_argument("--models", nargs="+", choices=("latest_goal_mlp", "goal_metadata_mlp", "latest_mlp", "mean_mlp", "attention", "gru", "lstm"),
                        default=["latest_mlp", "attention"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--attention-sweep", action="store_true", help="Static + mean + attention widths 32/64/128 with/without positions; fixed 64-wide classifier")
    parser.add_argument("--no-position-embeddings", action="store_true")
    parser.add_argument("--classifier-width", type=int)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument('--classifier-activation',choices=('relu','leaky_relu'),default='relu',
                        help='Final MLP activation only; leaky_relu uses fixed negative slope 0.01')
    parser.add_argument('--feature-normalization',choices=('none','standard'),default='none',
                        help='Training-only latest/goal per-column standardization; latest_goal_mlp only')
    parser.add_argument("--wire-localization", action="store_true",
                        help="Crop goal and history around the localized wire before DINOv2 preprocessing")
    parser.add_argument("--wire-detector", choices=("heuristic", "nnunet"), default="heuristic",
                        help="Wire detector used to place the preprocessing crop")
    parser.add_argument("--nnunet-model", type=Path, default=None,
                        help="Dataset 503 trainer folder with fold checkpoints")
    parser.add_argument("--nnunet-splits", type=Path, default=None,
                        help="splits_final.json; defaults to the model folder")
    for name in IMAGE_FILTERS:
        parser.add_argument("--" + name.replace("_", "-"), action="store_true",
                            help=f"Apply the {name.replace('_', ' ')} full-frame filter before DINOv2 preprocessing")
    parser.add_argument("--extraction-batch-size", type=int, default=32,
                        help="Cases per feature-extraction batch (wire crop, filters, resize and encoder)")
    parser.add_argument("--benchmark", action="store_true", help="Also time raw-case preparation + encoder + head")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score every validation-selected checkpoint once on the test partition; "
                             "with --benchmark, time each trained head on up to 16 test cases")
    args = parser.parse_args(argv)
    if args.feature_normalization == 'standard' and (args.attention_sweep or set(args.models) != {'latest_goal_mlp'}):
        parser.error('Standardization experiment supports latest_goal_mlp only, without attention sweep')
    if not os.environ.get("PSCRATCH") or args.data_dir is None:
        parser.error("Run on Perlmutter with PSCRATCH and DATA_DIR set")
    scratch = Path(os.environ["PSCRATCH"]).resolve()
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    if any(scratch not in p.parents for p in (args.data_dir, args.output_dir)):
        parser.error("Data/output must be beneath personal PSCRATCH")
    if args.output_dir == args.data_dir or args.data_dir in args.output_dir.parents:
        parser.error("Keep output outside dataset")
    if args.output_dir.exists():
        parser.error("Output exists; use a new run directory")
    if (min(args.epochs, args.patience, args.batch_size, args.extraction_batch_size) < 1 or not np.isfinite(args.lr)
            or args.lr <= 0 or not np.isfinite(args.weight_decay) or args.weight_decay < 0
            or (args.classifier_width is not None and args.classifier_width <= 0)
            or not 0 <= args.dropout < 1 or args.width <= 0 or args.width % 4):
        parser.error("Invalid model/training settings")
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Models/seeds must be unique")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use an allocated compute node")
    from guidewire.data.dataset import GuidewireDataset
    from guidewire.data.preprocessing import DINOv2Preprocessor
    datasets = {p: GuidewireDataset(args.data_dir, split_position=args.split_position, partition=p)
                for p in ("train", "validation", "test")}
    check_partitions(datasets)
    if args.encoder == "resnet18":
        from guidewire.encoders.cnn import FrameEncoder
        encoder = FrameEncoder().to(args.device).eval()
        backbone, feature_dim = encoder.backbone, 512
    else:
        from guidewire.encoders.vit import DINOv2Encoder
        encoder = DINOv2Encoder(device=args.device)
        backbone, feature_dim = encoder.backbone, 384
    backbone.requires_grad_(False)
    snapshot = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}
    args.output_dir.mkdir(parents=True, mode=0o700)
    write_json(args.output_dir / "status.json", {"status": "extracting"})
    image_filters = tuple(name for name in IMAGE_FILTERS if getattr(args, name))
    if args.wire_detector == "nnunet" and not args.wire_localization:
        parser.error("--wire-detector nnunet needs --wire-localization")
    preprocessor = DINOv2Preprocessor(wire_localization=args.wire_localization, image_filters=image_filters,
                                      filter_device=args.device, wire_detector=args.wire_detector)
    if preprocessor.needs_static_mask:
        preprocessor.fit_static_mask(datasets["train"])
    if args.wire_detector == "nnunet":
        if args.nnunet_model is None:
            parser.error("--nnunet-model is required for --wire-detector nnunet")
        from guidewire.pipeline.nnunet_infer import (
            case_stem, latest_masks_for_cases, load_splits, map_segmenter_cases, resolve_model_folder,
        )
        scratch = Path(os.environ["PSCRATCH"]).resolve()
        model_folder = resolve_model_folder(args.nnunet_model.resolve())
        if scratch not in model_folder.parents and model_folder != scratch:
            parser.error("--nnunet-model must be beneath personal PSCRATCH")
        split_path = (args.nnunet_splits or model_folder).resolve()
        if scratch not in split_path.parents and split_path != scratch:
            parser.error("--nnunet-splits must be beneath personal PSCRATCH")
        splits = load_splits(split_path)
        case_episodes, missing_cases = map_segmenter_cases(datasets["train"], splits)
        if missing_cases:
            parser.error("Segmenter split case IDs were not found in the steering training partition")
        mask_cache = args.output_dir / "nnunet_masks"
        latest_masks = {}
        for partition in ("train", "validation", "test") if args.evaluate_test else ("train", "validation"):
            cases = [datasets[partition][index] for index in range(len(datasets[partition]))]
            latest_masks.update(latest_masks_for_cases(
                cases, model_folder, splits, case_episodes, mask_cache / partition,
                preprocessor.static_mask,
            ))
        preprocessor.wire_mask_provider = (
            lambda _history, case_id: latest_masks[case_stem(case_id)]
        )
    start = time.perf_counter()
    static_controls = not args.attention_sweep and set(args.models) <= {'latest_goal_mlp','goal_metadata_mlp','latest_mlp'}
    include_latest = set(args.models) != {'goal_metadata_mlp'}
    model_history = 'all' if not static_controls else 'latest' if include_latest else 'none'
    def extract(dataset):
        return collect_images(dataset,preprocessor,encoder,args.encoder,model_history,
                              batch_size=args.extraction_batch_size)
    _, train_features = extract(datasets['train'])
    _, val_features = extract(datasets['validation'])
    test_features = extract(datasets['test'])[1] if args.evaluate_test else None
    extraction_seconds = time.perf_counter() - start
    train = tensors(train_features[args.encoder], args.device)
    validation = tensors(val_features[args.encoder], args.device)
    scale = metadata_scale(train[2])
    train = (train[0], train[1], train[2] / scale, train[3])
    validation = (validation[0], validation[1], validation[2] / scale, validation[3])
    test = timed_positions = timed_cases = None
    if args.evaluate_test:
        test = tensors(test_features[args.encoder], args.device)
        test = (test[0], test[1], test[2] / scale, test[3])
        if args.benchmark:
            # Evenly spaced test cases, decoded once; partition order matches the extracted rows.
            timed_positions = np.linspace(0, len(test[3]) - 1, min(16, len(test[3])), dtype=int)
            timed_cases = [datasets['test'][int(position)] for position in timed_positions]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(feature_dim=feature_dim, extraction_visual_roles=(('goal + latest' if include_latest else 'goal only')
                                                                if static_controls else 'goal + six history images'),
                  feature_normalization_fit_cases=len(train[3]) if args.feature_normalization == 'standard' else None,
                  feature_normalization_constant_threshold=1e-6 if args.feature_normalization == 'standard' else None,
                  metadata_scaling="train-only population std; no centering",
                  metadata_scale=scale.cpu().tolist(),
                  preparation=(("RGB nnU-Net wire-localized 512 crop -> 518 bicubic mean padding"
                                if args.wire_detector == "nnunet" else
                                "RGB wire-localized 512 crop -> 518 bicubic mean padding")
                               if args.wire_localization or args.wire_detector == "nnunet"
                               else "RGB full-view 518 bicubic mean padding")
                              + "".join(" + " + name for name in image_filters),
                  encoder_weights="ResNet18_Weights.DEFAULT" if args.encoder == "resnet18" else "vit_small_patch14_dinov2.lvd142m")
    source_dir = Path(__file__).resolve().parents[2]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source_dir, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=source_dir, capture_output=True, text=True)
    import importlib.metadata
    versions = {}
    for package in ("numpy", "scikit-learn", "Pillow", "torchvision", "timm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    purpose = ("validation-selected checkpoints, each scored once on the test partition" if args.evaluate_test
               else "development validation; no test predictions")
    report = {"format_version": 2, "purpose": purpose, "config": config,
              "git_commit": git.stdout.strip(), "git_dirty": bool(dirty.stdout.strip()),
              "python": platform.python_version(), "torch": torch.__version__,
              "versions": versions,
              "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
              "partition_counts": {p: len(d) for p, d in datasets.items()},
              "source_hashes": {p: hashlib.sha256((source_dir / p).read_bytes()).hexdigest()
                                for p in ("guidewire/temporal/models.py", "guidewire/temporal/evaluation.py", "guidewire/evaluation/probes.py",
                                          "guidewire/encoders/cnn.py", "guidewire/encoders/vit.py", "guidewire/data/preprocessing.py",
                                          "guidewire/data/wire_localization.py", "guidewire/data/dataset.py",
                                          "guidewire/data/batch_preparation.py", "guidewire/data/pillow_resize.py",
                                          *(f"guidewire/data/image_filters/{name}.py" for name in image_filters))},
              "extraction_seconds": extraction_seconds, "results": {}}
    predictions = {k: val_features[args.encoder][k].tolist() for k in ("case_id", "episode", "row_index", "y")}
    predictions["advance_probabilities"] = {}
    test_predictions = None
    if test is not None:
        test_predictions = {k: test_features[args.encoder][k].tolist() for k in ("case_id", "episode", "row_index", "y")}
        test_predictions["advance_probabilities"] = {}
    majority = int(train[3].float().mean() > .5)
    report["results"]["majority"] = {"validation": metrics(validation[3].cpu().numpy(),
                                                                   np.full(len(validation[3]), majority))}
    variants = experiment_variants(args)
    report["variants"] = variants
    for variant in variants:
        kind = variant["kind"]
        for seed in args.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if args.device == "cuda":
                torch.cuda.manual_seed_all(seed)
            head = FeatureHead(kind, feature_dim, variant["width"], args.dropout,
                               position_embeddings=variant["position_embeddings"],
                               classifier_width=variant["classifier_width"],
                               classifier_activation=args.classifier_activation,
                               feature_normalization=args.feature_normalization).to(args.device)
            if args.feature_normalization == 'standard':
                head.fit_feature_normalization(train[0],train[1])
            checkpoint_config = dict(config, width=variant["width"],
                                     classifier_width=variant["classifier_width"],
                                     position_embeddings=variant["position_embeddings"])
            result = fit(head, train, validation, epochs=args.epochs, patience=args.patience,
                         batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay, seed=seed,
                         epoch_callback=lambda history: write_json(
                             args.output_dir / (variant["name"] + "-seed" + str(seed) + "-history.json"), history),
                         final_checkpoint_callback=lambda state, epoch: torch.save(
                             {"head_state": state, "config": checkpoint_config, "kind": kind,
                              "seed": seed, "checkpoint_role": "final", "checkpoint_epoch": epoch},
                             args.output_dir / (variant["name"] + "-seed" + str(seed) + "-final.pt")))
            val_p = probabilities(head, validation)
            result.update(variant=variant, train=assess(head, train),
                          validation=assess(head, validation),
                          validation_balanced_accuracy_95pct=episode_interval(
                              validation[3].cpu().numpy(), val_p, val_features[args.encoder]["episode"]),
                          trainable_parameters=sum(p.numel() for p in head.parameters()))
            key = variant["name"] + ":seed=" + str(seed)
            result['feature_roles'] = ('latest image + goal; no metadata' if kind == 'latest_goal_mlp' else
                                       'goal + six chronological depth/time pairs' if kind == 'goal_metadata_mlp' else
                                       'latest + goal + six depth/time pairs' if kind == 'latest_mlp' else
                                       'history + goal + six depth/time pairs')
            if test is not None:
                test_p = probabilities(head, test)
                result.update(test=assess(head, test),
                              test_balanced_accuracy_95pct=episode_interval(
                                  test[3].cpu().numpy(), test_p, test_features[args.encoder]["episode"]))
                test_predictions["advance_probabilities"][key] = test_p.tolist()
            if args.benchmark and timed_cases is not None:
                latency = benchmark_cases(timed_cases, preprocessor, encoder, head, scale, args.device)
                expected = test_p[timed_positions] >= .5
                latency["decisions_matching_scored_predictions"] = int(
                    sum(action == want for action, want in zip(latency.pop("case_actions"), expected)))
                if args.wire_detector == "nnunet":
                    latency["scope"] += "; nnU-Net masks were predicted before timing and are excluded"
                result["latency"] = latency
            elif args.benchmark:
                if kind in ('latest_goal_mlp','goal_metadata_mlp','latest_mlp') and not args.wire_localization:
                    dataset = datasets['train']
                    row = dataset.indices[0]
                    record = dataset.records[row]
                    case = dict(goal=dataset._read_image(record['paths'][0],row),
                                history=[] if kind=='goal_metadata_mlp' else [dataset._read_image(record['paths'][-1],row)],
                                depth_relative_mm=record['depth_relative_mm'],history_offsets_s=record['history_offsets_s'])
                else:
                    case = datasets['train'][0]
                result["latency"] = benchmark(case, preprocessor,
                                               encoder, head, scale, args.device)
            report["results"][key] = result
            predictions["advance_probabilities"][key] = val_p.tolist()
            torch.save({"head_state": head.state_dict(), "config": checkpoint_config, "kind": kind,
                        "seed": seed, "best_epoch": result["best_epoch"],
                        "checkpoint_role": "selected", "checkpoint_epoch": result["best_epoch"]},
                       args.output_dir / (variant["name"] + "-seed" + str(seed) + ".pt"))
            write_json(args.output_dir / "metrics.json", report)
            write_json(args.output_dir / "validation_predictions.private.json", predictions)
            if test_predictions is not None:
                write_json(args.output_dir / "test_predictions.private.json", test_predictions)
            write_learning_reports(args.output_dir,report['results'])
            print(key, "validation BA", result["validation"]["balanced_accuracy"],
                  *(("test BA", result["test"]["balanced_accuracy"]) if "test" in result else ()), flush=True)
    if backbone.training or any(p.requires_grad or p.grad is not None for p in backbone.parameters()) or any(
            not torch.equal(v.detach().cpu(), snapshot[k]) for k, v in backbone.state_dict().items()):
        raise RuntimeError("Frozen encoder changed")
    report["encoder_unchanged"] = True
    write_json(args.output_dir / "metrics.json", report)
    if test is None:
        lines = ["# Development comparison", "", "Validation-selected; not final test results.", "",
                 "| Model/seed | Train BA | Validation BA | Retract recall | Advance recall | Parameters |",
                 "|---|---:|---:|---:|---:|---:|"]
    else:
        lines = ["# Test comparison", "", "Checkpoints selected on validation, then scored once on test. "
                 "Recalls are test recalls.", "",
                 "| Model/seed | Train BA | Validation BA | Test BA | Test accuracy | Retract recall | Advance recall "
                 "| Median ms | p95 ms | Parameters |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, r in report["results"].items():
        v = r["validation"]
        train_ba = "{:.3f}".format(r["train"]["balanced_accuracy"]) if "train" in r else "—"
        if test is None:
            lines.append("| {} | {} | {:.3f} | {:.3f} | {:.3f} | {} |".format(
                key, train_ba, v["balanced_accuracy"], v["retract_recall"], v["advance_recall"], r.get("trainable_parameters", 0)))
            continue
        t = r.get("test")
        total = r.get("latency", {}).get("milliseconds", {}).get("total")
        lines.append("| {} | {} | {:.3f} | {} | {} | {} | {} | {} | {} | {} |".format(
            key, train_ba, v["balanced_accuracy"],
            *(("{:.3f}".format(t[name]) if t else "—")
              for name in ("balanced_accuracy", "accuracy", "retract_recall", "advance_recall")),
            *(("{:.1f}".format(total[name]) if total else "—") for name in ("median", "p95")),
            r.get("trainable_parameters", 0)))
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(args.output_dir / "status.json", {"status": "completed"})


if __name__ == "__main__":
    main()
