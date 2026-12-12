"""Bounded split-0 development training. Real artifacts stay on Perlmutter.

Fresh initialization only. Checkpoints support evaluation, not training resume.
"""

from guidewire.vit_policy._provenance import source_hashes
from guidewire.data.crop_review import CropReview, PREVIEW_SIZE
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from guidewire.vit_policy.vit_gru_debug import freeze_and_snapshot, verify_frozen, supervise, training_inputs

# Preserve the completed AdamW recipe by default; comparisons use explicit CLI flags.
CONFIG = dict(model="gru", architecture="late_goal", seed=0, hidden_size=64, batch_size=32, lr=0.001,
              optimizer="AdamW", weight_decay=0.01, max_epochs=100,
              max_updates=900, patience=20, head_seconds=120,
              extraction_seconds=300, overall_seconds=600,
              split_position=0, image_chunk_size=1)
OUTPUT_BYTES = 20 * 1024 * 1024


def resolve_config(config, **overrides):
    """Resolve actual settings without permitting larger operational budgets."""
    # Checkpoints/configurations predating architecture selection used late fusion.
    resolved = dict(model="gru", architecture="late_goal")
    resolved.update(config)
    resolved.update({key: value for key, value in overrides.items() if value is not None})
    if resolved['architecture'] not in ('late_goal', 'early_goal'):
        raise ValueError('Unsupported architecture')
    if resolved['model'] not in ('gru', 'static_latest_goal_metadata', 'static_grid_goal_metadata'):
        raise ValueError('Unsupported model')
    if resolved['model'] != 'gru' and resolved['architecture'] != 'late_goal':
        raise ValueError('GRU architecture selection is unavailable for the static model')
    crop_size = resolved.get('goal_crop_size')
    if crop_size is not None:
        if resolved['model'] != 'static_latest_goal_metadata':
            raise ValueError('Goal cropping is available only for static_latest_goal_metadata')
        if type(crop_size) is not int or crop_size <= 0 or crop_size % 32:
            raise ValueError('Goal crop size must be a positive multiple of 32')
    if resolved['optimizer'] not in ('Adam', 'AdamW'):
        raise ValueError('Unsupported optimizer')
    for key in ('lr', 'weight_decay', 'head_seconds', 'extraction_seconds', 'overall_seconds'):
        value = resolved[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Invalid ' + key)
    if resolved['lr'] <= 0 or resolved['weight_decay'] < 0:
        raise ValueError('Invalid learning rate or weight decay')
    for key, ceiling in (('max_epochs', 100), ('max_updates', 900), ('patience', 20),
                         ('batch_size', 32)):
        if type(resolved[key]) is not int or not 1 <= resolved[key] <= ceiling:
            raise ValueError('Invalid or excessive ' + key)
    for key, ceiling in (('head_seconds', 120), ('extraction_seconds', 300),
                         ('overall_seconds', 600)):
        if not 0 < resolved[key] <= ceiling:
            raise ValueError('Invalid or excessive ' + key)
    if type(resolved['seed']) is not int or not 0 <= resolved['seed'] < 2**32:
        raise ValueError('Invalid seed')
    for key, expected in (('hidden_size', 64), ('split_position', 0), ('image_chunk_size', 1)):
        if type(resolved[key]) is not int or resolved[key] != expected:
            raise ValueError('Unsupported ' + key)
    return resolved


def selected_config(model='gru', architecture='late_goal', optimizer=None, weight_decay=None,
                    *, goal_crop_size=None):
    """Static comparison uses the baseline Adam recipe; GRU defaults stay intact."""
    static = model in ('static_latest_goal_metadata', 'static_grid_goal_metadata')
    return resolve_config(CONFIG, model=model, architecture=architecture, goal_crop_size=goal_crop_size,
                          optimizer=optimizer if optimizer is not None else ('Adam' if static else CONFIG['optimizer']),
                          weight_decay=weight_decay if weight_decay is not None else (0.0 if static else CONFIG['weight_decay']))


def make_head(config):
    if config.get('model', 'gru') == 'gru':
        from guidewire.vit_policy.vit_gru import ViTGRUHead
        return ViTGRUHead(config.get('architecture', 'late_goal'))
    if config['model'] == 'static_latest_goal_metadata' and config.get('architecture', 'late_goal') == 'late_goal':
        from guidewire.vit_policy.vit_static import ViTStaticHead
        return ViTStaticHead()
    if config['model'] == 'static_grid_goal_metadata' and config.get('architecture', 'late_goal') == 'late_goal':
        from guidewire.vit_policy.vit_grid import ViTGridHead
        return ViTGridHead()
    raise ValueError('Unsupported model/architecture')


def head_description(head):
    static = getattr(head, 'model', 'gru') != 'gru'
    grid = getattr(head, 'model', 'gru') == 'static_grid_goal_metadata'
    return dict(model=getattr(head, 'model', 'gru'),
                head_type=type(head).__name__,
                trainable_parameters=sum(p.numel() for p in head.parameters() if p.requires_grad),
                feature_roles=(['latest_grid16x384', 'goal_grid16x384', 'six_chronological_depth_time_pairs12']
                               if grid else ['latest_image384', 'goal384', 'six_chronological_depth_time_pairs12']
                               if static else ['six_chronological_image384_depth_time_steps', 'goal384']),
                visual_history_frames=1 if static else 6,
                spatial_grid=([4, 4] if grid else None),
                regional_projection_width=(16 if grid else None))


def save_bytes(directory, name, data, limit=OUTPUT_BYTES):
    """Count old files plus temporary replacement against the storage cap."""
    directory = Path(directory)
    used = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
    if used + len(data) > limit:
        raise RuntimeError('Output storage limit reached')
    temporary = directory / (name + '.tmp')
    with temporary.open('xb') as handle:
        handle.write(data)
    temporary.replace(directory / name)


def save_json(directory, name, value):
    save_bytes(directory, name, (json.dumps(value, indent=2, allow_nan=False)+'\n').encode())


def validation_inputs(dataset, scales):
    import torch
    rows, labels = [], []
    for index in dataset.indices:
        record = dataset.records[index]
        depth, offsets = record['depth_relative_mm'], record['history_offsets_s']
        if len(depth) != 6 or len(offsets) != 6:
            raise ValueError('Expected six metadata steps')
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in depth + offsets):
            raise ValueError('Nonfinite metadata')
        if depth[-1] != 0 or offsets[-1] != 0 or any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError('Invalid relative metadata order/endpoints')
        if type(record['label']) is not int or record['label'] not in (0, 1):
            raise ValueError('Invalid label')
        rows.append(list(zip(depth, offsets)))
        labels.append(record['label'])
    # Reuse the training scales: validation must never choose its own scales.
    metadata = (torch.tensor(rows, dtype=torch.float64) / scales).float()
    if not torch.isfinite(metadata).all():
        raise ValueError('Nonfinite scaled metadata')
    return metadata, torch.tensor(labels, dtype=torch.long)


def check_partitions(train, validation):
    if train.partition != 'train' or validation.partition != 'validation':
        raise ValueError('Only training and validation allowed')
    if train.split_position != 0 or validation.split_position != 0:
        raise ValueError('Only split position 0 allowed')
    if not 0 < len(train) <= 267 or not 0 < len(validation) <= 80:
        raise ValueError('Partition case budget exceeded or empty')
    for dataset in (train, validation):
        if len(set(dataset.indices)) != len(dataset):
            raise ValueError('Duplicate partition rows')
    if set(train.indices) & set(validation.indices):
        raise ValueError('Overlapping partition rows')
    episodes = [{d.records[i]['episode'] for i in d.indices} for d in (train, validation)]
    if episodes[0] & episodes[1]:
        raise ValueError('Overlapping partition episodes')


def _prepared_static_cases(dataset, prepare, goal_crop_size):
    from guidewire.data.preprocessing import goal_crop

    def prepare_case(index):
        decode_start = time.perf_counter()
        goal, latest, goal_xy = dataset.read_goal_and_latest(index)
        prepare_start = time.perf_counter()
        if goal_crop_size is not None:
            if goal.size != latest.size:
                raise ValueError('Goal and latest images must have identical dimensions for a shared crop')
            goal, geometry = goal_crop(goal, goal_xy, goal_crop_size, mode='RGB', keep_in_frame=True)
            latest = latest.crop(geometry['crop_box_ltrb'])
        goal = prepare.prepare_image(goal)['tensor']
        latest = prepare.prepare_image(latest)['tensor']
        return goal, latest, prepare_start - decode_start, time.perf_counter() - prepare_start

    # Limit decoded images and prepared tensors to a pair of cases at a time.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for first in range(0, len(dataset), 2):
            indices = range(first, min(first + 2, len(dataset)))
            yield from pool.map(prepare_case, indices)


def extract(datasets, prepare, encoder, *, seconds=300, clock=time.monotonic, model='gru',
            goal_crop_size=None, timings=None):
    import torch

    if model not in ('gru', 'static_latest_goal_metadata', 'static_grid_goal_metadata'):
        raise ValueError('Unsupported extraction model')
    start = clock()
    result = []
    if sum(map(len, datasets)) > 347:
        raise ValueError('Extraction case budget exceeded')
    decode_seconds = prepare_seconds = encode_seconds = 0.0
    for dataset in datasets:
        histories, goals = [], []
        cases = (closing(_prepared_static_cases(dataset, prepare, goal_crop_size))
                 if model == 'static_latest_goal_metadata' else nullcontext())
        with cases as prepared_cases:
            for index in range(len(dataset)):
                if clock() - start >= seconds:
                    raise TimeoutError('extraction_time_limit')
                if model == 'static_latest_goal_metadata':
                    goal, latest, decode_elapsed, prepare_elapsed = next(prepared_cases)
                    encode_start = time.perf_counter()
                    feature = encoder.encode_latest(goal, latest, image_chunk_size=1)
                    decode_seconds += decode_elapsed
                    prepare_seconds += prepare_elapsed
                elif model == 'gru':
                    case = dataset[index]
                    prepared = prepare.prepare_case(case)
                    feature = encoder.encode(prepared['goal'], prepared['history'], image_chunk_size=1)
                else:
                    case = dataset[index]
                    goal = prepare.prepare_image(case['goal'])['tensor']
                    latest = prepare.prepare_image(case['history'][-1])['tensor']
                    feature = encoder.encode_latest_grid(goal, latest, image_chunk_size=1)
                # Encoder inference tensors cannot be saved for backward by the head.
                # Clone outside inference mode; retain vectors/compact grids on CPU.
                histories.append(feature['history_features'].detach().cpu().clone())
                goals.append(feature['goal_features'].detach().cpu().clone())
                if model == 'static_latest_goal_metadata':
                    encode_seconds += time.perf_counter() - encode_start
                if clock() - start >= seconds:
                    raise TimeoutError('extraction_time_limit')
        result.append((torch.stack(histories), torch.stack(goals)))
    if timings is not None and model == 'static_latest_goal_metadata':
        # Worker durations overlap. The caller reports wall time as extraction_seconds.
        timings.update(decode_seconds=decode_seconds, prepare_seconds=prepare_seconds,
                       encode_and_transfer_seconds=encode_seconds)
    return result


def metrics(logits, labels):
    import torch
    from torch.nn import functional as F
    if logits.shape != (len(labels), 2) or not torch.isfinite(logits).all():
        raise ValueError('Invalid/nonfinite scores')
    if labels.dtype != torch.long or set(labels.tolist()) != {0, 1}:
        raise ValueError('Both integer label classes required')
    # Match static evaluation: exact score ties predict ADVANCE.
    predicted = (logits[:, 1] >= logits[:, 0]).long()
    counts = torch.bincount(labels * 2 + predicted, minlength=4).reshape(2, 2)
    recalls = counts.diag().double() / counts.sum(1)
    return dict(loss=F.cross_entropy(logits, labels).item(),
                accuracy=(predicted == labels).float().mean().item(),
                balanced_accuracy=recalls.mean().item(),
                retract_recall=recalls[0].item(), advance_recall=recalls[1].item(),
                confusion_matrix=counts.tolist(), n=len(labels))


def evaluate(head, data):
    import torch
    # Evaluation measures performance without computing gradients or changing weights.
    was_training = head.training
    head.eval()
    try:
        with torch.no_grad():
            logits = head(*data[:3])
            return metrics(logits, data[3]), logits.detach().clone()
    finally:
        head.train(was_training)


def save_checkpoint(directory, name, head, context, epoch, updates, scores):
    import torch
    config = dict(context['config'])
    if config.get('architecture', head.architecture) != head.architecture:
        raise ValueError('Checkpoint architecture does not match head')
    if config.get('model', 'gru') != getattr(head, 'model', 'gru'):
        raise ValueError('Checkpoint model does not match head')
    config['architecture'] = head.architecture
    config['model'] = getattr(head, 'model', 'gru')
    context = dict(context, config=config, head=head_description(head))
    buffer = io.BytesIO()
    torch.save(dict(format_version=1, state_dict={k: v.detach().cpu() for k, v in head.state_dict().items()},
                    context=context, epoch=epoch, updates=updates, validation=scores), buffer)
    save_bytes(directory, name, buffer.getvalue())


def load_checkpoint(path, device='cpu'):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['format_version'] != 1 or checkpoint['context']['config']['hidden_size'] != 64:
        raise ValueError('Unsupported checkpoint configuration')
    scales = torch.tensor(checkpoint['context']['metadata_scale_depth_time'])
    if scales.shape != (2,) or not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Invalid checkpoint scales')
    head = make_head(checkpoint['context']['config']).to(device)
    head.load_state_dict(checkpoint['state_dict'], strict=True)
    if any(not torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError('Nonfinite checkpoint weights')
    head.eval()
    return head, checkpoint


def train_fresh(train, validation, directory, context, *, max_epochs=None,
                max_updates=None, seconds=None, patience=None, clock=time.monotonic):
    import torch
    from torch.nn import functional as F
    config = resolve_config(context['config'], max_epochs=max_epochs,
                            max_updates=max_updates, head_seconds=seconds, patience=patience)
    # Save the resolved values, including reduced test/work limits, not stale defaults.
    context = dict(context, config=config)
    max_epochs, max_updates = config['max_epochs'], config['max_updates']
    seconds, patience = config['head_seconds'], config['patience']
    # Fresh initialization; the frozen encoder is not part of this optimizer.
    torch.manual_seed(config['seed'])
    head = make_head(config).to(train[0].device)
    optimizer_class = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW}[config['optimizer']]
    optimizer = optimizer_class(head.parameters(), lr=config['lr'],
                                weight_decay=config['weight_decay'])
    generator = torch.Generator().manual_seed(config['seed'])
    start = clock()
    initial, _ = evaluate(head, train)
    evaluate(head, validation)  # Validate labels and tensor contracts before updates.
    best, stale, updates = -1.0, 0, 0
    history, best_logits = [], None
    stop = 'max_epochs'
    # One epoch visits every training case once, in a newly shuffled order.
    # Each data tuple is (history features, goal features, scaled metadata, labels).
    for epoch in range(1, max_epochs + 1):
        complete = True
        head.train()
        # Keep the smaller last batch: 267 cases give eight batches of 32 and one of 11.
        for batch in torch.randperm(len(train[3]), generator=generator).split(config['batch_size']):
            if clock() - start >= seconds or updates >= max_updates:
                stop = 'head_time_limit' if clock() - start >= seconds else 'max_updates'
                complete = False
                break
            batch = batch.to(train[0].device)
            # Clear the previous batch's gradients, then score this batch.
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(*(x[batch] for x in train[:3])), train[3][batch])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            # Backward computes how each learned weight contributed to the error.
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
                raise RuntimeError('Invalid training gradients')
            # Update only selected head weights; AdamW applies decoupled weight decay.
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in head.parameters()):
                raise RuntimeError('Nonfinite head weights')
            updates += 1
        if not complete or clock() - start >= seconds:
            if complete:
                stop = 'head_time_limit'
            break
        # Measure both partitions at the SAME weights after a complete epoch.
        # Validation is used for selection only; it never enters optimizer.step().
        train_scores, _ = evaluate(head, train)
        val_scores, logits = evaluate(head, validation)
        entry = dict(epoch=epoch, updates=updates, train=train_scores, validation=val_scores)
        history.append(entry)
        save_checkpoint(directory, 'latest.pt', head, context, epoch, updates, val_scores)
        # Strict improvement keeps the earlier checkpoint on equal scores.
        # stale counts complete epochs since the last improvement.
        if val_scores['balanced_accuracy'] > best:
            best, stale, best_logits = val_scores['balanced_accuracy'], 0, logits.cpu()
            save_checkpoint(directory, 'best.pt', head, context, epoch, updates, val_scores)
        else:
            stale += 1
        save_json(directory, 'history.json', history)
        if stale >= patience:
            stop = 'early_stopping'
            break
        if updates >= max_updates:
            stop = 'max_updates'
            break
    result = dict(status='completed' if history else 'incomplete', stop_reason=stop,
                  updates=updates, completed_epochs=len(history), initial_train=initial,
                  head_seconds=clock()-start, reload_verified=False)
    if history:
        # Reconstruct a separate model from disk and check its predictions.
        # This tests evaluation reload, not interrupted-training resumption.
        restored, checkpoint = load_checkpoint(Path(directory)/'best.pt', train[0].device)
        scores, logits = evaluate(restored, validation)
        if not torch.allclose(logits.cpu(), best_logits, rtol=1e-6, atol=1e-7):
            raise RuntimeError('Checkpoint predictions changed after reload')
        result.update(best_epoch=checkpoint['epoch'], best_validation=scores, reload_verified=True)
    return result


def run_worker(args):
    import torch
    import importlib.metadata
    from guidewire.data.dataset import GuidewireDataset
    from guidewire.data.preprocessing import CHECKPOINT, DINOv2Preprocessor
    from guidewire.encoders.vit import DINOv2Encoder
    torch.set_num_threads(2)
    config = selected_config(args.model, args.architecture, args.optimizer, args.weight_decay,
                             goal_crop_size=args.goal_crop_size)
    # Only train/validation are instantiated; test images remain reserved.
    train = GuidewireDataset(args.data_dir, split_position=config['split_position'], partition='train')
    validation = GuidewireDataset(args.data_dir, split_position=config['split_position'], partition='validation')
    check_partitions(train, validation)
    if (len(train), len(validation)) != (267, 80):
        raise ValueError('Real split-0 counts must be 267/80')
    review_context = {}
    if args.crop_review is not None:
        review = CropReview(args.crop_review, args.data_dir)
        review_options = dict(include_screened=args.include_screened, apply_crop=not args.review_full_frame)
        train, train_counts = review.partition(train, **review_options)
        validation, validation_counts = review.partition(validation, **review_options)
        coverage = {'train': train_counts, 'validation': validation_counts}
        print('Crop review coverage:', json.dumps(coverage), flush=True)
        review_context = {'crop_review_sha256': review.digest, 'crop_review_coverage': coverage,
                          'crop_review_include_screened': args.include_screened,
                          'crop_review_view': 'full_frame' if args.review_full_frame else 'crop'}
        if not all(group['approved'][action] + group.get('screened', {}).get(action, 0) > 0
                   for group in coverage.values() for action in ('RETRACT', 'ADVANCE')):
            raise ValueError('Selected crops must include both classes in training and validation')
    # Learn unit-conversion scales from training metadata only.
    metadata, labels, scales = training_inputs(train)
    val_metadata, val_labels = validation_inputs(validation, scales)
    if set(labels.tolist()) != {0, 1} or set(val_labels.tolist()) != {0, 1}:
        raise ValueError('Both classes required in each development partition')
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    # Frozen pretrained ViT does the expensive image work once.
    # Later epochs reuse its outputs rather than encoding the images again.
    encoder = DINOv2Encoder(device=device)
    snapshot = freeze_and_snapshot(encoder.backbone)
    crop_size = config.get('goal_crop_size')
    timings = {}
    start = time.monotonic()
    prepare = DINOv2Preprocessor(size=PREVIEW_SIZE) if review_context else DINOv2Preprocessor()
    features = extract((train, validation), prepare, encoder,
                       seconds=config['extraction_seconds'], model=config['model'],
                       goal_crop_size=crop_size, timings=timings)
    extraction_seconds = time.monotonic()-start
    verify_frozen(encoder.backbone, snapshot)
    preparation = 'Existing full-view 518-square DINOv2Preprocessor; no augmentation'
    source_files = ['vit_gru_train.py', 'vit_gru.py', 'vit_static.py', 'vit_grid.py', 'vit_gru_debug.py',
                    'vit.py', 'preprocessing.py', 'dataset.py']
    if crop_size is not None:
        preparation = f'Shared {crop_size}-square in-frame RGB goal crop, then 518-square DINOv2Preprocessor; no augmentation'
    if review_context:
        if not args.review_full_frame:
            preparation = f'Selected shared logo-free crop, then {PREVIEW_SIZE}-square DINOv2Preprocessor; no augmentation'
        source_files.append('crop_review.py')
    context = dict(config=config, head=head_description(make_head(config)), checkpoint=CHECKPOINT,
                   preparation=preparation,
                   metadata_scale_depth_time=scales.tolist(), metadata_scaling='training population std; no centering',
                   train_rows=list(train.indices), validation_rows=list(validation.indices),
                   code_sha256=source_hashes(source_files),
                   git_commit=subprocess.run(['git','rev-parse','HEAD'], cwd=Path(__file__).parent,
                                             capture_output=True, text=True).stdout.strip(),
                   git_dirty=bool(subprocess.run(['git','status','--porcelain'], cwd=Path(__file__).parent,
                                                 capture_output=True, text=True).stdout.strip()),
                   versions={name: importlib.metadata.version(name) for name in ('torch','timm','Pillow')},
                   **review_context)
    save_json(args.output_dir, 'run_context.json', context)
    data = [tuple(x.to(device) for x in (*feature, meta, target))
            for feature, meta, target in zip(features, (metadata,val_metadata), (labels,val_labels))]
    result = train_fresh(*data, args.output_dir, context)
    verify_frozen(encoder.backbone, snapshot)
    result.update(encoder_unchanged=True, extraction_seconds=extraction_seconds,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
    if timings:
        result['extraction_stages_seconds'] = timings
    result.update(review_context)
    save_json(args.output_dir, 'summary.json', result)
    return 0 if result['status']=='completed' else 2


def main(argv=None):
    config = resolve_config(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=os.environ.get('DATA_DIR'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--model', choices=('gru', 'static_latest_goal_metadata', 'static_grid_goal_metadata'), default='gru',
                        help='GRU (default), static image summaries, or static 4x4 patch grids; both static models retain all movement metadata')
    parser.add_argument('--architecture', choices=('late_goal', 'early_goal'),
                        default=config['architecture'], help='Goal at classifier only, or also at every GRU step')
    parser.add_argument('--optimizer', choices=('Adam', 'AdamW'), default=None, help='Default: AdamW for GRU; Adam for static')
    parser.add_argument('--weight-decay', type=float, default=None, help='Default: 0.01 for GRU; 0 for static')
    parser.add_argument('--goal-crop-size', type=int,
                        help='In-frame RGB crop size in native pixels for static_latest_goal_metadata (default: full view)')
    parser.add_argument('--crop-review', type=Path,
                        help='Train the static model on approved logo-free crops in this review manifest')
    parser.add_argument('--include-screened', action='store_true',
                        help='Also use automatically screened crops without a manual decision')
    parser.add_argument('--review-full-frame', action='store_true',
                        help='Use the manifest-selected rows with original full-frame images')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        config = selected_config(args.model, args.architecture, args.optimizer, args.weight_decay,
                                 goal_crop_size=args.goal_crop_size)
    except ValueError as error:
        parser.error(str(error))
    if args.crop_review is not None and (args.model != 'static_latest_goal_metadata' or args.goal_crop_size is not None):
        parser.error('--crop-review requires static_latest_goal_metadata and cannot combine with --goal-crop-size')
    if args.include_screened and args.crop_review is None:
        parser.error('--include-screened requires --crop-review')
    if args.review_full_frame and args.crop_review is None:
        parser.error('--review-full-frame requires --crop-review')
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('PSCRATCH') or args.data_dir is None:
        parser.error('Use an allocated Perlmutter compute node with PSCRATCH and DATA_DIR set')
    scratch = Path(os.environ['PSCRATCH']).resolve()
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    if any(scratch not in p.parents for p in (args.data_dir,args.output_dir)):
        parser.error('Data/output must be beneath PSCRATCH')
    if args.output_dir == args.data_dir or args.data_dir in args.output_dir.parents:
        parser.error('Output must be outside dataset')
    if not args.data_dir.is_dir():
        parser.error('Missing dataset directory')
    if args.crop_review is not None:
        args.crop_review = args.crop_review.resolve()
        if scratch not in args.crop_review.parents or not args.crop_review.is_file():
            parser.error('Crop review must be an existing manifest beneath PSCRATCH')
    if args.worker:
        return run_worker(args)
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    args.output_dir.mkdir(parents=True, mode=0o700)
    start = time.monotonic()
    # Parent process can stop the worker even if a native call/download hangs.
    # This terminates the worker, NOT the Slurm allocation; release that separately.
    command = [sys.executable, '-B', '-m', 'guidewire.vit_policy.vit_gru_train', '--worker',
               '--data-dir', str(args.data_dir), '--output-dir', str(args.output_dir),
               '--device', args.device, '--model', config['model'],
               '--architecture', config['architecture'], '--optimizer', config['optimizer'],
               '--weight-decay', str(config['weight_decay'])]
    if args.goal_crop_size is not None:
        command.extend(['--goal-crop-size', str(args.goal_crop_size)])
    if args.crop_review is not None:
        command.extend(['--crop-review', str(args.crop_review)])
    if args.include_screened:
        command.append('--include-screened')
    if args.review_full_frame:
        command.append('--review-full-frame')
    code, timeout = supervise(command, seconds=config['overall_seconds'])
    path = args.output_dir/'summary.json'
    result = json.loads(path.read_text()) if path.exists() else {}
    if timeout or code:
        result['status'] = 'overall_time_limit' if timeout else 'worker_failed'
    result.update(process_seconds=time.monotonic()-start, process_exit_code=code,
                  overall_limit_reached=timeout)
    save_json(args.output_dir, 'summary.json', result)
    print('Status: {}. Private results remain in output directory.'.format(result['status']))
    return code


if __name__ == '__main__':
    sys.exit(main())
