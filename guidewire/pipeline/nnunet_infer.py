"""Dataset 503 nnU-Net inference with the training channel order.

Channel 0 is the newest cleaned grayscale frame. Channel 1 is the black
top-hat response. Checkpoints stay outside Git and are passed as a path.

Prediction runs in this process: the channels are built on the GPU with the
arithmetic ``guidewire.nnunet.export.write_image_channels`` uses for the
training PNGs, and one ``nnUNetPredictor`` per model folder and fold is
loaded once and kept. Its settings are those of
``nnUNetv2_predict_from_modelfolder``'s defaults (sliding windows with step
0.5, Gaussian weighting, mirroring), so the masks match the command's.
"""

import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image
import torch

from guidewire.nnunet.export import fit_static_mask


EXPECTED_CHANNELS = ("cleaned_gray", "tophat_7px")


def resolve_model_folder(path):
    """Accept a trainer folder or a parent that contains one trainer folder."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"nnU-Net model path does not exist: {path}")
    if (path / "dataset.json").is_file() or (path / "fold_0").is_dir():
        return path
    children = [child for child in path.iterdir() if child.is_dir() and child.name.startswith("nnUNetTrainer")]
    if len(children) == 1:
        return children[0]
    raise FileNotFoundError(
        "Expected a Dataset 503 trainer folder with dataset.json and fold_*/checkpoint_best.pth"
    )


def available_folds(model_folder):
    model_folder = Path(model_folder)
    folds = []
    for child in sorted(model_folder.glob("fold_*")):
        if (child / "checkpoint_best.pth").is_file():
            folds.append(int(child.name.split("_", 1)[1]))
    return folds


def read_channel_names(model_folder):
    dataset_json = Path(model_folder) / "dataset.json"
    if not dataset_json.is_file():
        return None
    payload = json.loads(dataset_json.read_text())
    names = payload.get("channel_names") or {}
    return tuple(names[str(i)] for i in range(len(names)))


def check_dataset_503_channels(model_folder):
    names = read_channel_names(model_folder)
    if names is None:
        raise FileNotFoundError(f"dataset.json missing under {model_folder}")
    if names != EXPECTED_CHANNELS:
        raise ValueError(
            "Dataset 503 inputs must be cleaned_gray then tophat_7px; "
            f"checkpoint channel_names are {names}"
        )
    return names


def load_splits(path):
    path = Path(path)
    if path.is_dir():
        candidate = path / "splits_final.json"
        if not candidate.is_file():
            raise FileNotFoundError(f"splits_final.json not found under {path}")
        path = candidate
    return json.loads(path.read_text())


def case_stem(case_id):
    text = str(case_id)
    return text if text.startswith("case_") else f"case_{text}"


def fold_for_episode(episode, splits, case_episodes, available):
    """Return an out-of-fold trainer fold for ``episode``, or None if unseen."""
    episode = str(episode)
    for fold, split in enumerate(splits):
        if fold not in available:
            continue
        val_episodes = {
            str(case_episodes[stem])
            for stem in split.get("val", [])
            if stem in case_episodes
        }
        if episode in val_episodes:
            return fold
    return None


def segmenter_episodes(splits, case_episodes):
    episodes = set()
    for split in splits:
        for stem in list(split.get("train", [])) + list(split.get("val", [])):
            if stem in case_episodes:
                episodes.add(str(case_episodes[stem]))
    return episodes


def map_segmenter_cases(dataset, splits):
    """Map Dataset 503 case stems to steering-train episodes."""
    wanted = set()
    for split in splits:
        wanted.update(split.get("train", []))
        wanted.update(split.get("val", []))
    mapping = {}
    for index in range(len(dataset)):
        case = dataset[index]
        stem = case_stem(case["case_id"])
        if stem in wanted:
            mapping[stem] = str(case["episode"])
    missing = sorted(wanted - set(mapping))
    return mapping, missing


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def dataset_503_inputs(frames, static_mask, device):
    """Float32 numpy [N, 2, 1, H, W] nnU-Net inputs of same-sized Pillow frames.

    Per frame, the 8-bit cleaned gray and the 8-bit black top-hat scaled by
    its 99.9th percentile over unignored pixels, as ``write_image_channels``
    saves them and nnU-Net's natural-image reader loads them back. The
    refill, the filters and the quantile run batched on ``device``.
    """
    from guidewire.data import wire_localization as wire
    from guidewire.data.batch_preparation import scan_frames, worker_pool
    from guidewire.data.image_filters import torch_ops

    with torch.inference_mode(), torch_ops.exact_float32():
        levels, ignore, _ = scan_frames(frames, [static_mask], [(frame, 0) for frame in range(len(frames))],
                                        device, worker_pool())
        table = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0).to(device)
        clean = torch_ops.smooth_fill(table[levels.long()][:, None], ignore)
        response = torch_ops.black_tophat(torch_ops.gaussian(clean, wire.WIRE_BLUR), wire.WIRE_WINDOW)
        response = torch.where(ignore, torch.zeros_like(response), response)
        scales = [max(scale, 1e-6) for scale in torch_ops.masked_quantile(response, ~ignore, 0.999)]
        scale = torch.tensor(scales, dtype=torch.float32, device=device).view(-1, 1, 1, 1)
        channels = torch.cat((clean * 255.0, response / scale * 255.0), 1)
        channels = channels.round().clamp_(0, 255)
    return channels.cpu().numpy()[:, :, None]


_PREDICTORS = {}
_PREDICTORS_LOCK = threading.Lock()


def predictor(model_folder, fold, device):
    """The kept ``nnUNetPredictor`` of one fold's best checkpoint on ``device``."""
    model_folder = resolve_model_folder(model_folder)
    key = (str(model_folder), int(fold), str(device))
    with _PREDICTORS_LOCK:
        if key not in _PREDICTORS:
            checkpoint = model_folder / f"fold_{fold}" / "checkpoint_best.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
            check_dataset_503_channels(model_folder)
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            loaded = nnUNetPredictor(
                tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                perform_everything_on_device=torch.device(device).type == "cuda",
                device=torch.device(device), verbose=False, verbose_preprocessing=False, allow_tqdm=False,
            )
            loaded.initialize_from_trained_model_folder(str(model_folder), use_folds=(int(fold),),
                                                        checkpoint_name="checkpoint_best.pth")
            _PREDICTORS[key] = loaded
        return _PREDICTORS[key]


def predict_masks(frames, model_folder, fold, static_mask, *, device=None):
    """Bool [H, W] wire masks of same-sized Pillow frames from one fold's best checkpoint."""
    device = device or default_device()
    inputs = dataset_503_inputs(list(frames), static_mask, device)
    model = predictor(model_folder, fold, device)
    # The natural-image reader gives 2D images this spacing; segmentations come back [1, H, W].
    return [model.predict_single_npy_array(image, {"spacing": (999, 1, 1)}, None, None, False)[0] > 0
            for image in inputs]


def read_mask(path, shape=None):
    mask = np.asarray(Image.open(path).convert("L")) > 0
    if shape is not None and mask.shape != tuple(shape):
        raise ValueError(f"Mask shape {mask.shape} does not match frame {shape}")
    return mask


def history_stem(case_id, index):
    return f"{case_stem(case_id)}_h{index}"


def latest_masks_for_cases(cases, model_folder, splits, case_episodes, cache_dir, static_mask):
    """Newest-frame nnU-Net masks, using an out-of-fold checkpoint when required.

    Episodes the segmenter never saw use the first available fold. A case whose
    episode was used to train every available fold raises ValueError.
    """
    model_folder = resolve_model_folder(model_folder)
    folds = available_folds(model_folder)
    if not folds:
        raise FileNotFoundError(f"No fold_*/checkpoint_best.pth under {model_folder}")
    seen = segmenter_episodes(splits, case_episodes)
    grouped = {}
    for case in cases:
        fold = fold_for_episode(case["episode"], splits, case_episodes, folds)
        if fold is None:
            if str(case["episode"]) in seen:
                raise ValueError(
                    "No out-of-fold nnU-Net checkpoint for episode " + str(case["episode"])
                )
            fold = folds[0]
        grouped.setdefault(fold, []).append(case)
    masks = {}
    for fold, fold_cases in grouped.items():
        masks.update(cached_or_predict(
            fold_cases, model_folder, fold, cache_dir, static_mask, history=False
        ))
    return masks


def cached_or_predict(cases, model_folder, fold, cache_dir, static_mask, *, history=False):
    """Reuse cached masks; predict only the missing stems for one fold.

    ``history=False`` predicts the newest frame only. ``history=True``
    predicts all six history frames for the geometry-transformer series.
    """
    cache_dir = Path(cache_dir) / f"fold_{fold}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for case in cases:
        if history:
            for index, frame in enumerate(case["history"]):
                jobs.append((case, frame, history_stem(case["case_id"], index)))
        else:
            jobs.append((case, case["history"][-1], case_stem(case["case_id"])))
    missing = [(case, frame, stem) for case, frame, stem in jobs if not (cache_dir / f"{stem}.png").is_file()]
    # Frames go to the predictor in groups of one size, a case's worth at a time.
    for start in range(0, len(missing), 8):
        group = missing[start:start + 8]
        sizes = {}
        for _case, frame, stem in group:
            sizes.setdefault(frame.size, []).append((frame, stem))
        for same in sizes.values():
            masks = predict_masks([frame for frame, _ in same], model_folder, fold, static_mask)
            for (_frame, stem), mask in zip(same, masks):
                # Label values as the command writes them: 0 background, 1 wire.
                Image.fromarray(mask.astype(np.uint8)).save(cache_dir / f"{stem}.png")
    if history:
        masks = {}
        for case in cases:
            masks[case_stem(case["case_id"])] = [
                read_mask(
                    cache_dir / f"{history_stem(case['case_id'], index)}.png",
                    (frame.height, frame.width),
                )
                for index, frame in enumerate(case["history"])
            ]
        return masks
    masks = {}
    for case in cases:
        stem = case_stem(case["case_id"])
        frame = case["history"][-1]
        masks[stem] = read_mask(cache_dir / f"{stem}.png", (frame.height, frame.width))
    return masks
