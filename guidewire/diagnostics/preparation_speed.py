"""Time batched model-input preparation against the image-by-image path.

Usage, on a Perlmutter GPU node:
    python -m guidewire.diagnostics.preparation_speed --split-position 0 --cases 64 \\
        --wire-localization --contrast-vessel-enhancement

Decodes training cases into memory, then prepares them twice: case by case with
``localize_crop_box``, ``filter_images`` and ``prepare_image``, and in batches
with ``prepare_batch``. Prints the wall time per case of each, the speed-up and
whether both give the same crop boxes and tensors. Decoding is timed apart.
Only aggregate numbers are printed and nothing is written.

Both paths share the faster refill and geodesics, so this measures batching
alone. For the change against an older commit, compare ``extraction_seconds``
in the ``metrics.json`` of two ``guidewire.temporal.evaluation`` runs.
"""

import argparse
import os
from pathlib import Path
import time

import torch

from guidewire.data.batch_preparation import MODEL_HISTORY, worker_count
from guidewire.data.preprocessing import IMAGE_FILTERS, STD


def per_image(prepare, case, model_history):
    """One case prepared image by image: model tensors [1+T,3,S,S] and the crop box."""
    history = case["history"]
    box = (prepare.localize_crop_box(history, case["depth_relative_mm"])
           if prepare.wire_localization else None)
    selected = {"all": history, "latest": history[-1:], "none": []}[model_history]
    images = prepare.filter_images([case["goal"], *selected])
    if box is not None:
        images = [image.crop(box) for image in images]
    return torch.stack([prepare.prepare_image(image)["tensor"] for image in images]), box


def batched(prepare, cases, model_history, batch_size):
    """All cases prepared in batches: model tensors [N,1+T,3,S,S] on the filter device and the crop boxes."""
    tensors, boxes = [], []
    for start in range(0, len(cases), batch_size):
        chunk = cases[start:start + batch_size]
        batch = prepare.prepare_batch([case["goal"] for case in chunk], [case["history"] for case in chunk],
                                      model_history=model_history)
        images = batch["goal"][:, None]
        if batch["history"] is not None:
            images = torch.cat([images, batch["history"]], dim=1)
        tensors.append(images)
        boxes += batch["crop_boxes"] or [None] * len(chunk)
    return torch.cat(tensors), boxes


def compare(prepare, cases, model_history, batch_size):
    """Seconds per case of both paths and how their outputs differ."""
    device = torch.device(prepare.filter_device)

    def timed(run):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return result, (time.perf_counter() - start) / len(cases)

    def one_by_one():
        prepared = [per_image(prepare, case, model_history) for case in cases]
        # The encoder reads the tensors on the device, so the transfer belongs to this path.
        return torch.stack([tensors for tensors, _ in prepared]).to(device), [box for _, box in prepared]

    # The first calls pay one-time costs (CUDA start-up, kernels, worker threads).
    per_image(prepare, cases[0], model_history)
    batched(prepare, cases[:1], model_history, batch_size)
    (expected, expected_boxes), image_seconds = timed(one_by_one)
    (actual, boxes), batch_seconds = timed(lambda: batched(prepare, cases, model_history, batch_size))
    difference = (actual - expected).abs()
    return {
        "image_seconds": image_seconds,
        "batch_seconds": batch_seconds,
        "equal_boxes": sum(tuple(a) == tuple(b) for a, b in zip(boxes, expected_boxes) if a is not None),
        "identical": bool(torch.equal(actual, expected)),
        # One 8-bit level of the least stretched channel, in normalized units.
        "max_levels": float(difference.max()) * 255 * min(STD),
        "differing_share": float((difference > 0).float().mean()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("DATA_DIR"))
    parser.add_argument("--split-position", type=int, required=True)
    parser.add_argument("--cases", type=int, default=64, help="Training cases to prepare")
    parser.add_argument("--batch-size", type=int, default=32, help="Cases per prepare_batch call")
    parser.add_argument("--model-history", choices=MODEL_HISTORY, default="latest",
                        help="History frames that become model inputs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wire-localization", action="store_true")
    for name in IMAGE_FILTERS:
        parser.add_argument("--" + name.replace("_", "-"), action="store_true")
    args = parser.parse_args(argv)
    if args.data_dir is None:
        parser.error("Set DATA_DIR or pass --data-dir")
    if min(args.cases, args.batch_size) < 1:
        parser.error("--cases and --batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use an allocated compute node")
    from guidewire.data.dataset import GuidewireDataset
    from guidewire.data.preprocessing import DINOv2Preprocessor
    dataset = GuidewireDataset(args.data_dir, split_position=args.split_position, partition="train")
    image_filters = tuple(name for name in IMAGE_FILTERS if getattr(args, name))
    prepare = DINOv2Preprocessor(wire_localization=args.wire_localization, image_filters=image_filters,
                                 filter_device=args.device)
    if prepare.needs_static_mask:
        prepare.fit_static_mask(dataset)
    count = min(args.cases, len(dataset))
    start = time.perf_counter()
    cases = [dataset[index] for index in range(count)]
    decode_seconds = (time.perf_counter() - start) / count
    result = compare(prepare, cases, args.model_history, args.batch_size)

    steps = ["wire crop"] * args.wire_localization + list(image_filters) or ["full view"]
    print("{} training cases, {} ({}), {} worker threads".format(
        count, args.device, torch.cuda.get_device_name() if args.device == "cuda" else "no GPU", worker_count()))
    print("preparation: {}; model history: {}".format(" + ".join(steps), args.model_history))
    print("decode, one thread (not in the times below): {:8.1f} ms/case".format(decode_seconds * 1000))
    print("image by image:                              {:8.1f} ms/case".format(result["image_seconds"] * 1000))
    print("prepare_batch, {:3d} cases per batch:           {:8.1f} ms/case  ({:.1f}x)".format(
        args.batch_size, result["batch_seconds"] * 1000, result["image_seconds"] / result["batch_seconds"]))
    if args.wire_localization:
        print("equal crop boxes: {}/{}".format(result["equal_boxes"], count))
    if result["identical"]:
        print("model tensors: identical")
    else:
        print("model tensors: largest difference {:.2f} of 255 levels; {:.4%} of values differ".format(
            result["max_levels"], result["differing_share"]))


if __name__ == "__main__":
    main()
