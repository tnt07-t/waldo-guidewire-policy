"""Build the wire-vessel geometry cache for one split. Real data stays on Perlmutter.

Reads the train and validation partitions; test membership is checked for
leakage, and test images are opened only with ``--with-test``. The static
overlay mask is fitted on train. For each case this saves, at the K selected patch positions, frozen
DINOv2 patch tokens of the unmarked goal frame and f1-f6 (float16), the
geometry descriptors, pairwise distances and per-frame series. Outputs go to
a new private directory; nothing is written into the repository.
"""

import argparse
import json
import os
from pathlib import Path
import time

import torch

from guidewire.data.batch_preparation import prepare_images
from guidewire.data.dataset import GuidewireDataset
from guidewire.data.preprocessing import CHECKPOINT, DINOv2Preprocessor
from guidewire.data.wire_localization import fit_static_mask
from guidewire.evaluation.probes import check_partitions
from guidewire.geometry.descriptors import CHANNELS, SERIES, TOKENS, case_geometry


PARTITIONS = ("train", "validation")


def extract_case(case, prepare, encoder, static_mask, *, tokens=TOKENS, device="cpu"):
    """Cache entries of one raw case; the marked goal image is not used."""
    images = [case["goal_raw"], *case["history"]]
    geometry = case_geometry(images, case["goal_xy"], case["depth_relative_mm"],
                             case["history_offsets_s"], static_mask=static_mask,
                             tokens=tokens, device=device)
    patches = encoder.encode_patches(prepare_images(prepare, images, device=encoder.device))
    positions = torch.from_numpy(geometry["positions"]).to(patches.device)
    return {
        "visual": patches[:, positions].half().cpu(),
        "geometry": torch.from_numpy(geometry["patch"]),
        "pair": torch.from_numpy(geometry["pair"]).half(),
        "positions": torch.from_numpy(geometry["positions"]).long(),
        "series": torch.from_numpy(geometry["series"]),
    }


def extract_partition(dataset, prepare, encoder, static_mask, *, tokens=TOKENS, device="cpu",
                      limit=None, log=print):
    """Stacked cache entries and case identities for one partition, in partition order."""
    count = len(dataset) if limit is None else min(limit, len(dataset))
    entries, identity = [], {"label": [], "episode": [], "case_id": [], "row_index": []}
    start = time.perf_counter()
    for position in range(count):
        case = dataset[position]
        entries.append(extract_case(case, prepare, encoder, static_mask, tokens=tokens, device=device))
        for key in identity:
            identity[key].append(case[key])
        if (position + 1) % 20 == 0 or position + 1 == count:
            log("{} {}/{} cases, {:.0f} s".format(dataset.partition, position + 1, count,
                                                  time.perf_counter() - start))
    cache = {key: torch.stack([entry[key] for entry in entries]) for key in entries[0]}
    cache["label"] = torch.tensor(identity["label"], dtype=torch.long)
    cache["row_index"] = torch.tensor(identity["row_index"], dtype=torch.long)
    cache["episode"], cache["case_id"] = identity["episode"], identity["case_id"]
    return cache


def summarize(cache):
    """Aggregate-only checks that are safe to print."""
    series = cache["series"]
    found = series[..., SERIES.index("wire_found")]
    return {
        "cases": len(cache["label"]),
        "advance": int(cache["label"].sum()),
        "frames_with_wire": float(found.mean()),
        "cases_without_any_wire": int((found.sum(1) == 0).sum()),
        "geometry_finite": bool(torch.isfinite(cache["geometry"]).all()),
        "pair_finite": bool(torch.isfinite(cache["pair"].float()).all()),
        "series_finite": bool(torch.isfinite(series).all()),
        "channel_means": dict(zip(CHANNELS, cache["geometry"].mean((0, 1, 2)).tolist())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--split-position", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New private directory for the cache, e.g. under $PSCRATCH")
    parser.add_argument("--tokens", type=int, default=TOKENS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cases per partition, for a smoke run")
    parser.add_argument("--with-test", action="store_true",
                        help="Also cache the held-out test partition for final scoring")
    args = parser.parse_args(argv)
    if not args.data_dir:
        parser.error("set DATA_DIR or provide --data-dir")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    datasets = {name: GuidewireDataset(args.data_dir, split_position=args.split_position, partition=name)
                for name in ("train", "validation", "test")}
    check_partitions(datasets)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    from guidewire.encoders.vit import DINOv2Encoder

    encoder = DINOv2Encoder(device=args.device)
    prepare = DINOv2Preprocessor()
    static_mask = fit_static_mask(datasets["train"])
    report = {"checkpoint": CHECKPOINT, "split_position": args.split_position, "tokens": args.tokens,
              "limit": args.limit, "channels": CHANNELS, "series": SERIES, "partitions": {}}
    for name in PARTITIONS + (("test",) if args.with_test else ()):
        cache = extract_partition(datasets[name], prepare, encoder, static_mask, tokens=args.tokens,
                                  device=args.device, limit=args.limit)
        cache.update(split_position=args.split_position, partition=name, channels=CHANNELS, series_names=SERIES)
        torch.save(cache, args.output_dir / "{}.pt".format(name))
        report["partitions"][name] = summarize(cache)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "extraction.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
