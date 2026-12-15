"""Train and compare wire-vessel transformer arms on the geometry cache.

Real data stays on Perlmutter. Reads ``train.pt`` and ``validation.pt`` from
``guidewire.geometry.extract``. Each arm trains with several seeds using the
shared ``temporal.evaluation.fit`` loop (class-weighted loss, checkpoint
selected by validation balanced accuracy). With ``--evaluate-test`` the
selected checkpoint of every arm and seed is also scored once on ``test.pt``
(extracted with ``--with-test``); test never influences training or selection.
Reports hold aggregate metrics only and go to a new private directory.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from guidewire.evaluation.probes import fit_probe, metrics
from guidewire.geometry.descriptors import CHANNELS
from guidewire.geometry.model import (
    ARMS, BIASES, FRAME_SETS, SERIES_MODES, SIZES, build_model, model_config, save_checkpoint,
    series_features,
)
from guidewire.temporal.evaluation import assess, fit


PROBES = {"series_probe": "full", "metadata_probe": "metadata"}
CUSTOM = "custom"
# Flags that define the custom arm; giving any of them selects it.
CUSTOM_FLAGS = ("visual", "geometry", "bias", "frames", "series", "channels", "drop_channels")


def load(path, device):
    """(inputs..., labels) for ``WireVesselTransformer`` from one cache file."""
    cache = torch.load(path, map_location="cpu", weights_only=True)
    return (cache["visual"].to(device), cache["geometry"].float().to(device),
            cache["pair"].float().to(device), cache["positions"].long().to(device),
            cache["series"].float().to(device), cache["label"].long().to(device))


def shuffled_frames(data, seed):
    """The same cases with f1-f6 permuted per case; the goal frame stays first."""
    visual, geometry, pair, positions, series, labels = data
    generator = torch.Generator().manual_seed(seed)
    order = torch.stack([torch.randperm(6, generator=generator) for _ in labels]).to(labels.device)
    cases = torch.arange(len(labels), device=labels.device)[:, None]
    frames = torch.cat((torch.zeros_like(order[:, :1]), order + 1), 1)
    return (visual[cases, frames], geometry[cases, frames], pair, positions,
            series[cases, order], labels)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_probe(name, train, validation, test=None):
    """Logistic regression on series features; C chosen on validation like the static probes."""
    mode = PROBES[name]
    train_x = series_features(train[4].cpu(), mode).numpy()
    val_x = series_features(validation[4].cpu(), mode).numpy()
    train_y, val_y = train[-1].cpu().numpy(), validation[-1].cpu().numpy()
    model, trials = fit_probe(train_x, train_y, val_x, val_y)
    report = {"features": train_x.shape[1], "trials": trials,
              "train": metrics(train_y, model.predict_proba(train_x)[:, 1]),
              "validation": metrics(val_y, model.predict_proba(val_x)[:, 1])}
    if test is not None:
        test_x = series_features(test[4].cpu(), mode).numpy()
        report["test"] = metrics(test[-1].cpu().numpy(), model.predict_proba(test_x)[:, 1])
    return report


def run_arm(config, train, validation, *, seed, training, checkpoint=None, test=None):
    """One seed of one ``model_config``: fitted model metrics plus the frame-shuffle control.

    With ``checkpoint`` (a path), the selected weights are saved with their config.
    With ``test``, the selected weights are also scored on it.
    """
    torch.manual_seed(seed)
    model = build_model(config).to(train[-1].device)
    model.fit_normalization(train[1], train[4])
    result = fit(model, train, validation, seed=seed, **training)
    if checkpoint is not None:
        save_checkpoint(checkpoint, model, config, seed=seed)
    report = {
        "seed": seed, "parameters": parameter_count(model),
        "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
        "training_seconds": result["training_seconds"],
        "train": assess(model, train), "validation": assess(model, validation),
    }
    if test is not None:
        report["test"] = assess(model, test)
    if config["frames"] == "all":
        shuffled = assess(model, shuffled_frames(validation, seed))
        report["validation_frame_shuffle"] = shuffled
        report["frame_shuffle_ba_delta"] = (shuffled["balanced_accuracy"]
                                            - report["validation"]["balanced_accuracy"])
    return report


def mean_sd(values):
    values = list(values)
    return statistics.fmean(values), statistics.pstdev(values) if len(values) > 1 else 0.0


def summary_lines(results):
    lines = ["# Wire-vessel geometry arms", "",
             "Validation metrics; transformer arms are mean ± population sd over seeds.",
             "Shuffle Δ is the balanced-accuracy change with f1-f6 permuted per case.", "",
             "| Arm | Params | Val BA | Retract recall | Advance recall | ROC AUC | Shuffle Δ | Train BA |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        if name in PROBES:
            v = result["validation"]
            lines.append("| {} | {} features | {:.3f} | {:.3f} | {:.3f} | {:.3f} | - | {:.3f} |".format(
                name, result["features"], v["balanced_accuracy"], v["retract_recall"],
                v["advance_recall"], v["roc_auc"], result["train"]["balanced_accuracy"]))
            continue
        runs = result["seeds"]

        def cell(key, part="validation"):
            return "{:.3f} ± {:.3f}".format(*mean_sd(run[part][key] for run in runs))

        shuffle = ("{:+.3f}".format(mean_sd(run["frame_shuffle_ba_delta"] for run in runs)[0])
                   if "frame_shuffle_ba_delta" in runs[0] else "-")
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            name, runs[0]["parameters"], cell("balanced_accuracy"), cell("retract_recall"),
            cell("advance_recall"), cell("roc_auc"), shuffle, cell("balanced_accuracy", "train")))
    if any("test" in result or "test" in result.get("seeds", [{}])[0] for result in results.values()):
        lines += test_lines(results)
    return lines


def test_lines(results):
    """Held-out test metrics of each arm's validation-selected checkpoints."""
    lines = ["", "## Held-out test", "",
             "Each seed's checkpoint was selected on validation; test was scored once.", "",
             "| Arm | Test acc | Test BA | Retract recall | Advance recall | ROC AUC |",
             "|---|---:|---:|---:|---:|---:|"]
    keys = ("accuracy", "balanced_accuracy", "retract_recall", "advance_recall", "roc_auc")
    for name, result in results.items():
        if name in PROBES:
            cells = ["{:.3f}".format(result["test"][key]) for key in keys]
        else:
            cells = ["{:.3f} ± {:.3f}".format(*mean_sd(run["test"][key] for run in result["seeds"]))
                     for key in keys]
        lines.append("| {} | {} |".format(name, " | ".join(cells)))
    return lines


def describe(config):
    """One-line summary of a model configuration."""
    channels = ("all {}".format(len(CHANNELS)) if tuple(config["channels"]) == CHANNELS
                else ",".join(config["channels"]))
    return ("visual={visual} geometry={geometry} bias={bias} frames={frames} series={series} "
            "width={width} heads={heads} layers={layers} dropout={dropout} channels=".format(**config)
            + channels)


def arm_listing():
    lines = ["Preset arms (python -m guidewire.geometry train --arms NAME ...):"]
    lines += ["  {:<17} {}".format(name, describe(model_config(name))) for name in ARMS]
    lines += ["Probes: " + ", ".join(PROBES),
              "Custom: --arms custom, or any component flag; starts from --base (default hybrid_vessel).",
              "Geometry channels: " + ", ".join(CHANNELS)]
    return lines


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  --arms hybrid_vessel geometry          two presets\n"
               "  --no-visual --bias euclidean           custom arm from hybrid_vessel\n"
               "  --base geometry --drop-channels goal_geodesic --name no_goal_field\n"
               "  --list-arms                            show presets and channels")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--list-arms", action="store_true", help="Print preset arms and exit")
    parser.add_argument("--arms", nargs="+", default=None, choices=list(PROBES) + list(ARMS) + [CUSTOM],
                        help="Default: every probe and preset, or only the custom arm if a "
                             "component flag is given")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="Save each seed's selected weights and config in the output directory")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score each selected checkpoint on test.pt (extract with --with-test)")

    custom = parser.add_argument_group("custom arm components (unset ones come from --base)")
    custom.add_argument("--base", default="hybrid_vessel", choices=list(ARMS))
    custom.add_argument("--name", default=CUSTOM, help="Report name of the custom arm")
    custom.add_argument("--visual", action=argparse.BooleanOptionalAction, default=None,
                        help="DINOv2 patch tokens")
    custom.add_argument("--geometry", action=argparse.BooleanOptionalAction, default=None,
                        help="Geometry descriptor on each token")
    custom.add_argument("--bias", choices=BIASES, help="Spatial attention bias")
    custom.add_argument("--frames", choices=FRAME_SETS, help="all = goal + f1-f6; latest = goal + f6")
    custom.add_argument("--series", choices=SERIES_MODES, help="Per-frame series branch")
    channels = custom.add_mutually_exclusive_group()
    channels.add_argument("--channels", nargs="+", choices=CHANNELS, help="Keep only these channels")
    channels.add_argument("--drop-channels", nargs="+", choices=CHANNELS, help="Remove these channels")

    sizes = parser.add_argument_group("model size (every transformer arm)")
    for key, value in SIZES.items():
        sizes.add_argument("--" + key, type=type(value), default=value)

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--patience", type=int, default=15)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--lr", type=float, default=1e-3)
    training.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def resolve_arms(args, parser):
    """[(report name, probe name or model config)] in run order; errors go through ``parser``."""
    custom_given = any(getattr(args, key) is not None for key in CUSTOM_FLAGS)
    arms = args.arms
    if arms is None:
        arms = [CUSTOM] if custom_given else list(PROBES) + list(ARMS)
    if len(set(arms)) != len(arms):
        parser.error("--arms lists an arm twice")
    if custom_given and CUSTOM not in arms:
        parser.error("component flags define the custom arm; add 'custom' to --arms")
    if args.name in set(PROBES) | set(ARMS):
        parser.error("--name must not repeat a preset or probe name")
    sizes = {key: getattr(args, key) for key in SIZES}
    selected = []
    for arm in arms:
        if arm in PROBES:
            selected.append((arm, arm))
            continue
        try:
            if arm == CUSTOM:
                chosen = args.channels
                if args.drop_channels:
                    chosen = [name for name in CHANNELS if name not in args.drop_channels]
                config = model_config(args.base, visual=args.visual, geometry=args.geometry,
                                      bias=args.bias, frames=args.frames, series=args.series,
                                      channels=chosen, **sizes)
            else:
                config = model_config(arm, **sizes)
            build_model(config)
        except ValueError as error:
            parser.error("{}: {}".format(arm, error))
        selected.append((args.name if arm == CUSTOM else arm, config))
    return selected


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_arms:
        print("\n".join(arm_listing()))
        return
    if args.cache_dir is None or args.output_dir is None:
        parser.error("--cache-dir and --output-dir are required")
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    arms = resolve_arms(args, parser)
    train = load(args.cache_dir / "train.pt", args.device)
    validation = load(args.cache_dir / "validation.pt", args.device)
    test = None
    if args.evaluate_test:
        if not (args.cache_dir / "test.pt").is_file():
            parser.error("--evaluate-test needs test.pt; extract the cache with --with-test")
        test = load(args.cache_dir / "test.pt", args.device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    training = dict(epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                    lr=args.lr, weight_decay=args.weight_decay)
    results, start = {}, time.perf_counter()
    for name, arm in arms:
        if isinstance(arm, str):
            results[name] = run_probe(arm, train, validation, test)
        else:
            print("{}: {}".format(name, describe(arm)), flush=True)
            results[name] = {"config": arm, "seeds": [
                run_arm(arm, train, validation, seed=seed, training=training,
                        checkpoint=(args.output_dir / "{}_seed{}.pt".format(name, seed)
                                    if args.save_checkpoints else None), test=test)
                for seed in range(args.seeds)]}
        print("{} done, {:.0f} s".format(name, time.perf_counter() - start), flush=True)
    report = {"cache_dir": str(args.cache_dir), "training": training,
              "sizes": {key: getattr(args, key) for key in SIZES}, "majority_balanced_accuracy": 0.5,
              "validation_cases": int(len(validation[-1])),
              "validation_advance": int(validation[-1].sum()), "results": results}
    if test is not None:
        report.update(test_cases=int(len(test[-1])), test_advance=int(test[-1].sum()))
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=float) + "\n", encoding="utf-8")
    lines = summary_lines(results)
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
