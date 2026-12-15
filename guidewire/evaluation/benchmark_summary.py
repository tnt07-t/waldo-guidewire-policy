"""One table of test accuracy and decision latency over a ``scripts/benchmark_all`` run.

Usage:
    python -m guidewire.evaluation.benchmark_summary RUN_ROOT

Reads the ``metrics.json`` of every finished run under ``RUN_ROOT`` and writes
``RUN_ROOT/SUMMARY.md``. Every model is reported at the seed with the best
validation balanced accuracy (the three-seed votes report the vote), so test
scores never choose between seeds. Missing or unfinished runs are listed,
not skipped silently. Only aggregate numbers are read and written.
"""

import argparse
import json
from pathlib import Path

import numpy as np


COLUMNS = ("Model", "Runner", "Val BA", "Mean test BA", "Test BA", "Test accuracy", "Retract recall",
           "Advance recall", "Median ms", "p95 ms", "Timed decisions matching")


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _matching(timing):
    """How many timed decisions equal the scored predictions, as "matched/timed"."""
    if not timing or "cases" not in timing:
        return None
    if "decisions_matching_scored_predictions" in timing:
        return "{}/{}".format(timing["decisions_matching_scored_predictions"], timing["cases"])
    if "cached_prediction_mismatches" in timing:
        # The heuristic-pipeline timer counts the decisions that differ instead.
        return "{}/{}".format(timing["cases"] - timing["cached_prediction_mismatches"], timing["cases"])
    return None


def _row(model, runner, validation_ba, test_scores, mean_test_ba, median, p95, matching):
    return {"model": model, "runner": runner, "validation_ba": validation_ba, "mean_test_ba": mean_test_ba,
            "test": test_scores, "median": median, "p95": p95, "matching": matching}


def pipeline_rows(report, runner):
    """Crop and crop + geometry heads, then the geometry-transformer arms, of ``guidewire.pipeline``."""
    timing = report.get("timing") or {}
    arms = list(report["arms"].items())
    for detector, block in (report.get("geometry_transformer") or {}).items():
        arms += [(f"{detector}_transformer_{name}", arm) for name, arm in block["arms"].items()]
    rows = []
    for name, arm in arms:
        time = timing.get(name) or {}
        rows.append(_row(name, runner, arm["validation"]["balanced_accuracy"], arm.get("test"),
                         arm.get("test_balanced_accuracy_mean"), time.get("milliseconds_median"),
                         time.get("milliseconds_p95"), _matching(time)))
    return rows


def vote_rows(report, runner):
    """The three-seed geometry vote of ``guidewire.pipeline.geometry_vote``."""
    timing = report.get("timing") or {}
    test = report.get("test_vote")
    return [_row(f"geometry_vote_{report['wire_input']}", runner, report["vote"]["balanced_accuracy"], test,
                 None, timing.get("milliseconds_median"), timing.get("milliseconds_p95"), _matching(timing))]


def head_rows(report, runner):
    """The frozen-encoder heads of ``guidewire.temporal.evaluation``, one row per variant."""
    config = report["config"]
    view = "wire crop" if config.get("wire_localization") else "full frame"
    by_variant = {}
    for key, result in report["results"].items():
        if ":seed=" in key:
            by_variant.setdefault(key.split(":seed=")[0], []).append(result)
    rows = []
    for variant, results in by_variant.items():
        best = max(results, key=lambda result: result["validation"]["balanced_accuracy"])
        tests = [result["test"]["balanced_accuracy"] for result in results if "test" in result]
        total = (best.get("latency") or {}).get("milliseconds", {}).get("total", {})
        rows.append(_row(f"{config['encoder']} {view} {variant}", runner,
                         best["validation"]["balanced_accuracy"], best.get("test"),
                         float(np.mean(tests)) if tests else None, total.get("median"), total.get("p95"),
                         _matching(best.get("latency"))))
    return rows


def collect(root):
    """``(rows, problems)`` over every run directory under ``root``."""
    root = Path(root)
    rows, problems = [], []
    for metrics in sorted(root.glob("runs/**/metrics.json")):
        report = _load(metrics)
        runner = str(metrics.parent.relative_to(root / "runs"))
        if report is None:
            problems.append(f"{runner}: metrics.json is unreadable")
            continue
        try:
            if "arms" in report:
                rows += pipeline_rows(report, runner)
            elif "wire_input" in report:
                rows += vote_rows(report, runner)
            elif "results" in report:
                if _load(metrics.parent / "status.json") != {"status": "completed"}:
                    problems.append(f"{runner}: did not complete; rows are from the seeds that finished")
                rows += head_rows(report, runner)
            else:
                problems.append(f"{runner}: unknown report format")
        except KeyError as error:
            problems.append(f"{runner}: missing {error}")
    for log in sorted(root.glob("logs/*.status")):
        status = log.read_text().strip()
        if status != "0":
            problems.append(f"{log.stem}: exited with status {status}; see logs/{log.stem}.log")
    return rows, problems


def _cell(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def summary(rows, problems):
    lines = ["# All-model benchmark", "",
             "Each model is the seed with the best validation balanced accuracy, scored once on the test partition. "
             "Votes report the three-seed vote. Mean test BA averages every seed. "
             "Latency is batch-one from decoded frames to a decision, on test cases, with the run pinned "
             "to the CPUs nearest its GPU while the other three runs share the node.", "",
             "| " + " | ".join(COLUMNS) + " |", "|---|---|" + "---:|" * (len(COLUMNS) - 2)]
    for row in sorted(rows, key=lambda row: -(row["test"] or {}).get("balanced_accuracy", -1.0)):
        test = row["test"] or {}
        lines.append("| " + " | ".join([
            row["model"], row["runner"], _cell(row["validation_ba"]), _cell(row["mean_test_ba"]),
            _cell(test.get("balanced_accuracy")), _cell(test.get("accuracy")),
            _cell(test.get("retract_recall")), _cell(test.get("advance_recall")),
            _cell(row["median"], 1), _cell(row["p95"], 1), row["matching"] or "—",
        ]) + " |")
    if problems:
        lines += ["", "## Problems", ""] + [f"- {problem}" for problem in problems]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="RUN_ROOT of scripts/benchmark_all/run.sh")
    args = parser.parse_args(argv)
    rows, problems = collect(args.root)
    text = "\n".join(summary(rows, problems)) + "\n"
    (args.root / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
