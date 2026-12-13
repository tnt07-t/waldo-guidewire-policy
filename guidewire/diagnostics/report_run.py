"""Print validation accuracy and latency from a temporal evaluation run directory.

Usage: python3 -B guidewire/diagnostics/report_run.py RUN_DIR
Reads only metrics.json written by guidewire/temporal/evaluation.py.
"""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    report = json.loads((args.run_dir / "metrics.json").read_text(encoding="utf-8"))
    for key, result in report["results"].items():
        validation = result["validation"]
        print(key)
        print("  validation balanced accuracy: {:.4f}".format(validation["balanced_accuracy"]))
        print("  retract recall: {:.4f}  advance recall: {:.4f}".format(
            validation["retract_recall"], validation["advance_recall"]))
        print("  95% interval:", result.get("validation_balanced_accuracy_95pct"))
        latency = result.get("latency")
        if latency is None:
            print("  latency: not recorded (run with --benchmark)")
            continue
        for stage, stats in latency["milliseconds"].items():
            print("  latency {:<13} median {:.2f} ms  p95 {:.2f} ms".format(
                stage, stats["median"], stats["p95"]))
        print("  peak CUDA bytes:", latency["peak_cuda_allocated_bytes"])


if __name__ == "__main__":
    main()
