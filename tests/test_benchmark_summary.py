"""Invented-report checks for the all-model benchmark summary."""

import json
from pathlib import Path
import tempfile
import unittest

from guidewire.evaluation.benchmark_summary import collect, main


def _scores(ba):
    return {"balanced_accuracy": ba, "accuracy": ba + 0.01, "retract_recall": ba - 0.05, "advance_recall": ba + 0.05}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class BenchmarkSummaryTests(unittest.TestCase):
    def _run_root(self, root):
        timing = {"milliseconds_median": 120.0, "milliseconds_p95": 140.0, "cases": 16,
                  "decisions_matching_scored_predictions": 16}
        _write(root / "runs/pipeline/metrics.json", {
            "arms": {"heuristic_crop_geometry": {"validation": _scores(0.70), "test": _scores(0.66),
                                                 "test_balanced_accuracy_mean": 0.64}},
            "geometry_transformer": {"heuristic": {"arms": {"geometry": {
                "validation": _scores(0.65), "test": _scores(0.60), "test_balanced_accuracy_mean": 0.61}}}},
            # The heuristic-pipeline timer reports mismatches rather than matches.
            "timing": {"heuristic_crop_geometry": {"milliseconds_median": 120.0, "milliseconds_p95": 140.0,
                                                   "cases": 16, "cached_prediction_mismatches": 1}},
        })
        _write(root / "runs/votes/strongest-soft/metrics.json", {
            "wire_input": "strongest-soft", "vote": _scores(0.69), "test_vote": _scores(0.62),
            "timing": dict(timing, milliseconds_median=1400.0, decisions_matching_scored_predictions=15)})
        heads = {"config": {"encoder": "dinov2", "wire_localization": True},
                 "results": {"majority": {"validation": _scores(0.5)}}}
        # Seed 1 wins on validation, so its test score is reported even though seed 0 tests higher.
        for seed, (validation, test) in enumerate(((0.55, 0.70), (0.60, 0.58))):
            heads["results"][f"gru:seed={seed}"] = {
                "validation": _scores(validation), "test": _scores(test),
                "latency": {"cases": 16, "decisions_matching_scored_predictions": 16,
                            "milliseconds": {"total": {"median": 50.0 + seed, "p95": 60.0}}}}
        _write(root / "runs/heads-dinov2/wire-crop/metrics.json", heads)
        _write(root / "runs/heads-dinov2/wire-crop/status.json", {"status": "completed"})
        (root / "logs").mkdir()
        (root / "logs/pipeline.status").write_text("0\n")
        (root / "logs/votes.status").write_text("1\n")

    def test_every_runner_is_read_and_seeds_are_chosen_on_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._run_root(root)
            rows, problems = collect(root)
            by_model = {row["model"]: row for row in rows}
            self.assertEqual(set(by_model), {"heuristic_crop_geometry", "heuristic_transformer_geometry",
                                             "geometry_vote_strongest-soft", "dinov2 wire crop gru"})
            gru = by_model["dinov2 wire crop gru"]
            self.assertEqual((gru["validation_ba"], gru["test"]["balanced_accuracy"], gru["median"]), (0.60, 0.58, 51.0))
            self.assertAlmostEqual(gru["mean_test_ba"], 0.64)
            self.assertEqual(by_model["geometry_vote_strongest-soft"]["matching"], "15/16")
            self.assertIsNone(by_model["heuristic_transformer_geometry"]["median"])
            self.assertEqual(by_model["heuristic_crop_geometry"]["matching"], "15/16")
            self.assertEqual(problems, ["votes: exited with status 1; see logs/votes.log"])

            main([str(root)])
            text = (root / "SUMMARY.md").read_text()
            lines = [line for line in text.splitlines() if line.startswith("| ") and "Model" not in line]
            # Sorted by test balanced accuracy, best first.
            self.assertTrue(lines[0].startswith("| heuristic_crop_geometry |"))
            self.assertIn("## Problems", text)


if __name__ == "__main__":
    unittest.main()
