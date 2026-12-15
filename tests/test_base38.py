"""Run the documented Base38 command on synthetic cases and reload its checkpoint."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from guidewire.pipeline.evaluate import make_head
from guidewire.pipeline.features import GEOMETRY_NAMES, METADATA_NAMES


class Base38Tests(unittest.TestCase):
    def test_validation_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(118)
            records = []
            for i in range(6):
                paths = [f"{i}-{frame}.png" for frame in range(7)]
                for path in paths:
                    Image.fromarray(rng.integers(100, 180, (150, 176), dtype=np.uint8)).save(root / path)
                records.append(dict(case_id=str(i), episode=str(i), paths=paths, clean_paths=paths,
                                    goal_xy=[80, 60], depth_relative_mm=[-5, -4, -3, -2, -1, 0],
                                    history_offsets_s=[-10, -8, -6, -4, -2, 0], label=i % 2))
            (root / "cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
            (root / "splits.json").write_text(json.dumps([
                dict(fold=0, train=[0, 1, 2, 3], validation=[4, 5], test=[])]))
            env = dict(os.environ, PSCRATCH=directory, DATA_DIR=directory, DEVICE="cpu",
                       PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                       OMP_NUM_THREADS="1")
            script = Path(__file__).resolve().parents[1] / "scripts/base38.sh"
            subprocess.run(["bash", str(script), "0"], env=env, check=True)
            run, = root.glob("base38-split0-*")
            results = run / "results"
            report = json.loads((results / "metrics.json").read_text())
            name = "heuristic_geometry_metadata"
            self.assertEqual(list(report["arms"]), [name])
            arm = report["arms"][name]
            self.assertEqual(arm["features"], list(GEOMETRY_NAMES + METADATA_NAMES))
            self.assertEqual(arm["seeds"], [0, 1, 2])
            self.assertEqual(report["timing"][name]["cached_prediction_mismatches"], 0)
            head = make_head(0, 38).eval()
            head.load_state_dict(torch.load(results / "base38.pt", weights_only=True, map_location="cpu"))
            with np.load(run / "cache/heuristic_validation_v2.npz") as cache:
                metadata = [row["depth_relative_mm"] + row["history_offsets_s"] for row in records[4:]]
                inputs = np.column_stack((cache["geometry"], metadata))
            with torch.no_grad():
                predicted = head(torch.tensor(inputs, dtype=torch.float32)).softmax(-1)[:, 1]
            np.testing.assert_allclose(predicted.numpy(), np.load(results / "base38-validation-probability.npy"),
                                       atol=1e-6)
