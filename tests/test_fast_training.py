"""The sync-free and batched seed trainers against temporal.fit, on invented features."""

import unittest

import numpy as np
import torch

from guidewire.pipeline import evaluate


def invented(n, dim, seed, device="cpu", shift=1.5):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    x = rng.normal(size=(n, dim)).astype(np.float32)
    x[:, 0] += shift * y  # Learnable, but not instantly separable by default.
    return (torch.from_numpy(x).to(device), torch.from_numpy(y).long().to(device))


class FastTrainingTests(unittest.TestCase):
    def check_identical(self, device, feature_dim, dim):
        train, validation = invented(150, dim, 0, device), invented(70, dim, 1, device)
        runs = {impl: evaluate.fit_arm(train, validation, feature_dim=feature_dim, seed=3, epochs=12,
                                       patience=4, device=device, impl=impl)
                for impl in ("reference", "fast")}
        reference, fast = runs["reference"], runs["fast"]
        self.assertEqual(reference["best_epoch"], fast["best_epoch"])
        self.assertEqual(reference["epochs_run"], fast["epochs_run"])
        self.assertEqual(reference["validation"], fast["validation"])
        np.testing.assert_array_equal(reference["validation_probability"], fast["validation_probability"])
        state, other = reference["head"].state_dict(), fast["head"].state_dict()
        self.assertEqual(list(state), list(other))
        for key in state:
            self.assertTrue(torch.equal(state[key], other[key]), key)

    def test_fast_fit_is_bitwise_identical_on_cpu(self):
        self.check_identical("cpu", 0, 9)
        self.check_identical("cpu", 4, 14)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fast_fit_is_bitwise_identical_on_cuda(self):
        self.check_identical("cuda", 0, 40)
        self.check_identical("cuda", 16, 60)

    def test_non_finite_inputs_still_fail(self):
        train, validation = invented(40, 5, 0), invented(20, 5, 1)
        train[0][3, 2] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Non-finite"):
            evaluate.fit_arm(train, validation, feature_dim=0, seed=0, epochs=2, patience=1,
                             device="cpu", impl="fast")

    def test_validation_needs_both_classes(self):
        train, validation = invented(40, 5, 0), invented(20, 5, 1)
        validation = (validation[0], torch.zeros_like(validation[1]))
        with self.assertRaisesRegex(ValueError, "Both classes"):
            evaluate.fit_arm(train, validation, feature_dim=0, seed=0, epochs=2, patience=1,
                             device="cpu", impl="fast")

    def test_batched_seeds_keep_each_seed_and_its_checkpoint(self):
        train, validation = invented(64, 6, 0), invented(30, 6, 1)
        seeds = [0, 1, 2]
        heads = [evaluate._seeded_head(train, 0, seed, "cpu") for seed in seeds]
        initial = [{k: v.clone() for k, v in head.state_dict().items()} for head in heads]
        # A vanishing step leaves every weight unchanged, so each head must get its own seed's slice back.
        results = evaluate._fit_batched(heads, seeds, train, validation, epochs=5, patience=2, lr=1e-30)
        for head, before, result in zip(heads, initial, results):
            self.assertEqual(result, {"best_epoch": 1, "epochs_run": 3})
            for key, value in head.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]), key)
            self.assertFalse(head.training)
        fresh = evaluate._seeded_head(train, 0, 1, "cpu")
        self.assertTrue(torch.equal(fresh[0].weight, initial[1]["0.weight"]))

    def test_batched_seeds_learn(self):
        train, validation = invented(400, 6, 0, shift=4.0), invented(200, 6, 1, shift=4.0)
        seeds = [0, 1, 2]
        heads = [evaluate._seeded_head(train, 0, seed, "cpu") for seed in seeds]
        results = evaluate._fit_batched(heads, seeds, train, validation, epochs=30, patience=10)
        for head, result in zip(heads, results):
            run = evaluate._seed_run(head, 0, result, train, validation)
            self.assertGreater(run["validation"]["balanced_accuracy"], 0.9)
            self.assertLessEqual(result["best_epoch"], result["epochs_run"])


if __name__ == "__main__":
    unittest.main()
