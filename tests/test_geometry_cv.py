import unittest

import numpy as np

from guidewire.pipeline.geometry_cv import episode_folds, majority, paired_interval


class GeometryCrossValidationTests(unittest.TestCase):
    def test_episodes_are_scored_once_and_never_used_to_select_their_checkpoint(self):
        episodes = np.repeat(np.arange(25), 4)
        labels = np.tile([0, 1, 0, 1], 25)
        folds = episode_folds(labels, episodes)
        np.testing.assert_array_equal(
            np.sort(np.concatenate([score for _, _, score in folds])),
            np.arange(len(labels)),
        )
        for fit, select, score in folds:
            self.assertEqual(len(np.unique(np.concatenate([fit, select, score]))), len(labels))
            groups = [set(episodes[subset]) for subset in (fit, select, score)]
            self.assertTrue(groups[0].isdisjoint(groups[1] | groups[2]))
            self.assertTrue(groups[1].isdisjoint(groups[2]))

    def test_paired_gain_uses_the_same_episodes_and_vote_threshold(self):
        episodes = np.repeat(np.arange(5), 2)
        labels = np.tile([0, 1], 5)
        baseline = majority(np.tile([0.1, 0.5, 0.7], (len(labels), 1)))
        np.testing.assert_array_equal(baseline, np.ones(len(labels), dtype=bool))
        interval = paired_interval(labels, episodes, baseline, labels)
        self.assertEqual(interval, {"interval": [0.5, 0.5], "valid_resamples": 2000})


if __name__ == "__main__":
    unittest.main()
