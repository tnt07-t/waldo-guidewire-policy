"""Decisions and crop pixels shared by preview and training, with invented inputs."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from guidewire.data.crop_review import CropReview, NATIVE_SIZE, check_box
from guidewire.data.dataset import GuidewireDataset
from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.vit_policy.vit_gru_train import _prepared_static_cases, main


class CropReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name)
        self.root = self.scratch / 'data'
        self.root.mkdir()
        self.path = self.scratch / 'review.json'
        self.box = (100, 100, 868, 868)
        self.goal = Image.new('RGB', NATIVE_SIZE)
        self.latest = Image.new('RGB', NATIVE_SIZE)
        ImageDraw.Draw(self.goal).ellipse((398, 398, 402, 402), fill='red')
        ImageDraw.Draw(self.latest).line((210, 190, 420, 250), fill='white', width=3)
        self.goal.save(self.root / 'goal.png')
        self.latest.save(self.root / 'latest.png')
        rows = [{'paths': ['goal.png'] + ['latest.png'] * 6, 'goal_xy': [400, 400], 'label': i % 2}
                for i in range(5)]
        (self.root / 'cases.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        (self.root / 'splits.json').write_text(json.dumps([{'fold': 0, 'train': [3, 0, 1], 'validation': [2, 4]}]))
        self.train = GuidewireDataset(self.root, split_position=0, partition='train')
        self.validation = GuidewireDataset(self.root, split_position=0, partition='validation')

    def test_exclusions_counts_and_exact_training_pixels(self):
        review = CropReview(self.path, self.root)
        review.save(self.train, {0: None, 1: self.box})
        review.save(self.validation, {0: self.box})
        reread = CropReview(self.path, self.root)
        train, counts = reread.partition(self.train)
        validation, _ = reread.partition(self.validation)
        self.assertEqual(train.indices, (0,))
        self.assertEqual(validation.indices, (2,))
        self.assertEqual(counts, {'approved': {'RETRACT': 1, 'ADVANCE': 0},
                                  'excluded': {'RETRACT': 0, 'ADVANCE': 1},
                                  'pending': {'RETRACT': 0, 'ADVANCE': 1}})
        prepare = DINOv2Preprocessor()
        (goal, latest, _, _), = list(_prepared_static_cases(train, prepare, None))
        for image, tensor in ((self.goal, goal), (self.latest, latest)):
            expected = prepare.prepare_image(image.crop(self.box))['tensor']
            self.assertTrue(tensor.equal(expected))

    def test_invalid_geometry_and_dataset_revision(self):
        for box in ((0, 0, 1065, 1050), (401, 0, 764, 768), (-1, 0, 764, 768)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                check_box((400, 400), box)
        CropReview(self.path, self.root).save(self.train, {1: self.box})
        with (self.root / 'cases.jsonl').open('a') as handle:
            handle.write('\n')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            CropReview(self.path, self.root)

    def test_concurrent_reviews_merge_distinct_rows_and_reject_stale_edits(self):
        first = CropReview(self.path, self.root)
        second = CropReview(self.path, self.root)
        first.save(self.train, {0: self.box})
        second.save(self.train, {1: self.box})
        with self.assertRaisesRegex(ValueError, 'reviewed elsewhere'):
            first.save(self.train, {1: None})
        selected, _ = second.partition(self.train)
        self.assertEqual(selected.indices, (3, 0))

    def test_screened_crops_are_opt_in_and_manual_decisions_take_precedence(self):
        review = CropReview(self.path, self.root)
        review.save(self.train, {0: self.box, 1: self.box, 2: None}, screened=True)
        review.save(self.train, {0: None, 2: self.box})
        manual, _ = review.partition(self.train)
        combined, counts = review.partition(self.train, include_screened=True)
        self.assertEqual(manual.indices, (1,))
        self.assertEqual(combined.indices, (0, 1))
        self.assertEqual(counts['excluded']['ADVANCE'], 1)
        self.assertEqual(counts['screened']['RETRACT'], 1)
        review.save(self.train, {1: None}, screened=True)
        combined, counts = review.partition(self.train, include_screened=True)
        self.assertEqual(combined.indices, (1,))
        self.assertEqual(counts['flagged']['RETRACT'], 1)

    def test_full_frame_control_reuses_reviewed_rows_and_original_pixels(self):
        review = CropReview(self.path, self.root)
        review.save(self.train, {0: self.box, 1: self.box}, screened=True)
        review.save(self.train, {0: None, 2: self.box})
        review.save(self.validation, {0: self.box})
        prepare = DINOv2Preprocessor()
        for dataset, expected_rows in ((self.train, (0, 1)), (self.validation, (2,))):
            with self.subTest(partition=dataset.partition):
                cropped, counts = review.partition(dataset, include_screened=True)
                full_frame, full_counts = review.partition(dataset, include_screened=True, apply_crop=False)
                self.assertEqual(full_frame.indices, expected_rows)
                self.assertEqual(full_frame.indices, cropped.indices)
                self.assertEqual(full_counts, counts)
                self.assertEqual(full_frame.read_goal_and_latest(0)[2], (400, 400))
                for goal, latest, _, _ in _prepared_static_cases(full_frame, prepare, None):
                    self.assertTrue(goal.equal(prepare.prepare_image(self.goal)['tensor']))
                    self.assertTrue(latest.equal(prepare.prepare_image(self.latest)['tensor']))

    def test_full_frame_flag_is_forwarded_only_with_manifest(self):
        output = self.scratch / 'run'
        model = ['--model', 'static_latest_goal_metadata']
        with self.assertRaises(SystemExit):
            main([*model, '--output-dir', str(output), '--review-full-frame'])
        self.assertFalse(output.exists())

        CropReview(self.path, self.root).save(self.train, {1: self.box})
        with patch.dict(os.environ, PSCRATCH=str(self.scratch), SLURM_JOB_ID='synthetic'), patch(
                'guidewire.vit_policy.vit_gru_train.supervise', return_value=(124, True)) as supervisor:
            self.assertEqual(main([*model, '--data-dir', str(self.root), '--output-dir', str(output),
                                   '--crop-review', str(self.path), '--review-full-frame']), 124)
        self.assertIn('--review-full-frame', supervisor.call_args.args[0])
