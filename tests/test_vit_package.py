"""Package provenance and worker entry points, using no dataset or weights."""
import hashlib
from pathlib import Path
import subprocess
import sys
import unittest

from guidewire.vit_policy._provenance import REPO_ROOT, source_hashes


class PackageIntegrationTests(unittest.TestCase):
    def test_hashes_resolve_the_packaged_sources(self):
        hashes = source_hashes(('dataset.py', 'preprocessing.py', 'vit.py', 'vit_gru_train.py'))
        self.assertIn('guidewire/data/dataset.py', hashes)
        self.assertIn('guidewire/encoders/vit.py', hashes)
        self.assertIn('guidewire/vit_policy/_provenance.py', hashes)
        for name, digest in hashes.items():
            self.assertEqual(digest, hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest())

    def test_worker_modules_import_in_real_subprocesses(self):
        for name in ('vit_gru_debug', 'vit_gru_train', 'vit_static_finetune_train'):
            with self.subTest(module=name):
                result = subprocess.run([sys.executable, '-B', '-m',
                    'guidewire.vit_policy.' + name, '--worker', '--help'],
                    cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--output-dir', result.stdout)
