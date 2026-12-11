"""Hash actual package sources while keeping private data out of provenance."""
import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED = {
    'crop_review.py': 'guidewire/data/crop_review.py',
    'dataset.py': 'guidewire/data/dataset.py',
    'preprocessing.py': 'guidewire/data/preprocessing.py',
    'vit.py': 'guidewire/encoders/vit.py',
}


def source_hashes(names):
    paths = [SHARED.get(name, 'guidewire/vit_policy/' + name) for name in names]
    paths.append('guidewire/vit_policy/_provenance.py')
    return {path: hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
            for path in paths}
