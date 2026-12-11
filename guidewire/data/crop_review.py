"""Perlmutter-only crop decisions shared by the review notebook and trainer."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile


NATIVE_SIZE = (1065, 1050)
LOGO_BOX = (766, 970, *NATIVE_SIZE)
LOGO_PAD = 2
PREVIEW_SIZE = 518
PARTITIONS = ('train', 'validation')


def crop_pair(goal, latest, goal_xy, box):
    """Validate the shared native window and return the exact reviewed images."""
    if goal.size != NATIVE_SIZE or latest.size != NATIVE_SIZE:
        raise ValueError('Logo bounds require 1065 × 1050 native images')
    check_box(goal_xy, box)
    return goal.crop(box), latest.crop(box)


def check_box(goal_xy, box):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError('Expected four integer crop coordinates')
    left, top, right, bottom = box
    width, height = NATIVE_SIZE
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('Crop bounds lie outside the native image')
    if right > LOGO_BOX[0] - LOGO_PAD and bottom > LOGO_BOX[1] - LOGO_PAD:
        raise ValueError('Crop overlaps the logo exclusion region')
    x, y = (math.floor(value + 0.5) for value in goal_xy)
    if not (left <= x < right and top <= y < bottom):
        raise ValueError('Crop excludes the marked goal')


class CropReview:
    """Read decisions from a stable manifest snapshot and save reviewed batches."""

    def __init__(self, path, data_root):
        self.path = Path(path)
        self.data_root = Path(data_root).resolve()
        self.header = {
            'version': 2,
            'split_position': 0,
            'preview_size': PREVIEW_SIZE,
            'dataset_sha256': {name: sha256((self.data_root / name).read_bytes()).hexdigest()
                               for name in ('cases.jsonl', 'splits.json')},
        }
        self.entries, self.screens, self.digest = self._read()

    def _read(self):
        if not self.path.exists():
            return {name: {} for name in PARTITIONS}, {name: {} for name in PARTITIONS}, None
        raw = self.path.read_bytes()
        doc = json.loads(raw)
        legacy = doc.get('header') == dict(self.header, version=1) and 'screened' not in doc
        if doc.get('header') != self.header and not legacy:
            raise ValueError('Review manifest does not match the dataset, split, or preview size')
        entries = doc.get('decisions')
        screens = doc.get('screened', {name: {} for name in PARTITIONS})
        for groups in (entries, screens):
            if (not isinstance(groups, dict) or set(groups) != set(PARTITIONS)
                    or any(not isinstance(group, dict) for group in groups.values())):
                raise ValueError('Expected training and validation review decisions')
        return entries, screens, sha256(raw).hexdigest()

    def save(self, dataset, choices, *, screened=False):
        """Save crop windows. Null marks manual exclusion or a flagged screen."""
        import fcntl

        self._check_dataset(dataset)
        updates = {}
        for position, box in choices.items():
            if type(position) is not int or not 0 <= position < len(dataset):
                raise ValueError('A decision refers to a position outside the partition')
            row = dataset.indices[position]
            if box is not None:
                check_box(dataset.records[row]['goal_xy'], box)
                box = list(box)
            updates[str(row)] = box
        if not updates:
            return
        lock = self.path.with_suffix(self.path.suffix + '.lock')
        with lock.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            entries, screens, digest = self._read()
            previous = (self.screens if screened else self.entries)[dataset.partition]
            current = (screens if screened else entries)[dataset.partition]
            if digest != self.digest and any(previous.get(row, ()) != current.get(row, ()) for row in updates):
                raise ValueError('The same cases were reviewed elsewhere. Reload before changing them.')
            current.update(updates)
            with tempfile.NamedTemporaryFile(mode='w', dir=self.path.parent, delete=False) as output:
                temporary = Path(output.name)
                try:
                    json.dump({'header': self.header, 'decisions': entries, 'screened': screens}, output, indent=2)
                    output.flush()
                    temporary.replace(self.path)
                finally:
                    temporary.unlink(missing_ok=True)
            self.entries, self.screens, self.digest = self._read()

    def _check_dataset(self, dataset):
        if dataset.root != self.data_root:
            raise ValueError('Review dataset does not match the manifest source')
        if dataset.split_position != 0 or dataset.partition not in self.entries:
            raise ValueError('Only split 0 training and validation can be reviewed')

    def partition(self, dataset, *, include_screened=False, apply_crop=True):
        """Select the same reviewed rows for cropped or full-frame inputs."""
        self._check_dataset(dataset)
        decisions = self.entries[dataset.partition]
        screens = self.screens[dataset.partition] if include_screened else {}
        if (decisions.keys() | screens.keys()) - {str(row) for row in dataset.indices}:
            raise ValueError('Review manifest contains a row outside its partition')
        counts = {status: Counter({0: 0, 1: 0}) for status in ('approved', 'excluded', 'pending')}
        if include_screened:
            counts.update({status: Counter({0: 0, 1: 0}) for status in ('screened', 'flagged')})
        selected = []
        for position, row in enumerate(dataset.indices):
            record = dataset.records[row]
            key = str(row)
            if key in decisions:
                box = decisions[key]
                status = 'approved' if box is not None else 'excluded'
            elif key in screens:
                box = screens[key]
                status = 'screened' if box is not None else 'flagged'
            else:
                box = None
                status = 'pending'
            if box is not None:
                check_box(record['goal_xy'], box)
                selected.append((position, tuple(box)))
            counts[status][record['label']] += 1
        return ReviewedCrops(dataset, selected, apply_crop=apply_crop), {
            status: {'RETRACT': labels[0], 'ADVANCE': labels[1]}
            for status, labels in counts.items()
        }


class ReviewedCrops:
    """Expose selected rows, in the original order, to the static trainer."""

    def __init__(self, dataset, selected, *, apply_crop=True):
        self.dataset = dataset
        self.selected = selected
        self.apply_crop = apply_crop
        self.partition = dataset.partition
        self.split_position = dataset.split_position
        self.records = dataset.records
        self.indices = tuple(dataset.indices[position] for position, _ in selected)

    def __len__(self):
        return len(self.indices)

    def read_goal_and_latest(self, index):
        position, box = self.selected[index]
        goal, latest, goal_xy = self.dataset.read_goal_and_latest(position)
        if self.apply_crop:
            goal, latest = crop_pair(goal, latest, goal_xy, box)
            goal_xy = (goal_xy[0] - box[0], goal_xy[1] - box[1])
        return goal, latest, goal_xy
