"""Read original-resolution guidewire cases without model preprocessing.

Real dataset access must run on Perlmutter. Only Pillow is required; PyTorch
is not required for this initial reader.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import operator
import os
from pathlib import Path

from PIL import Image


class GuidewireDataset:
    """An indexable view of one partition of one supplied split object.

    ``split_position`` is a zero-based position in splits.json, NOT the
    object's ``fold`` value. No split is chosen implicitly.
    """

    def __init__(self, data_dir, *, split_position, partition):
        self.root = Path(data_dir).expanduser().resolve()
        if partition not in ("train", "validation", "test"):
            raise ValueError("partition must be train, validation, or test")
        self.records = []
        with (self.root / "cases.jsonl").open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise ValueError(
                        "Invalid JSON at cases.jsonl line {}".format(line_number)
                    ) from exc
                self.records.append(record)
        with (self.root / "splits.json").open(encoding="utf-8") as handle:
            splits = json.load(handle)
        if type(split_position) is not int or not 0 <= split_position < len(splits):
            raise ValueError("split_position is outside the supplied split list")
        self.split_position = split_position
        self.partition = partition
        self.fold = splits[split_position]["fold"]
        # Partition entries are row positions in cases.jsonl, not case IDs.
        self.indices = tuple(splits[split_position][partition])
        if any(type(i) is not int or not 0 <= i < len(self.records)
               for i in self.indices):
            raise ValueError("Selected partition contains an invalid record index")

    def __len__(self):
        return len(self.indices)

    def _read_image(self, relative_path, row_index):
        relative_path = Path(relative_path)
        if relative_path.is_absolute():
            raise ValueError("Image paths must be relative to the dataset root")
        # Resolve .. and symlinks before checking that the file stays inside root.
        path = (self.root / relative_path).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("Image path escapes the dataset root") from exc
        try:
            with Image.open(path) as image:
                image.load()
                # Detach pixels from the file so no open file handle is returned.
                # Preserve resolution, color mode, and pixel values.
                return image.copy()
        except (OSError, ValueError) as exc:
            raise OSError(
                "Cannot decode image for record row {}: {}".format(
                    row_index, relative_path
                )
            ) from exc

    def _image_record(self, index):
        row_index = self.indices[operator.index(index)]
        record = self.records[row_index]
        if len(record["paths"]) != 7:
            raise ValueError("Expected goal plus six history paths")
        if len(record["goal_xy"]) != 2:
            raise ValueError("Expected goal_xy to hold two coordinates")
        return row_index, record

    def read_goal_and_latest(self, index):
        """Read the marked goal, newest history image, and native goal coordinates."""
        row_index, record = self._image_record(index)
        paths = record["paths"]
        goal = self._read_image(paths[0], row_index)
        latest = self._read_image(paths[-1], row_index)
        return goal, latest, tuple(record["goal_xy"])

    def read_latest(self, index):
        """Decode f6 alone and return it with the native target coordinates."""
        row_index, record = self._image_record(index)
        return self._read_image(record["paths"][-1], row_index), tuple(record["goal_xy"])

    def read_recent(self, index, count):
        """Decode the last history frames in chronological order."""
        if not 1 <= count <= 6:
            raise ValueError("Expected between one and six history frames")
        row_index, record = self._image_record(index)
        frames = tuple(self._read_image(path, row_index) for path in record["paths"][-count:])
        return frames, tuple(record["goal_xy"])

    def __getitem__(self, index):
        return self.read_window(index, 6)

    def _window_paths(self, index, frames, marked_goal):
        """Validated record fields and (goal, goal_raw, history) relative paths."""
        if not 1 <= frames <= 6:
            raise ValueError("Expected one to six history frames")
        row_index, record = self._image_record(index)
        depth = record["depth_relative_mm"]
        time = record["history_offsets_s"]
        if len(depth) != 6 or len(time) != 6:
            raise ValueError("Expected six aligned depths and time offsets")
        clean_paths = record["clean_paths"]
        if len(clean_paths) != 7:
            raise ValueError("Expected goal plus six history clean paths")
        # paths[0] is the marked goal; paths[1:] are oldest-to-newest history.
        # clean_paths[0] is the same goal frame without the target marking.
        paths = record["paths"]
        return row_index, record, (paths[0] if marked_goal else None, clean_paths[0], paths[-frames:])

    @staticmethod
    def _window(row_index, record, frames, images, goal, goal_raw, history):
        return {
            "goal": None if goal is None else images[goal],
            "goal_raw": images[goal_raw],
            "goal_xy": list(record["goal_xy"]),
            "history": [images[path] for path in history],
            "depth_relative_mm": list(record["depth_relative_mm"][-frames:]),
            "history_offsets_s": list(record["history_offsets_s"][-frames:]),
            "label": record["label"],
            "case_id": record["case_id"],
            "episode": record["episode"],
            "row_index": row_index,
        }

    def read_window(self, index, frames, *, marked_goal=True, pool=None):
        """Decode only the newest aligned history and the required goal views.

        ``pool`` optionally decodes the frames concurrently. Pillow releases
        the GIL while decoding.
        """
        return self.read_windows([index], frames, marked_goal=marked_goal, pool=pool)[0]

    def read_windows(self, indices, frames, *, marked_goal=True, pool=None, workers=None):
        """``read_window`` for many cases. Each distinct file is decoded once.

        Overlapping windows of one episode share history frames, so a frame
        held by several cases is the same Image object. Pillow operations
        used downstream return new images and never modify a shared frame.
        Pixels, modes and sizes equal separate ``read_window`` calls.
        """
        plans = [(frames,) + self._window_paths(i, frames, marked_goal) for i in indices]
        first_row = {}
        for _, row_index, _, (goal, goal_raw, history) in plans:
            for path in (goal, goal_raw, *history):
                if path is not None:
                    first_row.setdefault(path, row_index)
        jobs = list(first_row.items())

        def read(job):
            return self._read_image(*job)

        if pool is not None and len(jobs) > 1:
            decoded = list(pool.map(read, jobs))
        elif (workers or 1) > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(min(workers, len(jobs)), thread_name_prefix="decode") as own:
                decoded = list(own.map(read, jobs))
        else:
            decoded = list(map(read, jobs))
        images = dict(zip(first_row, decoded))
        return [self._window(row_index, record, n, images, *paths)
                for n, row_index, record, paths in plans]


def decode_workers():
    """Usable CPUs for image decoding, bounded by the Slurm allocation."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(available, int(os.environ.get("SLURM_CPUS_PER_TASK", available))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--split-position", type=int, required=True)
    parser.add_argument("--partition", choices=("train", "validation", "test"),
                        required=True)
    parser.add_argument("--count", type=int, default=1,
                        help="Number of cases to decode, not a training batch size")
    args = parser.parse_args()
    if not args.data_dir:
        parser.error("set DATA_DIR or provide --data-dir")
    if args.count <= 0:
        parser.error("--count must be positive")
    dataset = GuidewireDataset(args.data_dir, split_position=args.split_position,
                               partition=args.partition)
    print("Selected partition cases:", len(dataset))
    count = min(args.count, len(dataset))
    for i in range(count):
        case = dataset[i]
        images = [case["goal"]] + case["history"]
        print("Sample {}: {} images; sizes={}; modes={}; depths={}; times={}".format(
            i, len(images), sorted({image.size for image in images}),
            sorted({image.mode for image in images}),
            len(case["depth_relative_mm"]), len(case["history_offsets_s"])))
    print("Decoded {} cases; no preprocessing applied.".format(count))


if __name__ == "__main__":
    main()
