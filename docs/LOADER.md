# Original-resolution case loader

Use `guidewire.data.dataset` to read original images on Perlmutter. See the [dataset restrictions and splits](DATASET.md).

## Select cases

```python
import os
from guidewire.data.dataset import GuidewireDataset

cases = GuidewireDataset(
    os.environ["DATA_DIR"],
    split_position=0,
    partition="train",
)
case = cases[0]
```

The split position indexes `splits.json`. The loader preserves the order of the selected partition in that split.

## Returned case

- `goal`: one detached Pillow image from `paths[0]`, including the supplied target marking.
- `goal_raw`: one detached Pillow image from `clean_paths[0]`, the same goal frame without the target marking.
  It goes through the same path checks as every other image.
  A record without seven `clean_paths` or two `goal_xy` values raises `ValueError`.
- `goal_xy`: the record's two target pixel coordinates `[x, y]` from the top-left, unchanged, in the same pixel coordinates as the history frames.
- `history`: six detached Pillow images from `paths[1:]`, in chronological order.
- `depth_relative_mm`: six original numbers, aligned with history.
- `history_offsets_s`: six original numbers, aligned with history.
- `label`: original action label (`0` RETRACT, `1` ADVANCE), kept separate from image inputs.
- `case_id`, `episode`, `row_index`: tracing information, not predictive inputs.

Image size, mode, and pixels are preserved. Images are decoded on request, not all loaded at construction. Files are closed before images are returned. Missing or unreadable images cause an error instead of silently removing cases. Path checks prevent reading outside the dataset root. Metadata JSON is read at construction, but the supplied files are never modified.
