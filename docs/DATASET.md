# Short-horizon dataset

Follow the [scratch setup](../README.md#reproduce-the-main-runs) before using the [case loader](LOADER.md).

## Sources and restrictions

Instructor source on Perlmutter: `/global/cfs/cdirs/m4999/studentdata/shorthorizon2`.

The instructor recommends a separate copy in each student's `$PSCRATCH`. Use `cp -a` to preserve internal hard-linked duplicate images; see the README for portable commands.

The dataset is sensitive and MUST NOT leave Perlmutter. Do not download images, case records, or derived sensitive artifacts to laptops, GitHub, external APIs, or external tracking services. Shared documentation may contain schema descriptions, aggregate counts, and portable setup paths without private records. Local inspection and any logs containing sensitive details must remain on Perlmutter.

Preserve the supplied package. The instructor permits corrections to questionable labels or goal markings, but corrections must be traceable and recorded separately from supplied data. A correction-record format has not been agreed.

## Task and aggregate counts

- ADVANCE = 1: 259 cases.
- RETRACT = 0: 157 cases.
- Total: 416 decision points from 120 episodes.

These are inferred operator-action labels, not independently verified optimal actions. Owner-reported JSONL checks confirm these case, episode, and label counts. Assistant tools have not independently accessed the dataset.

## Package structure

- `README.md`: dataset-supplied documentation; general schema and limitations text supplied by owner on 2026-10-30.
- `manifest.json`: all case records and five episode-based splits.
- `cases.jsonl`: the same records in the same order, one JSON object per line.
- `splits.json`: the same five splits.
- `validation.json`: checks performed during dataset preparation; it does not establish that a student's copy has passed integrity checks.
- `cases/<case>/`: `goal.png` (target-marked reference), `goal_raw.png` (unannotated reference), `f1.png` through `f6.png` (chronological history), and `metadata.json`.
- `frames/<episode>/<frame>.png`: unique unannotated frames.

Duplicate images are hard links within the package. It does not depend on original videos or another dataset. All recorded image paths are relative to the dataset root.

The supplied README states that original video/dataset paths, external build provenance, source row references, and auxiliary clarity scores were omitted. No model-generated annotations or predictions are included. Original frame indices and timestamps do not imply a dependency on the videos.

## Case schema

- `case_id`, `episode`: case identifier and episode grouping.
- `label`, `label_name`: action label.
- `paths`: seven task images, target-marked goal first followed by six chronological history frames ending at now.
- `clean_paths`: corresponding unannotated images.
- `render_dir`, `image_roles`: rendering directory and image roles; exact value structure remains uninspected.
- `image_size_wh`: width 1065, height 1050 pixels.
- `goal_xy`: target pixel coordinates measured from the top-left.
- `source_frames`, `source_times_s`: aligned with the seven images.
- `history_offsets_s`: six times relative to now; spacing may vary.
- `depth_relative_mm`: six depths relative to current depth; last value is zero.

The goal is a separate reference image. Only the six history frames form the time series.

## Episode splits

Partition sizes follow the zero-based position in `splits.json`.

- Object 0: train 267, validation 80, test 69.
- Object 1: train 271, validation 73, test 72.
- Object 2: train 270, validation 75, test 71.
- Object 3: train 263, validation 72, test 81.
- Object 4: train 241, validation 52, test 123.

Owner-reported validation using zero-based positions in `cases.jsonl` passes for all five objects: indices are valid, every record appears exactly once across train/validation/test, and all three partition pairs have zero shared episodes. This supports row-position indexing and verifies coverage and episode separation under that interpretation. Memberships do not all match `case_id` values. The supplied README does not explicitly define indexing, and the `fold` field name alone does not establish standard five-fold cross-validation or the intended reporting protocol.

Validation episodes can recur across split positions. See the [episode-grouped evaluation](grp1/DETECTOR_PIPELINE.md#episode-grouped-cross-validation) for a comparison that scores each development episode once.

## Crop review

For each pair in the [logo-free review notebook](../notebooks/dino_poster_logo_free_review.ipynb), the marked goal is on the left and the latest frame is on the right. Review the detector-guided 768-pixel proposal when it fits and the wider bottom- or right-trimmed options. Confirm the physical tip in both images and the goal marker in the reference image. Leave cases without a verified pair pending. This workflow previews inputs before any training decision. Keep case-level outputs and notes on Perlmutter and share only aggregates.
