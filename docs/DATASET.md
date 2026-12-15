# Dataset

## Current input review — December 7

Every candidate model input must show the physical guidewire tip and exclude the corner logo. In Andrew’s `bb54922` coverage check, goal-centered crops held the marked tip with a 32-pixel margin in 5/30 tuning cases at 512 pixels, 17/30 at 768, and 23/30 at 1024. Wire-centered crops held it in 27/30 at 512 and 28/30 at 768. Those native-pixel measurements motivate the new proposals. Review the final 518 × 518 inputs to verify actual visibility.

**Current Perlmutter copy.** For the already deployed screening workflow, open the flagged notebook from the Perlmutter VS Code terminal. No Git update is needed.

```bash
code ~/waldo-reviewed-crops/notebooks/dino_poster_logo_free_flagged_review.ipynb
```

Use **Python (waldo ViT)** and **Run All**. The page cell screens the training partition by default and displays only unresolved flags. It saves screening results along the way. Keep the notebook and review manifest on Perlmutter.

**Published preview.** To extract the earlier output-free visual preview from the review branch, run these commands in an existing Perlmutter clone. The final command preserves an existing copy at the destination.

```bash
git fetch origin tran/data-preprocessing
git archive FETCH_HEAD notebooks/dino_poster_logo_free_review.ipynb |
  tar -xkf - --strip-components=1 -C "$HOME"
```

Open `~/dino_poster_logo_free_review.ipynb` on Perlmutter, select the project Python kernel with PyTorch, Pillow, NumPy, and SciPy, and use **Run All**. The default page shows training positions 6–8. To skim the full split, set `FIRST_CASE = 1` and `CASES_PER_PAGE = 8` in the last cell, then rerun that cell with `FIRST_CASE = 9`, `17`, and so on. The notebook uses `$PSCRATCH/CS5470_FinalProject/shorthorizon2` by default. Set `DATA_DIR` before starting the kernel if your copy uses another directory under `$PSCRATCH`.

For each pair in the [logo-free review notebook](../notebooks/dino_poster_logo_free_review.ipynb), the marked goal is on the left and the latest frame is on the right. Review the detector-guided 768-pixel proposal when it fits and the wider bottom- or right-trimmed options. Confirm the physical tip in both images and the goal marker in the reference image. Leave cases without a verified pair pending. This workflow previews inputs before any training decision. Keep case-level outputs and notes on Perlmutter and share only aggregates.

### Save reviewed crops and train on the approved subset

The page cell defaults to `SHOW = 'flagged'`. It saves a crop automatically when a logo-free window contains the goal and keeps both detected wire segments with a 32-pixel native margin. It shows only cases that need a decision. Set `SHOW = 'all'` to spot-check the automatic choices or see previously reviewed cases. This geometry check can miss a faint physical tip after resizing or accept a segment on the wrong structure. Automatic choices and human approvals are stored separately.

In the review page cell, choose `PARTITION = 'train'` or `'validation'` and render the cases. In the final cell, set `REVIEW_PARTITION` to match and enter one decision per reviewed case, for example `DECISIONS = {6: 'medium', 7: 'bottom', 8: 'exclude'}`. Use `medium`, `bottom`, or `right` only when the displayed crop has a visible physical tip in both images and retains the goal marker. Use `exclude` when no available crop passes. Unreviewed cases stay pending. The notebook shows saved selections and aggregate counts by action. Decisions default to `$PSCRATCH/waldo-logo-free-review.json` and must stay on Perlmutter.

Once the review and run are approved, use the project Python environment on an allocated Perlmutter GPU node. Run this from `~/waldo-reviewed-crops` or a checkout containing the updated reviewed-crop trainer:

```bash
python -m guidewire.vit_policy.vit_gru_train \
  --model static_latest_goal_metadata \
  --data-dir "${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}" \
  --crop-review "${CROP_REVIEW_JSON:-$PSCRATCH/waldo-logo-free-review.json}" \
  --include-screened \
  --output-dir "$PSCRATCH/waldo-reviewed-$(date +%Y%m%d-%H%M%S)"
```

The trainer applies each saved window to the original goal and latest image, then prepares the same 518 × 518 pixels shown during review. With `--include-screened`, it also uses automatically screened crops that have no manual decision. A manual choice or exclusion takes precedence. Unresolved flagged cases and unscanned cases stay out. The report separates manual approvals, screened candidates, exclusions, flagged cases, and pending cases by action. Both action classes must be present in each selected subset. Validation balanced accuracy applies to the selected subset. A controlled comparison needs the same cases in both arms. The test split remains reserved.

### Compare cropped and full-frame inputs on the same cases

On an allocated Perlmutter GPU node, run this block from a checkout containing the trainer with `--review-full-frame`. Both runs use a private snapshot of the same review manifest and each writes to its own directory.

```bash
(
  set -eu
  run_root=$(mktemp -d "$PSCRATCH/waldo-matched.XXXXXXXX")
  cp "${CROP_REVIEW_JSON:-$PSCRATCH/waldo-logo-free-review.json}" "$run_root/review.json"
  for view in crop full_frame; do
    set --
    if [ "$view" = full_frame ]; then
      set -- --review-full-frame
    fi
    python -m guidewire.vit_policy.vit_gru_train \
      --model static_latest_goal_metadata \
      --data-dir "${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}" \
      --crop-review "$run_root/review.json" --include-screened \
      --output-dir "$run_root/$view" "$@"
  done
  printf 'Paired run directory: %s\n' "$run_root"
)
```

Check that both private `run_context.json` files have the same `crop_review_sha256`, `train_rows`, `validation_rows`, and training configuration. The `crop_review_view` field identifies which input each run used. Check for completed runs in both `summary.json` files and compare validation balanced accuracy, RETRACT recall, and ADVANCE recall. Share aggregate scores and coverage only.

<a id="current-plan-for-goal-anchored-crops-on-perlmutter"></a>

## Historical plan for goal-anchored crops on Perlmutter

Proceed with manual crop review independently of detector research. Use the published notebook at `8da1387` for the crop review. Compare original and crop in **Training pages** (code cell 3), inspect flagged cases in cell 4, and use the manual annotation and crop/logo checks in cells 6 and 7. Check the goal, physical tip, visible wire, surrounding vessel context and crop boundary on clipped cases. Keep case-level data on Perlmutter and wait for Tran’s approval before scoring the paired full-view and crop inputs with the saved split-0 summary-static model.

Detector research continues separately. The [preprocessing progress log](grp2/PROGRESS.md#preprocessing-review-and-independent-inspection--november-30december-1) records the published baseline and local-only trials. Compare missed wires, false overlays and previously correct cases, and trace whether the physical wire survives the upstream thin-structure, recurrence and wire-candidate masks.

1. **Build and inspect one RGB crop.** Start with one split-0 training case on Perlmutter. Use the existing `goal_crop` helper with `mode="RGB"` and `keep_in_frame=True` and the same goal-anchored crop window for the goal image and history frames. Try 768 native pixels as the first candidate. Preserve the originals. Preview the original with the crop bounds overlaid, then show the full-view and cropped inputs after the actual 518 × 518 DINOv2 preparation.
2. **Audit coverage before comparing scores.** Preselect a small split-0 training sample across episodes. Check that the window retains the goal, the physical tip and enough surrounding vessel context. Check roadmap-to-history alignment and flag ambiguous tips separately. If the tip is often far from the goal, enlarge or reconsider the shared crop rule. Share aggregate counts and keep all case details on Perlmutter.
3. **Compare the inputs with the saved model.** Use the same saved split-0 summary-static checkpoint and movement metadata for full-view and crop variants. Differences measure sensitivity of that model to the new input. Measuring an accuracy benefit requires matched training and evaluation. Keep the test partition reserved.
4. **Consider one localized enhancement after the crop baseline.** Reuse Andrew’s diagnostics to try one localized guidewire or goal-region enhancement, preserving the goal marker. Keep the initial crop comparison free of additional image edits.

### Run the first crop preview

The canonical notebook is [vit_goal_crop_in_frame.ipynb](../notebooks/vit_goal_crop_in_frame.ipynb). Run setup in code cell 1. For crop review, start with `PAGE = 1` in **Training pages** (cell 3), which defaults to 30 paired goal and `f6` thumbnails. Set `PAGE_VIEW = "crop"` to see the same cases through the shared 768 × 768 in-frame window. Increment `PAGE` to continue. Use `CASE_POSITION` in cell 4 for the original and 518 × 518 model-input comparisons. For detector review, run **Wire detection pages** (cell 2), then increment `WIRE_PAGE` to inspect the uncropped marked goal and final `f6` with their overlays.

Run this block from inside your existing clone in the Perlmutter shell. It backs up existing files and copies the published notebook and pinned helpers without merging or switching branches.

```bash
bash -c '
set -eu
cd "$(git rev-parse --show-toplevel)"
git fetch origin tran/data-preprocessing preprocessing
backup=$(mktemp -d "$HOME/waldo-wire-backup.XXXXXX")
load_file() {
  local name=${2##*/}
  git show "$1:$2" > "$backup/$name.new"
  if [ -e "$2" ]; then
    cp -p "$2" "$backup/$name"
  fi
  cp -p "$backup/$name.new" "$2"
}
nb=notebooks/vit_goal_crop_in_frame.ipynb
load_file 8da1387 guidewire/data/dataset.py
load_file 8da1387 guidewire/data/preprocessing.py
load_file 8da1387 guidewire/diagnostics/wire_continuity.py
load_file 41bb7cf guidewire/diagnostics/frame_structures.py
load_file 41bb7cf guidewire/diagnostics/image_probes.py
load_file 8da1387 "$nb"
grep -nF "## Wire detection pages" "$nb"
printf "Preprocessing review installed. Backup directory %s\n" "$backup"
'
```

Open `notebooks/vit_goal_crop_in_frame.ipynb` in the existing project kernel. Restart the kernel before running setup. Cell 1 finds the checkout by walking up from the notebook's folder, so open the notebook from inside your clone. The notebook defaults to `$PSCRATCH/CS5470_FinalProject/shorthorizon2`. If your verified scratch copy lives elsewhere under `$PSCRATCH`, set `DATA_DIR` in cell 1 to its path. The notebook checks for `cases.jsonl` and `splits.json`.

Run the setup and first comparison to see the marked goal and `f6` originals with the crop window overlaid, alongside their full-view and cropped 518 × 518 DINOv2 inputs. The in-frame notebook starts with a 768 × 768 window centered on each case’s goal, shifts it by the smallest amount needed on each axis to stay inside the frame, and applies that window to all seven RGB images. Both native dimensions must be at least 768 pixels. The setup reports the goal position in the crop and zero padding. Check whether the crop excludes the logo, retains the goal, physical tip and surrounding vessel context, and preserves alignment of shared landmarks. Run the optional earlier-history comparison if it helps you follow the wire.

For split-wide preparation, tally how often the centered window would require shifting using the native dimensions and goal coordinates for split-0 training cases. Apply the same in-frame crop as each case is read and inspect a sample for tip and vessel coverage. The original notebook at `77b4fb0` repeated edge pixels and printed padding in left, top, right, bottom order.

The dataset reader supplies `goal_xy` for the target. If you can identify the physical tip in the newest original, enter its native pixel coordinates in the optional coverage cell. The cell reports whether it falls outside the crop, inside within 32 pixels of an edge, or inside at least 32 pixels from the edge. Leave an ambiguous tip unscored. Keep executed outputs, images, coordinates, and per-case observations on Perlmutter.

### Inspect one case where the crop clips the wire

The notebook has an optional check for a manually marked tip and bottom-right writing. Use a case where the baseline clipped the wire. Enter `TIP_XY` on the newest original, then set `LOGO_TOP_LEFT` just above and left of the writing. Together with the image's bottom-right corner this marks a rectangle covering the writing. Keep both annotations on Perlmutter.

The check selects the closest valid in-frame 768 × 768 window containing the goal and tip. It excludes the rectangle unless the goal lies inside it. If the constraints are incompatible, it reports the conflict and keeps the requested crop size. Compare the baseline and candidate for visible wire, vessel context and writing. The main gallery still shows the baseline. Audit tip predictions from the existing detector against manual marks on a small sample before considering automatic selection.

### Test Andrew’s wire detector

In the canonical notebook, choose a clipped split-0 training case in the detail view and mark the physical tip on the newest original before running **Test Andrew’s wire detector** at the bottom. Changing the case clears the previous hand mark. The check runs Andrew’s phase 1 detector on all six history images and displays the wire outline and estimated tip on `f6` alongside your mark. It reports the anchor or abstention, elapsed time, and the distance to your mark when both tips are available. If supplied, `LOGO_TOP_LEFT` masks the corner rectangle as a static region for this one-case check.

Set `TRY_ESTIMATED_CROP = False` for the overlay alone. With the option enabled and a tip estimated, inspect whether the candidate crop retains the wire and vessel context while excluding the writing when possible. Use the pinned detector modules from the install above and verify that SciPy is available in the kernel. Keep annotated images and coordinates on Perlmutter.

### Compare direction-aware wire links

For the single-case detector review, run setup (cell 1), select the case in cell 4 and optionally mark its original `f6` tip in cell 6. Run Andrew’s detector in cell 8. **Compare direction-aware wire links** (cell 9) reuses its fragments and anchor. **Rank the wire fragments for one case** (cell 10) displays the highest-ranked fragment. Inspect the overlays for sideways joins, smooth bends and tip placement. The direction-aware candidate crop is off by default. Use independently marked training cases before drawing conclusions about coverage.

## Optional one-case tip occlusion pilot on Perlmutter

The local-only `notebooks/vit_tip_occlusion_pilot.ipynb` uses one split-0 training case and defaults to position 0 in that partition. View the newest history frame first, then enter the tip center and a nearby control center over similar background without a visible wire. Inspect the original and two same-size occlusions in the native-resolution patch zoom and at the actual 518 × 518 model input before scoring.

For scoring, use the saved split-0 summary-static checkpoint and its saved movement scales. Each occlusion changes only the newest frame. Compare the change in ADVANCE probability from the original for the tip and nearby patches. The tip patch may also cover surrounding structures, so use this case to check that the edits are interpretable and the workflow runs. Keep images, patch coordinates and per-case scores on Perlmutter.

## Single-frame geometry review on Perlmutter

From a Perlmutter checkout containing the review code, run this in the project Python environment with PyTorch, NumPy, SciPy, and Pillow:

```bash
python -m guidewire.diagnostics.review_single_frame --count 6
```

The command selects the first six distinct episodes in the split-0 training list and decodes only `f6` for each. It uses `DATA_DIR` when set and otherwise reads `$PSCRATCH/CS5470_FinalProject/shorthorizon2`. Start with `--count 1` for a smoke check. Use `--device cuda` on a GPU allocation to put the Frangi filter on the GPU. Open the PNG panels from the printed scratch directory in the Perlmutter VS Code session. Keep panels and per-case notes on Perlmutter.

Run `python -m guidewire.diagnostics.review_single_frame --all-training` to render all 267 split-0 training cases in split order. Each PNG is named for its one-based training position, from `train-001.png` through `train-267.png`.

By default each panel compares two vessel filters side by side (`--vessels compare`); pass `--vessels frangi` or `--vessels contrast` for the earlier four-tile panel with one filter.
The `frangi` filter is the notebook 09 port, whose sensitivity `c` comes from the 99.5th percentile of the whole frame, so the catheter and bone edges set the scale and faint vessels fall below the map threshold.
The `contrast` filter first measures each pixel in log intensity against its sigma 30 surroundings, because X-ray attenuation multiplies and the same dye is the same log step in bright and dark regions.
It divides that detail by the local texture level (sigma 40, clipped at the 95th percentile and floored at the 25th), sets `c` to twice the median Hessian strength, and keeps a scale only where both sides across the tube are brighter than its centre, which damps step edges such as vertebral borders.
The relative-contrast tile shows that normalized input with vessels dark.
In the local-contrast vessel map, that tile also guides the gap filling: a gap pixel at least 1.5 texture units darker than its surroundings is free to cross, so bridges follow faint dark valleys for up to three times the plain 24 pixel search, while gaps across bright background stay expensive.
Thin dark bone lines still pass this single-frame check, and only motion or dye history can separate them.

For each case, first inspect the native `f6` and identify the visible wire and tip independently. Compare with the cleaned frame, then check whether the cyan wire and tip arrow follow the physical wire. The pink ring shows the original `goal_xy`. The vessel map shows connected vessels in white on black. Frangi pieces of at least 0.10 response are joined across gaps of up to about 24 empty pixels along the cheapest path, which follows faint response where it exists. A joined group stays white when it reaches a strong seed (at least 0.35) and covers at least 400 pixels. Bridged gaps take the brightness of the vessel ends they join. Weak or isolated response stays dim gray. Compare the vessel map to the green route and its entrance arrow. Gold dashes show gaps from the tip or goal to the nearest supported route cell. Verify that the green path follows a vessel and that the displayed angle agrees with the visible directions. A small angle indicates alignment and an angle near 180° indicates opposing directions. The endpoint order, Frangi response and path are image-based estimates. Record ambiguous human judgments, false tips, and implausible routes independently of the automatic flags.

### Compare the current wire with the catheter-anchored detector

The current single-frame wire ranks thin pieces by their absolute top-hat, so a wire inside dye loses to the walls of a hollow catheter over bright lung.
The anchored detector divides the top-hat by the local closing (`1 - I / closing(I)`), so a wire over dye and over lung score alike.
It marks the catheter where a thin ridge has a parallel partner 4-10 px away across a brighter lumen, drops thin pieces that lie mostly on it, and resets the thresholds without it.
From the catheter end nearest `goal_xy` it follows the cheapest path toward the goal, preferring thin dark ridges and crossing dye or a contrast-filled catheter tip when needed.
The wire is the chain of thin pieces met along that path without a gap of more than 40 px, and the tip is its end farthest from the catheter.
Without a catheter or a chain it falls back to the strongest remaining piece, weighted by catheter proximity when a catheter end exists.

```bash
module load pytorch/2.13.0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m guidewire.diagnostics.review_single_frame \
  --all-training --wire-detector anchored --workers 8
```

Use `--count 6` for a smoke check.
Each panel shows native `f6`, the relative top-hat with the catheter in brown, the current wire, and the anchored wire with the orange catheter mask and end marker and the gold path.
The two status lines below report the current flags and how the anchored wire was found.
Record per case whether each detector follows the physical wire and where each tip lands, and note cases where the catheter is missed or covers a vessel.
These parameters are first guesses tuned only on invented frames.

### Follow the device to its distal end

While the guidewire is still inside the catheter, the strongest thin piece can be a stretch of the catheter, cut out where it crosses bone or vessels.
The current heuristic then calls the piece end farther from the border the tip, which can point back down the catheter, hundreds of pixels from the real tip.
The device trace (`guidewire/diagnostics/device_trace.py`) keeps the current piece and follows the curve from both of its ends on the relative top-hat `1 - I / closing(I)`, which scores a dark line over dye and over lung alike.
Each 3 px step takes the strongest ridge in a ±20° fan ahead, and over gaps of up to 24 px the fan reaches further from the last accepted point.
A step is accepted at 40% of the chosen piece's median relative top-hat, so a trace stops before faint vessels.
If exactly one trace ends within 20 px of the border, or of a masked region joined to it, the device enters there and the other trace's end becomes the tip.
If the border trace starts from the heuristic's proximal end, the tip moves only when the other trace adds at least 30 px.
Otherwise the current tip stands.

```bash
python -m guidewire.diagnostics.review_single_frame --positions 5 --wire-detector traced
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m guidewire.diagnostics.review_single_frame \
  --all-training --wire-detector traced --workers 8
```

`--positions` renders the listed one-based training positions, as numbered in `train-NNN.png`.
Each panel shows native `f6`, the relative top-hat with both gold traces and an orange ring at a border end, the current wire, and the device-traced wire.
The status lines report the current flags and what the trace decided.
Check that every moved tip lands on the physical tip, and that cases the current heuristic already gets right keep their tip.
`analyze_frame(..., trace=True)` applies the same step before the vessel route.
These parameters are first guesses tuned only on invented frames.

### Compare the heuristic with Suhani’s nnU-Net

From the updated checkout on a Perlmutter GPU allocation, activate the existing nnU-Net environment and set `NNUNET_MODEL` to the accessible Dataset 503 model directory containing `fold_0/checkpoint_best.pth`, `dataset.json`, and `plans.json`. Run:

```bash
python -m guidewire.diagnostics.review_single_frame --all-training \
  --wire-mode compare --device cuda --nnunet-model "${NNUNET_MODEL:?Set NNUNET_MODEL to Suhani's Dataset 503 model directory}"
```

Use `--count 1` in place of `--all-training` for a smoke check. Each comparison panel shows native `f6`, the heuristic overlay, and the nnU-Net mask in the same native coordinates. Switch to `--wire-mode nnunet` for just the original and learned overlay. For the original four-panel gallery, use the default `heuristic` mode without any nnU-Net argument.

Inference uses the pilot’s cleaned grayscale and black top-hat channels. The printed gallery directory also contains `nnunet-masks`. To rerender, replace `--nnunet-model` with `--nnunet-masks /path/to/nnunet-masks` and omit `--device cuda` for CPU rendering. The mask directory must cover every requested position. Keep the source images, channels, masks, and galleries on Perlmutter. This is a visual review of the steering training split, which includes cases the segmenter trained on.

Review the three-frame heuristic below before starting learned-mask inference. For the later nnU-Net comparison, use real learned masks from one case or the six saved validation predictions if available. Compare the original, heuristic wire/tip overlay, and learned mask on the same `f6` frames. Inspect wire continuity, false positives, and the visible endpoint before expanding to all 267 training cases. A reliable learned tip can then be evaluated as a start point for the existing Frangi route search toward `goal_xy`.

### Review wire progression across two or three frames

Run the full split-0 training comparison directly from the updated Perlmutter checkout in a compute allocation. Set workers to fit the allocated CPUs and memory. The temporal heuristic runs on CPU.

```bash
module load pytorch/2.13.0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m guidewire.diagnostics.review_single_frame \
  --all-training --frames 3 --layers compare --workers 2
```

Each training PNG shows original f4, f5 and f6 above three cleaned f6 overlays. Edge, native-size fixed overlay (including warning and logo), and cursor masking plus smooth filling feed all three detectors. Read left to right. `baseline` preserves the overlap tracker. `appearance` rescores up to four strong pieces by contrast, projected length, smoothness, historical support, intensity and width consistency. It rejects a candidate if any five-sample centerline median differs from its overall median by more than 24 grayscale levels. Among candidates scoring at least 70% of the best, it prefers coherent endpoint travel with overlapping shafts and stable appearance. A border-only tip has no motion history. `combined` adds a short aligned faint extension in orange only if its median intensity and width agree within 24 levels and 45% and it passes internal consistency checks. Gaps remain unfilled. These are provisional tolerances. Check false rejections at crossings and meaningful changes in tip position. The printed processing times cover the selected variants together and exclude image I/O, learned inference and panel rendering.

Select one variant with `--layers baseline`, `--layers appearance` or `--layers combined`. Omitting `--layers` keeps the original temporal review.

Use `--frames 2` for `f5–f6` or omit the flag for the original `f6` review. For a comparison on a GPU allocation, use the existing nnU-Net environment and run:

```bash
python -m guidewire.diagnostics.review_single_frame --all-training --frames 3 \
  --wire-mode compare --nnunet-model "${NNUNET_MODEL:?Set NNUNET_MODEL to Suhani's Dataset 503 model directory}"
```

Use `--wire-mode nnunet` to show only the learned detections. The temporal gallery shows each detector’s chronological frames, the latest tip estimate, and a map of where the earlier masks overlap. Cyan marks the selected wire, muted purple marks other candidates, and gold connects the estimated tip positions. The cyan arrow is the latest local wire tangent. The tip can travel in the opposite direction during retraction.

The detector runs separately on each frame. Recent overlap gives matching candidates a modest boost, with the final shape constrained to pixels detected in `f6`. The track requires overlapping components and one endpoint that moves more than the other. Missing or ambiguous matches are labeled in the panel. Sudden image motion, foreshortening, and stable tips can make this cue inconclusive. Suhani trained on `f6`, so masks from older frames are an exploratory use of the checkpoint.

Saved masks use `case_<id>_f4.png`, `case_<id>_f5.png`, and the existing `case_<id>.png` for `f6`. A three-frame mask cache also works with two or one frame. Keep the masks and gallery on Perlmutter.

### Compare vessel maps at a fixed tip

In an interactive Perlmutter compute shell with this checkout, run the CPU gallery on split 0. Keep the entire output in scratch.

```bash
module load pytorch/2.13.0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m guidewire.diagnostics.review_vessels --all-training --workers 16
```

Use at most the allocated CPU count. The default tip is Appearance on f4–f6, with no faint extension. Select `--tip single`, `baseline`, `appearance` or `combined` for a separate run. A border estimate has no motion evidence. One tip and tangent are held fixed within each panel. When there is no estimate or an endpoint is masked, inspect the maps alone. Snapped vessel cells can differ between maps. Gold connectors show those distances. Both columns use the same Dijkstra settings. Optional `--turn-cost` applies a heading penalty of 18 times one minus the cosine of the turn to **both** paths. It can discourage false turns at crossings but can also penalize real forks.

The two columns show **Baseline** and **Layered**. Read the unmarked maps above the route overlays. Baseline uses Frangi on cleaned f6. Layered divides out the sigma-60 background and adds back 70% of the seven-pixel black top-hat before Frangi to reduce narrow wire shortcuts. This can also weaken narrow vessels. The same processing applies to any accepted history frame. Without a clearer aligned frame the candidate uses processed f6 alone. This compares the combined method as a whole and cannot attribute gains to individual layers.

History adapts notebook 10 to one case. Rank usable half-resolution area above or equal to 0.15 with a common sensitivity (median of the six half-maximum Hessian norms). This differs from the training-wide calibration and episode grouping. Relative rank can favor clutter. Check only scores above f6, in descending order. Estimate translation by cross-correlating masked band-pass images at half resolution. Require correlation at least 0.55, peak margin 0.05 outside four half-resolution pixels and shifts up to 16 native pixels per axis. Local motion can still misalign branches. Take the larger of current and 75% of aligned earlier response only on jointly valid pixels with current response at least 0.08 or response at least 0.20 within a five-pixel square radius. These settings are exploratory. No future cases, action labels or marked goal image enter the maps.

Review tip validity separately. For each map record visible branch coverage, lost anatomy and false lines even if routing abstains. For readable anatomy with a credible tip, compare branch choice, gaps, crossing errors and entrance direction. Keep border-only tips and unreadable cases separate. Higher connection counts alone do not show better routing. Private JSON beside each PNG includes tip source and status, history selection, route flags, projected lengths, length-to-chord ratios, entrance vectors, angles, snap gaps and processing times in the order printed by the runner. Angles compare the wire tangent with the route entrance, independent of travel direction. These are 2D diagnostics only.

### Single-frame review gate and paired classifier plan

The following protocol is proposed. The local synthetic pilot verified panel generation. The independent Perlmutter audit and classifier comparison are pending.

1. **Fix the audit sample.** Use the episode-diverse six-case split-0 training pilot above. Keep a separate challenge set for difficult cases. Audit both flagged and unflagged predictions and report each sample separately so enrichment for failures does not distort pilot coverage.
2. **Record independent marks before revealing estimates.** In a staged review, show only raw native-resolution `f6`, with action and predictions hidden. Mark the tip and a nearby proximal point on the wire. Their displacement from proximal point to tip defines the forward direction. Then reveal `goal_xy` and mark the visible vessel branch toward it and its entrance direction, or record ambiguous branch or unreadable anatomy. Save the marks before revealing cleanup, continuous vessel response and the overlay. The current combined panel already draws wire and route arrows. Highlight the actual tangent segments used for both arrows in the proposed review and keep both endpoint snap gaps visible. Verify that 0° means aligned and 180° means opposite.
3. **Set and apply the gate.** Use repeated independent human marks on training cases to set native-pixel and angular tolerances before scoring predictions. Check tip offset, tip direction and reversals, route entrance direction, agreement with the chosen branch, vessel support across the route, snap gaps, and whether cleanup removes visible anatomy or leaves artifacts that drive a prediction. Report usable and ambiguous counts over all reviewed cases, plus pass/failure counts with the number assessable for each check. Count confident-looking failures among unflagged cases. Revise the estimator or flags for unflagged reversals or unsupported routes, then repeat the gate on fresh, previously untouched training episodes. Tran reviews the evidence and approves moving to classification.
4. **Lock both inputs and the analysis after signoff.** Freeze geometry features and flags. Compare geometry alone against identical geometry plus one frozen DINOv2 embedding of cleaned `f6` before any review annotations. Fix the encoder, input preparation and pooling before fitting. Keep the encoder frozen throughout. Use the same 267 split-0 training rows and 80 validation rows in both arms, retaining ambiguous rows with shared flags and imputing missing geometry from each fold’s training rows.
5. **Fit and compare matched predictions.** Use identical episode-grouped training-only cross-validation folds, logistic heads, scaling procedure, class-weight rule, decision threshold and candidate `C` grid. Fit scaling and imputation inside each training fold and select `C` separately per arm by training-fold cross-validation. Refit on all training episodes and score validation once. Report each arm’s balanced accuracy and per-action recall, the paired balanced-accuracy difference (embedding arm minus geometry), and an interval from resampling whole validation episodes with both arms’ predictions kept together. Report discordant correctness counts in both directions and usable/ambiguous coverage with denominators. This split-0 comparison is exploratory. Reserve all 69 test rows. Action labels represent operator decisions. Keep images, marks, embeddings and per-case predictions on Perlmutter and share only aggregates.

## Independent tip and crop audit on Perlmutter

**Question.** Can a person identify the physical guidewire tip in the latest frame, and does Andrew’s frozen estimate agree well enough to inform crop coverage? The goal marker shows where the operator is aiming and can be far from the tip.

1. **Pick six split-0 training cases from six episodes.** Use the first supplied split's `train` list as zero-based row positions in `cases.jsonl`. Aim for three ADVANCE and three RETRACT. Choose all six before opening any detector overlays and start with one case.
2. **Label the latest frame independently.** Compare `goal.png` and `goal_raw.png` to locate the target, then follow the wire through `f1.png` to `f6.png` at native resolution. Mark a confident tip location in `f6.png` or flag human ambiguity. Check roadmap-to-history alignment using vessel landmarks. Use the existing model-input preview to record whether resizing makes a tip that was visible at native resolution harder to see.
3. **Compare with the frozen estimate.** Agree on a pixel tolerance at native resolution before looking at the overlays. Use the estimator from Andrew’s pinned preprocessing revision. Report agreement, missed tips, and incorrect estimates among human-confident cases. Count human-ambiguous cases separately. If available, note whether the estimate used the catheter or the border fallback. Use all selected cases as the denominator for detection, including cases where the estimator abstains. For crop coverage, score retention where both a human-confident tip and a crop are available. Report the number unscorable out of all selected cases separately.

In [Andrew’s phase 1 notebook](https://github.com/tnt07-t/waldo-guidewire-policy/blob/41bb7cfb88cf377a9b81c77a80a74ca38a6f2ec4/notebooks/preprocessing_phase_1.ipynb), set `EXAMPLES` to the preselected split-0 dataset positions in section 0. Save the independent judgments on Perlmutter before viewing overlays. Run the training-only static-mask setup in section 1 and the example predictions in section 2. The audit needs neither the full survey in section 4 nor geometric augmentation. If using the existing DINOv2 preview, the baseline fits the full RGB image into 518 × 518 with bicubic resizing and centered padding.

**Report back in aggregate.** Include the number reviewed, human-confident and ambiguous cases, resizing losses, aligned cases, estimates within tolerance, missed tips and incorrect estimates. Keep images, overlays, coordinates, IDs and per-case notes on Perlmutter.

**Use the audit to choose the next comparison.** If the estimates are reliable enough and resizing obscures otherwise visible tips, use audited tip locations to assess crop coverage. If a crop preserves the tip and the anatomical context needed for the task, consider a matched comparison with the current full view using the same frozen action model. The first audit uses the existing estimator and preview.

**Where the additional data fit.** According to the project owner's package summary, the long-horizon package provides 68 labeled frames for tip and branch-point checks plus 32 held-out frames. The 60 reviewed maps in `waldo-extra` can help assess vessel traces and junctions. Neither package supplies additional ADVANCE/RETRACT labels. Their contents and overlap with the action recordings still need verification on Perlmutter before auxiliary training.

## Sources and restrictions

Sources: project-owner instructions and the dataset-supplied `README.md` text pasted from Perlmutter on 2026-10-30. The supplied README confirms the aggregate counts, package/schema descriptions, variable history spacing, and proxy-label limitations below. Assistant tools have not directly accessed the dataset.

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

The goal image is a separate reference, NOT a seventh chronological history step. The proposal's “artery map” may refer to this image; that correspondence is unconfirmed.

Owner-reported first-record type inspection matches the listed fields: `case_id`, `episode`, `label_name`, and `render_dir` are strings; `label` is an integer; the remaining listed fields are lists. This checks first-record types only, not all records, list lengths, or image contents. Owner-reported summaries confirm 416 records and 416 unique `case_id` values.

## Preprocessing and splits

The initial DINOv2 preparation trial is documented in [APPROACHES.md](APPROACHES.md); final training preprocessing and the evaluation protocol remain open. Owner-reported structural inspection confirms `splits.json` is a list of five objects, each with `fold` (integer), `train`, `validation`, and `test` (lists).

Partition sizes by object position (not the uninspected `fold` value):

- Object 0: train 267, validation 80, test 69.
- Object 1: train 271, validation 73, test 72.
- Object 2: train 270, validation 75, test 71.
- Object 3: train 263, validation 72, test 81.
- Object 4: train 241, validation 52, test 123.

Owner-reported validation using zero-based positions in `cases.jsonl` passes for all five objects: indices are valid, every record appears exactly once across train/validation/test, and all three partition pairs have zero shared episodes. This supports row-position indexing and verifies coverage and episode separation under that interpretation. Memberships do not all match `case_id` values. The supplied README does not explicitly define indexing, and the `fold` field name alone does not establish standard five-fold cross-validation or the intended reporting protocol.

Pending verification on Perlmutter:

- Agree on the evaluation/reporting protocol and check cross-fold relationships if needed; within-split coverage and episode separation have passed under row-position indexing.
- Compare manifest, JSONL, and split definitions; check full image decoding and visual/content correctness if needed. Metadata lengths, path safety, referenced image availability, and PNG header dimensions have passed the checks below; full metadata alignment remains unverified.

## Image and metadata checks

Owner-run read-only checks on Perlmutter passed across 416 cases and 5,543 unique referenced image paths:

- Expected list lengths: seven paths, clean paths, image roles, source frames, and source times; six history offsets and depths; two goal coordinates and image dimensions.
- Last history offset and relative depth equal zero.
- Referenced paths are relative, resolve inside the dataset root, and are readable.
- PNG signatures and header dimensions match 1065 × 1050.
- 5,127 referenced paths have filesystem link counts greater than one, confirming hard links are present. This does not establish that every intended hard link was preserved.

Reported errors: none. These checks do not decode full images, verify visual content, compare all records with the manifest, or establish semantic alignment of metadata and frames. The path count is not a count of unique image contents or filesystem inodes.

Proposed preprocessing and loader shapes are recorded in `APPROACHES.md`; they are suggestions, not dataset requirements.

## Visual observations

Owner-reported visual inspection on Perlmutter, 2026-11-03.
How many cases were inspected was not specified; these are not claims about every case.

- `goal_xy` uses the same pixel coordinates as the history frames; the goal image shows the same view.
- The guidewire appears dark, about 3-4 px wide and long relative to its width.
- History frames are black and white (grayscale content).
- The view does not shift between frames within a case.
- Typical tip distance from `goal_xy` is not yet known.

Two raw case records from one episode, shared by the owner on 2026-11-03, are consistent with the coordinate fact and add the following.
They cover two records only and cannot confirm the visual facts above.

- The goal image is a real frame of the same episode: `clean_paths[0]` is an unannotated frame under `frames/<episode>/`, and `source_frames[0]` and `source_times_s[0]` give its frame index and time.
- Both records share the same goal frame and identical `goal_xy`, so cases within an episode can share one target.
- The goal frame's time is not tied to the history window: in one record it fell inside the window, in the other about 4 s before its start (about 8 s before now).
- History spacing was a uniform 0.8 s (48 source frames, so about 60 fps) in both records.
- `case_id` ends with the source frame index of the now frame.
- In both records `depth_relative_mm` rose over the window (the wire advanced 13.6 mm and 26.1 mm), yet the label was RETRACT.

## Verification log

- 2026-10-30 — Dataset validation [completed for stated checks; owner-run on Perlmutter]. Confirmed 416 unique cases, 120 episodes, labels 0:157 and 1:259. All five supplied split objects pass index bounds, exact once-only coverage, and zero shared episodes between partitions under zero-based record indexing. Across 5,543 referenced image paths, metadata-length, zero-ending depth/time, path safety/readability, and PNG header/dimension checks reported no errors; 5,127 paths have multiple hard links. Supplied dataset README reviewed. No data changed. Remaining limits: full decoding, visual/content correctness, semantic metadata alignment, manifest consistency, and cross-fold evaluation protocol are not verified. Subsequent raw-reader tests and one-case decoding/display are recorded in [Group 2 progress](grp2/PROGRESS.md); these do not establish full-dataset decoding or semantic correctness. Do not repeat completed checks without a changed copy, code change, or concrete concern.

## Open questions

The [before-GRU evaluation runner](EVALUATION.md) now consumes one explicitly selected supplied train/validation split and checks episode/row separation against test membership. It does not open test images or evaluate test labels. This development protocol does not resolve the intended five-split final reporting procedure. Private prediction files remain on Perlmutter; no dataset records were accessed for local implementation.

- What do the five splits mean, and which evaluation protocol should the team use?
- Does “artery map” mean the supplied goal reference?
- What correction format and review process should the team adopt?
