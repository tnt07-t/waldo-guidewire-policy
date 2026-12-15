# Fast guidewire advance and retract decisions

Team 21, Four Caffeinated Cows: Suhani Aggarwal, Sabrina Zheng, Andrew Zhang, and Tran Tran.  
Advisor: Jamal Hashim, `jah649@cornell.edu`, GitHub `@jamalh110`.

This project predicts the next operator action, ADVANCE or RETRACT, at a short-horizon decision point. The input is a target-marked goal image, six recent X-rays, and the relative depth and time history. The labels are the expert’s recorded next move.

Code: <https://github.com/tnt07-t/waldo-guidewire-policy>.  
Project Waldo: <https://projectwaldo.ai/>.

**[Run Base38, the final model](#run-base38)** after completing the [Perlmutter setup](#reproduce-the-main-runs).

## Task

Project Waldo is building an agent for the first step of an angioplasty: steering a guidewire through the coronary arteries to a blockage. The agent drives a Corindus CorPath GRX catheter robot on a Mentice simulator. The live view is an X-ray. The guidewire is a thin dark curve, about 3–4 pixels wide, and the only actions are advance and retract.

Project Waldo recorded 512 expert procedures, 11.1 hours, with the robot actions logged against the video. The short-horizon task asks, at each decision point, whether the next move should be advance or retract. Hosted vision-language models reach higher agreement with the expert, and they are slow. Astra agrees with the cardiologist 82% of the time and takes 3–4 seconds per decision. Always answering ADVANCE scores 62%. A useful model for this task has to be accurate and fast on one GPU.

The short-horizon package contains 416 decisions from 120 episodes: 259 ADVANCE and 157 RETRACT. Classes are imbalanced, so accuracy is reported overall and for each action. Balanced accuracy is the mean of RETRACT recall and ADVANCE recall at a cutoff of 0.5. The results in this report are validation scores from the supplied splits. The test partitions were held out.

Training and latency measurement used Perlmutter A100s. The recorded heuristic latency used one A100.

## Method

**Base38** is Model C, the six-frame numeric baseline. It uses the heuristic wire detector and the original latest-frame vessel route. The classifier receives 15 tip, centroid and route measurements, 11 history summaries, six relative depths and six time offsets. A 64-unit hidden layer with ReLU and dropout feeds two action scores. The X-rays supply geometry directly, so the model needs no image encoder weights.

The crop comparison adds image embeddings. A rule-based detector finds the wire, places a crop around the goal and the latest frame, and a frozen ResNet-18 encodes those two crops. Geometry describes the tip, the wire, the vessel route toward the goal, and how that relation changes across the six frames. Depth and time enter the same classifier.

```text
six history frames -> wire masks and crop location
goal + latest frame -> 512 px crop -> 518 x 518 RGB -> frozen ResNet-18
full frames -> tip, centroid, vessel route, and history summaries
depth and time
  -> small MLP
  -> RETRACT / ADVANCE
```

The second model family is the geometry transformer. Each decision keeps 128 image patches and attaches wire and vessel measurements to those patches. Attention uses distance along the vessels, then follows the same patch through time. The vote averages three trained seeds. The stronger wire input keeps the strongest detected segment and the continuous wire-filter response.

An nnU-Net wire segmenter was trained and then used in the same crop-and-geometry pipeline. Its masks followed the visible wire. On the action task, the heuristic detector scored higher, so the heuristic detector is the front end used for steering.

Earlier image-only heads, including frozen ResNet and DINOv2 classifiers and short temporal models, stayed near the low 60s in balanced accuracy. Whole-frame embeddings blur a wire this thin, and adding visual history did not raise the action score enough to keep those heads as the main method.

## Results

| Model | Validation balanced accuracy | Notes |
|---|---:|---|
| **Base38** | **68.22% on split 0** | Three-seed mean accuracy 68.75%, RETRACT recall 64.71%, ADVANCE recall 71.74%. |
| **Base38** | **69.19% on split 1** | Three-seed mean accuracy 68.49%, RETRACT recall 79.41%, ADVANCE recall 58.97%. |
| Heuristic crop + geometry | 70.16% on split 0 | Mean of three seeds. RETRACT recall 82.35%, ADVANCE recall 57.97%, overall accuracy 68.33%. |
| Heuristic crop + geometry | 59.59% on split 1 | Same setup. The split 0 score did not repeat. |
| Crop only | 64.92% on split 0 | Same comparison, without the geometry features. |
| nnU-Net crop + geometry | 59.93% on split 0 | Learned masks, with a different crop center and detector geometry. |
| Geometry transformer, depth and time | 68.61% on split 0 | Heuristic masks. More stable across seeds than the full-series transformer. |
| Geometry vote, graded wire response | 70.63% on split 1 | Overall accuracy 71.23%. |
| Same vote | 66.76% mean on splits 1–4 | Split scores 70.63%, 63.19%, 63.87%, and 69.35%. |
| Geometry vote, five episode-grouped folds | 57.03% | 347 cases. The overlapping split averages were higher than this fold score. |

A later cached rerun of heuristic crop + geometry scored 72.36% mean balanced accuracy on split 0. The cache provenance for that rerun is unresolved.

On one A100, the earlier heuristic crop + geometry path took 98.30 ms median and 108.04 ms p95 per decision. That timing starts from decoded frames and uses a newly initialized head. The trained geometry vote took about 1.5 seconds median from decoded frames on splits 1–4, and about 2.4–2.8 seconds when image reading was included.

The split 0 crop-and-geometry score is above the 62% always-advance accuracy floor and below Astra’s 82%. The same model is much faster than Astra’s 3–4 second decision time. Split 1 and the five-fold geometry check show that the higher single-split scores are not yet stable across episodes.

## Design changes

The first models read whole-frame embeddings. That was a direct test of whether a pretrained encoder could see the action. Validation scores stayed near 55–61% balanced accuracy, and several models fit the training set much more closely than the validation set. A 3–4 pixel wire shrinks further when the frame is resized for the encoder, so the later models measure the wire and the vessels at native resolution.

Crops were kept only when the physical tip stayed in the window. A 512-pixel crop centered on the goal held the marked tip, with a 32-pixel margin, in 5 of 30 tuning cases. Crops centered on the detected wire held it in 27 of 30. The action pipeline therefore places the crop from the wire detector.

Geometry became the main representation because the decision is about the wire’s relation to the vessel route and the goal. The transformer uses soft wire and vessel maps. Hard tip tracks and vessel graphs were too brittle to be the only input. On split 0, dropping the derived route summaries from the transformer’s time branch raised balanced accuracy from 63.60% to 65.84%. The later vote uses that simpler time branch.

Combining the wire crop with geometry produced the strongest matched split 0 arm, 70.16%. Crop alone scored 64.92% in the same comparison. Adding those geometry features was the change that moved the crop model.

The geometry vote first used a binary strongest-segment mask and scored 56.49% on split 1. Restoring the continuous wire response, while keeping the same segment rule, raised that split to 70.63%. Graded wire evidence mattered for this model. The 70.63% score did not repeat on splits 2–4.

Episode-grouped folds were added because validation cases can overlap across the supplied splits. Scoring each development episode once lowered the geometry-vote result to about 57% balanced accuracy. That check is the stricter reading of the geometry vote.

nnU-Net reached 0.810 mean Dice and 0.972 mean clDice on six wire-segmentation images. The matched action run scored 59.93%. Mask quality on those images did not produce a better ADVANCE/RETRACT model, so steering kept the heuristic detector.

Decision time was measured on the full path, from frames to the action. The first crop-and-geometry timers took several seconds because cleanup and wire extraction ran more than once. That version shares that work and overlaps CPU stages with GPU filtering. The 98 ms figure is the latency of that path.

## Reproduce the main runs

Run these commands on Perlmutter. Keep images, marks, masks, predictions, and checkpoints under `$PSCRATCH`. Use a new output directory for each run.

```sh
module load conda
conda env update -n final_project_env -f environment.yml
conda activate final_project_env
```

```sh
salloc --account=YOUR_GPU_ACCOUNT --constraint=gpu --qos=shared_interactive \
  --nodes=1 --ntasks=1 --cpus-per-task=32 --gpus=1 --time=01:00:00
srun --ntasks=1 --cpus-per-task=32 --gpus=1 --pty bash -i
```

```sh
conda activate final_project_env
export DATA_DIR="${PSCRATCH:?PSCRATCH must be set}/CS5470_FinalProject/shorthorizon2"
export HF_HOME="$PSCRATCH/waldo-cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$PSCRATCH/waldo-cache/torch"
mkdir -p "$HF_HUB_CACHE" "$TORCH_HOME"
test -f "$DATA_DIR/cases.jsonl" && test -f "$DATA_DIR/splits.json"
```

If the dataset is not already in scratch, copy it once:

```sh
mkdir -p "$PSCRATCH/CS5470_FinalProject"
cp -a /global/cfs/cdirs/m4999/studentdata/shorthorizon2 "$PSCRATCH/CS5470_FinalProject/shorthorizon2"
```

Skip that copy when `$DATA_DIR` already exists.

### Run Base38

Update the environment on the login node first, including for existing installs.
From the repository root in the GPU shell, run one split at a time.

```sh
conda run --no-capture-output -n final_project_env bash scripts/base38.sh 0
# Repeat on the second supplied split if needed
conda run --no-capture-output -n final_project_env bash scripts/base38.sh 1
```

The launcher prints the Python executable before checking dependencies. If it points outside `final_project_env`, deactivate any nested virtualenv and unset `WALDO_PYTHON` before retrying.

Each invocation trains seeds 0, 1 and 2 with six frames, heuristic detection and `--crop-encoder none`. Validation balanced accuracy selects the checkpoint. The script times that trained model on up to 16 decoded validation cases and leaves the test partition untouched.

The script prints a fresh `$PSCRATCH/base38-split<split>-<id>/results` directory. Open `summary.md` for scores and latency. In `metrics.json`, check `arms.heuristic_geometry_metadata.linear_inputs` is 38 and `timing.heuristic_geometry_metadata.cached_prediction_mismatches` is zero. The selected weights are in `base38.pt` and the ADVANCE probabilities in validation order are in `base38-validation-probability.npy`. See [timing a saved checkpoint](docs/LATENCY.md) to rerun inference.

### Heuristic crop and geometry

This trains the crop-and-geometry model and the two geometry transformers on one split.

```sh
python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --wire-detector heuristic --geometry-transformer \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$PSCRATCH/waldo-pipeline-cache/split0" \
  --output-dir "$PSCRATCH/waldo-pipeline/heuristic-geometry-split0-$(date +%Y%m%d-%H%M%S)"
```

Use `--split-position 1` and a matching cache directory for split 1. Leave out `--geometry-transformer` to train only the crop-and-geometry model. Scores are in `summary.md` and `metrics.json`. Report each class recall as the mean of the three seed recalls in `metrics.json`.

`--benchmark` times the crop-and-geometry path on up to 16 validation cases. To profile the crop comparison with a fresh head on one A100:

```sh
python -m guidewire.pipeline.profile_latency --split-position 0 --fresh-head
```

### Geometry transformers

`--geometry-transformer` trains:

- `geometry`: patch geometry, vessel-distance attention, and the full time series
- `geometry_metadata_series`: the same patch geometry, with depth and time as the time series

To train those arms from a saved geometry cache:

```sh
python -m guidewire.geometry extract \
  --data-dir "$DATA_DIR" --split-position 0 --device cuda \
  --output-dir "$PSCRATCH/geometry/split0-$(date +%Y%m%d-%H%M%S)"

python -m guidewire.geometry train \
  --cache-dir "$CACHE_DIR" \
  --output-dir "$PSCRATCH/geometry/split0-arms-$(date +%Y%m%d-%H%M%S)" \
  --device cuda --seeds 3 --epochs 100 --patience 15 \
  --arms geometry custom --base geometry --series metadata \
  --name geometry_metadata_series --save-checkpoints
```

Set `CACHE_DIR` to the extraction directory. `--seeds 3` trains seeds 0, 1, and 2.

The three-seed vote:

```sh
python -m guidewire.pipeline.geometry_vote \
  --data-dir "$DATA_DIR" --split-position 1 --device cuda \
  --wire-input strongest-soft \
  --output-dir "$PSCRATCH/waldo-pipeline/geometry-vote-split1-$(date +%Y%m%d-%H%M%S)"
```

`strongest-soft` is the graded-wire vote used for the 70.63% split 1 result.

The five-fold check:

```sh
OUT="$PSCRATCH/waldo-pipeline/geometry-cv-v1"
python -m guidewire.pipeline.geometry_cv --data-dir "$DATA_DIR" --output-dir "$OUT" --plan
sbatch -A YOUR_GPU_ACCOUNT scripts/geometry_cv.sbatch "$DATA_DIR" "$OUT"
python -m guidewire.pipeline.geometry_cv --data-dir "$DATA_DIR" --output-dir "$OUT" --summarize
```

Run the last command after all five array tasks finish.

### nnU-Net comparison

```sh
source scripts/nnunet/env.sh
MODEL="$PSCRATCH/waldo-nnunet/results/Dataset503_GuidewireWire/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d"

python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --compare --geometry-transformer \
  --nnunet-model "$MODEL" \
  --nnunet-splits "$nnUNet_preprocessed/Dataset503_GuidewireWire/splits_final.json" \
  --marks-csv "$PSCRATCH/waldo-wire-annotations/tip_marks_split0.csv" \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$PSCRATCH/waldo-pipeline-cache/split0" \
  --output-dir "$PSCRATCH/waldo-pipeline/compare-geometry-split0-$(date +%Y%m%d-%H%M%S)"
```

Validation cases from a segmenter-training episode are left out. Training masks come from the fold that held that episode out.

## Data

Split 0 has 267 training, 80 validation, and 69 test cases. Split 1 has 271, 73, and 72. `split_position` is the zero-based split in `splits.json`. Training fits the model. Validation selects the checkpoint by balanced accuracy. Test cases stay unused.

The dataset stays on Perlmutter. Shared files may include aggregate scores only.

## Repository

```text
guidewire/pipeline/     Base38, crop + geometry, geometry vote, five-fold check, latency
guidewire/geometry/     patch geometry and transformer training
guidewire/nnunet/       wire segmentation
guidewire/data/         case reader and crop preparation
guidewire/encoders/     frozen ResNet-18 and DINOv2
docs/                   experiment notes
tests/                  python -m unittest discover -s tests
```

Further notes: [benchmark progress](docs/BENCHMARK_PROGRESS.md), [crop and geometry pipeline](docs/grp1/DETECTOR_PIPELINE.md), [geometry transformer](docs/grp2/GEOMETRY_TRANSFORMER.md), [latency](docs/LATENCY.md), and [dataset](docs/DATASET.md).
