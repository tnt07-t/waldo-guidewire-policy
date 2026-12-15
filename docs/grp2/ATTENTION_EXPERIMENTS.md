# CNN–attention development experiments

## Current conclusion — 2026-11-05

Feature standardization resolved a major training obstacle in the latest+goal
MLP. Generalization remains weak: training reaches 100% balanced accuracy while
validation returns near chance. Higher dropout and weight decay produced no
clear validation-BA improvement. No final model is selected.

Historical images have not demonstrated a benefit in the tested pipelines.
Their usefulness remains unresolved because training failures, input conditioning
and architecture differ across comparisons. Metadata necessity and goal-marker
understanding are not established.

## Shared development protocol

| Item | Setting |
|---|---|
| Data | Supplied split position 0: 267 training, 80 validation, 69 reserved test cases; episode/row separation checked |
| Inputs | Marked goal reference; up to six chronological images; aligned relative depth/time where enabled |
| Image encoder | Frozen ImageNet-pretrained ResNet-18, 512 features/image; separate goal/history roles |
| Preparation | Full-view RGB resize/pad to 518 square; pretrained pixel normalization |
| Head | 64-unit hidden classifier; activation and temporal processing specified per experiment |
| Optimization | AdamW, learning rate .001, batch 32, training-derived class weights, gradient clip 1 |
| Default regularization | Dropout .1, weight decay .001 |
| Budget | Seed 0, at most 100 epochs, patience 15 |
| Selection | Earliest strictly highest validation balanced accuracy; threshold .5 |
| Reporting | Accuracy, BA, both recalls, AUC, loss; initial/selected/final states kept distinct |

**BA** is the average of RETRACT and ADVANCE recall. Training loss during updates
includes class weighting/dropout; full-partition evaluation loss is unweighted
cross-entropy with dropout disabled. Selected checkpoints are the reported
models; final checkpoints are diagnostic. Validation is reused for development,
so scores are not unbiased final estimates. Test data remains untouched.

## Approaches implemented

| Runner model | Predictive inputs | Trainable parameters at width 64 |
|---|---|---:|
| `latest_mlp` | Latest image + goal + all depth/time pairs | 66,498 |
| `mean_mlp` | Mean of six image embeddings + goal + all depth/time pairs | 66,498 |
| `attention` | Six aligned image/depth/time steps, then late goal fusion | 103,874 |
| `latest_goal_mlp` | Latest image + goal; no metadata | 65,730 |
| `goal_metadata_mlp` | Goal + all depth/time pairs; no history imagery | 33,730 |

Static and mean pooling provide inexpensive reference heads for testing whether
history adds value. Projection limits temporal computation; positions represent
order; the final MLP provides nonlinear prediction. These are design hypotheses,
not demonstrated advantages.

Attention projects each 514-value step to 64, adds learned positions, applies
one four-head Transformer encoder layer, and joins the final-position summary
with the 512-value goal. The final MLP maps 576→64→2. Attention operates across
frames, not pixels. Internal attention feedforward uses GELU; the classifier
initially used ReLU and later supports LeakyReLU (.01 negative slope).

Optional GRU/LSTM controls and width/position sweeps exist in code but are not
completed experiments in this log. These controls do not replace teammate models.

## Completed development results

All rows use the protocol above unless the change column specifies otherwise.
Scores are validation-selected, owner-reported aggregates. Repeated diagnostic
runs reproduced earlier displayed scores and are not independent experiments.

| Date | Model / change | Selected train BA | Selected validation BA | Outcome |
|---|---|---:|---:|---|
| Nov 3 | Latest MLP, raw features, ReLU | .577 | .597 | Fast static reference; later validation deteriorates |
| Nov 3 | Mean-history MLP, raw features, ReLU | .596 | .601 | Tiny BA difference; substantially slower |
| Nov 3 | Attention, raw features, ReLU | .500 | .500 | Epoch-1 checkpoint predicts RETRACT throughout validation |
| Nov 4 | Latest+goal, raw features, ReLU | .500 | .500 | Subsequent health check confirms inactive hidden layer |
| Nov 4 | Goal+metadata, raw features, ReLU | .575 | .561 | Final train/validation BA .637/.490 |
| Nov 5 | Latest+goal, raw features, LeakyReLU | .500 | .500 | Gradients restored; weak score separation/generalization |
| Nov 5 | Latest+goal, standardized, LeakyReLU | .964 | .588 | Training fit restored; strong overfitting remains |
| Nov 5 | Same, dropout .3 | .941 | .584 | Modest probability-metric improvement; no clear BA gain |
| Nov 5 | Same reference, weight decay .01 | .964 | .588 | Negligible change in this short run |

Latest MLP retract/advance recalls were .824/.370; mean-history recalls were
.941/.261. The small BA difference conceals a stronger retract bias, not balanced
improvement. The full static reference reproduces .597 BA in the input-control run.
Comparisons across different normalization/activation settings cannot isolate
metadata value. Latest+goal versus goal+metadata changes two input sources.
Parameter counts also differ; no input or encoder superiority is established.
