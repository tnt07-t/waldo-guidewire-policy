# CNN–GRU baseline

The working architecture is frozen ResNet-18, shared LayerNorm and 512-to-64
projection, a one-layer GRU with hidden size 64, and a 128-to-64-to-2 MLP. The
head has 67,586 trainable parameters. Depth/time normalization uses training
statistics. The goal is a separate reference, not a history step.

The classifier returns probabilities in class order `[RETRACT, ADVANCE]`.
Training and evaluation pass `return_logits=True` for class-weighted
cross-entropy. Softmax is not an overfitting remedy.

The shared frozen-feature evaluation (scikit-learn probe on detached ResNet features, CNN kept frozen) is recorded in [EVALUATION.md](../EVALUATION.md); it does not verify this GRU path.

See the [regularization configurations and commands](NEXT_EXPERIMENTS.md) and [detector comparison](DETECTOR_PIPELINE.md).
