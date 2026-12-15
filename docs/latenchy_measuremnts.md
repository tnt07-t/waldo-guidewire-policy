# Measurements

## p1 closeset 38

Comparison of `baseline` and `closest38` from `summary.json`, using seeds 0, 1, and 2. Each run evaluates 80 examples: 34 retract and 46 advance.

### Mean results

Means are calculated across the three seeds. Percentage-point changes apply to accuracy and recall; other changes use the metric's original scale.

| Metric | Baseline | Closest38 | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 68.75% | 69.58% | +0.83 pp |
| Balanced accuracy | 68.22% | 69.97% | +1.75 pp |
| Retract recall | 64.71% | 72.55% | +7.84 pp |
| Advance recall | 71.74% | 67.39% | -4.35 pp |
| ROC AUC | 0.695226 | 0.697357 | +0.002131 |
| Advance average precision | 0.774159 | 0.785107 | +0.010948 |
| Log loss (lower is better) | 0.723545 | 0.703790 | -0.019755 |
| Brier score (lower is better) | 0.237953 | 0.236027 | -0.001926 |

### Per-seed results

Values below are rounded to six decimal places. Confusion matrices use rows for true labels and columns for predicted labels, ordered `[retract, advance]`, consistent with the reported recalls.

| Variant | Seed | Best epoch | n | Accuracy | Balanced accuracy | Retract recall | Advance recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0 | 18 | 80 | 0.712500 | 0.692455 | 0.558824 | 0.826087 |
| Baseline | 1 | 14 | 80 | 0.637500 | 0.638747 | 0.647059 | 0.630435 |
| Baseline | 2 | 8 | 80 | 0.712500 | 0.715473 | 0.735294 | 0.695652 |
| Closest38 | 0 | 5 | 80 | 0.700000 | 0.704604 | 0.735294 | 0.673913 |
| Closest38 | 1 | 14 | 80 | 0.675000 | 0.675192 | 0.676471 | 0.673913 |
| Closest38 | 2 | 8 | 80 | 0.712500 | 0.719309 | 0.764706 | 0.673913 |

| Variant | Seed | Confusion matrix | ROC AUC | Advance average precision | Log loss | Brier score |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline | 0 | `[[19, 15], [8, 38]]` | 0.732097 | 0.824902 | 0.702980 | 0.225806 |
| Baseline | 1 | `[[22, 12], [17, 29]]` | 0.636829 | 0.700518 | 0.736294 | 0.253560 |
| Baseline | 2 | `[[25, 9], [14, 32]]` | 0.716752 | 0.797057 | 0.731361 | 0.234492 |
| Closest38 | 0 | `[[25, 9], [15, 31]]` | 0.693734 | 0.784561 | 0.665331 | 0.228981 |
| Closest38 | 1 | `[[23, 11], [15, 31]]` | 0.664322 | 0.752827 | 0.722046 | 0.247207 |
| Closest38 | 2 | `[[26, 8], [15, 31]]` | 0.734015 | 0.817933 | 0.723994 | 0.231893 |

## p1 keep40

Comparison of `baseline` and `keep40` from `summary.json`, using seeds 0, 1, and 2. Each run evaluates 80 examples: 34 retract and 46 advance.

### Mean results

Means are calculated across the three seeds. Percentage-point changes apply to accuracy and recall; other changes use the metric's original scale.

| Metric | Baseline | Keep40 | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 68.75% | 68.33% | -0.42 pp |
| Balanced accuracy | 68.22% | 68.37% | +0.15 pp |
| Retract recall | 64.71% | 68.63% | +3.92 pp |
| Advance recall | 71.74% | 68.12% | -3.62 pp |
| ROC AUC | 0.695226 | 0.695652 | +0.000426 |
| Advance average precision | 0.774159 | 0.773541 | -0.000618 |
| Log loss (lower is better) | 0.723545 | 0.701507 | -0.022038 |
| Brier score (lower is better) | 0.237953 | 0.232649 | -0.005303 |

### Per-seed results

Values below are rounded to six decimal places. Confusion matrices use rows for true labels and columns for predicted labels, ordered `[retract, advance]`, consistent with the reported recalls.

| Variant | Seed | Best epoch | n | Accuracy | Balanced accuracy | Retract recall | Advance recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0 | 18 | 80 | 0.712500 | 0.692455 | 0.558824 | 0.826087 |
| Baseline | 1 | 14 | 80 | 0.637500 | 0.638747 | 0.647059 | 0.630435 |
| Baseline | 2 | 8 | 80 | 0.712500 | 0.715473 | 0.735294 | 0.695652 |
| Keep40 | 0 | 18 | 80 | 0.687500 | 0.689898 | 0.705882 | 0.673913 |
| Keep40 | 1 | 17 | 80 | 0.675000 | 0.667519 | 0.617647 | 0.717391 |
| Keep40 | 2 | 3 | 80 | 0.687500 | 0.693734 | 0.735294 | 0.652174 |

| Variant | Seed | Confusion matrix | ROC AUC | Advance average precision | Log loss | Brier score |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline | 0 | `[[19, 15], [8, 38]]` | 0.732097 | 0.824902 | 0.702980 | 0.225806 |
| Baseline | 1 | `[[22, 12], [17, 29]]` | 0.636829 | 0.700518 | 0.736294 | 0.253560 |
| Baseline | 2 | `[[25, 9], [14, 32]]` | 0.716752 | 0.797057 | 0.731361 | 0.234492 |
| Keep40 | 0 | `[[24, 10], [15, 31]]` | 0.703964 | 0.768254 | 0.706826 | 0.235903 |
| Keep40 | 1 | `[[21, 13], [13, 33]]` | 0.690537 | 0.778068 | 0.737663 | 0.231059 |
| Keep40 | 2 | `[[25, 9], [16, 30]]` | 0.692455 | 0.774301 | 0.660033 | 0.230986 |

## p1 closest44

Comparison of `baseline` and `closest44` from `summary.json`, using seeds 0, 1, and 2. Each run evaluates 80 examples: 34 retract and 46 advance.

### Mean results

Means are calculated across the three seeds. Percentage-point changes apply to accuracy and recall; other changes use the metric's original scale.

| Metric | Baseline | Closest44 | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 68.75% | 69.58% | +0.83 pp |
| Balanced accuracy | 68.22% | 68.31% | +0.09 pp |
| Retract recall | 64.71% | 59.80% | -4.90 pp |
| Advance recall | 71.74% | 76.81% | +5.07 pp |
| ROC AUC | 0.695226 | 0.708227 | +0.013001 |
| Advance average precision | 0.774159 | 0.773801 | -0.000358 |
| Log loss (lower is better) | 0.723545 | 0.669783 | -0.053762 |
| Brier score (lower is better) | 0.237953 | 0.228897 | -0.009056 |

### Per-seed results

Values below are rounded to six decimal places. Confusion matrices use rows for true labels and columns for predicted labels, ordered `[retract, advance]`, consistent with the reported recalls.

| Variant | Seed | Best epoch | n | Accuracy | Balanced accuracy | Retract recall | Advance recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0 | 18 | 80 | 0.712500 | 0.692455 | 0.558824 | 0.826087 |
| Baseline | 1 | 14 | 80 | 0.637500 | 0.638747 | 0.647059 | 0.630435 |
| Baseline | 2 | 8 | 80 | 0.712500 | 0.715473 | 0.735294 | 0.695652 |
| Closest44 | 0 | 26 | 80 | 0.712500 | 0.700128 | 0.617647 | 0.782609 |
| Closest44 | 1 | 24 | 80 | 0.687500 | 0.666880 | 0.529412 | 0.804348 |
| Closest44 | 2 | 29 | 80 | 0.687500 | 0.682225 | 0.647059 | 0.717391 |

| Variant | Seed | Confusion matrix | ROC AUC | Advance average precision | Log loss | Brier score |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline | 0 | `[[19, 15], [8, 38]]` | 0.732097 | 0.824902 | 0.702980 | 0.225806 |
| Baseline | 1 | `[[22, 12], [17, 29]]` | 0.636829 | 0.700518 | 0.736294 | 0.253560 |
| Baseline | 2 | `[[25, 9], [14, 32]]` | 0.716752 | 0.797057 | 0.731361 | 0.234492 |
| Closest44 | 0 | `[[21, 13], [10, 36]]` | 0.732097 | 0.803724 | 0.672530 | 0.222830 |
| Closest44 | 1 | `[[18, 16], [9, 37]]` | 0.705882 | 0.754376 | 0.651552 | 0.227330 |
| Closest44 | 2 | `[[22, 12], [13, 33]]` | 0.686701 | 0.763302 | 0.685266 | 0.236531 |
