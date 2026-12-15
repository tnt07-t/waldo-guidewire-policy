# Timing Base38

Follow the [Perlmutter setup](../README.md#reproduce-the-main-runs) and run `bash scripts/base38.sh 0`. The script times the selected Model C checkpoint after two warmups. It reports median and p95 time for up to 16 evenly spaced validation decisions, from decoded frames through the classifier. Disk reads and training are excluded.

## Replay a saved checkpoint

Use the same dataset and split in a shell with one visible A100. Set `RESULTS` to the results directory printed by the script.

```sh
RESULTS="$PSCRATCH/base38-split0-REPLACE_WITH_RUN_ID/results"
python -m guidewire.pipeline.profile_latency \
  --split-position 0 --history-frames 6 --crop-encoder none \
  --head "$RESULTS/base38.pt" --workers 1 4 8
```

The profiler reconstructs the static overlay mask from the training partition, checks the optimized path against the reference, and prints timing comparisons for each worker count. Use worker counts within your CPU allocation. For split 1, change both the path and split position.
