# Experiment Guide

## Research Questions

This project studies when dynamic batching improves throughput, how much latency it adds, and which wait windows or batch sizes work best under different request loads.

## Suggested Matrix

Start with the mock backend to validate the benchmark machinery:

```bash
python -m dynamic_batching.benchmark \
  --backend mock \
  --policy none,fixed,dynamic \
  --clients 1,4,16 \
  --arrival-rate 2,8,32 \
  --max-batch-size 1,4,8 \
  --max-wait-ms 5,10,25,50 \
  --duration-sec 5 \
  --output results/mock_matrix.csv
```

Then repeat on the transformer backend with longer durations:

```bash
python -m dynamic_batching.benchmark \
  --backend transformers \
  --model distilgpt2 \
  --policy none,fixed,dynamic \
  --clients 1,4,16 \
  --arrival-rate 2,8,32 \
  --max-batch-size 1,4,8 \
  --max-wait-ms 5,10,25,50 \
  --prompt-len 16,32 \
  --max-new-tokens 16 \
  --duration-sec 30 \
  --output results/distilgpt2_matrix.csv
```

The current CLI accepts one prompt length per invocation, so run separate commands for different prompt lengths.

## Metrics to Report

Use request-level CSV rows for latency distributions and summary JSON rows for high-level comparisons:

- requests per second
- tokens per second
- average latency
- p95 latency
- average queue wait
- average batch size
- peak GPU memory when CUDA is available

## Expected Interpretation

Dynamic batching should usually help most at moderate or high arrival rates, where the wait window can collect useful batches without waiting the full timeout. At low arrival rates, it may mostly add queueing delay. Fixed batching is useful as a contrast because it can maximize batch size but risks poor tail latency when traffic is sparse.

