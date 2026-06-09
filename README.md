# Dynamic Batching for Transformer Inference

This project benchmarks batching policies for transformer text-generation inference on a single machine. It compares request-by-request inference, fixed-size batching, and dynamic batching with a maximum wait window.

The core server is an in-process `asyncio` scheduler. It supports a real Hugging Face/PyTorch backend for GPU experiments and a deterministic mock backend for development, tests, and machines without a working NVIDIA driver.

## Setup

Create an environment and install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,plots]'
```

For real transformer inference, also install:

```bash
python -m pip install -e '.[transformers]'
```

The default transformer model is `distilgpt2`. You can use `gpt2`, `facebook/opt-350m`, or another Hugging Face causal language model with `--model`.

## Quick Smoke Benchmark

This command uses the mock backend and should run without a GPU:

```bash
python -m dynamic_batching.benchmark \
  --backend mock \
  --policy none,fixed,dynamic \
  --clients 2,8 \
  --arrival-rate 4,16 \
  --max-batch-size 1,4 \
  --max-wait-ms 5,25 \
  --duration-sec 2 \
  --output results/mock_benchmark.csv
```

The benchmark writes request-level rows to the CSV file and aggregate summaries to `results/mock_benchmark_summary.json`.

## GPU Benchmark

After installing PyTorch and Transformers with CUDA support, run:

```bash
python -m dynamic_batching.benchmark \
  --backend transformers \
  --model distilgpt2 \
  --policy none,fixed,dynamic \
  --clients 4,16 \
  --arrival-rate 8,32 \
  --max-batch-size 1,4,8 \
  --max-wait-ms 5,10,25,50 \
  --prompt-len 32 \
  --max-new-tokens 32 \
  --duration-sec 20 \
  --output results/gpu_benchmark.csv
```

If CUDA is unavailable, the transformer backend falls back to CPU. The mock backend remains the recommended path for scheduler debugging.

## Plot Results

Install the plotting extra, then run:

```bash
python -m dynamic_batching.plot_results \
  --input results/mock_benchmark.csv \
  --output-dir results/plots
```

Plots include requests per second, tokens per second, average latency, p95 latency, average batch size, and GPU memory/utilization when available.

## Report

The current report draft is in `REPORT.md`. The main GPU benchmark used for that draft writes:

- `results/gpu_report.csv`
- `results/gpu_report_summary.json`
- `results/gpu_plots/*.png`

The mock benchmark used for validation writes:

- `results/mock_report.csv`
- `results/mock_report_summary.json`
- `results/plots/*.png`

The real Hugging Face/PyTorch CPU sanity check writes:

- `results/tiny_transformers_report.csv`
- `results/tiny_transformers_report_summary.json`
- `results/tiny_transformers_plots/*.png`

## Output Columns

Request rows include the policy, backend, model, workload settings, latency, queue wait time, inference time, batch size, generated tokens, GPU memory, and GPU utilization when measurable.

## Tests

```bash
pytest
```
