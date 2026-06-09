# Dynamic Batching Policies for Transformer Inference

## Abstract

This project studies how batching policies affect latency and throughput in a transformer inference serving system. I implemented an `asyncio`-based inference scheduler with three policies: no batching, fixed-size batching, and dynamic batching with a maximum batch size and maximum wait time. The system supports both a mock inference backend for repeatable local testing and a Hugging Face/PyTorch backend for real transformer inference. The final experiment ran `distilgpt2` on CUDA and collected 144 benchmark configurations, showing that batching can substantially improve token throughput and reduce latency under heavier request load.

## 1. Introduction

Transformer inference is expensive because each request requires neural network computation. Serving requests one at a time can minimize queueing delay, but it may underutilize parallel hardware. Batching requests can improve hardware efficiency by processing multiple prompts together, but it can also increase user-visible latency because requests may wait in a queue before inference begins.

The main research question is:

**How do different batching policies affect throughput, latency, and batching efficiency for transformer inference on a single machine?**

This project focuses on three policies:

- **No batching:** process each request independently.
- **Fixed-size batching:** collect up to a configured batch size before inference, with a timeout to avoid deadlock under low traffic.
- **Dynamic batching:** process a batch when it reaches the maximum batch size or when the maximum wait window expires.

## 2. System Design

The system is implemented as an in-process Python service using `asyncio`. Clients submit requests concurrently to an `InferenceScheduler`. Each submitted request is placed into an `asyncio.Queue` with a per-request future. A background scheduler task groups queued requests according to the selected batching policy and sends each batch to an inference backend.

The backend interface is pluggable:

- `MockBackend` simulates inference latency and gives larger batches a configurable efficiency advantage.
- `TransformersBackend` loads a Hugging Face causal language model such as `distilgpt2` and runs `model.generate(...)` with PyTorch.

The benchmark runner records request-level metrics including latency, queue wait time, inference time, batch size, generated tokens, throughput, and optional GPU memory/utilization fields. Results are written to CSV and summary JSON files, and the plotting script generates figures for throughput, token rate, latency, p95 latency, and average batch size.

## 3. Methodology

For the main GPU experiment, I ran the Hugging Face/PyTorch backend with `distilgpt2`, prompt length 24 words, and 16 generated tokens per request:

```bash
python -m dynamic_batching.benchmark \
  --backend transformers \
  --model distilgpt2 \
  --policy none,fixed,dynamic \
  --clients 4,8,16 \
  --arrival-rate 4,12,24 \
  --max-batch-size 1,4,8 \
  --max-wait-ms 5,10,25,50 \
  --prompt-len 24 \
  --max-new-tokens 16 \
  --duration-sec 20 \
  --output results/gpu_report.csv
```

This produced 144 benchmark configurations and 35,190 request-level measurements. GPU plots were generated with:

```bash
python -m dynamic_batching.plot_results \
  --input results/gpu_report.csv \
  --output-dir results/gpu_plots
```

The GPU measured data are stored in `results/gpu_report.csv` and `results/gpu_report_summary.json`.

For validation, I also ran the mock backend with four concurrent clients, prompt length 24 words, and 16 generated tokens per request. I varied the offered request rate and batching policy:

```bash
python3 -m dynamic_batching.benchmark \
  --backend mock \
  --policy none,fixed,dynamic \
  --clients 4 \
  --arrival-rate 4,12,24 \
  --max-batch-size 4 \
  --max-wait-ms 10,25 \
  --prompt-len 24 \
  --max-new-tokens 16 \
  --duration-sec 2 \
  --output results/mock_report.csv
```

Plots were generated with:

```bash
python3 -m dynamic_batching.plot_results \
  --input results/mock_report.csv \
  --output-dir results/plots
```

The mock measured data are stored in `results/mock_report.csv` and `results/mock_report_summary.json`.

I also ran a real Hugging Face/PyTorch CPU benchmark with a tiny GPT-2 model:

```bash
.venv/bin/python -m dynamic_batching.benchmark \
  --backend transformers \
  --model sshleifer/tiny-gpt2 \
  --policy none,fixed,dynamic \
  --clients 2 \
  --arrival-rate 2,4 \
  --max-batch-size 2 \
  --max-wait-ms 10,25 \
  --prompt-len 8 \
  --max-new-tokens 4 \
  --duration-sec 1 \
  --output results/tiny_transformers_report.csv
```

The transformer CPU data are stored in `results/tiny_transformers_report.csv` and `results/tiny_transformers_report_summary.json`.

## 4. GPU Results

The main GPU results show that batching becomes most useful when request load is high. The table below focuses on the 16-client case, where the difference between individual inference and batching is clearest.

| Policy | Arrival Rate | Batch | Wait | Throughput | Tokens/sec | Avg Latency | p95 Latency | Avg Batch | GPU Memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 4 req/s | 1 | 5 ms | 4.58 req/s | 73.2 | 478.3 ms | 883.5 ms | 1.00 | 325.4 MB |
| fixed | 4 req/s | 8 | 5 ms | 4.77 req/s | 78.6 | 109.6 ms | 153.6 ms | 8.00 | 366.6 MB |
| dynamic | 4 req/s | 8 | 50 ms | 4.68 req/s | 76.0 | 199.5 ms | 511.8 ms | 4.50 | 375.3 MB |
| none | 12 req/s | 1 | 5 ms | 12.17 req/s | 194.7 | 506.2 ms | 933.3 ms | 1.00 | 325.4 MB |
| fixed | 12 req/s | 8 | 5 ms | 12.71 req/s | 209.7 | 125.8 ms | 242.2 ms | 8.00 | 366.6 MB |
| dynamic | 12 req/s | 8 | 50 ms | 12.46 req/s | 202.5 | 204.8 ms | 534.8 ms | 4.50 | 375.3 MB |
| none | 24 req/s | 1 | 5 ms | 14.41 req/s | 230.5 | 1070.1 ms | 1850.2 ms | 1.00 | 342.2 MB |
| fixed | 24 req/s | 8 | 5 ms | 24.62 req/s | 406.2 | 108.2 ms | 153.3 ms | 8.00 | 375.3 MB |
| dynamic | 24 req/s | 8 | 50 ms | 24.07 req/s | 391.1 | 238.0 ms | 606.3 ms | 4.50 | 375.3 MB |

At the highest load shown here, no batching only reached 14.41 requests/sec and 230.5 tokens/sec, while fixed batching with batch size 8 reached 24.62 requests/sec and 406.2 tokens/sec. Dynamic batching with a 50 ms wait window also handled the load well, reaching 24.07 requests/sec and 391.1 tokens/sec. This supports the central hypothesis: batching improves GPU efficiency when enough requests arrive close together.

The generated GPU plots are:

- `results/gpu_plots/throughput_rps.png`
- `results/gpu_plots/tokens_per_sec.png`
- `results/gpu_plots/avg_latency_ms.png`
- `results/gpu_plots/p95_latency_ms.png`
- `results/gpu_plots/avg_batch_size.png`
- `results/gpu_plots/max_gpu_memory_mb.png`

## 5. Mock Backend Results

| Policy | Arrival Rate | Wait Window | Throughput | Tokens/sec | Avg Latency | p95 Latency | Avg Batch |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 4 req/s | 10 ms | 5.67 req/s | 90.79 | 70.51 ms | 112.88 ms | 1.00 |
| none | 12 req/s | 10 ms | 13.25 req/s | 211.93 | 70.47 ms | 112.84 ms | 1.00 |
| none | 24 req/s | 10 ms | 24.60 req/s | 393.59 | 70.48 ms | 112.82 ms | 1.00 |
| fixed | 4 req/s | 10 ms | 5.81 req/s | 92.89 | 65.22 ms | 65.25 ms | 4.00 |
| fixed | 12 req/s | 10 ms | 13.54 req/s | 216.70 | 65.20 ms | 65.26 ms | 4.00 |
| fixed | 24 req/s | 10 ms | 25.17 req/s | 402.69 | 65.20 ms | 65.25 ms | 4.00 |
| dynamic | 4 req/s | 10 ms | 5.81 req/s | 92.89 | 65.21 ms | 65.25 ms | 4.00 |
| dynamic | 4 req/s | 25 ms | 5.80 req/s | 92.87 | 65.21 ms | 65.27 ms | 4.00 |
| dynamic | 12 req/s | 10 ms | 13.54 req/s | 216.70 | 65.22 ms | 65.32 ms | 4.00 |
| dynamic | 12 req/s | 25 ms | 13.55 req/s | 216.72 | 65.19 ms | 65.24 ms | 4.00 |
| dynamic | 24 req/s | 10 ms | 25.17 req/s | 402.74 | 65.21 ms | 65.29 ms | 4.00 |
| dynamic | 24 req/s | 25 ms | 25.17 req/s | 402.66 | 65.63 ms | 70.43 ms | 4.00 |

The generated plots are:

- `results/plots/throughput_rps.png`
- `results/plots/tokens_per_sec.png`
- `results/plots/avg_latency_ms.png`
- `results/plots/p95_latency_ms.png`
- `results/plots/avg_batch_size.png`

## 6. Transformer CPU Sanity Check

CUDA was not available inside the Codex/IDE sandbox: `torch.cuda.is_available()` returned `False`, and `/dev/nvidia*` device files were not visible there. To verify the real inference path anyway, I ran a small CPU benchmark with `sshleifer/tiny-gpt2`.

| Policy | Arrival Rate | Wait Window | Throughput | Tokens/sec | Avg Latency | p95 Latency | Avg Batch |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 2 req/s | 10 ms | 3.90 req/s | 15.59 | 163.67 ms | 314.25 ms | 1.00 |
| none | 4 req/s | 10 ms | 5.89 req/s | 23.58 | 17.83 ms | 28.78 ms | 1.00 |
| fixed | 2 req/s | 10 ms | 3.95 req/s | 17.80 | 19.61 ms | 29.77 ms | 2.00 |
| fixed | 4 req/s | 10 ms | 5.94 req/s | 25.72 | 9.79 ms | 10.14 ms | 2.00 |
| dynamic | 2 req/s | 10 ms | 3.95 req/s | 17.78 | 10.83 ms | 11.58 ms | 2.00 |
| dynamic | 2 req/s | 25 ms | 3.94 req/s | 17.75 | 11.37 ms | 13.24 ms | 2.00 |
| dynamic | 4 req/s | 10 ms | 5.93 req/s | 25.71 | 11.69 ms | 13.13 ms | 2.00 |
| dynamic | 4 req/s | 25 ms | 5.92 req/s | 25.63 | 12.75 ms | 13.67 ms | 2.00 |

These results are not representative of an RTX 3080 Laptop GPU because they were collected on CPU with a very small model. They do show that the real transformer backend works end to end, including tokenization, batched generation, CSV output, summaries, and plots. The generated plots are in `results/tiny_transformers_plots/`.

## 7. Discussion

The GPU benchmark confirms that batching matters most when the server is under load. With 16 clients and an offered rate of 24 requests/sec, no batching fell behind: it achieved only 14.41 requests/sec, averaged 1070.1 ms latency, and had p95 latency of 1850.2 ms. Fixed batching with batch size 8 handled the offered load, reaching 24.62 requests/sec and 406.2 tokens/sec with average latency of 108.2 ms. Dynamic batching with batch size 8 and a 50 ms wait window also handled the offered load, reaching 24.07 requests/sec and 391.1 tokens/sec.

The results also show a latency-throughput tradeoff. Dynamic batching can improve throughput by allowing requests to share GPU work, but it does not always minimize latency. In the 16-client, 24 requests/sec case, dynamic batching with a 50 ms wait window had much better throughput than no batching, but its p95 latency was 606.3 ms, higher than fixed batching's 153.3 ms. This happened because fixed batching in this workload formed full batches quickly, while dynamic batching sometimes processed smaller batches or allowed requests to wait longer.

GPU memory usage increased modestly with batching. No batching used about 325-342 MB in the representative 16-client cases, while fixed and dynamic batching reached about 366-375 MB. This is expected because larger batches require more activation memory, but the increase was small relative to the 16 GB VRAM available on the target GPU.

The mock benchmark confirms that the scheduler and measurement pipeline work correctly. No batching always produced an average batch size of 1. Fixed and dynamic batching reached the configured maximum batch size of 4 in the mock workload because the four clients issued requests in synchronized bursts. As a result, fixed and dynamic batching had similar mock performance.

In the mock backend, batching slightly improved throughput and token rate. For example, at 24 requests per second, no batching achieved 24.60 requests/sec and 393.59 tokens/sec, while dynamic batching with a 10 ms wait window achieved 25.17 requests/sec and 402.74 tokens/sec. Average latency also decreased from about 70.48 ms to about 65.21 ms because the mock backend models batched inference as more efficient than individual inference.

The mock p95 latency behavior shows the same basic tradeoff. Dynamic batching with a 25 ms wait window at 24 requests/sec had p95 latency of 70.43 ms, higher than the 65.29 ms observed with the 10 ms window. This matches the expected scheduling tradeoff: a longer batching window can create more opportunity to batch, but it can also increase tail latency when requests wait longer before execution.

The tiny transformer CPU benchmark is included only as a sanity check. It verifies the real Hugging Face/PyTorch backend independently of the GPU run, but it should not be used to draw conclusions about the RTX GPU because it uses a much smaller model and ran on CPU inside the Codex/IDE sandbox.

## 8. Reproducibility

To reproduce the final GPU results on the RTX 3080 Laptop GPU, activate the project environment and run:

```bash
source .venv/bin/activate
python -m dynamic_batching.benchmark \
  --backend transformers \
  --model distilgpt2 \
  --policy none,fixed,dynamic \
  --clients 4,8,16 \
  --arrival-rate 4,12,24 \
  --max-batch-size 1,4,8 \
  --max-wait-ms 5,10,25,50 \
  --prompt-len 24 \
  --max-new-tokens 16 \
  --duration-sec 20 \
  --output results/gpu_report.csv
python -m dynamic_batching.plot_results \
  --input results/gpu_report.csv \
  --output-dir results/gpu_plots
```

The most important output files are `results/gpu_report.csv`, `results/gpu_report_summary.json`, and the plots in `results/gpu_plots/`.

## 9. Conclusion

This project implements a working dynamic batching benchmark for transformer inference serving. The final `distilgpt2` GPU results show that batching can substantially improve throughput under high request load. In the 16-client, 24 requests/sec case, no batching achieved 230.5 tokens/sec and average latency above one second, while fixed batching with batch size 8 achieved 406.2 tokens/sec and average latency of 108.2 ms. Dynamic batching also improved high-load throughput, reaching 391.1 tokens/sec with a 50 ms wait window. Overall, the results support the expected systems tradeoff: batching can improve GPU efficiency and throughput, but the batching policy and wait window strongly affect tail latency.
