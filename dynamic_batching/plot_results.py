from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


def load_summary(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "summaries" in data:
            return data["summaries"]
        if isinstance(data, list):
            return data

    summary_path = path.with_name(f"{path.stem}_summary.json")
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["policy"], row["arrival_rate"])
        grouped.setdefault(key, []).append(row)
    summaries = []
    for (policy, rate), group in grouped.items():
        latencies = sorted(float(row["latency_ms"]) for row in group)
        p95 = latencies[int(max(0, round(len(latencies) * 0.95) - 1))]
        summaries.append(
            {
                "policy": policy,
                "arrival_rate": float(rate),
                "throughput_rps": len(group),
                "tokens_per_sec": sum(float(row["generated_tokens"]) for row in group),
                "avg_latency_ms": mean(latencies),
                "p95_latency_ms": p95,
                "avg_batch_size": mean(float(row["batch_size"]) for row in group),
            }
        )
    return summaries


def plot_metric(summaries: list[dict[str, Any]], output_dir: Path, metric: str, ylabel: str) -> None:
    import matplotlib.pyplot as plt

    by_policy: dict[str, list[dict[str, Any]]] = {}
    for summary in summaries:
        by_policy.setdefault(str(summary["policy"]), []).append(summary)

    plt.figure(figsize=(8, 5))
    for policy, rows in sorted(by_policy.items()):
        rows = sorted(rows, key=lambda row: (float(row["arrival_rate"]), float(row.get("max_wait_ms", 0))))
        x_values = [float(row["arrival_rate"]) for row in rows]
        y_values = [row.get(metric) for row in rows]
        plt.plot(x_values, y_values, marker="o", label=policy)
    plt.xlabel("Arrival rate (requests/sec)")
    plt.ylabel(ylabel)
    plt.title(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{metric}.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dynamic batching benchmark results.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    summaries = load_summary(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("throughput_rps", "Requests per second"),
        ("tokens_per_sec", "Tokens per second"),
        ("avg_latency_ms", "Average latency (ms)"),
        ("p95_latency_ms", "p95 latency (ms)"),
        ("avg_batch_size", "Average batch size"),
        ("max_gpu_memory_mb", "GPU memory (MB)"),
        ("max_gpu_utilization_pct", "GPU utilization (%)"),
    ]
    for metric, ylabel in metrics:
        if any(summary.get(metric) is not None for summary in summaries):
            plot_metric(summaries, args.output_dir, metric, ylabel)
    print(f"wrote plots to {args.output_dir}")


if __name__ == "__main__":
    main()

