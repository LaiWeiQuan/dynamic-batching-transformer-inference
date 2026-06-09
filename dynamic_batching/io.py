from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from dynamic_batching.models import Response


FIELDS = [
    "request_id",
    "policy",
    "backend",
    "model",
    "clients",
    "arrival_rate",
    "prompt_len",
    "max_new_tokens",
    "latency_ms",
    "queue_wait_ms",
    "inference_time_ms",
    "batch_size",
    "generated_tokens",
    "gpu_memory_mb",
    "gpu_utilization_pct",
]


def write_results(output: Path, responses: list[Response], summaries: list[dict[str, Any]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [response.to_row() for response in responses]
    if output.suffix == ".json":
        output.write_text(
            json.dumps({"responses": rows, "summaries": summaries}, indent=2),
            encoding="utf-8",
        )
        csv_path = output.with_suffix(".csv")
    else:
        csv_path = output

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = csv_path.with_name(f"{csv_path.stem}_summary.json")
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

