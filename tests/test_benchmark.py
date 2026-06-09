import csv
from pathlib import Path

from dynamic_batching.benchmark import build_parser, main_async
import asyncio


def test_mock_cli_smoke_writes_results(tmp_path: Path):
    output = tmp_path / "bench.csv"
    parser = build_parser()
    args = parser.parse_args(
        [
            "--backend",
            "mock",
            "--policy",
            "dynamic",
            "--max-batch-size",
            "2",
            "--max-wait-ms",
            "2",
            "--clients",
            "2",
            "--arrival-rate",
            "8",
            "--prompt-len",
            "4",
            "--max-new-tokens",
            "2",
            "--duration-sec",
            "0.2",
            "--output",
            str(output),
        ]
    )
    asyncio.run(main_async(args))

    assert output.exists()
    assert output.with_name("bench_summary.json").exists()
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert rows[0]["policy"] == "dynamic"

