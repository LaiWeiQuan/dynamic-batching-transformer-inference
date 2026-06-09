from __future__ import annotations

import argparse
import asyncio
import itertools
import time
from pathlib import Path
from typing import Any

from dynamic_batching.backends import MockBackend, TransformersBackend
from dynamic_batching.io import write_results
from dynamic_batching.models import BatchPolicy, Response
from dynamic_batching.scheduler import InferenceScheduler
from dynamic_batching.workload import run_workload, summarize


def _csv_values(value: str, cast: type) -> list[Any]:
    return [cast(part.strip()) for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark transformer batching policies.")
    parser.add_argument("--backend", choices=["mock", "transformers"], default="mock")
    parser.add_argument("--policy", default="none,fixed,dynamic")
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--max-batch-size", default="1,4,8")
    parser.add_argument("--max-wait-ms", default="5,10,25")
    parser.add_argument("--clients", default="4")
    parser.add_argument("--arrival-rate", default="8")
    parser.add_argument("--prompt-len", default="16")
    parser.add_argument("--max-new-tokens", default="16")
    parser.add_argument("--duration-sec", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.csv"))
    parser.add_argument("--device", default=None)
    return parser


def make_backend(name: str, model: str, device: str | None) -> MockBackend | TransformersBackend:
    if name == "mock":
        return MockBackend()
    return TransformersBackend(model_name=model, device=device)


async def run_one(
    *,
    backend_name: str,
    policy: str,
    model: str,
    max_batch_size: int,
    max_wait_ms: float,
    clients: int,
    arrival_rate: float,
    prompt_len: int,
    max_new_tokens: int,
    duration_sec: float,
    device: str | None,
) -> tuple[list[Response], dict[str, Any]]:
    backend = make_backend(backend_name, model, device)
    scheduler = InferenceScheduler(
        backend=backend,
        policy=BatchPolicy(policy),
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
    )
    await backend.warmup()
    started = time.perf_counter()
    async with scheduler:
        responses = await run_workload(
            scheduler,
            clients=clients,
            arrival_rate=arrival_rate,
            duration_sec=duration_sec,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
        )
    elapsed = time.perf_counter() - started
    summary = summarize(responses, elapsed)
    summary.update(
        {
            "policy": policy,
            "backend": backend.name,
            "model": backend.model_name,
            "max_batch_size": max_batch_size,
            "max_wait_ms": max_wait_ms,
            "clients": clients,
            "arrival_rate": arrival_rate,
            "prompt_len": prompt_len,
            "max_new_tokens": max_new_tokens,
            "duration_sec": duration_sec,
            "elapsed_sec": elapsed,
        }
    )
    return responses, summary


async def main_async(args: argparse.Namespace) -> None:
    policies = _csv_values(args.policy, str)
    batch_sizes = _csv_values(args.max_batch_size, int)
    wait_windows = _csv_values(args.max_wait_ms, float)
    client_counts = _csv_values(args.clients, int)
    arrival_rates = _csv_values(args.arrival_rate, float)
    prompt_lengths = _csv_values(args.prompt_len, int)
    max_new_token_values = _csv_values(args.max_new_tokens, int)

    all_responses: list[Response] = []
    summaries: list[dict[str, Any]] = []
    for (
        policy,
        clients,
        arrival_rate,
        batch_size,
        wait_ms,
        prompt_len,
        max_new_tokens,
    ) in itertools.product(
        policies,
        client_counts,
        arrival_rates,
        batch_sizes,
        wait_windows,
        prompt_lengths,
        max_new_token_values,
    ):
        if policy == BatchPolicy.NONE and (batch_size != batch_sizes[0] or wait_ms != wait_windows[0]):
            continue
        if policy == BatchPolicy.FIXED and wait_ms != wait_windows[0]:
            continue
        print(
            "running",
            f"backend={args.backend}",
            f"policy={policy}",
            f"clients={clients}",
            f"rate={arrival_rate}",
            f"batch={batch_size}",
            f"wait_ms={wait_ms}",
            f"prompt_len={prompt_len}",
            f"max_new_tokens={max_new_tokens}",
            flush=True,
        )
        responses, summary = await run_one(
            backend_name=args.backend,
            policy=policy,
            model=args.model,
            max_batch_size=batch_size,
            max_wait_ms=wait_ms,
            clients=clients,
            arrival_rate=arrival_rate,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            duration_sec=args.duration_sec,
            device=args.device,
        )
        all_responses.extend(responses)
        summaries.append(summary)

    write_results(args.output, all_responses, summaries)
    print(f"wrote {len(all_responses)} request rows to {args.output}", flush=True)


def main() -> None:
    parser = build_parser()
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
