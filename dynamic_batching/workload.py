from __future__ import annotations

import asyncio
import math
import time

from dynamic_batching.models import Request, Response
from dynamic_batching.scheduler import InferenceScheduler


def make_prompt(prompt_len: int, seed: int = 0) -> str:
    words = [
        "systems",
        "batching",
        "latency",
        "throughput",
        "gpu",
        "queue",
        "scheduler",
        "parallel",
    ]
    return " ".join(words[(seed + index) % len(words)] for index in range(prompt_len))


async def run_workload(
    scheduler: InferenceScheduler,
    clients: int,
    arrival_rate: float,
    duration_sec: float,
    prompt_len: int,
    max_new_tokens: int,
) -> list[Response]:
    if clients < 1:
        raise ValueError("clients must be at least 1")
    if arrival_rate <= 0:
        raise ValueError("arrival_rate must be positive")
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")

    per_client_rate = arrival_rate / clients
    interval_sec = 1.0 / per_client_rate
    stop_at = time.perf_counter() + duration_sec

    async def client_loop(client_id: int) -> list[Response]:
        responses: list[Response] = []
        sequence = 0
        next_at = time.perf_counter()
        while time.perf_counter() < stop_at:
            now = time.perf_counter()
            if next_at > now:
                await asyncio.sleep(next_at - now)
            prompt = make_prompt(prompt_len, seed=client_id + sequence)
            response = await scheduler.submit(Request(prompt, max_new_tokens))
            response.clients = clients
            response.arrival_rate = arrival_rate
            responses.append(response)
            sequence += 1
            next_at += interval_sec
        return responses

    results = await asyncio.gather(*(client_loop(client_id) for client_id in range(clients)))
    return [response for client_results in results for response in client_results]


def summarize(responses: list[Response], elapsed_sec: float) -> dict[str, float | int | str | None]:
    if not responses:
        return {
            "requests": 0,
            "throughput_rps": 0.0,
            "tokens_per_sec": 0.0,
            "avg_latency_ms": None,
            "p95_latency_ms": None,
            "avg_batch_size": None,
        }

    latencies = sorted(response.latency_ms for response in responses)
    p95_index = min(len(latencies) - 1, math.ceil(len(latencies) * 0.95) - 1)
    total_tokens = sum(response.generated_tokens for response in responses)
    return {
        "requests": len(responses),
        "throughput_rps": len(responses) / elapsed_sec,
        "tokens_per_sec": total_tokens / elapsed_sec,
        "avg_latency_ms": sum(latencies) / len(latencies),
        "p95_latency_ms": latencies[p95_index],
        "avg_batch_size": sum(response.batch_size for response in responses) / len(responses),
        "max_gpu_memory_mb": max(
            (response.gpu_memory_mb for response in responses if response.gpu_memory_mb is not None),
            default=None,
        ),
        "max_gpu_utilization_pct": max(
            (
                response.gpu_utilization_pct
                for response in responses
                if response.gpu_utilization_pct is not None
            ),
            default=None,
        ),
    }

