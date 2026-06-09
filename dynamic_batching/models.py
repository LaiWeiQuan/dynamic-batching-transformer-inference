from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class BatchPolicy(StrEnum):
    NONE = "none"
    FIXED = "fixed"
    DYNAMIC = "dynamic"


@dataclass(slots=True)
class Request:
    prompt: str
    max_new_tokens: int
    request_id: str = field(default_factory=lambda: uuid4().hex)


@dataclass(slots=True)
class BackendOutput:
    texts: list[str]
    generated_tokens: list[int]
    inference_time_ms: float
    gpu_memory_mb: float | None = None
    gpu_utilization_pct: float | None = None


@dataclass(slots=True)
class Response:
    request_id: str
    text: str
    generated_tokens: int
    latency_ms: float
    queue_wait_ms: float
    inference_time_ms: float
    batch_size: int
    policy: str
    backend: str
    model: str
    prompt_len: int
    max_new_tokens: int
    clients: int | None = None
    arrival_rate: float | None = None
    gpu_memory_mb: float | None = None
    gpu_utilization_pct: float | None = None

    def to_row(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "policy": self.policy,
            "backend": self.backend,
            "model": self.model,
            "clients": self.clients,
            "arrival_rate": self.arrival_rate,
            "prompt_len": self.prompt_len,
            "max_new_tokens": self.max_new_tokens,
            "latency_ms": self.latency_ms,
            "queue_wait_ms": self.queue_wait_ms,
            "inference_time_ms": self.inference_time_ms,
            "batch_size": self.batch_size,
            "generated_tokens": self.generated_tokens,
            "gpu_memory_mb": self.gpu_memory_mb,
            "gpu_utilization_pct": self.gpu_utilization_pct,
        }

