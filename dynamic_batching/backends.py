from __future__ import annotations

import asyncio
import time
from typing import Protocol

from dynamic_batching.models import BackendOutput, Request


class InferenceBackend(Protocol):
    name: str
    model_name: str

    async def warmup(self) -> None:
        ...

    async def generate(self, requests: list[Request]) -> BackendOutput:
        ...


class MockBackend:
    """Deterministic backend for scheduler tests and CPU-only smoke runs."""

    name = "mock"

    def __init__(
        self,
        model_name: str = "mock-transformer",
        base_latency_ms: float = 8.0,
        per_token_ms: float = 1.2,
        batch_efficiency: float = 0.65,
    ) -> None:
        self.model_name = model_name
        self.base_latency_ms = base_latency_ms
        self.per_token_ms = per_token_ms
        self.batch_efficiency = batch_efficiency

    async def generate(self, requests: list[Request]) -> BackendOutput:
        start = time.perf_counter()
        max_tokens = max((request.max_new_tokens for request in requests), default=0)
        batch_factor = 1.0 + max(0, len(requests) - 1) * self.batch_efficiency
        sleep_ms = self.base_latency_ms + self.per_token_ms * max_tokens * batch_factor
        await asyncio.sleep(sleep_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        texts = [
            f"{request.prompt} [mock generated {request.max_new_tokens} tokens]"
            for request in requests
        ]
        return BackendOutput(
            texts=texts,
            generated_tokens=[request.max_new_tokens for request in requests],
            inference_time_ms=elapsed_ms,
            gpu_memory_mb=None,
            gpu_utilization_pct=None,
        )

    async def warmup(self) -> None:
        return None


class TransformersBackend:
    """Hugging Face/PyTorch backend used for the real GPU experiments."""

    name = "transformers"

    def __init__(
        self,
        model_name: str = "distilgpt2",
        device: str | None = None,
        dtype: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.device_name = device
        self.dtype_name = dtype
        self._loaded = False
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load(self) -> None:
        if self._loaded:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install transformer dependencies with "
                "`python -m pip install -e '.[transformers]'`."
            ) from exc

        device = self.device_name
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        torch_dtype = "auto"
        if self.dtype_name == "float16":
            torch_dtype = torch.float16
        elif self.dtype_name == "float32":
            torch_dtype = torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
        )
        model.to(device)
        model.eval()

        self.device_name = device
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._loaded = True

    async def warmup(self) -> None:
        await asyncio.to_thread(self._load)

    async def generate(self, requests: list[Request]) -> BackendOutput:
        self._load()
        return await asyncio.to_thread(self._generate_sync, requests)

    def _generate_sync(self, requests: list[Request]) -> BackendOutput:
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None

        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model
        prompts = [request.prompt for request in requests]
        max_new_tokens = max(request.max_new_tokens for request in requests)

        encoded = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device_name)

        if self.device_name == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        if self.device_name == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        texts: list[str] = []
        token_counts: list[int] = []
        for index, output_ids in enumerate(generated):
            new_ids = output_ids[int(input_lengths[index]) :]
            token_counts.append(len(new_ids))
            texts.append(tokenizer.decode(output_ids, skip_special_tokens=True))

        gpu_memory_mb = None
        if self.device_name == "cuda":
            gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

        return BackendOutput(
            texts=texts,
            generated_tokens=token_counts,
            inference_time_ms=elapsed_ms,
            gpu_memory_mb=gpu_memory_mb,
            gpu_utilization_pct=None,
        )
