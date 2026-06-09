from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from dynamic_batching.backends import InferenceBackend
from dynamic_batching.models import BatchPolicy, Request, Response


@dataclass(slots=True)
class _QueuedRequest:
    request: Request
    future: asyncio.Future[Response]
    submitted_at: float


class InferenceScheduler:
    def __init__(
        self,
        backend: InferenceBackend,
        policy: BatchPolicy | str,
        max_batch_size: int = 8,
        max_wait_ms: float = 10.0,
    ) -> None:
        self.backend = backend
        self.policy = BatchPolicy(policy)
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_ms = max(0.0, max_wait_ms)
        self._queue: asyncio.Queue[_QueuedRequest | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._closed = False

    async def __aenter__(self) -> "InferenceScheduler":
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()

    async def start(self) -> None:
        if self._worker is None:
            self._closed = False
            self._worker = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._worker is None:
            return
        self._closed = True
        await self._queue.put(None)
        await self._worker
        self._worker = None

    async def submit(self, request: Request) -> Response:
        if self._closed:
            raise RuntimeError("scheduler is closed")
        await self.start()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Response] = loop.create_future()
        await self._queue.put(_QueuedRequest(request, future, time.perf_counter()))
        return await future

    async def _run(self) -> None:
        pending: list[_QueuedRequest] = []
        while True:
            item = await self._queue.get()
            if item is None:
                if pending:
                    await self._process_batch(pending)
                return

            if self.policy == BatchPolicy.NONE:
                await self._process_batch([item])
                continue

            pending.append(item)
            if self.policy == BatchPolicy.FIXED:
                while len(pending) < self.max_batch_size:
                    try:
                        next_item = await asyncio.wait_for(self._queue.get(), self.max_wait_ms / 1000.0)
                    except asyncio.TimeoutError:
                        break
                    if next_item is None:
                        await self._process_batch(pending)
                        return
                    pending.append(next_item)
                await self._process_batch(pending)
                pending = []
                continue

            deadline = pending[0].submitted_at + self.max_wait_ms / 1000.0
            while len(pending) < self.max_batch_size:
                timeout = deadline - time.perf_counter()
                if timeout <= 0:
                    break
                try:
                    next_item = await asyncio.wait_for(self._queue.get(), timeout)
                except asyncio.TimeoutError:
                    break
                if next_item is None:
                    await self._process_batch(pending)
                    return
                pending.append(next_item)
            await self._process_batch(pending)
            pending = []

    async def _process_batch(self, batch: list[_QueuedRequest]) -> None:
        if not batch:
            return

        output = await self.backend.generate([item.request for item in batch])
        finished_at = time.perf_counter()
        for index, item in enumerate(batch):
            if item.future.cancelled():
                continue
            latency_ms = (finished_at - item.submitted_at) * 1000.0
            # The actual queue wait is latency minus shared backend time.
            queue_wait_ms = max(0.0, latency_ms - output.inference_time_ms)
            item.future.set_result(
                Response(
                    request_id=item.request.request_id,
                    text=output.texts[index],
                    generated_tokens=output.generated_tokens[index],
                    latency_ms=latency_ms,
                    queue_wait_ms=queue_wait_ms,
                    inference_time_ms=output.inference_time_ms,
                    batch_size=len(batch),
                    policy=self.policy.value,
                    backend=self.backend.name,
                    model=self.backend.model_name,
                    prompt_len=len(item.request.prompt.split()),
                    max_new_tokens=item.request.max_new_tokens,
                    gpu_memory_mb=output.gpu_memory_mb,
                    gpu_utilization_pct=output.gpu_utilization_pct,
                )
            )
