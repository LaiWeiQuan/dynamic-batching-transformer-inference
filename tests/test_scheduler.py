import asyncio

from dynamic_batching.backends import MockBackend
from dynamic_batching.models import BatchPolicy, Request
from dynamic_batching.scheduler import InferenceScheduler


def run(coro):
    return asyncio.run(coro)


def test_no_batching_processes_single_requests():
    async def scenario():
        backend = MockBackend(base_latency_ms=1, per_token_ms=0)
        async with InferenceScheduler(backend, BatchPolicy.NONE, max_batch_size=4) as scheduler:
            responses = await asyncio.gather(
                scheduler.submit(Request("hello", 2)),
                scheduler.submit(Request("world", 2)),
            )
        assert [response.batch_size for response in responses] == [1, 1]
        assert all(response.policy == "none" for response in responses)

    run(scenario())


def test_fixed_batching_waits_for_batch_size():
    async def scenario():
        backend = MockBackend(base_latency_ms=1, per_token_ms=0)
        async with InferenceScheduler(backend, BatchPolicy.FIXED, max_batch_size=3) as scheduler:
            tasks = [
                asyncio.create_task(scheduler.submit(Request(f"prompt {index}", 1)))
                for index in range(3)
            ]
            responses = await asyncio.gather(*tasks)
        assert [response.batch_size for response in responses] == [3, 3, 3]
        assert all(response.policy == "fixed" for response in responses)

    run(scenario())


def test_dynamic_batching_flushes_on_max_size():
    async def scenario():
        backend = MockBackend(base_latency_ms=1, per_token_ms=0)
        async with InferenceScheduler(
            backend,
            BatchPolicy.DYNAMIC,
            max_batch_size=2,
            max_wait_ms=100,
        ) as scheduler:
            responses = await asyncio.gather(
                scheduler.submit(Request("a", 1)),
                scheduler.submit(Request("b", 1)),
            )
        assert [response.batch_size for response in responses] == [2, 2]

    run(scenario())


def test_dynamic_batching_flushes_on_timeout():
    async def scenario():
        backend = MockBackend(base_latency_ms=1, per_token_ms=0)
        async with InferenceScheduler(
            backend,
            BatchPolicy.DYNAMIC,
            max_batch_size=4,
            max_wait_ms=5,
        ) as scheduler:
            response = await scheduler.submit(Request("lonely", 1))
        assert response.batch_size == 1
        assert response.queue_wait_ms >= 0

    run(scenario())

