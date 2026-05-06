"""
Basic usage example for speculative-tools.

Demonstrates how speculative execution reduces latency in a simulated
agent workflow where tool calls follow predictable patterns.
"""

import asyncio
import time

from speculative_tools import SpeculativeRuntime, ThresholdStrategy
from speculative_tools.predictor import NGramPredictor


# Simulate tools with artificial latency
async def search_database(query: str) -> list[dict]:
    """Simulate a database search with 200ms latency."""
    await asyncio.sleep(0.2)
    return [
        {"id": 1, "title": f"Result for '{query}'", "score": 0.95},
        {"id": 2, "title": f"Another result for '{query}'", "score": 0.87},
    ]


async def fetch_details(item_id: int) -> dict:
    """Simulate fetching item details with 150ms latency."""
    await asyncio.sleep(0.15)
    return {
        "id": item_id,
        "content": f"Detailed content for item {item_id}",
        "metadata": {"author": "system", "created": "2026-01-01"},
    }


async def summarize(text: str) -> str:
    """Simulate a summarization call with 300ms latency."""
    await asyncio.sleep(0.3)
    return f"Summary: {text[:50]}..."


async def format_response(data: dict) -> str:
    """Simulate response formatting with 50ms latency."""
    await asyncio.sleep(0.05)
    return f"Formatted: {data}"


async def main():
    # Create runtime with a predictor that will learn from traces
    predictor = NGramPredictor(n=3)
    strategy = ThresholdStrategy(min_confidence=0.2)
    runtime = SpeculativeRuntime(
        predictor=predictor,
        strategy=strategy,
        cache_ttl=60.0,
        max_speculations=3,
    )

    # Register tools
    runtime.register("search_database", search_database)
    runtime.register("fetch_details", fetch_details)
    runtime.register("summarize", summarize)
    runtime.register("format_response", format_response)

    print("=" * 60)
    print("Speculative Tools - Basic Usage Demo")
    print("=" * 60)

    # Phase 1: Training - run the same pattern several times to build history
    print("\n--- Phase 1: Training (building prediction model) ---")
    for i in range(5):
        async with runtime.trace():
            results = await runtime.call("search_database", query=f"query_{i}")
            details = await runtime.call("fetch_details", item_id=results[0]["id"])
            summary = await runtime.call("summarize", text=details["content"])
            await runtime.call("format_response", data={"summary": summary})
        print(f"  Training trace {i+1}/5 recorded")

    # Phase 2: Execution with speculation
    print("\n--- Phase 2: Execution with speculation active ---")
    print(f"  Predictor has seen {predictor._trace_count} traces")

    # In a real agent, the LLM takes time to "think" between tool calls.
    # This is the window during which speculations complete.
    LLM_THINK_TIME = 0.25  # 250ms simulated LLM generation time

    # Measure non-speculative execution (with simulated LLM think time)
    runtime.engine.enabled = False
    start = time.perf_counter()
    async with runtime.trace():
        results = await runtime.call("search_database", query="test")
        await asyncio.sleep(LLM_THINK_TIME)  # LLM decides next step
        details = await runtime.call("fetch_details", item_id=results[0]["id"])
        await asyncio.sleep(LLM_THINK_TIME)
        summary = await runtime.call("summarize", text=details["content"])
        await asyncio.sleep(LLM_THINK_TIME)
        final = await runtime.call("format_response", data={"summary": summary})
    baseline_ms = (time.perf_counter() - start) * 1000
    print(f"\n  Baseline (no speculation): {baseline_ms:.1f}ms")

    # Measure speculative execution (same think time, but speculations
    # complete during the LLM think window)
    runtime.engine.enabled = True
    start = time.perf_counter()
    async with runtime.trace():
        results = await runtime.call("search_database", query="test2")
        await asyncio.sleep(LLM_THINK_TIME)  # Speculation runs during this gap
        details = await runtime.call("fetch_details", item_id=results[0]["id"])
        await asyncio.sleep(LLM_THINK_TIME)
        summary = await runtime.call("summarize", text=details["content"])
        await asyncio.sleep(LLM_THINK_TIME)
        final = await runtime.call("format_response", data={"summary": summary})
    speculative_ms = (time.perf_counter() - start) * 1000
    print(f"  Speculative execution:    {speculative_ms:.1f}ms")

    if baseline_ms > 0:
        speedup = baseline_ms / speculative_ms if speculative_ms > 0 else float("inf")
        print(f"  Speedup:                  {speedup:.2f}x")

    # Print statistics
    stats = runtime.stats
    print(f"\n--- Engine Statistics ---")
    print(f"  Total tool calls:        {stats.total_calls}")
    print(f"  Speculation hits:        {stats.speculation_hits}")
    print(f"  Speculation misses:      {stats.speculation_misses}")
    print(f"  Hit rate:                {stats.hit_rate:.1%}")
    print(f"  Speculations launched:   {stats.speculations_launched}")
    print(f"  Speculations discarded:  {stats.speculations_discarded}")
    print(f"  Total latency saved:     {stats.total_latency_saved_ms:.1f}ms")


if __name__ == "__main__":
    asyncio.run(main())
