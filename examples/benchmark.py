"""
Benchmark comparing speculative vs. sequential tool execution.

Measures latency reduction across different workload patterns
and speculation strategies.
"""

import asyncio
import time
import statistics
from dataclasses import dataclass

from speculative_tools import (
    SpeculativeRuntime,
    GreedyStrategy,
    ThresholdStrategy,
    BudgetStrategy,
)
from speculative_tools.predictor import NGramPredictor
from speculative_tools.strategies import AdaptiveStrategy


# Simulated tools with configurable latency
def make_tool(name: str, latency_ms: float):
    """Create a simulated tool with fixed latency."""
    async def tool_fn(**kwargs):
        await asyncio.sleep(latency_ms / 1000)
        return {"tool": name, "args": kwargs, "ts": time.time()}
    tool_fn.__name__ = name
    return tool_fn


@dataclass
class BenchmarkResult:
    strategy_name: str
    pattern_name: str
    baseline_ms: float
    speculative_ms: float
    speedup: float
    hit_rate: float
    traces_trained: int


# Define workload patterns
PATTERNS = {
    "linear_chain": [
        # search -> fetch -> process -> format (sequential dependency)
        ["search", "fetch", "process", "format"],
    ] * 10,
    "fan_out": [
        # search -> (fetch_a, fetch_b, fetch_c) pattern
        ["search", "fetch_a", "fetch_b", "fetch_c"],
    ] * 10,
    "conditional": [
        # Two alternating patterns
        ["check", "route_a", "process_a"],
        ["check", "route_b", "process_b"],
    ] * 5,
    "mixed": [
        ["search", "fetch", "format"],
        ["search", "fetch", "analyze", "format"],
        ["search", "fetch", "format"],
        ["lookup", "transform", "store"],
        ["search", "fetch", "format"],
    ] * 2,
}

TOOL_LATENCIES = {
    "search": 200,
    "fetch": 150,
    "fetch_a": 150,
    "fetch_b": 150,
    "fetch_c": 150,
    "process": 100,
    "process_a": 100,
    "process_b": 100,
    "format": 50,
    "check": 80,
    "route_a": 120,
    "route_b": 120,
    "analyze": 180,
    "lookup": 160,
    "transform": 90,
    "store": 70,
}


async def run_baseline(tools: dict, pattern: list[str]) -> float:
    """Run a pattern without speculation, measuring total latency."""
    start = time.perf_counter()
    for tool_name in pattern:
        fn = tools[tool_name]
        await fn()
    return (time.perf_counter() - start) * 1000


async def run_speculative(
    runtime: SpeculativeRuntime, pattern: list[str]
) -> float:
    """Run a pattern with speculation, measuring total latency."""
    start = time.perf_counter()
    async with runtime.trace():
        for tool_name in pattern:
            await runtime.call(tool_name)
    return (time.perf_counter() - start) * 1000


async def benchmark_strategy(
    strategy_name: str,
    strategy,
    pattern_name: str,
    sequences: list[list[str]],
) -> BenchmarkResult:
    """Benchmark a single strategy on a single pattern."""
    # Create tools
    tools = {name: make_tool(name, latency) for name, latency in TOOL_LATENCIES.items()}

    # Create runtime with strategy
    predictor = NGramPredictor(n=3)
    runtime = SpeculativeRuntime(
        predictor=predictor,
        strategy=strategy,
        cache_ttl=60.0,
        max_speculations=5,
    )
    for name, fn in tools.items():
        runtime.register(name, fn)

    # Training phase: run 80% of sequences to build prediction model
    split = int(len(sequences) * 0.8)
    train_sequences = sequences[:split]
    test_sequences = sequences[split:]

    for seq in train_sequences:
        async with runtime.trace():
            for tool_name in seq:
                await runtime.call(tool_name)

    # Testing phase: measure latency on remaining sequences
    baseline_times = []
    speculative_times = []

    for seq in test_sequences:
        # Baseline
        baseline_ms = await run_baseline(tools, seq)
        baseline_times.append(baseline_ms)

        # Speculative
        spec_ms = await run_speculative(runtime, seq)
        speculative_times.append(spec_ms)

    avg_baseline = statistics.mean(baseline_times) if baseline_times else 0
    avg_speculative = statistics.mean(speculative_times) if speculative_times else 0
    speedup = avg_baseline / avg_speculative if avg_speculative > 0 else 1.0

    return BenchmarkResult(
        strategy_name=strategy_name,
        pattern_name=pattern_name,
        baseline_ms=avg_baseline,
        speculative_ms=avg_speculative,
        speedup=speedup,
        hit_rate=runtime.stats.hit_rate,
        traces_trained=len(train_sequences),
    )


async def main():
    print("=" * 70)
    print("Speculative Tools - Benchmark Suite")
    print("=" * 70)
    print()

    strategies = {
        "Greedy": GreedyStrategy(),
        "Threshold(0.3)": ThresholdStrategy(min_confidence=0.3),
        "Threshold(0.5)": ThresholdStrategy(min_confidence=0.5),
        "Budget(1.0)": BudgetStrategy(budget=1.0),
        "Adaptive": AdaptiveStrategy(),
    }

    results: list[BenchmarkResult] = []

    for pattern_name, sequences in PATTERNS.items():
        print(f"\nPattern: {pattern_name}")
        print("-" * 50)

        for strategy_name, strategy in strategies.items():
            result = await benchmark_strategy(
                strategy_name, strategy, pattern_name, sequences
            )
            results.append(result)
            print(
                f"  {strategy_name:20s} | "
                f"Baseline: {result.baseline_ms:6.0f}ms | "
                f"Speculative: {result.speculative_ms:6.0f}ms | "
                f"Speedup: {result.speedup:.2f}x | "
                f"Hit rate: {result.hit_rate:.0%}"
            )

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    best_by_pattern: dict[str, BenchmarkResult] = {}
    for r in results:
        if r.pattern_name not in best_by_pattern or r.speedup > best_by_pattern[r.pattern_name].speedup:
            best_by_pattern[r.pattern_name] = r

    print(f"\n{'Pattern':<20} {'Best Strategy':<20} {'Speedup':<10} {'Hit Rate':<10}")
    print("-" * 60)
    for pattern, best in best_by_pattern.items():
        print(f"{pattern:<20} {best.strategy_name:<20} {best.speedup:<10.2f}x {best.hit_rate:<10.0%}")


if __name__ == "__main__":
    asyncio.run(main())
