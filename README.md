# speculative-tools

Speculative execution engine for LLM agent tool calls. Predicts upcoming tool invocations based on learned execution patterns and pre-executes them in parallel, reducing agent latency without changing behavior.

## Problem

In LLM agent systems, tool calls are the dominant latency bottleneck. The standard execution loop is strictly sequential:

```
LLM thinks -> decides tool -> waits for tool result -> thinks again -> ...
```

Each tool call blocks the entire pipeline. For agents that follow predictable patterns (search then fetch, check then process), this serial execution wastes time on tool calls whose inputs could have been anticipated.

## What This Does

`speculative-tools` applies speculative execution -- the same principle used in CPU branch prediction -- to LLM agent tool calls:

1. **Observes** tool call sequences across agent turns
2. **Learns** common patterns via n-gram models over tool sequences
3. **Predicts** likely next tool calls with confidence scores
4. **Pre-executes** high-confidence predictions in parallel while the current tool runs
5. **Serves cached results** instantly when predictions are confirmed (speculation hit)
6. **Discards** incorrect predictions with no behavioral change (speculation miss)

The agent produces identical outputs whether speculation is enabled or not. Speculation only affects latency, never correctness.

## Why This Is Interesting

- Draws from CPU architecture (branch prediction, speculative execution) and applies it to a new domain (agentic AI)
- Inspired by recent research: [Speculative Actions](https://arxiv.org/abs/2510.04371) (Oct 2025), [PASTE](https://arxiv.org/abs/2603.18897) (Microsoft Research, Mar 2026), and [Optimizing Agentic LM Inference](https://arxiv.org/abs/2512.15834) (Dec 2025)
- Zero behavioral change: speculation is purely a latency optimization
- Self-tuning: the adaptive strategy adjusts aggressiveness based on observed hit rates
- Drop-in: wraps existing tool registries without requiring agent logic changes

## Architecture

```
                    +------------------+
                    |   Agent / LLM    |
                    +--------+---------+
                             |
                    tool call request
                             |
                    +--------v---------+
                    | SpeculativeEngine |
                    +--------+---------+
                             |
              +--------------+--------------+
              |              |              |
     +--------v---+  +------v------+  +----v-------+
     | ResultCache |  | Predictor   |  | Strategy   |
     | (TTL-based) |  | (N-gram /   |  | (Threshold/|
     |             |  |  Query-Aware)|  |  Adaptive) |
     +--------+---+  +------+------+  +----+-------+
              |              |              |
              |   predictions with confidence
              |              |              |
              |     +--------v---------+   |
              |     | Speculation Pool |<--+
              |     | (async workers)  | selected predictions
              |     +--------+---------+
              |              |
              +--> results cached for fast retrieval
```

**Flow:**
1. Agent requests a tool call
2. Engine checks cache -- if hit, returns immediately
3. If miss, executes the tool normally
4. After execution, predictor generates predictions for next likely calls
5. Strategy selects which predictions to speculate on
6. Selected predictions are pre-executed in background async tasks
7. Results are cached with TTL for the next `execute()` call

## Installation

```bash
pip install -e .

# With OpenAI adapter support
pip install -e ".[openai]"

# With dev dependencies (tests)
pip install -e ".[dev]"
```

## Quick Start

```python
import asyncio
from speculative_tools import SpeculativeRuntime

runtime = SpeculativeRuntime()

@runtime.tool()
async def search(query: str) -> list:
    # Simulate slow search
    await asyncio.sleep(0.2)
    return [{"id": 1, "title": f"Result: {query}"}]

@runtime.tool()
async def fetch_details(item_id: int) -> dict:
    await asyncio.sleep(0.15)
    return {"id": item_id, "content": "..."}

async def main():
    # Train the predictor by running typical patterns
    for _ in range(10):
        async with runtime.trace():
            results = await runtime.call("search", query="example")
            await runtime.call("fetch_details", item_id=1)

    # Now speculation is active: after search, fetch_details is pre-executed
    async with runtime.trace():
        results = await runtime.call("search", query="test")
        # This will be a speculation hit -- near-instant
        details = await runtime.call("fetch_details", item_id=1)

    print(f"Hit rate: {runtime.stats.hit_rate:.0%}")
    print(f"Latency saved: {runtime.stats.total_latency_saved_ms:.0f}ms")

asyncio.run(main())
```

## Strategies

| Strategy | Behavior | Best For |
|----------|----------|----------|
| `GreedyStrategy` | Execute all predictions up to slot limit | Cheap tools, high tolerance for wasted compute |
| `ThresholdStrategy(min_confidence)` | Only speculate above confidence cutoff | Balanced workloads |
| `BudgetStrategy(budget, tool_costs)` | Maximize expected value within compute budget | Expensive tools, cost-sensitive environments |
| `AdaptiveStrategy` | Self-tunes threshold based on hit rate | Production deployments with varying patterns |

## OpenAI Agent Integration

```python
from openai import AsyncOpenAI
from speculative_tools.openai_adapter import OpenAISpeculativeAdapter

client = AsyncOpenAI()
adapter = OpenAISpeculativeAdapter(min_confidence=0.25)

adapter.register_tool("get_weather", get_weather_fn, schema=weather_schema)
adapter.register_tool("get_forecast", get_forecast_fn, schema=forecast_schema)

messages = [{"role": "user", "content": "Weather in NYC?"}]
result = await adapter.run_agent_loop(client, messages, model="gpt-4o")

print(f"Speculation hits: {result['stats'].speculation_hits}")
```

## Examples

```bash
# Basic demonstration with simulated tools
python examples/basic_usage.py

# OpenAI agent with speculation (needs OPENAI_API_KEY or runs in simulation)
python examples/openai_agent_demo.py

# Full benchmark across strategies and patterns
python examples/benchmark.py
```

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Key Design Decisions

- **N-gram over tool names**: Simple, fast, and effective for short repeating sequences. No neural network overhead.
- **Argument prediction via pattern matching**: Uses majority-vote over historical arguments in the same context. Works well when arguments are repetitive.
- **TTL-based cache**: Speculative results expire after 30s by default. This prevents stale data from being served when the world state changes between calls.
- **Async-native**: All speculation runs as background `asyncio` tasks, naturally overlapping with LLM generation time.
- **Non-speculative tools**: Tools with side effects can be marked `speculative=False` to prevent pre-execution.

## Limitations

- Prediction accuracy depends on pattern regularity. Highly variable tool sequences will see low hit rates.
- Argument prediction is limited to commonly repeated values. Novel arguments will miss.
- Not suitable for tools with expensive side effects (writes, sends, mutations) unless explicitly safe.
- Memory grows with trace history. Use `predictor.save()`/`predictor.load()` for long-running processes.

## References

- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2022) -- foundational speculative decoding paper
- "Speculative Actions: A Lossless Framework for Faster Agentic Systems" (Oct 2025) -- [arxiv.org/abs/2510.04371](https://arxiv.org/abs/2510.04371)
- "Optimizing Agentic Language Model Inference via Speculative Tool Calls" (Dec 2025) -- [arxiv.org/abs/2512.15834](https://arxiv.org/abs/2512.15834)
- "Act While Thinking (PASTE)" (Microsoft Research, Mar 2026) -- [arxiv.org/abs/2603.18897](https://arxiv.org/abs/2603.18897)
- "W&D: Scaling Parallel Tool Calling for Efficient Deep Research Agents" (Feb 2026) -- [arxiv.org/html/2602.07359v1](https://arxiv.org/html/2602.07359v1)
