"""
OpenAI function-calling agent with speculative tool execution.

This example shows how to wrap an OpenAI-based agent with speculative-tools
to reduce tool-call latency. The adapter predicts upcoming tool calls and
pre-executes them while the model is generating.

Requirements:
    pip install openai speculative-tools

Usage:
    export OPENAI_API_KEY=your-key
    python openai_agent_demo.py
"""

import asyncio
import json
import os
import time

from speculative_tools.openai_adapter import OpenAISpeculativeAdapter


# Define tool functions
async def get_weather(city: str) -> dict:
    """Get current weather for a city."""
    # Simulate API call with latency
    await asyncio.sleep(0.3)
    weather_data = {
        "new york": {"temp": 72, "condition": "sunny", "humidity": 45},
        "london": {"temp": 58, "condition": "cloudy", "humidity": 78},
        "tokyo": {"temp": 68, "condition": "partly cloudy", "humidity": 55},
    }
    return weather_data.get(city.lower(), {"temp": 65, "condition": "unknown", "humidity": 50})


async def get_forecast(city: str, days: int = 3) -> list[dict]:
    """Get weather forecast for upcoming days."""
    await asyncio.sleep(0.25)
    base_temp = {"new york": 72, "london": 58, "tokyo": 68}.get(city.lower(), 65)
    return [
        {"day": i + 1, "temp": base_temp + (i * 2 - 1), "condition": "fair"}
        for i in range(days)
    ]


async def get_alerts(city: str) -> list[str]:
    """Get any active weather alerts."""
    await asyncio.sleep(0.15)
    return []  # No alerts in simulation


# OpenAI tool schemas
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Get weather forecast for upcoming days",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "days": {"type": "integer", "description": "Number of forecast days"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_alerts",
            "description": "Get active weather alerts for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        },
    },
]


async def run_with_speculation():
    """Run the agent with speculative tool execution."""
    # Check for API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("Note: OPENAI_API_KEY not set. Running in simulation mode.")
        print("Set the key to test with actual OpenAI API calls.\n")
        await run_simulation()
        return

    from openai import AsyncOpenAI

    client = AsyncOpenAI()

    # Create speculative adapter
    adapter = OpenAISpeculativeAdapter(
        min_confidence=0.25,
        cache_ttl=30.0,
        max_speculations=3,
    )

    # Register tools
    for schema in TOOL_SCHEMAS:
        fn_name = schema["function"]["name"]
        fn_map = {
            "get_weather": get_weather,
            "get_forecast": get_forecast,
            "get_alerts": get_alerts,
        }
        adapter.register_tool(fn_name, fn_map[fn_name], schema=schema)

    # Run several queries to build up prediction patterns
    queries = [
        "What's the weather like in New York?",
        "What's the weather in London and what's the forecast?",
        "How's the weather in Tokyo? Any alerts?",
        "What's the weather in New York and the 5-day forecast?",
        "Tell me about weather in London.",
    ]

    print("Running agent with speculative tool execution...\n")
    for query in queries:
        print(f"Query: {query}")
        messages = [{"role": "user", "content": query}]

        start = time.perf_counter()
        result = await adapter.run_agent_loop(
            client, messages, model="gpt-4o-mini"
        )
        elapsed = (time.perf_counter() - start) * 1000

        print(f"  Tool calls: {result['tool_calls']}, Time: {elapsed:.0f}ms")
        stats = result["stats"]
        print(f"  Hits: {stats.speculation_hits}, Misses: {stats.speculation_misses}")
        print()


async def run_simulation():
    """Demonstrate the concept without API calls."""
    from speculative_tools import SpeculativeRuntime
    from speculative_tools.predictor import NGramPredictor

    runtime = SpeculativeRuntime(
        predictor=NGramPredictor(n=3),
        max_speculations=3,
    )

    runtime.register("get_weather", get_weather)
    runtime.register("get_forecast", get_forecast)
    runtime.register("get_alerts", get_alerts)

    print("Simulation: Demonstrating speculative tool execution")
    print("(Install openai and set OPENAI_API_KEY for full demo)\n")

    # Train the predictor with common patterns
    # Pattern: get_weather -> get_forecast (users often want both)
    print("Training predictor with common tool sequences...")
    for city in ["new york", "london", "tokyo"] * 3:
        async with runtime.trace():
            await runtime.call("get_weather", city=city)
            await runtime.call("get_forecast", city=city, days=3)

    # Pattern: get_weather -> get_alerts (safety check)
    for city in ["new york", "london"] * 2:
        async with runtime.trace():
            await runtime.call("get_weather", city=city)
            await runtime.call("get_alerts", city=city)

    print(f"  Trained on {runtime.engine.predictor._trace_count} traces\n")

    # Now demonstrate speculation
    print("Executing with speculation active:")
    print("-" * 40)

    start = time.perf_counter()
    async with runtime.trace():
        # After get_weather, predictor should speculate get_forecast
        weather = await runtime.call("get_weather", city="new york")
        print(f"  get_weather -> {weather}")

        # This should be a speculation hit if predictor learned the pattern
        forecast = await runtime.call("get_forecast", city="new york", days=3)
        print(f"  get_forecast -> {forecast[0]}")

    total_ms = (time.perf_counter() - start) * 1000

    stats = runtime.stats
    print(f"\n  Total time: {total_ms:.0f}ms")
    print(f"  Speculation hits: {stats.speculation_hits}")
    print(f"  Hit rate: {stats.hit_rate:.0%}")
    print(f"  Latency saved: {stats.total_latency_saved_ms:.0f}ms")


async def main():
    print("=" * 60)
    print("Speculative Tools - OpenAI Agent Demo")
    print("=" * 60)
    print()
    await run_with_speculation()


if __name__ == "__main__":
    asyncio.run(main())
