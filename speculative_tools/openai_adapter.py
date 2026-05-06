"""
Adapter for OpenAI function-calling agents.

Wraps the OpenAI ChatCompletion API with speculative tool execution,
transparently pre-executing tools while the model is generating.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable, Optional

from speculative_tools.core import SpeculativeEngine, ToolCall, EngineStats
from speculative_tools.predictor import NGramPredictor, QueryAwarePredictor
from speculative_tools.strategies import ThresholdStrategy

logger = logging.getLogger(__name__)


class OpenAISpeculativeAdapter:
    """
    Drop-in speculative wrapper for OpenAI function-calling agents.

    Intercepts tool calls from the model response, checks the speculative
    cache before executing, and pre-fetches likely next tools.

    Example:
        from openai import AsyncOpenAI
        from speculative_tools.openai_adapter import OpenAISpeculativeAdapter

        client = AsyncOpenAI()
        adapter = OpenAISpeculativeAdapter()

        adapter.register_tool("get_weather", get_weather_fn)
        adapter.register_tool("get_forecast", get_forecast_fn)

        # Run agent loop with speculation
        messages = [{"role": "user", "content": "What's the weather?"}]
        result = await adapter.run_agent_loop(client, messages, model="gpt-4")
    """

    def __init__(
        self,
        min_confidence: float = 0.3,
        cache_ttl: float = 30.0,
        max_speculations: int = 5,
    ):
        predictor = QueryAwarePredictor(ngram_predictor=NGramPredictor(n=3))
        strategy = ThresholdStrategy(min_confidence=min_confidence)
        self.engine = SpeculativeEngine(
            predictor=predictor,
            strategy=strategy,
            cache_ttl=cache_ttl,
            max_concurrent_speculations=max_speculations,
        )
        self._predictor = predictor
        self._tools: dict[str, Callable] = {}
        self._tool_schemas: list[dict[str, Any]] = []

    def register_tool(
        self,
        name: str,
        fn: Callable,
        schema: Optional[dict[str, Any]] = None,
    ) -> None:
        """Register a tool with its function and optional OpenAI schema."""
        self._tools[name] = fn
        self.engine.register_tool(name, fn)
        if schema:
            self._tool_schemas.append(schema)

    async def run_agent_loop(
        self,
        client: Any,
        messages: list[dict[str, Any]],
        model: str = "gpt-4",
        max_iterations: int = 10,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Run a complete agent loop with speculative tool execution.

        Returns the final assistant message and execution stats.
        """
        # Set query context for prediction
        user_msg = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        self._predictor.set_query(user_msg)
        self.engine.begin_trace()

        iteration = 0
        total_tool_time_ms = 0.0
        tool_calls_made = 0

        try:
            while iteration < max_iterations:
                iteration += 1

                # Call the model
                call_kwargs = {
                    "model": model,
                    "messages": messages,
                    **kwargs,
                }
                if self._tool_schemas:
                    call_kwargs["tools"] = self._tool_schemas

                response = await client.chat.completions.create(**call_kwargs)
                choice = response.choices[0]

                # If no tool calls, we are done
                if choice.finish_reason == "stop" or not choice.message.tool_calls:
                    messages.append(choice.message.model_dump())
                    break

                # Process tool calls with speculative execution
                messages.append(choice.message.model_dump())
                tool_results = []

                for tc in choice.message.tool_calls:
                    fn_name = tc.function.name
                    fn_args = json.loads(tc.function.arguments)

                    start = time.perf_counter()
                    tool_call = ToolCall(name=fn_name, arguments=fn_args)
                    result = await self.engine.execute(tool_call)
                    elapsed_ms = (time.perf_counter() - start) * 1000

                    total_tool_time_ms += elapsed_ms
                    tool_calls_made += 1

                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result.result, default=str),
                    })

                    if result.hit:
                        logger.info(
                            f"Speculation hit for {fn_name} "
                            f"(served in {elapsed_ms:.1f}ms)"
                        )

                messages.extend(tool_results)

        finally:
            self.engine.end_trace()

        return {
            "messages": messages,
            "iterations": iteration,
            "tool_calls": tool_calls_made,
            "total_tool_time_ms": total_tool_time_ms,
            "stats": self.engine.stats,
        }

    @property
    def stats(self) -> EngineStats:
        return self.engine.stats
