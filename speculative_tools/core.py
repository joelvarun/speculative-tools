"""
Core speculative execution engine.

Coordinates prediction, pre-execution, and cache management to reduce
tool-call latency in LLM agent workflows.
"""

from __future__ import annotations

import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from speculative_tools.predictor import ToolPredictor, NGramPredictor
from speculative_tools.cache import ResultCache
from speculative_tools.strategies import SpeculationStrategy, ThresholdStrategy

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """Represents a tool call with its name and arguments."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def cache_key(self) -> str:
        """Generate a deterministic cache key for this tool call."""
        import hashlib
        import json

        payload = json.dumps({"name": self.name, "args": self.arguments}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class SpeculationResult:
    """Result of a speculative execution attempt."""

    tool_call: ToolCall
    result: Any
    was_speculative: bool
    latency_ms: float
    hit: bool  # True if speculation cache was used


@dataclass
class EngineStats:
    """Statistics about speculation performance."""

    total_calls: int = 0
    speculation_hits: int = 0
    speculation_misses: int = 0
    speculations_launched: int = 0
    speculations_discarded: int = 0
    total_latency_saved_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        if self.total_calls == 0:
            return 0.0
        return self.speculation_hits / self.total_calls

    @property
    def avg_latency_saved_ms(self) -> float:
        if self.speculation_hits == 0:
            return 0.0
        return self.total_latency_saved_ms / self.speculation_hits


class SpeculativeEngine:
    """
    Main engine that coordinates speculative tool execution.

    The engine observes tool call sequences, predicts future calls,
    and pre-executes them in parallel to reduce latency.
    """

    def __init__(
        self,
        predictor: Optional[ToolPredictor] = None,
        strategy: Optional[SpeculationStrategy] = None,
        cache_ttl: float = 30.0,
        max_concurrent_speculations: int = 5,
        enabled: bool = True,
    ):
        self.predictor = predictor or NGramPredictor(n=3)
        self.strategy = strategy or ThresholdStrategy(min_confidence=0.3)
        self.cache = ResultCache(default_ttl=cache_ttl)
        self.max_concurrent = max_concurrent_speculations
        self.enabled = enabled
        self.stats = EngineStats()
        self._tool_registry: dict[str, Callable] = {}
        self._current_trace: list[ToolCall] = []
        self._pending_speculations: dict[str, asyncio.Task] = {}

    def register_tool(self, name: str, fn: Callable) -> None:
        """Register a tool function that can be speculatively executed."""
        self._tool_registry[name] = fn

    async def execute(self, tool_call: ToolCall) -> SpeculationResult:
        """
        Execute a tool call, using cached speculative results if available.

        This is the main entry point. Call this instead of directly invoking tools.
        """
        self.stats.total_calls += 1
        start = time.perf_counter()

        cache_key = tool_call.cache_key()

        # Check if we have a speculative result cached
        cached = self.cache.get(cache_key)
        if cached is not None:
            latency_ms = (time.perf_counter() - start) * 1000
            self.stats.speculation_hits += 1
            self.stats.total_latency_saved_ms += cached["original_latency_ms"] - latency_ms
            logger.info(
                f"Speculation HIT for {tool_call.name} "
                f"(saved ~{cached['original_latency_ms']:.1f}ms)"
            )
            result = SpeculationResult(
                tool_call=tool_call,
                result=cached["result"],
                was_speculative=True,
                latency_ms=latency_ms,
                hit=True,
            )
        else:
            self.stats.speculation_misses += 1
            # Execute normally
            actual_result = await self._execute_tool(tool_call)
            latency_ms = (time.perf_counter() - start) * 1000
            result = SpeculationResult(
                tool_call=tool_call,
                result=actual_result,
                was_speculative=False,
                latency_ms=latency_ms,
                hit=False,
            )

        # Record in trace and trigger new speculations
        self._current_trace.append(tool_call)
        if self.enabled:
            await self._speculate()

        return result

    async def _execute_tool(self, tool_call: ToolCall) -> Any:
        """Execute a tool call directly."""
        fn = self._tool_registry.get(tool_call.name)
        if fn is None:
            raise ValueError(f"Tool '{tool_call.name}' not registered")

        if asyncio.iscoroutinefunction(fn):
            return await fn(**tool_call.arguments)
        else:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: fn(**tool_call.arguments))

    async def _speculate(self) -> None:
        """Generate predictions and launch speculative executions."""
        predictions = self.predictor.predict(self._current_trace)
        selected = self.strategy.select(predictions, self.max_concurrent)

        for prediction in selected:
            tool_call = ToolCall(
                name=prediction.tool_name, arguments=prediction.arguments
            )
            cache_key = tool_call.cache_key()

            # Skip if already cached or already being speculated
            if self.cache.get(cache_key) is not None:
                continue
            if cache_key in self._pending_speculations:
                continue

            # Launch speculative execution
            task = asyncio.create_task(self._run_speculation(tool_call, cache_key))
            self._pending_speculations[cache_key] = task
            self.stats.speculations_launched += 1
            logger.debug(f"Speculating: {tool_call.name}({tool_call.arguments})")

    async def _run_speculation(self, tool_call: ToolCall, cache_key: str) -> None:
        """Run a speculative tool execution and cache the result."""
        try:
            start = time.perf_counter()
            result = await self._execute_tool(tool_call)
            latency_ms = (time.perf_counter() - start) * 1000

            self.cache.put(
                cache_key,
                {"result": result, "original_latency_ms": latency_ms},
            )
            logger.debug(f"Speculation complete: {tool_call.name} ({latency_ms:.1f}ms)")
        except Exception as e:
            logger.warning(f"Speculation failed for {tool_call.name}: {e}")
            self.stats.speculations_discarded += 1
        finally:
            self._pending_speculations.pop(cache_key, None)

    def begin_trace(self) -> None:
        """Start a new execution trace (call at the beginning of each agent turn)."""
        self._current_trace = []
        self.cache.clear()
        self._pending_speculations.clear()

    def end_trace(self) -> None:
        """End the current trace and record it for learning."""
        if self._current_trace:
            self.predictor.record_trace(list(self._current_trace))
        self._current_trace = []

    async def wait_pending(self) -> None:
        """Wait for all pending speculations to complete."""
        if self._pending_speculations:
            await asyncio.gather(
                *self._pending_speculations.values(), return_exceptions=True
            )
