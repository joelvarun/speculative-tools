"""
High-level runtime that provides a decorator-based API for speculative tools.

This module offers the simplest way to integrate speculative execution
into an existing agent system.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
from typing import Any, Callable, Optional

from speculative_tools.core import SpeculativeEngine, ToolCall
from speculative_tools.predictor import ToolPredictor, NGramPredictor
from speculative_tools.strategies import SpeculationStrategy, ThresholdStrategy

logger = logging.getLogger(__name__)

# Module-level registry for the @tool decorator
_global_tools: dict[str, Callable] = {}


def tool(
    name: Optional[str] = None,
    description: str = "",
    speculative: bool = True,
):
    """
    Decorator to register a function as a speculative tool.

    Args:
        name: Tool name (defaults to function name).
        description: Human-readable description.
        speculative: Whether this tool can be speculatively executed.
            Set to False for tools with side effects.

    Usage:
        @tool(name="search")
        async def search_documents(query: str) -> list[dict]:
            ...
    """

    def decorator(fn: Callable) -> Callable:
        tool_name = name or fn.__name__
        fn._tool_metadata = {
            "name": tool_name,
            "description": description,
            "speculative": speculative,
            "parameters": _extract_parameters(fn),
        }
        _global_tools[tool_name] = fn
        return fn

    return decorator


def _extract_parameters(fn: Callable) -> dict[str, Any]:
    """Extract parameter info from function signature."""
    sig = inspect.signature(fn)
    params = {}
    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        param_info: dict[str, Any] = {"name": param_name}
        if param.annotation != inspect.Parameter.empty:
            param_info["type"] = str(param.annotation)
        if param.default != inspect.Parameter.empty:
            param_info["default"] = param.default
        params[param_name] = param_info
    return params


class SpeculativeRuntime:
    """
    Complete runtime for speculative tool execution.

    Provides a simple interface to:
    1. Register tools (via decorator or direct registration)
    2. Execute tool calls with automatic speculation
    3. Manage traces across agent turns

    Example:
        runtime = SpeculativeRuntime()

        @runtime.tool()
        async def fetch_data(url: str) -> dict:
            ...

        async with runtime.trace():
            result = await runtime.call("fetch_data", url="https://example.com")
    """

    def __init__(
        self,
        predictor: Optional[ToolPredictor] = None,
        strategy: Optional[SpeculationStrategy] = None,
        cache_ttl: float = 30.0,
        max_speculations: int = 5,
    ):
        self.engine = SpeculativeEngine(
            predictor=predictor or NGramPredictor(n=3),
            strategy=strategy or ThresholdStrategy(min_confidence=0.3),
            cache_ttl=cache_ttl,
            max_concurrent_speculations=max_speculations,
        )
        self._tools: dict[str, dict[str, Any]] = {}

    def tool(
        self,
        name: Optional[str] = None,
        description: str = "",
        speculative: bool = True,
    ):
        """Decorator to register a tool with this runtime."""

        def decorator(fn: Callable) -> Callable:
            tool_name = name or fn.__name__
            self.register(tool_name, fn, description=description, speculative=speculative)
            return fn

        return decorator

    def register(
        self,
        name: str,
        fn: Callable,
        description: str = "",
        speculative: bool = True,
    ) -> None:
        """Register a tool function."""
        self._tools[name] = {
            "fn": fn,
            "description": description,
            "speculative": speculative,
        }
        if speculative:
            self.engine.register_tool(name, fn)

    async def call(self, tool_name: str, **kwargs: Any) -> Any:
        """
        Execute a tool call with speculative optimization.

        If the tool was predicted and pre-executed, returns the cached result.
        Otherwise executes normally and triggers new speculations.
        """
        tool_info = self._tools.get(tool_name)
        if tool_info is None:
            raise ValueError(f"Tool '{tool_name}' not registered")

        tc = ToolCall(name=tool_name, arguments=kwargs)

        if tool_info["speculative"]:
            result = await self.engine.execute(tc)
            return result.result
        else:
            # Non-speculative tools are executed directly
            fn = tool_info["fn"]
            if asyncio.iscoroutinefunction(fn):
                return await fn(**kwargs)
            else:
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(None, lambda: fn(**kwargs))

    def trace(self):
        """Context manager for an execution trace."""
        return _TraceContext(self.engine)

    @property
    def stats(self):
        """Access engine statistics."""
        return self.engine.stats

    def list_tools(self) -> list[dict[str, Any]]:
        """List all registered tools with metadata."""
        return [
            {"name": name, **{k: v for k, v in info.items() if k != "fn"}}
            for name, info in self._tools.items()
        ]


class _TraceContext:
    """Async context manager for execution traces."""

    def __init__(self, engine: SpeculativeEngine):
        self._engine = engine

    async def __aenter__(self):
        self._engine.begin_trace()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self._engine.wait_pending()
        self._engine.end_trace()
        return False


def create_runtime_from_globals(
    predictor: Optional[ToolPredictor] = None,
    strategy: Optional[SpeculationStrategy] = None,
    **kwargs,
) -> SpeculativeRuntime:
    """
    Create a runtime pre-loaded with all @tool-decorated functions.

    Useful when tools are defined across multiple modules using the
    module-level @tool decorator.
    """
    runtime = SpeculativeRuntime(predictor=predictor, strategy=strategy, **kwargs)
    for name, fn in _global_tools.items():
        meta = fn._tool_metadata
        runtime.register(
            name=meta["name"],
            fn=fn,
            description=meta["description"],
            speculative=meta["speculative"],
        )
    return runtime
