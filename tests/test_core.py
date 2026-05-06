"""Tests for the speculative execution engine."""

import asyncio
import pytest
import time

from speculative_tools.core import SpeculativeEngine, ToolCall
from speculative_tools.predictor import NGramPredictor
from speculative_tools.cache import ResultCache
from speculative_tools.strategies import ThresholdStrategy, GreedyStrategy


@pytest.fixture
def engine():
    """Create a basic engine for testing."""
    predictor = NGramPredictor(n=2)
    strategy = ThresholdStrategy(min_confidence=0.2)
    e = SpeculativeEngine(
        predictor=predictor,
        strategy=strategy,
        cache_ttl=10.0,
        max_concurrent_speculations=3,
    )
    return e


@pytest.fixture
def slow_tools():
    """Tool functions with simulated latency."""
    async def tool_a(x: int = 1) -> dict:
        await asyncio.sleep(0.1)
        return {"tool": "a", "x": x}

    async def tool_b(y: str = "default") -> dict:
        await asyncio.sleep(0.1)
        return {"tool": "b", "y": y}

    async def tool_c() -> dict:
        await asyncio.sleep(0.1)
        return {"tool": "c"}

    return {"tool_a": tool_a, "tool_b": tool_b, "tool_c": tool_c}


class TestToolCall:
    def test_cache_key_deterministic(self):
        tc1 = ToolCall(name="search", arguments={"query": "hello"})
        tc2 = ToolCall(name="search", arguments={"query": "hello"})
        assert tc1.cache_key() == tc2.cache_key()

    def test_cache_key_different_args(self):
        tc1 = ToolCall(name="search", arguments={"query": "hello"})
        tc2 = ToolCall(name="search", arguments={"query": "world"})
        assert tc1.cache_key() != tc2.cache_key()

    def test_cache_key_different_tools(self):
        tc1 = ToolCall(name="search", arguments={"query": "hello"})
        tc2 = ToolCall(name="fetch", arguments={"query": "hello"})
        assert tc1.cache_key() != tc2.cache_key()


class TestResultCache:
    def test_put_and_get(self):
        cache = ResultCache(default_ttl=10.0)
        cache.put("key1", {"result": 42})
        assert cache.get("key1") == {"result": 42}

    def test_miss(self):
        cache = ResultCache()
        assert cache.get("nonexistent") is None

    def test_ttl_expiry(self):
        cache = ResultCache(default_ttl=0.05)
        cache.put("key1", "value1")
        assert cache.get("key1") == "value1"
        time.sleep(0.06)
        assert cache.get("key1") is None

    def test_invalidate(self):
        cache = ResultCache()
        cache.put("key1", "value1")
        assert cache.invalidate("key1") is True
        assert cache.get("key1") is None
        assert cache.invalidate("key1") is False

    def test_clear(self):
        cache = ResultCache()
        cache.put("a", 1)
        cache.put("b", 2)
        cache.clear()
        assert cache.size == 0

    def test_max_size_eviction(self):
        cache = ResultCache(max_size=3)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        cache.put("d", 4)  # Should trigger eviction
        assert cache.size <= 3


class TestNGramPredictor:
    def test_empty_trace_no_predictions(self):
        predictor = NGramPredictor(n=2)
        preds = predictor.predict([])
        assert preds == []

    def test_learns_sequence(self):
        predictor = NGramPredictor(n=2)
        # Record: A -> B -> C several times
        for _ in range(5):
            trace = [
                ToolCall(name="A"),
                ToolCall(name="B"),
                ToolCall(name="C"),
            ]
            predictor.record_trace(trace)

        # After seeing A, should predict B
        preds = predictor.predict([ToolCall(name="A")])
        assert len(preds) > 0
        assert preds[0].tool_name == "B"

    def test_confidence_increases_with_frequency(self):
        predictor = NGramPredictor(n=2)
        # A -> B happens 8 times, A -> C happens 2 times
        for _ in range(8):
            predictor.record_trace([ToolCall(name="A"), ToolCall(name="B")])
        for _ in range(2):
            predictor.record_trace([ToolCall(name="A"), ToolCall(name="C")])

        preds = predictor.predict([ToolCall(name="A")])
        b_pred = next(p for p in preds if p.tool_name == "B")
        c_pred = next(p for p in preds if p.tool_name == "C")
        assert b_pred.confidence > c_pred.confidence


class TestSpeculativeEngine:
    @pytest.mark.asyncio
    async def test_basic_execution(self, engine, slow_tools):
        for name, fn in slow_tools.items():
            engine.register_tool(name, fn)

        tc = ToolCall(name="tool_a", arguments={"x": 5})
        result = await engine.execute(tc)
        assert result.result == {"tool": "a", "x": 5}
        assert result.hit is False

    @pytest.mark.asyncio
    async def test_speculation_hit(self, engine, slow_tools):
        for name, fn in slow_tools.items():
            engine.register_tool(name, fn)

        # Train: tool_a -> tool_b pattern
        for _ in range(10):
            engine.begin_trace()
            await engine.execute(ToolCall(name="tool_a", arguments={"x": 1}))
            await engine.execute(ToolCall(name="tool_b", arguments={"y": "test"}))
            engine.end_trace()

        # Now execute tool_a - should speculate tool_b
        engine.begin_trace()
        await engine.execute(ToolCall(name="tool_a", arguments={"x": 1}))

        # Give speculation time to complete
        await asyncio.sleep(0.15)

        # tool_b should now be a hit
        result = await engine.execute(ToolCall(name="tool_b", arguments={"y": "test"}))
        assert result.hit is True
        engine.end_trace()

    @pytest.mark.asyncio
    async def test_stats_tracking(self, engine, slow_tools):
        for name, fn in slow_tools.items():
            engine.register_tool(name, fn)

        engine.begin_trace()
        await engine.execute(ToolCall(name="tool_a"))
        engine.end_trace()

        assert engine.stats.total_calls == 1

    @pytest.mark.asyncio
    async def test_unregistered_tool_raises(self, engine):
        tc = ToolCall(name="nonexistent")
        with pytest.raises(ValueError, match="not registered"):
            await engine.execute(tc)

    @pytest.mark.asyncio
    async def test_disabled_engine(self, engine, slow_tools):
        for name, fn in slow_tools.items():
            engine.register_tool(name, fn)
        engine.enabled = False

        # Train
        for _ in range(10):
            engine.enabled = True
            engine.begin_trace()
            await engine.execute(ToolCall(name="tool_a"))
            await engine.execute(ToolCall(name="tool_b"))
            await engine.wait_pending()
            engine.end_trace()

        # Execute with engine disabled - no speculation should happen
        engine.enabled = False
        await engine.wait_pending()
        engine.begin_trace()
        await engine.execute(ToolCall(name="tool_a"))
        await asyncio.sleep(0.15)
        result = await engine.execute(ToolCall(name="tool_b"))
        assert result.hit is False
        engine.end_trace()


class TestStrategies:
    def test_greedy_takes_all(self):
        from speculative_tools.predictor import Prediction

        strategy = GreedyStrategy()
        preds = [
            Prediction("a", confidence=0.9),
            Prediction("b", confidence=0.5),
            Prediction("c", confidence=0.1),
        ]
        selected = strategy.select(preds, max_slots=5)
        assert len(selected) == 3

    def test_threshold_filters(self):
        from speculative_tools.predictor import Prediction

        strategy = ThresholdStrategy(min_confidence=0.4)
        preds = [
            Prediction("a", confidence=0.9),
            Prediction("b", confidence=0.5),
            Prediction("c", confidence=0.1),
        ]
        selected = strategy.select(preds, max_slots=5)
        assert len(selected) == 2
        assert all(p.confidence >= 0.4 for p in selected)

    def test_budget_respects_limit(self):
        from speculative_tools.predictor import Prediction
        from speculative_tools.strategies import BudgetStrategy

        strategy = BudgetStrategy(
            budget=0.5,
            tool_costs={"a": 0.3, "b": 0.3, "c": 0.1},
        )
        preds = [
            Prediction("a", confidence=0.9),
            Prediction("b", confidence=0.8),
            Prediction("c", confidence=0.7),
        ]
        selected = strategy.select(preds, max_slots=5)
        total_cost = sum(
            strategy.tool_costs.get(p.tool_name, strategy.default_cost)
            for p in selected
        )
        assert total_cost <= strategy.budget
