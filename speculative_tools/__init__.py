"""
speculative-tools: Speculative execution engine for LLM agent tool calls.

Predicts upcoming tool calls based on query patterns and execution history,
pre-executes them in parallel, and serves cached results on prediction hits.
"""

from speculative_tools.core import SpeculativeEngine
from speculative_tools.predictor import ToolPredictor, NGramPredictor
from speculative_tools.cache import ResultCache
from speculative_tools.runtime import SpeculativeRuntime, tool
from speculative_tools.strategies import (
    SpeculationStrategy,
    GreedyStrategy,
    ThresholdStrategy,
    BudgetStrategy,
)

__version__ = "0.1.0"
__all__ = [
    "SpeculativeEngine",
    "ToolPredictor",
    "NGramPredictor",
    "ResultCache",
    "SpeculativeRuntime",
    "tool",
    "SpeculationStrategy",
    "GreedyStrategy",
    "ThresholdStrategy",
    "BudgetStrategy",
]
