"""
Speculation strategies that decide which predictions to pre-execute.

Different strategies trade off between speculation aggressiveness
(more pre-executions = higher hit rate but more wasted compute)
and conservatism (fewer pre-executions = less waste but more misses).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from speculative_tools.predictor import Prediction


class SpeculationStrategy(ABC):
    """Abstract base class for speculation selection strategies."""

    @abstractmethod
    def select(
        self, predictions: list[Prediction], max_slots: int
    ) -> list[Prediction]:
        """
        Select which predictions to speculatively execute.

        Args:
            predictions: All predictions from the predictor, sorted by confidence.
            max_slots: Maximum number of concurrent speculations allowed.

        Returns:
            Subset of predictions to actually execute.
        """
        ...


class GreedyStrategy(SpeculationStrategy):
    """
    Execute all predictions up to the max slot limit.

    Most aggressive strategy - maximizes hit rate at the cost of
    potentially wasted compute. Good when tool executions are cheap.
    """

    def select(
        self, predictions: list[Prediction], max_slots: int
    ) -> list[Prediction]:
        return predictions[:max_slots]


class ThresholdStrategy(SpeculationStrategy):
    """
    Only execute predictions above a confidence threshold.

    Balanced strategy that avoids speculating on low-confidence predictions.
    """

    def __init__(self, min_confidence: float = 0.3):
        self.min_confidence = min_confidence

    def select(
        self, predictions: list[Prediction], max_slots: int
    ) -> list[Prediction]:
        filtered = [p for p in predictions if p.confidence >= self.min_confidence]
        return filtered[:max_slots]


class BudgetStrategy(SpeculationStrategy):
    """
    Speculation with a compute budget.

    Assigns a cost estimate to each tool and selects speculations
    that maximize expected value (confidence * value) within budget.
    """

    def __init__(
        self,
        budget: float = 1.0,
        tool_costs: Optional[dict[str, float]] = None,
        default_cost: float = 0.1,
    ):
        self.budget = budget
        self.tool_costs = tool_costs or {}
        self.default_cost = default_cost

    def select(
        self, predictions: list[Prediction], max_slots: int
    ) -> list[Prediction]:
        # Sort by expected value (confidence / cost)
        scored = []
        for pred in predictions:
            cost = self.tool_costs.get(pred.tool_name, self.default_cost)
            ev = pred.confidence / cost if cost > 0 else float("inf")
            scored.append((pred, cost, ev))

        scored.sort(key=lambda x: x[2], reverse=True)

        selected = []
        remaining_budget = self.budget
        for pred, cost, _ in scored:
            if len(selected) >= max_slots:
                break
            if cost <= remaining_budget:
                selected.append(pred)
                remaining_budget -= cost

        return selected


@dataclass
class AdaptiveConfig:
    """Configuration for the adaptive strategy."""

    initial_threshold: float = 0.3
    min_threshold: float = 0.1
    max_threshold: float = 0.8
    adaptation_rate: float = 0.05
    target_hit_rate: float = 0.5


class AdaptiveStrategy(SpeculationStrategy):
    """
    Self-tuning strategy that adjusts threshold based on hit rate.

    If hit rate is below target, lowers the threshold to speculate more.
    If hit rate is above target, raises the threshold to reduce waste.
    """

    def __init__(self, config: Optional[AdaptiveConfig] = None):
        self.config = config or AdaptiveConfig()
        self._threshold = self.config.initial_threshold
        self._hits = 0
        self._total = 0

    def select(
        self, predictions: list[Prediction], max_slots: int
    ) -> list[Prediction]:
        filtered = [p for p in predictions if p.confidence >= self._threshold]
        return filtered[:max_slots]

    def record_outcome(self, hit: bool) -> None:
        """Record whether a speculation was a hit or miss, and adapt."""
        self._total += 1
        if hit:
            self._hits += 1

        # Adapt every 10 observations
        if self._total % 10 == 0:
            current_rate = self._hits / self._total
            if current_rate < self.config.target_hit_rate:
                # Too many misses - be more selective
                self._threshold = min(
                    self.config.max_threshold,
                    self._threshold + self.config.adaptation_rate,
                )
            else:
                # Hit rate is good - can afford to be more aggressive
                self._threshold = max(
                    self.config.min_threshold,
                    self._threshold - self.config.adaptation_rate,
                )

    @property
    def current_threshold(self) -> float:
        return self._threshold
