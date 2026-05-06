"""
Tool call prediction module.

Implements predictors that learn from historical execution traces
to forecast upcoming tool calls in an agent workflow.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class Prediction:
    """A predicted tool call with confidence score."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0  # 0.0 to 1.0

    def __repr__(self) -> str:
        return f"Prediction({self.tool_name}, conf={self.confidence:.2f})"


class ToolPredictor(ABC):
    """Abstract base class for tool call predictors."""

    @abstractmethod
    def predict(self, trace: list) -> list[Prediction]:
        """
        Given the current execution trace, predict likely next tool calls.

        Args:
            trace: List of ToolCall objects executed so far in this turn.

        Returns:
            List of Predictions sorted by confidence (highest first).
        """
        ...

    @abstractmethod
    def record_trace(self, trace: list) -> None:
        """Record a completed trace for future prediction improvement."""
        ...


class NGramPredictor(ToolPredictor):
    """
    N-gram based predictor that learns tool call sequences.

    Uses variable-length n-gram matching over tool call sequences to predict
    the most likely next tool call. Also learns common argument patterns
    for each tool in each context.
    """

    def __init__(self, n: int = 3, max_predictions: int = 5):
        self.n = n
        self.max_predictions = max_predictions
        # Maps (tool_1, tool_2, ..., tool_n) -> {next_tool: count}
        self._transition_counts: dict[tuple[str, ...], dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        # Maps (context_tuple, tool_name) -> [argument_dicts]
        self._argument_patterns: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        # Total traces recorded
        self._trace_count: int = 0

    def predict(self, trace: list) -> list[Prediction]:
        """Predict next tool calls based on n-gram matching."""
        if not trace:
            return self._predict_initial()

        predictions: dict[str, float] = {}
        tool_names = [tc.name for tc in trace]

        # Try matching from longest to shortest context
        for context_len in range(min(self.n, len(tool_names)), 0, -1):
            context = tuple(tool_names[-context_len:])
            transitions = self._transition_counts.get(context)
            if transitions:
                total = sum(transitions.values())
                for next_tool, count in transitions.items():
                    # Longer context matches get higher base confidence
                    context_weight = context_len / self.n
                    confidence = (count / total) * context_weight
                    if next_tool not in predictions or predictions[next_tool] < confidence:
                        predictions[next_tool] = confidence

        # Build prediction objects with argument estimates
        results = []
        for tool_name, confidence in sorted(
            predictions.items(), key=lambda x: x[1], reverse=True
        )[: self.max_predictions]:
            args = self._predict_arguments(tool_names, tool_name)
            results.append(
                Prediction(tool_name=tool_name, arguments=args, confidence=confidence)
            )

        return results

    def _predict_initial(self) -> list[Prediction]:
        """Predict the first tool call (no context yet)."""
        start_transitions = self._transition_counts.get((), {})
        if not start_transitions:
            return []

        total = sum(start_transitions.values())
        results = []
        for tool_name, count in sorted(
            start_transitions.items(), key=lambda x: x[1], reverse=True
        )[: self.max_predictions]:
            confidence = count / total
            results.append(
                Prediction(tool_name=tool_name, arguments={}, confidence=confidence)
            )
        return results

    def _predict_arguments(
        self, context: list[str], tool_name: str
    ) -> dict[str, Any]:
        """Predict likely arguments for a tool call given context."""
        # Try to find argument patterns for this context + tool combination
        for context_len in range(min(self.n, len(context)), 0, -1):
            ctx = tuple(context[-context_len:])
            key = (ctx, tool_name)
            patterns = self._argument_patterns.get(key, [])
            if patterns:
                # Return the most recent matching pattern
                # (simple heuristic - could be improved with frequency analysis)
                return self._merge_argument_patterns(patterns)

        return {}

    def _merge_argument_patterns(self, patterns: list[dict[str, Any]]) -> dict[str, Any]:
        """Merge multiple argument patterns into the most likely combination."""
        if not patterns:
            return {}
        if len(patterns) == 1:
            return dict(patterns[0])

        # Find arguments that appear in >50% of patterns with consistent values
        arg_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for pattern in patterns:
            for key, value in pattern.items():
                arg_counts[key][json.dumps(value, sort_keys=True, default=str)] += 1

        result = {}
        threshold = len(patterns) * 0.5
        for key, value_counts in arg_counts.items():
            most_common_value, count = max(value_counts.items(), key=lambda x: x[1])
            if count >= threshold:
                result[key] = json.loads(most_common_value)

        return result

    def record_trace(self, trace: list) -> None:
        """Record a completed execution trace for learning."""
        if not trace:
            return

        self._trace_count += 1
        tool_names = [tc.name for tc in trace]

        # Record initial transition
        if tool_names:
            self._transition_counts[()][tool_names[0]] += 1

        # Record n-gram transitions
        for i in range(len(tool_names)):
            for context_len in range(1, min(self.n + 1, i + 1)):
                context = tuple(tool_names[i - context_len : i])
                next_tool = tool_names[i]
                self._transition_counts[context][next_tool] += 1

                # Record argument patterns
                if hasattr(trace[i], "arguments"):
                    key = (context, next_tool)
                    self._argument_patterns[key].append(trace[i].arguments)
                    # Keep only recent patterns to avoid memory bloat
                    if len(self._argument_patterns[key]) > 50:
                        self._argument_patterns[key] = self._argument_patterns[key][-25:]

        logger.debug(f"Recorded trace of length {len(trace)} (total: {self._trace_count})")

    def save(self, path: Path) -> None:
        """Persist predictor state to disk."""
        state = {
            "n": self.n,
            "trace_count": self._trace_count,
            "transitions": {
                json.dumps(k): dict(v) for k, v in self._transition_counts.items()
            },
            "argument_patterns": {
                json.dumps({"ctx": k[0], "tool": k[1]}): v
                for k, v in self._argument_patterns.items()
            },
        }
        path.write_text(json.dumps(state, indent=2, default=str))

    def load(self, path: Path) -> None:
        """Load predictor state from disk."""
        state = json.loads(path.read_text())
        self.n = state["n"]
        self._trace_count = state["trace_count"]
        self._transition_counts = defaultdict(lambda: defaultdict(int))
        for k_str, v in state["transitions"].items():
            key = tuple(json.loads(k_str))
            self._transition_counts[key] = defaultdict(int, v)


class QueryAwarePredictor(ToolPredictor):
    """
    Predictor that uses the initial query to inform tool call predictions.

    Combines n-gram sequence prediction with query classification to
    predict likely tool call chains before any tools have been executed.
    """

    def __init__(
        self,
        ngram_predictor: Optional[NGramPredictor] = None,
        query_patterns: Optional[dict[str, list[list[str]]]] = None,
    ):
        self.ngram = ngram_predictor or NGramPredictor()
        # Maps query pattern keywords -> common tool sequences
        self._query_patterns: dict[str, list[list[str]]] = query_patterns or {}
        # Maps query category -> tool sequences seen
        self._query_traces: dict[str, list[list[str]]] = defaultdict(list)

    def set_query(self, query: str) -> None:
        """Set the current query for context-aware prediction."""
        self._current_query = query
        self._query_category = self._classify_query(query)

    def predict(self, trace: list) -> list[Prediction]:
        """Predict using both n-gram patterns and query context."""
        ngram_preds = self.ngram.predict(trace)

        # If no trace yet and we have query context, use query-based prediction
        if not trace and hasattr(self, "_query_category"):
            query_preds = self._predict_from_query()
            return self._merge_predictions(query_preds, ngram_preds)

        return ngram_preds

    def _classify_query(self, query: str) -> str:
        """Simple keyword-based query classification."""
        query_lower = query.lower()
        for pattern, _ in self._query_patterns.items():
            if pattern in query_lower:
                return pattern
        return "general"

    def _predict_from_query(self) -> list[Prediction]:
        """Predict initial tool calls based on query category."""
        category = self._query_category
        sequences = self._query_traces.get(category, [])
        if not sequences:
            return []

        # Count first tools in matching sequences
        first_tool_counts: dict[str, int] = defaultdict(int)
        for seq in sequences:
            if seq:
                first_tool_counts[seq[0]] += 1

        total = sum(first_tool_counts.values())
        return [
            Prediction(tool_name=tool, confidence=count / total)
            for tool, count in sorted(
                first_tool_counts.items(), key=lambda x: x[1], reverse=True
            )[:5]
        ]

    def _merge_predictions(
        self, query_preds: list[Prediction], ngram_preds: list[Prediction]
    ) -> list[Prediction]:
        """Merge predictions from different sources."""
        merged: dict[str, Prediction] = {}
        for pred in query_preds:
            merged[pred.tool_name] = Prediction(
                tool_name=pred.tool_name,
                arguments=pred.arguments,
                confidence=pred.confidence * 0.6,  # Query gets 60% weight
            )
        for pred in ngram_preds:
            if pred.tool_name in merged:
                merged[pred.tool_name].confidence = min(
                    1.0, merged[pred.tool_name].confidence + pred.confidence * 0.4
                )
            else:
                merged[pred.tool_name] = Prediction(
                    tool_name=pred.tool_name,
                    arguments=pred.arguments,
                    confidence=pred.confidence * 0.4,
                )

        return sorted(merged.values(), key=lambda p: p.confidence, reverse=True)

    def record_trace(self, trace: list) -> None:
        """Record trace with query context."""
        self.ngram.record_trace(trace)
        if hasattr(self, "_query_category"):
            tool_names = [tc.name for tc in trace]
            self._query_traces[self._query_category].append(tool_names)
