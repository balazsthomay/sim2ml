"""Base converter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from sim2ml._types import SimulationResult


class BaseConverter(ABC):
    """Abstract base for all ML target converters."""

    @abstractmethod
    def convert(
        self, result: SimulationResult, fields: list[str] | None = None
    ) -> Any:
        """Convert simulation result to ML-ready format."""
        ...

    def _resolve_fields(
        self, result: SimulationResult, fields: list[str] | None
    ) -> list[str]:
        """Resolve requested fields, defaulting to all point fields."""
        if fields is None:
            return list(result.point_fields.keys())
        missing = set(fields) - set(result.point_fields.keys())
        if missing:
            raise ValueError(
                f"Fields not found in point data: {missing}. "
                f"Available: {set(result.point_fields.keys())}"
            )
        return fields
