"""sim2ml: Convert simulation data to ML-ready formats."""

from sim2ml._types import (
    FieldInfo,
    GridResult,
    PointCloudResult,
    SimulationResult,
    ValidationIssue,
    ValidationReport,
)
from sim2ml.reader import SimulationReader

__all__ = [
    "FieldInfo",
    "GridResult",
    "PointCloudResult",
    "SimulationResult",
    "SimulationReader",
    "ValidationIssue",
    "ValidationReport",
]
