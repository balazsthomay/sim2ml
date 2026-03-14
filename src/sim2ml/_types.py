"""Core dataclasses for simulation data representation."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import meshio
import numpy as np


@dataclass(frozen=True)
class FieldInfo:
    """Metadata about a single simulation field."""

    name: str
    location: Literal["point", "cell"]
    num_components: int  # 1=scalar, 3=vector


@dataclass
class SimulationResult:
    """Normalized representation of simulation data from any supported format."""

    points: np.ndarray  # (N, 3), always 3D coordinates
    cells: list[meshio.CellBlock]
    point_fields: dict[str, np.ndarray]  # (N, C), all fields at nodes
    cell_fields: dict[str, np.ndarray]  # (M, C), original cell-centered fields
    field_info: dict[str, FieldInfo]
    mesh_dim: Literal[2, 3]
    bounds: np.ndarray  # (3, 2) min/max per axis
    num_points: int
    num_cells: int
    source_path: Path
    source_format: str


@dataclass
class GridResult:
    """Regular grid interpolation output, channels-first for FNO compatibility."""

    data: np.ndarray  # (C, *spatial) channels-first
    mask: np.ndarray  # (*spatial) bool, True=inside domain
    field_names: list[str]
    channel_map: dict[str, slice]  # field name → channel slice
    resolution: tuple[int, ...]
    bounds: np.ndarray  # (D, 2) min/max per active axis


@dataclass
class PointCloudResult:
    """Point cloud output for transformer-style architectures."""

    positions: np.ndarray  # (N, D)
    features: np.ndarray  # (N, C)
    field_names: list[str]
    channel_map: dict[str, slice]
    neighbors: np.ndarray | None = None  # (N, K) k-NN indices


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding."""

    severity: Literal["error", "warning", "info"]
    check: str
    message: str
    field: str | None = None
    details: dict = dataclasses.field(default_factory=dict)


@dataclass
class ValidationReport:
    """Aggregated validation results."""

    issues: list[ValidationIssue]

    @property
    def is_valid(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def summary(self) -> str:
        n_err = len(self.errors)
        n_warn = len(self.warnings)
        n_info = len(self.issues) - n_err - n_warn
        status = "PASS" if self.is_valid else "FAIL"
        return f"[{status}] {n_err} errors, {n_warn} warnings, {n_info} info"
