"""Validation checks for simulation data quality."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from sim2ml._types import SimulationResult, ValidationIssue, ValidationReport

_NAN_INF_CHECK = "nan_inf"
_DEGENERATE_CELLS_CHECK = "degenerate_cells"
_FIELD_RANGE_CHECK = "field_range_outliers"
_ORPHAN_NODES_CHECK = "orphan_nodes"
_DUPLICATE_POINTS_CHECK = "duplicate_points"

_DEGENERATE_EPSILON = 1e-12
_DUPLICATE_TOLERANCE = 1e-10
_OUTLIER_STD_THRESHOLD = 10.0


class Validator:
    """Run quality checks on simulation data and produce a report."""

    def validate(self, result: SimulationResult) -> ValidationReport:
        """Run all validation checks on a SimulationResult."""
        issues: list[ValidationIssue] = []
        issues.extend(self._check_nan_inf(result))
        issues.extend(self._check_degenerate_cells(result))
        issues.extend(self._check_field_range_outliers(result))
        issues.extend(self._check_orphan_nodes(result))
        issues.extend(self._check_duplicate_points(result))
        return ValidationReport(issues=issues)

    def _check_nan_inf(self, result: SimulationResult) -> list[ValidationIssue]:
        """Check all point_fields for NaN or Inf values."""
        issues: list[ValidationIssue] = []
        for name, data in result.point_fields.items():
            nan_count = int(np.isnan(data).sum())
            if nan_count > 0:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        check=_NAN_INF_CHECK,
                        message=f"Field '{name}' contains {nan_count} NaN values",
                        field=name,
                        details={"nan_count": nan_count},
                    )
                )
            inf_count = int(np.isinf(data).sum())
            if inf_count > 0:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        check=_NAN_INF_CHECK,
                        message=f"Field '{name}' contains {inf_count} Inf values",
                        field=name,
                        details={"inf_count": inf_count},
                    )
                )
        return issues

    def _check_degenerate_cells(
        self, result: SimulationResult
    ) -> list[ValidationIssue]:
        """Check for zero-volume/zero-area cells."""
        issues: list[ValidationIssue] = []
        points = result.points

        cell_offset = 0
        for cell_block in result.cells:
            cell_type = cell_block.type
            connectivity = cell_block.data

            if cell_type == "triangle":
                degenerate_indices = self._find_degenerate_triangles(
                    points, connectivity
                )
            elif cell_type == "tetra":
                degenerate_indices = self._find_degenerate_tetrahedra(
                    points, connectivity
                )
            else:
                cell_offset += len(connectivity)
                continue

            if len(degenerate_indices) > 0:
                global_indices = (degenerate_indices + cell_offset).tolist()
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        check=_DEGENERATE_CELLS_CHECK,
                        message=(
                            f"{len(degenerate_indices)} degenerate {cell_type} "
                            f"cell(s) detected"
                        ),
                        details={
                            "cell_type": cell_type,
                            "count": len(degenerate_indices),
                            "cell_indices": global_indices,
                        },
                    )
                )
            cell_offset += len(connectivity)

        return issues

    def _find_degenerate_triangles(
        self, points: np.ndarray, connectivity: np.ndarray
    ) -> np.ndarray:
        """Return indices of triangles with near-zero area."""
        p0 = points[connectivity[:, 0]]
        p1 = points[connectivity[:, 1]]
        p2 = points[connectivity[:, 2]]

        edge1 = p1 - p0
        edge2 = p2 - p0

        cross = np.cross(edge1, edge2)
        areas = np.linalg.norm(cross, axis=1) * 0.5

        return np.where(areas < _DEGENERATE_EPSILON)[0]

    def _find_degenerate_tetrahedra(
        self, points: np.ndarray, connectivity: np.ndarray
    ) -> np.ndarray:
        """Return indices of tetrahedra with near-zero volume."""
        p0 = points[connectivity[:, 0]]
        p1 = points[connectivity[:, 1]]
        p2 = points[connectivity[:, 2]]
        p3 = points[connectivity[:, 3]]

        edge1 = p1 - p0
        edge2 = p2 - p0
        edge3 = p3 - p0

        # Volume = |det([e1, e2, e3])| / 6  (triple product)
        triple_product = np.abs(np.einsum("ij,ij->i", edge1, np.cross(edge2, edge3)))
        volumes = triple_product / 6.0

        return np.where(volumes < _DEGENERATE_EPSILON)[0]

    def _check_field_range_outliers(
        self, result: SimulationResult
    ) -> list[ValidationIssue]:
        """Flag field values more than 10 standard deviations from the mean."""
        issues: list[ValidationIssue] = []
        for name, data in result.point_fields.items():
            # Skip fields with NaN/Inf since stats are meaningless
            if np.any(~np.isfinite(data)):
                continue

            mean = np.mean(data, axis=0)
            std = np.std(data, axis=0)

            # Only check components with nonzero std
            for comp_idx in range(data.shape[1]):
                if std[comp_idx] < 1e-30:
                    continue
                deviation = np.abs(data[:, comp_idx] - mean[comp_idx])
                outlier_mask = deviation > _OUTLIER_STD_THRESHOLD * std[comp_idx]
                outlier_count = int(outlier_mask.sum())
                if outlier_count > 0:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            check=_FIELD_RANGE_CHECK,
                            message=(
                                f"Field '{name}' component {comp_idx} has "
                                f"{outlier_count} values beyond 10 standard "
                                f"deviations from the mean"
                            ),
                            field=name,
                            details={
                                "component": comp_idx,
                                "outlier_count": outlier_count,
                                "mean": float(mean[comp_idx]),
                                "std": float(std[comp_idx]),
                            },
                        )
                    )
        return issues

    def _check_orphan_nodes(self, result: SimulationResult) -> list[ValidationIssue]:
        """Find nodes not referenced by any cell."""
        referenced = set()
        for cell_block in result.cells:
            referenced.update(cell_block.data.ravel().tolist())

        all_node_indices = set(range(result.num_points))
        orphans = all_node_indices - referenced

        if orphans:
            return [
                ValidationIssue(
                    severity="warning",
                    check=_ORPHAN_NODES_CHECK,
                    message=f"{len(orphans)} orphan node(s) not referenced by any cell",
                    details={
                        "count": len(orphans),
                        "node_indices": sorted(orphans),
                    },
                )
            ]
        return []

    def _check_duplicate_points(
        self, result: SimulationResult
    ) -> list[ValidationIssue]:
        """Find points within tolerance of each other using cKDTree."""
        if result.num_points < 2:
            return []

        tree = cKDTree(result.points)
        pairs = tree.query_pairs(r=_DUPLICATE_TOLERANCE)

        if pairs:
            return [
                ValidationIssue(
                    severity="warning",
                    check=_DUPLICATE_POINTS_CHECK,
                    message=f"{len(pairs)} duplicate point pair(s) within tolerance",
                    details={
                        "count": len(pairs),
                        "pairs": [list(p) for p in sorted(pairs)],
                    },
                )
            ]
        return []
