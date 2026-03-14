"""Tests for the Validator module."""

from __future__ import annotations

import copy
from pathlib import Path

import meshio
import numpy as np
import pytest

from sim2ml._types import FieldInfo, SimulationResult, ValidationIssue
from sim2ml.reader import SimulationReader
from sim2ml.validation import Validator


@pytest.fixture
def reader() -> SimulationReader:
    return SimulationReader()


@pytest.fixture
def validator() -> Validator:
    return Validator()


def _read_via_file(
    reader: SimulationReader, mesh: meshio.Mesh, tmp_path: Path
) -> SimulationResult:
    """Write a meshio.Mesh to VTU and read it back as SimulationResult."""
    path = tmp_path / "test.vtu"
    meshio.vtu.write(str(path), mesh)
    return reader.read(path)


# ---------------------------------------------------------------------------
# Clean meshes pass validation
# ---------------------------------------------------------------------------


class TestCleanMeshes:
    def test_unit_cube_is_valid(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        report = validator.validate(result)
        assert report.is_valid
        assert len(report.errors) == 0

    def test_unit_square_is_valid(
        self, reader, validator, unit_square_tri_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_square_tri_mesh, tmp_path)
        report = validator.validate(result)
        assert report.is_valid
        assert len(report.errors) == 0

    def test_cell_data_mesh_is_valid(
        self, reader, validator, cell_data_mesh, tmp_path
    ):
        result = _read_via_file(reader, cell_data_mesh, tmp_path)
        report = validator.validate(result)
        assert report.is_valid


# ---------------------------------------------------------------------------
# NaN / Inf detection
# ---------------------------------------------------------------------------


class TestNanInfCheck:
    def test_nan_detected_as_error(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        result.point_fields["pressure"][0, 0] = np.nan
        result.point_fields["pressure"][1, 0] = np.nan

        report = validator.validate(result)

        assert not report.is_valid
        nan_errors = [
            i for i in report.errors if i.check == "nan_inf" and "NaN" in i.message
        ]
        assert len(nan_errors) == 1
        assert nan_errors[0].field == "pressure"
        assert nan_errors[0].details["nan_count"] == 2

    def test_inf_detected_as_error(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        result.point_fields["velocity"][5, 0] = np.inf
        result.point_fields["velocity"][6, 1] = -np.inf

        report = validator.validate(result)

        assert not report.is_valid
        inf_errors = [
            i for i in report.errors if i.check == "nan_inf" and "Inf" in i.message
        ]
        assert len(inf_errors) == 1
        assert inf_errors[0].field == "velocity"
        assert inf_errors[0].details["inf_count"] == 2

    def test_nan_and_inf_in_same_field(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        result.point_fields["pressure"][0, 0] = np.nan
        result.point_fields["pressure"][1, 0] = np.inf

        report = validator.validate(result)

        assert not report.is_valid
        nan_errors = [
            i
            for i in report.errors
            if i.check == "nan_inf" and i.field == "pressure" and "NaN" in i.message
        ]
        inf_errors = [
            i
            for i in report.errors
            if i.check == "nan_inf" and i.field == "pressure" and "Inf" in i.message
        ]
        assert len(nan_errors) == 1
        assert len(inf_errors) == 1


# ---------------------------------------------------------------------------
# Degenerate cells
# ---------------------------------------------------------------------------


class TestDegenerateCells:
    def test_degenerate_triangle_detected(self, validator):
        """Create a mesh with a zero-area triangle (collinear points)."""
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],  # collinear with first two -> zero area
                [0.0, 1.0, 0.0],
            ]
        )
        cells = [
            meshio.CellBlock("triangle", np.array([[0, 1, 2]])),  # degenerate
            meshio.CellBlock("triangle", np.array([[0, 1, 3]])),  # valid
        ]
        result = SimulationResult(
            points=points,
            cells=cells,
            point_fields={"f": np.zeros((4, 1))},
            cell_fields={},
            field_info={"f": FieldInfo(name="f", location="point", num_components=1)},
            mesh_dim=2,
            bounds=np.array([[0, 1], [0, 1], [0, 0]], dtype=np.float64),
            num_points=4,
            num_cells=2,
            source_path=Path("synthetic"),
            source_format="synthetic",
        )

        report = validator.validate(result)

        degen_warnings = [
            i for i in report.warnings if i.check == "degenerate_cells"
        ]
        assert len(degen_warnings) == 1
        assert degen_warnings[0].details["count"] == 1
        assert degen_warnings[0].details["cell_type"] == "triangle"
        assert 0 in degen_warnings[0].details["cell_indices"]

    def test_degenerate_tetrahedron_detected(self, validator):
        """Create a mesh with a zero-volume tetrahedron (coplanar points)."""
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.5, 0.0],  # coplanar -> zero volume
                [0.0, 0.0, 1.0],
            ]
        )
        cells = [
            meshio.CellBlock("tetra", np.array([[0, 1, 2, 3]])),  # degenerate
            meshio.CellBlock("tetra", np.array([[0, 1, 2, 4]])),  # valid
        ]
        result = SimulationResult(
            points=points,
            cells=cells,
            point_fields={"f": np.zeros((5, 1))},
            cell_fields={},
            field_info={"f": FieldInfo(name="f", location="point", num_components=1)},
            mesh_dim=3,
            bounds=np.array([[0, 1], [0, 1], [0, 1]], dtype=np.float64),
            num_points=5,
            num_cells=2,
            source_path=Path("synthetic"),
            source_format="synthetic",
        )

        report = validator.validate(result)

        degen_warnings = [
            i for i in report.warnings if i.check == "degenerate_cells"
        ]
        assert len(degen_warnings) == 1
        assert degen_warnings[0].details["count"] == 1
        assert degen_warnings[0].details["cell_type"] == "tetra"

    def test_no_degenerate_cells_in_well_shaped_mesh(self, validator):
        """A hand-crafted regular tetrahedron has no degenerate cells."""
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        cells = [meshio.CellBlock("tetra", np.array([[0, 1, 2, 3]]))]
        result = SimulationResult(
            points=points,
            cells=cells,
            point_fields={"f": np.zeros((4, 1))},
            cell_fields={},
            field_info={"f": FieldInfo(name="f", location="point", num_components=1)},
            mesh_dim=3,
            bounds=np.array([[0, 1], [0, 1], [0, 1]], dtype=np.float64),
            num_points=4,
            num_cells=1,
            source_path=Path("synthetic"),
            source_format="synthetic",
        )

        report = validator.validate(result)
        degen_warnings = [
            i for i in report.warnings if i.check == "degenerate_cells"
        ]
        assert len(degen_warnings) == 0


# ---------------------------------------------------------------------------
# Field range outliers
# ---------------------------------------------------------------------------


class TestFieldRangeOutliers:
    def test_outlier_detected(self, reader, validator, unit_cube_tet_mesh, tmp_path):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)

        # Inject a value far from the distribution
        data = result.point_fields["pressure"]
        mean = np.mean(data)
        std = np.std(data)
        data[0, 0] = mean + 20 * std  # 20 sigma out

        report = validator.validate(result)

        outlier_warnings = [
            i for i in report.warnings if i.check == "field_range_outliers"
        ]
        assert len(outlier_warnings) >= 1
        assert outlier_warnings[0].field == "pressure"
        assert outlier_warnings[0].details["outlier_count"] >= 1

    def test_no_outliers_in_clean_data(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        report = validator.validate(result)
        outlier_warnings = [
            i for i in report.warnings if i.check == "field_range_outliers"
        ]
        assert len(outlier_warnings) == 0

    def test_outlier_skipped_when_nan_present(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        """Fields with NaN/Inf are skipped by the outlier check."""
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        result.point_fields["pressure"][0, 0] = np.nan

        report = validator.validate(result)

        outlier_warnings = [
            i
            for i in report.warnings
            if i.check == "field_range_outliers" and i.field == "pressure"
        ]
        assert len(outlier_warnings) == 0


# ---------------------------------------------------------------------------
# Orphan nodes
# ---------------------------------------------------------------------------


class TestOrphanNodes:
    def test_orphan_nodes_detected(self, validator):
        """Create a mesh where some points aren't referenced by cells."""
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [5.0, 5.0, 5.0],  # orphan
                [9.0, 9.0, 9.0],  # orphan
            ]
        )
        cells = [
            meshio.CellBlock("triangle", np.array([[0, 1, 2]])),
        ]
        result = SimulationResult(
            points=points,
            cells=cells,
            point_fields={"f": np.zeros((5, 1))},
            cell_fields={},
            field_info={"f": FieldInfo(name="f", location="point", num_components=1)},
            mesh_dim=2,
            bounds=np.array([[0, 9], [0, 9], [0, 5]], dtype=np.float64),
            num_points=5,
            num_cells=1,
            source_path=Path("synthetic"),
            source_format="synthetic",
        )

        report = validator.validate(result)

        orphan_warnings = [
            i for i in report.warnings if i.check == "orphan_nodes"
        ]
        assert len(orphan_warnings) == 1
        assert orphan_warnings[0].details["count"] == 2
        assert set(orphan_warnings[0].details["node_indices"]) == {3, 4}

    def test_no_orphans_in_clean_mesh(
        self, reader, validator, unit_square_tri_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_square_tri_mesh, tmp_path)
        report = validator.validate(result)
        orphan_warnings = [
            i for i in report.warnings if i.check == "orphan_nodes"
        ]
        assert len(orphan_warnings) == 0


# ---------------------------------------------------------------------------
# Duplicate points
# ---------------------------------------------------------------------------


class TestDuplicatePoints:
    def test_duplicate_points_detected(self, validator):
        """Two points at virtually the same location."""
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1e-15],  # duplicate of point 0
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        cells = [
            meshio.CellBlock("triangle", np.array([[0, 2, 3], [1, 2, 3]])),
        ]
        result = SimulationResult(
            points=points,
            cells=cells,
            point_fields={"f": np.zeros((4, 1))},
            cell_fields={},
            field_info={"f": FieldInfo(name="f", location="point", num_components=1)},
            mesh_dim=2,
            bounds=np.array([[0, 1], [0, 1], [0, 0]], dtype=np.float64),
            num_points=4,
            num_cells=2,
            source_path=Path("synthetic"),
            source_format="synthetic",
        )

        report = validator.validate(result)

        dup_warnings = [
            i for i in report.warnings if i.check == "duplicate_points"
        ]
        assert len(dup_warnings) == 1
        assert dup_warnings[0].details["count"] == 1
        # The pair (0, 1) should be reported
        assert [0, 1] in dup_warnings[0].details["pairs"]

    def test_no_duplicates_in_clean_mesh(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        report = validator.validate(result)
        dup_warnings = [
            i for i in report.warnings if i.check == "duplicate_points"
        ]
        assert len(dup_warnings) == 0


# ---------------------------------------------------------------------------
# Summary format
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summary_pass_format(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        report = validator.validate(result)
        summary = report.summary()
        assert summary.startswith("[PASS]")
        assert "0 errors" in summary

    def test_summary_fail_format(
        self, reader, validator, unit_cube_tet_mesh, tmp_path
    ):
        result = _read_via_file(reader, unit_cube_tet_mesh, tmp_path)
        result.point_fields["pressure"][0, 0] = np.nan

        report = validator.validate(result)
        summary = report.summary()
        assert summary.startswith("[FAIL]")
        assert "1 errors" in summary or "1 error" in summary

    def test_summary_includes_warning_count(self, validator):
        """Validation with warnings but no errors."""
        # Mesh with orphan nodes -> warning, but no errors
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [5.0, 5.0, 5.0],  # orphan
            ]
        )
        cells = [meshio.CellBlock("triangle", np.array([[0, 1, 2]]))]
        result = SimulationResult(
            points=points,
            cells=cells,
            point_fields={"f": np.zeros((4, 1))},
            cell_fields={},
            field_info={"f": FieldInfo(name="f", location="point", num_components=1)},
            mesh_dim=2,
            bounds=np.array([[0, 5], [0, 5], [0, 5]], dtype=np.float64),
            num_points=4,
            num_cells=1,
            source_path=Path("synthetic"),
            source_format="synthetic",
        )

        report = validator.validate(result)
        summary = report.summary()
        assert summary.startswith("[PASS]")
        assert "0 errors" in summary
        # Should show at least 1 warning (orphan node)
        assert "warning" in summary
