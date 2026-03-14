"""Tests for SimulationReader."""

import meshio
import numpy as np
import pytest

from sim2ml.reader import SimulationReader


@pytest.fixture
def reader():
    return SimulationReader()


class TestRead:
    def test_read_vtu_roundtrip(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)

        result = reader.read(path)

        assert result.num_points == len(unit_cube_tet_mesh.points)
        assert result.source_format == "vtu"
        assert "pressure" in result.point_fields
        assert "velocity" in result.point_fields

    def test_read_missing_file(self, reader, tmp_path):
        with pytest.raises(FileNotFoundError):
            reader.read(tmp_path / "nonexistent.vtu")


class TestNormalize:
    def test_3d_detection(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)
        assert result.mesh_dim == 3

    def test_2d_detection(self, reader, unit_square_tri_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_square_tri_mesh)
        result = reader.read(path)
        assert result.mesh_dim == 2

    def test_points_always_3d(self, reader, unit_square_tri_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_square_tri_mesh)
        result = reader.read(path)
        assert result.points.shape[1] == 3

    def test_bounds(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)
        # Unit cube: bounds should be [0,1] for all axes
        np.testing.assert_allclose(result.bounds[:, 0], [0, 0, 0], atol=1e-10)
        np.testing.assert_allclose(result.bounds[:, 1], [1, 1, 1], atol=1e-10)


class TestFieldExtraction:
    def test_scalar_field_shape(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)
        # Scalar field should be (N, 1)
        assert result.point_fields["pressure"].shape == (result.num_points, 1)

    def test_vector_field_shape(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)
        assert result.point_fields["velocity"].shape == (result.num_points, 3)

    def test_field_info(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)
        assert result.field_info["pressure"].num_components == 1
        assert result.field_info["velocity"].num_components == 3
        assert result.field_info["pressure"].location == "point"

    def test_scalar_values_correct(self, reader, unit_cube_tet_mesh, tmp_path):
        """pressure = x + y + z should be preserved."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)
        expected = (
            result.points[:, 0] + result.points[:, 1] + result.points[:, 2]
        )
        np.testing.assert_allclose(
            result.point_fields["pressure"].ravel(), expected, atol=1e-10
        )


class TestCellToPointConversion:
    def test_cell_data_converted(self, reader, cell_data_mesh, tmp_path):
        """Cell-only data should be averaged to nodes."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), cell_data_mesh)
        result = reader.read(path)
        # density was cell data, should now appear in point_fields
        assert "density" in result.point_fields
        assert result.point_fields["density"].shape[0] == result.num_points

    def test_cell_to_point_analytically(self, reader, cell_data_mesh, tmp_path):
        """Two quads: cell 0 has density=1, cell 1 has density=2.

        Nodes 0,3 belong only to cell 0 → 1.0
        Nodes 2,5 belong only to cell 1 → 2.0
        Nodes 1,4 shared by both → (1+2)/2 = 1.5
        """
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), cell_data_mesh)
        result = reader.read(path)
        density = result.point_fields["density"].ravel()

        # Node ordering from cell_data_mesh fixture:
        # cell 0: [0, 1, 4, 3], cell 1: [1, 2, 5, 4]
        np.testing.assert_allclose(density[0], 1.0)  # only cell 0
        np.testing.assert_allclose(density[3], 1.0)  # only cell 0
        np.testing.assert_allclose(density[2], 2.0)  # only cell 1
        np.testing.assert_allclose(density[5], 2.0)  # only cell 1
        np.testing.assert_allclose(density[1], 1.5)  # shared
        np.testing.assert_allclose(density[4], 1.5)  # shared
