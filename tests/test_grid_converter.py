"""Tests for RegularGridConverter."""

import meshio
import numpy as np
import pytest

from sim2ml.converters.grid import RegularGridConverter
from sim2ml.reader import SimulationReader


@pytest.fixture
def reader():
    return SimulationReader()


class TestRegularGridConverter:
    def test_output_shape_3d(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=16)
        grid = converter.convert(result, fields=["pressure", "velocity"])

        # pressure=1ch + velocity=3ch = 4 channels
        assert grid.data.shape == (4, 16, 16, 16)
        assert grid.mask.shape == (16, 16, 16)

    def test_output_shape_2d(self, reader, unit_square_tri_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_square_tri_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=32)
        grid = converter.convert(result, fields=["temperature"])

        assert grid.data.shape == (1, 32, 32)
        assert grid.mask.shape == (32, 32)

    def test_channels_first(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        grid = converter.convert(result, fields=["pressure"])
        assert grid.data.shape[0] == 1  # 1 channel

    def test_channel_map(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        grid = converter.convert(result, fields=["pressure", "velocity"])

        assert grid.channel_map["pressure"] == slice(0, 1)
        assert grid.channel_map["velocity"] == slice(1, 4)

        pressure = grid.data[grid.channel_map["pressure"]]
        assert pressure.shape == (1, 8, 8, 8)

    def test_interpolation_accuracy_3d(self, reader, unit_cube_tet_mesh, tmp_path):
        """Test that pressure=x+y+z is recovered with low L2 error."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=16)
        grid = converter.convert(result, fields=["pressure"])

        # Build expected: x+y+z on the regular grid
        xs = np.linspace(0, 1, 16)
        xx, yy, zz = np.meshgrid(xs, xs, xs, indexing="ij")
        expected = xx + yy + zz

        # Only compare where mask is True (inside domain)
        mask = grid.mask
        actual = grid.data[0]  # pressure channel
        error = np.abs(actual[mask] - expected[mask])
        relative_l2 = np.sqrt(np.mean(error**2)) / np.sqrt(
            np.mean(expected[mask] ** 2)
        )
        assert relative_l2 < 0.05, f"Relative L2 error too high: {relative_l2}"

    def test_interpolation_accuracy_2d(self, reader, unit_square_tri_mesh, tmp_path):
        """Test that temperature=x^2+y is recovered with low error."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_square_tri_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=32)
        grid = converter.convert(result, fields=["temperature"])

        xs = np.linspace(0, 1, 32)
        xx, yy = np.meshgrid(xs, xs, indexing="ij")
        expected = xx**2 + yy

        mask = grid.mask
        actual = grid.data[0]
        error = np.abs(actual[mask] - expected[mask])
        relative_l2 = np.sqrt(np.mean(error**2)) / np.sqrt(
            np.mean(expected[mask] ** 2)
        )
        assert relative_l2 < 0.05, f"Relative L2 error too high: {relative_l2}"

    def test_vector_field_shapes(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        grid = converter.convert(result, fields=["velocity"])
        assert grid.data.shape == (3, 8, 8, 8)

    def test_mask_boundary(self, reader, unit_cube_tet_mesh, tmp_path):
        """Mask should be mostly True for convex domain like unit cube."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        grid = converter.convert(result, fields=["pressure"])
        # Unit cube is convex, so most/all interior points should be valid
        assert grid.mask.mean() > 0.8

    def test_no_nan_in_output(self, reader, unit_cube_tet_mesh, tmp_path):
        """Nearest-neighbor fallback should eliminate all NaNs."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        grid = converter.convert(result, fields=["pressure"])
        assert not np.isnan(grid.data).any()

    def test_resolution_expansion(self, reader, unit_cube_tet_mesh, tmp_path):
        """Single int resolution should expand to match mesh dims."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=10)
        grid = converter.convert(result, fields=["pressure"])
        assert grid.resolution == (10, 10, 10)

    def test_tuple_resolution(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=(8, 12, 16))
        grid = converter.convert(result, fields=["pressure"])
        assert grid.data.shape == (1, 8, 12, 16)

    def test_wrong_resolution_dims(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=(8, 12))
        with pytest.raises(ValueError, match="Resolution has 2 dims but mesh is 3D"):
            converter.convert(result, fields=["pressure"])

    def test_missing_field_raises(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        with pytest.raises(ValueError, match="Fields not found"):
            converter.convert(result, fields=["nonexistent"])

    def test_default_fields(self, reader, unit_cube_tet_mesh, tmp_path):
        """With fields=None, all point fields should be included."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        grid = converter.convert(result)
        # pressure(1) + velocity(3) = 4 channels
        assert grid.data.shape[0] == 4

    def test_float32_output(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = RegularGridConverter(resolution=8)
        grid = converter.convert(result, fields=["pressure"])
        assert grid.data.dtype == np.float32
