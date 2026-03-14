"""Tests for PointCloudConverter."""

import meshio
import numpy as np
import pytest

from sim2ml.converters.pointcloud import PointCloudConverter
from sim2ml.reader import SimulationReader


@pytest.fixture
def reader():
    return SimulationReader()


class TestPointCloudConverter:
    def test_output_type(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter()
        pc = converter.convert(result, fields=["pressure"])
        assert pc.positions.shape == (result.num_points, 3)
        assert pc.features.shape == (result.num_points, 1)

    def test_2d_positions(self, reader, unit_square_tri_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_square_tri_mesh)
        result = reader.read(path)

        converter = PointCloudConverter()
        pc = converter.convert(result, fields=["temperature"])
        assert pc.positions.shape[1] == 2  # 2D mesh

    def test_multiple_fields(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter()
        pc = converter.convert(result, fields=["pressure", "velocity"])
        assert pc.features.shape[1] == 4  # 1 + 3
        assert pc.channel_map["pressure"] == slice(0, 1)
        assert pc.channel_map["velocity"] == slice(1, 4)

    def test_knn_neighbors(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter(k_neighbors=5)
        pc = converter.convert(result, fields=["pressure"])
        assert pc.neighbors is not None
        assert pc.neighbors.shape == (result.num_points, 5)

    def test_no_knn_by_default(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter()
        pc = converter.convert(result, fields=["pressure"])
        assert pc.neighbors is None


class TestDownsampling:
    def test_random_downsample(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter(downsample="random", num_points=50)
        pc = converter.convert(result, fields=["pressure"])
        assert pc.positions.shape[0] == 50
        assert pc.features.shape[0] == 50

    def test_fps_downsample(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter(downsample="fps", num_points=50)
        pc = converter.convert(result, fields=["pressure"])
        assert pc.positions.shape[0] == 50

    def test_fps_spreads_points(self, reader, unit_cube_tet_mesh, tmp_path):
        """FPS should produce well-distributed points."""
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter(downsample="fps", num_points=20)
        pc = converter.convert(result, fields=["pressure"])

        # Check that points span most of the domain
        for d in range(3):
            span = pc.positions[:, d].max() - pc.positions[:, d].min()
            assert span > 0.5, f"FPS points too clustered in dim {d}"

    def test_voxel_downsample(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter(downsample="voxel", voxel_size=0.5)
        pc = converter.convert(result, fields=["pressure"])
        # With voxel_size=0.5 on unit cube, expect ~8 voxels (2^3)
        assert pc.positions.shape[0] <= result.num_points
        assert pc.positions.shape[0] >= 4  # at least a few points

    def test_random_requires_num_points(self):
        with pytest.raises(ValueError, match="num_points required"):
            PointCloudConverter(downsample="random")

    def test_voxel_requires_voxel_size(self):
        with pytest.raises(ValueError, match="voxel_size required"):
            PointCloudConverter(downsample="voxel")

    def test_downsample_with_knn(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter(
            downsample="random", num_points=50, k_neighbors=3
        )
        pc = converter.convert(result, fields=["pressure"])
        assert pc.positions.shape[0] == 50
        assert pc.neighbors.shape == (50, 3)

    def test_default_fields(self, reader, unit_cube_tet_mesh, tmp_path):
        path = tmp_path / "test.vtu"
        meshio.vtu.write(str(path), unit_cube_tet_mesh)
        result = reader.read(path)

        converter = PointCloudConverter()
        pc = converter.convert(result)
        # Should include all fields: pressure(1) + velocity(3) = 4
        assert pc.features.shape[1] == 4
