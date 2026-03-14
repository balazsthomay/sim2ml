"""Tests for GraphConverter."""

from __future__ import annotations

import meshio
import numpy as np
import pytest

torch_geometric = pytest.importorskip("torch_geometric")

from sim2ml.converters.graph import GraphConverter
from sim2ml.reader import SimulationReader


@pytest.fixture
def reader():
    return SimulationReader()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _read_mesh(mesh: meshio.Mesh, tmp_path) -> "SimulationResult":
    """Write a meshio Mesh to VTU and read it back via SimulationReader."""
    path = tmp_path / "test.vtu"
    meshio.vtu.write(str(path), mesh)
    return SimulationReader().read(path)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGraphConverterOutput:
    """Verify the shape and type of every output tensor."""

    def test_output_type(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)
        assert isinstance(data, torch_geometric.data.Data)

    def test_x_shape_3d(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result, fields=["pressure", "velocity"])
        # pressure(1) + velocity(3) = 4 channels
        assert data.x.shape == (result.num_points, 4)

    def test_x_shape_2d(self, reader, unit_square_tri_mesh, tmp_path):
        result = _read_mesh(unit_square_tri_mesh, tmp_path)
        data = GraphConverter().convert(result, fields=["temperature"])
        assert data.x.shape == (result.num_points, 1)

    def test_pos_shape_3d(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)
        assert data.pos.shape == (result.num_points, 3)

    def test_pos_shape_2d(self, reader, unit_square_tri_mesh, tmp_path):
        result = _read_mesh(unit_square_tri_mesh, tmp_path)
        data = GraphConverter().convert(result)
        assert data.pos.shape == (result.num_points, 2)

    def test_edge_index_shape(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)
        assert data.edge_index.dim() == 2
        assert data.edge_index.shape[0] == 2
        assert data.edge_index.shape[1] > 0

    def test_edge_attr_shape_3d(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)
        num_edges = data.edge_index.shape[1]
        assert data.edge_attr.shape == (num_edges, 4)

    def test_edge_attr_shape_2d(self, reader, unit_square_tri_mesh, tmp_path):
        result = _read_mesh(unit_square_tri_mesh, tmp_path)
        data = GraphConverter().convert(result)
        num_edges = data.edge_index.shape[1]
        # Still (E, 4) even for 2D (dz == 0)
        assert data.edge_attr.shape == (num_edges, 4)


class TestEdgeTopology:
    """Validate graph-theoretic properties of the constructed edges."""

    def test_undirected(self, reader, unit_cube_tet_mesh, tmp_path):
        """For every (i,j) there must exist (j,i)."""
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)

        ei = data.edge_index.numpy()
        forward = set(zip(ei[0], ei[1]))
        backward = set(zip(ei[1], ei[0]))
        assert forward == backward

    def test_undirected_2d(self, reader, unit_square_tri_mesh, tmp_path):
        result = _read_mesh(unit_square_tri_mesh, tmp_path)
        data = GraphConverter().convert(result)

        ei = data.edge_index.numpy()
        forward = set(zip(ei[0], ei[1]))
        backward = set(zip(ei[1], ei[0]))
        assert forward == backward

    def test_no_self_loops(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)

        ei = data.edge_index.numpy()
        assert not np.any(ei[0] == ei[1])

    def test_no_self_loops_2d(self, reader, unit_square_tri_mesh, tmp_path):
        result = _read_mesh(unit_square_tri_mesh, tmp_path)
        data = GraphConverter().convert(result)

        ei = data.edge_index.numpy()
        assert not np.any(ei[0] == ei[1])

    def test_no_duplicate_edges(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)

        ei = data.edge_index.numpy()
        pairs = set(zip(ei[0], ei[1]))
        # Number of unique pairs must equal total number of edges
        assert len(pairs) == ei.shape[1]

    def test_no_duplicate_edges_2d(self, reader, unit_square_tri_mesh, tmp_path):
        result = _read_mesh(unit_square_tri_mesh, tmp_path)
        data = GraphConverter().convert(result)

        ei = data.edge_index.numpy()
        pairs = set(zip(ei[0], ei[1]))
        assert len(pairs) == ei.shape[1]


class TestEdgeAttributes:
    """Validate edge_attr values."""

    def test_edge_length_positive(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)

        lengths = data.edge_attr[:, 3].numpy()
        assert np.all(lengths > 0)

    def test_edge_attr_antisymmetric_displacement(
        self, reader, unit_cube_tet_mesh, tmp_path
    ):
        """For paired edges (i,j) and (j,i) the displacement should be negated."""
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)

        ei = data.edge_index.numpy()
        attr = data.edge_attr.numpy()

        # Build a lookup from (src, tgt) -> displacement vector
        disp_map: dict[tuple[int, int], np.ndarray] = {}
        for k in range(ei.shape[1]):
            disp_map[(ei[0, k], ei[1, k])] = attr[k, :3]

        # Check a sample of edges
        checked = 0
        for k in range(min(200, ei.shape[1])):
            src, tgt = ei[0, k], ei[1, k]
            rev = disp_map.get((tgt, src))
            if rev is not None:
                np.testing.assert_allclose(
                    disp_map[(src, tgt)], -rev, atol=1e-6
                )
                checked += 1
        assert checked > 0

    def test_dz_zero_for_2d(self, reader, unit_square_tri_mesh, tmp_path):
        """In 2D meshes (z=0 everywhere), dz component must be zero."""
        result = _read_mesh(unit_square_tri_mesh, tmp_path)
        data = GraphConverter().convert(result)

        dz = data.edge_attr[:, 2].numpy()
        np.testing.assert_allclose(dz, 0.0, atol=1e-12)


class TestFieldResolution:
    """Validate field selection and error handling."""

    def test_missing_field_raises(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        with pytest.raises(ValueError, match="Fields not found"):
            GraphConverter().convert(result, fields=["nonexistent"])

    def test_default_fields_all_point_fields(
        self, reader, unit_cube_tet_mesh, tmp_path
    ):
        """With fields=None, all point fields are included."""
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result)
        # pressure(1) + velocity(3) = 4
        expected_channels = sum(
            arr.shape[1] for arr in result.point_fields.values()
        )
        assert data.x.shape[1] == expected_channels

    def test_single_field_selection(self, reader, unit_cube_tet_mesh, tmp_path):
        result = _read_mesh(unit_cube_tet_mesh, tmp_path)
        data = GraphConverter().convert(result, fields=["pressure"])
        assert data.x.shape[1] == 1


class TestConfig:
    """Validate converter config property."""

    def test_config_returns_graph_type(self):
        converter = GraphConverter()
        assert converter.config == {"type": "graph"}
