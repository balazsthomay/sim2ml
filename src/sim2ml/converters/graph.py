"""Graph converter for GNN-compatible output (torch_geometric.data.Data)."""

from __future__ import annotations

import numpy as np
import torch

from sim2ml._compat import require_torch_geometric
from sim2ml._types import SimulationResult
from sim2ml.converters._base import BaseConverter

# Local edges for each supported cell type.
# Each tuple (i, j) represents a local edge between the i-th and j-th node of the cell.
_CELL_EDGES: dict[str, list[tuple[int, int]]] = {
    # 2D
    "triangle": [(0, 1), (1, 2), (2, 0)],  # 3 edges
    "quad": [(0, 1), (1, 2), (2, 3), (3, 0)],  # 4 edges
    # 3D
    "tetra": [
        (0, 1), (0, 2), (0, 3),
        (1, 2), (1, 3),
        (2, 3),
    ],  # 6 edges
    "hexahedron": [
        # bottom face
        (0, 1), (1, 2), (2, 3), (3, 0),
        # top face
        (4, 5), (5, 6), (6, 7), (7, 4),
        # vertical edges
        (0, 4), (1, 5), (2, 6), (3, 7),
    ],  # 12 edges
}


class GraphConverter(BaseConverter):
    """Convert unstructured mesh to a torch_geometric graph.

    Output ``Data`` object contains:

    - ``x``:  node features ``(N, C)``
    - ``pos``:  node positions ``(N, D)`` where D equals ``mesh_dim``
    - ``edge_index``:  ``(2, E)`` undirected, no self-loops, no duplicates
    - ``edge_attr``:  ``(E, 4)`` relative position vector + Euclidean length
    """

    def __init__(self) -> None:
        pass

    @property
    def config(self) -> dict:
        """Hashable config for cache key generation."""
        return {"type": "graph"}

    def convert(
        self, result: SimulationResult, fields: list[str] | None = None
    ):
        """Convert *result* into a ``torch_geometric.data.Data`` graph.

        Parameters
        ----------
        result:
            Normalised simulation data produced by ``SimulationReader``.
        fields:
            Point field names to include as node features. ``None`` means all.

        Returns
        -------
        torch_geometric.data.Data
        """
        require_torch_geometric()
        from torch_geometric.data import Data

        field_names = self._resolve_fields(result, fields)

        # -- node features --
        feature_arrays = [result.point_fields[name] for name in field_names]
        x = np.concatenate(feature_arrays, axis=1).astype(np.float32)

        # -- positions (trim to mesh_dim) --
        active_dims = list(range(result.mesh_dim))
        pos = result.points[:, active_dims].astype(np.float32)

        # -- edge topology --
        edge_index = self._cells_to_edge_index(result.cells)

        # -- edge attributes --
        edge_attr = self._compute_edge_attr(
            result.points, edge_index, active_dims
        )

        return Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edge_index),
            pos=torch.from_numpy(pos),
            edge_attr=torch.from_numpy(edge_attr),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cells_to_edge_index(cells) -> np.ndarray:
        """Build an undirected, deduplicated ``(2, E)`` edge-index array.

        For each cell block the local edges are enumerated (e.g. 3 per
        triangle, 6 per tetrahedron), mapped to global node ids,
        deduplicated, and then both directions ``(i, j)`` and ``(j, i)``
        are emitted.
        """
        edge_set: set[tuple[int, int]] = set()

        for cell_block in cells:
            cell_type = cell_block.type
            local_edges = _CELL_EDGES.get(cell_type)
            if local_edges is None:
                raise ValueError(
                    f"Unsupported cell type for graph conversion: '{cell_type}'. "
                    f"Supported types: {sorted(_CELL_EDGES)}"
                )

            connectivity = cell_block.data  # (num_cells, nodes_per_cell)
            for local_i, local_j in local_edges:
                # Vectorised extraction of global node pairs for this local edge
                gi = connectivity[:, local_i]
                gj = connectivity[:, local_j]
                for a, b in zip(gi, gj):
                    # Canonical form (min, max) for dedup
                    edge_set.add((min(a, b), max(a, b)))

        if not edge_set:
            # Degenerate case: return empty (2, 0) int64 array
            return np.empty((2, 0), dtype=np.int64)

        # Unpack unique undirected edges and create both directions
        canonical = np.array(sorted(edge_set), dtype=np.int64)  # (U, 2)
        forward = canonical.T  # (2, U)
        backward = canonical[:, ::-1].T  # (2, U)
        edge_index = np.concatenate([forward, backward], axis=1)  # (2, 2U)

        return edge_index

    @staticmethod
    def _compute_edge_attr(
        points: np.ndarray,
        edge_index: np.ndarray,
        active_dims: list[int],
    ) -> np.ndarray:
        """Compute per-edge attributes: ``[dx, dy, dz, length]``.

        For 2D meshes ``dz`` is always 0 (positions are stored as 3D
        internally), so the attribute is still ``(E, 4)`` for uniformity.

        Parameters
        ----------
        points:
            Full ``(N, 3)`` coordinate array.
        edge_index:
            ``(2, E)`` source / target indices.
        active_dims:
            Indices of active spatial dimensions (e.g. ``[0, 1]`` for 2D).

        Returns
        -------
        np.ndarray of shape ``(E, 4)``
        """
        src = edge_index[0]
        tgt = edge_index[1]

        # Full 3D displacement (always 3 components)
        diff = points[tgt] - points[src]  # (E, 3)
        length = np.linalg.norm(diff[:, active_dims], axis=1, keepdims=True)  # (E, 1)

        edge_attr = np.concatenate([diff, length], axis=1).astype(np.float32)  # (E, 4)
        return edge_attr
