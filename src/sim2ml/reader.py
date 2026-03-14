"""Unified simulation file reader wrapping meshio."""

from __future__ import annotations

from pathlib import Path

import meshio
import numpy as np

from sim2ml._types import FieldInfo, SimulationResult

# Formats meshio handles well
SUPPORTED_FORMATS = {"vtu", "vtk", "cgns", "exodus", "stl", "gmsh", "med", "xdmf"}

_Z_TOLERANCE = 1e-10


class SimulationReader:
    """Read simulation files into a normalized SimulationResult."""

    def read(self, path: str | Path) -> SimulationResult:
        """Read a simulation file and return normalized result."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Simulation file not found: {path}")

        mesh = meshio.read(str(path))
        return self._normalize(mesh, path)

    def _normalize(self, mesh: meshio.Mesh, path: Path) -> SimulationResult:
        points = self._normalize_points(mesh.points)
        mesh_dim = self._detect_dimension(points)
        bounds = self._compute_bounds(points)

        point_fields: dict[str, np.ndarray] = {}
        cell_fields: dict[str, np.ndarray] = {}
        field_info: dict[str, FieldInfo] = {}

        # Extract point data
        for name, data in mesh.point_data.items():
            data = np.asarray(data, dtype=np.float64)
            if data.ndim == 1:
                data = data[:, np.newaxis]
            point_fields[name] = data
            field_info[name] = FieldInfo(
                name=name, location="point", num_components=data.shape[1]
            )

        # Extract cell data
        for name, blocks in mesh.cell_data.items():
            combined = np.concatenate(
                [np.asarray(b, dtype=np.float64) for b in blocks], axis=0
            )
            if combined.ndim == 1:
                combined = combined[:, np.newaxis]
            cell_fields[name] = combined
            field_info[name] = FieldInfo(
                name=name, location="cell", num_components=combined.shape[1]
            )

        # Convert cell-only fields to point data
        cell_only_names = set(cell_fields) - set(point_fields)
        if cell_only_names:
            converted = self._cell_data_to_point_data(
                mesh.cells, points, {n: cell_fields[n] for n in cell_only_names}
            )
            for name, data in converted.items():
                point_fields[name] = data
                field_info[name] = FieldInfo(
                    name=name, location="point", num_components=data.shape[1]
                )

        num_cells = sum(len(cb.data) for cb in mesh.cells)

        return SimulationResult(
            points=points,
            cells=list(mesh.cells),
            point_fields=point_fields,
            cell_fields=cell_fields,
            field_info=field_info,
            mesh_dim=mesh_dim,
            bounds=bounds,
            num_points=len(points),
            num_cells=num_cells,
            source_path=path,
            source_format=path.suffix.lstrip("."),
        )

    def _normalize_points(self, points: np.ndarray) -> np.ndarray:
        """Ensure points are (N, 3) float64."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2:
            raise ValueError(f"Expected 2D points array, got shape {points.shape}")
        if points.shape[1] == 2:
            points = np.column_stack([points, np.zeros(len(points))])
        if points.shape[1] != 3:
            raise ValueError(
                f"Expected 2 or 3 coordinate columns, got {points.shape[1]}"
            )
        return points

    def _detect_dimension(self, points: np.ndarray) -> int:
        """Detect 2D vs 3D based on z-range."""
        z = points[:, 2]
        z_range = z.max() - z.min()
        return 2 if z_range < _Z_TOLERANCE else 3

    def _compute_bounds(self, points: np.ndarray) -> np.ndarray:
        """Compute (3, 2) array of [min, max] per axis."""
        return np.column_stack([points.min(axis=0), points.max(axis=0)])

    def _cell_data_to_point_data(
        self,
        cells: list[meshio.CellBlock],
        points: np.ndarray,
        cell_fields: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Average cell-centered data to nodes via scatter-add."""
        n_points = len(points)
        counts = np.zeros(n_points, dtype=np.float64)

        # Build counts: how many cells touch each node
        for cb in cells:
            node_indices = cb.data.ravel()
            np.add.at(counts, node_indices, 1.0)

        # Avoid division by zero for orphan nodes
        counts = np.maximum(counts, 1.0)

        result: dict[str, np.ndarray] = {}
        for name, cell_data in cell_fields.items():
            n_components = cell_data.shape[1]
            point_values = np.zeros((n_points, n_components), dtype=np.float64)

            cell_offset = 0
            for cb in cells:
                n_cells_in_block = len(cb.data)
                block_data = cell_data[cell_offset : cell_offset + n_cells_in_block]
                cell_offset += n_cells_in_block

                # Scatter cell values to all nodes of each cell
                for local_cell_idx in range(n_cells_in_block):
                    node_indices = cb.data[local_cell_idx]
                    for ni in node_indices:
                        point_values[ni] += block_data[local_cell_idx]

            point_values /= counts[:, np.newaxis]
            result[name] = point_values

        return result
