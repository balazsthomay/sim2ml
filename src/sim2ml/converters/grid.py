"""Regular grid converter for FNO-compatible output."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay

from sim2ml._types import GridResult, SimulationResult
from sim2ml.converters._base import BaseConverter


class RegularGridConverter(BaseConverter):
    """Convert unstructured mesh data to regular grid tensors.

    Output shape: (C, *spatial) channels-first, matching FNO convention.
    Uses Delaunay-based linear interpolation with nearest-neighbor fallback
    for points outside the convex hull.
    """

    def __init__(self, resolution: int | tuple[int, ...] = 64) -> None:
        self._resolution_input = resolution

    @property
    def config(self) -> dict:
        """Hashable config for cache key generation."""
        return {"type": "grid", "resolution": self._resolution_input}

    def convert(
        self, result: SimulationResult, fields: list[str] | None = None
    ) -> GridResult:
        field_names = self._resolve_fields(result, fields)
        resolution = self._expand_resolution(result.mesh_dim)

        active_dims = self._active_dims(result.mesh_dim)
        source_points = result.points[:, active_dims]
        bounds = result.bounds[active_dims]  # (D, 2)

        target_grid, grid_shape = self._build_target_grid(bounds, resolution)

        # Precompute Delaunay triangulation once
        tri = Delaunay(source_points)
        nn_interp = NearestNDInterpolator(source_points, np.zeros(len(source_points)))

        channels = []
        for name in field_names:
            data = result.point_fields[name]  # (N, C)
            for c in range(data.shape[1]):
                values = data[:, c]
                interpolated = self._interpolate_field(
                    tri, source_points, values, target_grid, nn_interp
                )
                channels.append(interpolated.reshape(grid_shape))

        stacked = np.stack(channels, axis=0)  # (C, *spatial)

        # Build mask: True where linear interpolation succeeded (inside domain)
        test_values = np.ones(len(source_points))
        lin = LinearNDInterpolator(tri, test_values)
        mask_flat = lin(target_grid)
        mask = ~np.isnan(mask_flat).reshape(grid_shape)

        # Build channel map
        channel_map: dict[str, slice] = {}
        offset = 0
        for name in field_names:
            nc = result.point_fields[name].shape[1]
            channel_map[name] = slice(offset, offset + nc)
            offset += nc

        return GridResult(
            data=stacked.astype(np.float32),
            mask=mask,
            field_names=field_names,
            channel_map=channel_map,
            resolution=tuple(resolution),
            bounds=bounds,
        )

    def _expand_resolution(self, mesh_dim: int) -> tuple[int, ...]:
        """Expand single int to match mesh dimensionality."""
        if isinstance(self._resolution_input, int):
            return tuple([self._resolution_input] * mesh_dim)
        res = tuple(self._resolution_input)
        if len(res) != mesh_dim:
            raise ValueError(
                f"Resolution has {len(res)} dims but mesh is {mesh_dim}D"
            )
        return res

    def _active_dims(self, mesh_dim: int) -> list[int]:
        """Return active coordinate indices (skip z for 2D)."""
        return list(range(mesh_dim))

    def _build_target_grid(
        self, bounds: np.ndarray, resolution: tuple[int, ...]
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """Build regular grid query points.

        Returns:
            target_points: (M, D) array of query coordinates
            grid_shape: spatial shape tuple
        """
        axes = [
            np.linspace(bounds[d, 0], bounds[d, 1], resolution[d])
            for d in range(len(resolution))
        ]
        grids = np.meshgrid(*axes, indexing="ij")
        target_points = np.column_stack([g.ravel() for g in grids])
        grid_shape = tuple(resolution)
        return target_points, grid_shape

    def _interpolate_field(
        self,
        tri: Delaunay,
        source_points: np.ndarray,
        values: np.ndarray,
        target_points: np.ndarray,
        nn_interp: NearestNDInterpolator,
    ) -> np.ndarray:
        """Interpolate a single field component with nearest-neighbor fallback."""
        lin = LinearNDInterpolator(tri, values)
        result = lin(target_points)

        # Fill NaN (outside convex hull) with nearest neighbor
        nan_mask = np.isnan(result)
        if nan_mask.any():
            nn_interp.values = values[:, np.newaxis]
            result[nan_mask] = nn_interp(target_points[nan_mask]).ravel()

        return result
