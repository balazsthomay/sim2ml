"""Point cloud converter for transformer-style architectures."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from sim2ml._types import PointCloudResult, SimulationResult
from sim2ml.converters._base import BaseConverter


class PointCloudConverter(BaseConverter):
    """Convert unstructured mesh to point cloud with optional downsampling.

    Output: PointCloudResult with positions, features, and optional k-NN neighbors.
    """

    def __init__(
        self,
        downsample: Literal["none", "random", "fps", "voxel"] = "none",
        num_points: int | None = None,
        voxel_size: float | None = None,
        k_neighbors: int | None = None,
    ) -> None:
        self._downsample = downsample
        self._num_points = num_points
        self._voxel_size = voxel_size
        self._k_neighbors = k_neighbors

        if downsample in ("random", "fps") and num_points is None:
            raise ValueError(f"num_points required for downsample='{downsample}'")
        if downsample == "voxel" and voxel_size is None:
            raise ValueError("voxel_size required for downsample='voxel'")

    @property
    def config(self) -> dict:
        return {
            "type": "pointcloud",
            "downsample": self._downsample,
            "num_points": self._num_points,
            "voxel_size": self._voxel_size,
            "k_neighbors": self._k_neighbors,
        }

    def convert(
        self, result: SimulationResult, fields: list[str] | None = None
    ) -> PointCloudResult:
        field_names = self._resolve_fields(result, fields)
        active_dims = list(range(result.mesh_dim))
        positions = result.points[:, active_dims]

        # Stack field channels
        feature_blocks = []
        channel_map: dict[str, slice] = {}
        offset = 0
        for name in field_names:
            data = result.point_fields[name]
            feature_blocks.append(data)
            nc = data.shape[1]
            channel_map[name] = slice(offset, offset + nc)
            offset += nc
        features = np.concatenate(feature_blocks, axis=1).astype(np.float32)

        # Downsample
        indices = self._downsample_indices(positions, len(positions))
        positions = positions[indices].astype(np.float32)
        features = features[indices]

        # k-NN
        neighbors = None
        if self._k_neighbors is not None:
            tree = cKDTree(positions)
            _, neighbors = tree.query(positions, k=self._k_neighbors + 1)
            neighbors = neighbors[:, 1:]  # exclude self

        return PointCloudResult(
            positions=positions,
            features=features,
            field_names=field_names,
            channel_map=channel_map,
            neighbors=neighbors,
        )

    def _downsample_indices(
        self, positions: np.ndarray, n: int
    ) -> np.ndarray:
        """Return indices to keep after downsampling."""
        if self._downsample == "none":
            return np.arange(n)

        if self._downsample == "random":
            target = min(self._num_points, n)
            rng = np.random.default_rng(42)
            return rng.choice(n, size=target, replace=False)

        if self._downsample == "fps":
            return self._farthest_point_sampling(positions, self._num_points)

        if self._downsample == "voxel":
            return self._voxel_downsample(positions)

        raise ValueError(f"Unknown downsample method: {self._downsample}")

    def _farthest_point_sampling(
        self, positions: np.ndarray, num_points: int
    ) -> np.ndarray:
        """Iterative farthest point sampling."""
        n = len(positions)
        num_points = min(num_points, n)
        selected = np.zeros(num_points, dtype=np.int64)
        distances = np.full(n, np.inf)

        # Start with first point
        selected[0] = 0
        for i in range(1, num_points):
            last = positions[selected[i - 1]]
            d = np.sum((positions - last) ** 2, axis=1)
            distances = np.minimum(distances, d)
            selected[i] = np.argmax(distances)

        return selected

    def _voxel_downsample(self, positions: np.ndarray) -> np.ndarray:
        """Keep one point per voxel (closest to voxel center)."""
        voxel_indices = np.floor(positions / self._voxel_size).astype(np.int64)
        # Use structured array for unique grouping
        unique_voxels, inverse = np.unique(
            voxel_indices, axis=0, return_inverse=True
        )
        selected = []
        for i in range(len(unique_voxels)):
            mask = inverse == i
            points_in_voxel = np.where(mask)[0]
            center = (unique_voxels[i] + 0.5) * self._voxel_size
            dists = np.sum((positions[points_in_voxel] - center) ** 2, axis=1)
            selected.append(points_in_voxel[np.argmin(dists)])
        return np.array(selected, dtype=np.int64)
