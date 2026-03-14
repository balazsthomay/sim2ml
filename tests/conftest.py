"""Shared test fixtures: synthetic meshes for all test modules."""

from pathlib import Path

import meshio
import numpy as np
import pytest


@pytest.fixture
def unit_cube_tet_mesh() -> meshio.Mesh:
    """3D tetrahedral mesh of the unit cube [0,1]^3.

    Fields:
        pressure (point): x + y + z  (scalar)
        velocity (point): [x, -y, 0] (vector)
    """
    from scipy.spatial import Delaunay

    n = 6
    xs = np.linspace(0, 1, n)
    grid = np.array(np.meshgrid(xs, xs, xs, indexing="ij")).reshape(3, -1).T
    tri = Delaunay(grid)

    pressure = grid[:, 0] + grid[:, 1] + grid[:, 2]
    velocity = np.column_stack([grid[:, 0], -grid[:, 1], np.zeros(len(grid))])

    return meshio.Mesh(
        points=grid,
        cells=[("tetra", tri.simplices)],
        point_data={"pressure": pressure, "velocity": velocity},
    )


@pytest.fixture
def unit_square_tri_mesh() -> meshio.Mesh:
    """2D triangular mesh of the unit square [0,1]^2 (z=0).

    Fields:
        temperature (point): x^2 + y  (scalar)
    """
    from scipy.spatial import Delaunay

    n = 8
    xs = np.linspace(0, 1, n)
    grid_2d = np.array(np.meshgrid(xs, xs, indexing="ij")).reshape(2, -1).T
    tri = Delaunay(grid_2d)

    points_3d = np.column_stack([grid_2d, np.zeros(len(grid_2d))])
    temperature = grid_2d[:, 0] ** 2 + grid_2d[:, 1]

    return meshio.Mesh(
        points=points_3d,
        cells=[("triangle", tri.simplices)],
        point_data={"temperature": temperature},
    )


@pytest.fixture
def cell_data_mesh() -> meshio.Mesh:
    """Quad mesh with cell-centered data only (no point data)."""
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ]
    )
    cells = [("quad", np.array([[0, 1, 4, 3], [1, 2, 5, 4]]))]
    cell_data = {"density": [np.array([1.0, 2.0])]}

    return meshio.Mesh(points=points, cells=cells, cell_data=cell_data)


@pytest.fixture
def simulation_dir(tmp_path: Path, unit_cube_tet_mesh: meshio.Mesh) -> Path:
    """Directory containing 10 VTU files for dataset tests."""
    sim_dir = tmp_path / "simulations"
    sim_dir.mkdir()
    for i in range(10):
        mesh = meshio.Mesh(
            points=unit_cube_tet_mesh.points,
            cells=unit_cube_tet_mesh.cells,
            point_data={
                "pressure": unit_cube_tet_mesh.point_data["pressure"] + i * 0.1,
                "velocity": unit_cube_tet_mesh.point_data["velocity"] * (1 + i * 0.05),
            },
        )
        meshio.vtu.write(str(sim_dir / f"sim_{i:03d}.vtu"), mesh)
    return sim_dir
