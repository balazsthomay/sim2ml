"""Tests for SimulationDataset."""

import numpy as np
import pytest
import torch

from sim2ml.converters.grid import RegularGridConverter
from sim2ml.dataset import SimulationDataset


class TestDiscovery:
    def test_discovers_files(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(simulation_dir, converter)
        assert len(ds) == 10

    def test_no_files_raises(self, tmp_path):
        converter = RegularGridConverter(resolution=8)
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match="No files matching"):
            SimulationDataset(empty, converter)


class TestGetItem:
    def test_returns_dict_with_x_and_mask(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(simulation_dir, converter, fields=["pressure"])
        sample = ds[0]
        assert "x" in sample
        assert "mask" in sample

    def test_shape(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(
            simulation_dir, converter, fields=["pressure", "velocity"]
        )
        sample = ds[0]
        assert sample["x"].shape == (4, 8, 8, 8)  # 1+3 channels
        assert sample["mask"].shape == (8, 8, 8)

    def test_dtype(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(simulation_dir, converter, fields=["pressure"])
        sample = ds[0]
        assert sample["x"].dtype == torch.float32
        assert sample["mask"].dtype == torch.bool


class TestCaching:
    def test_cache_creates_files(self, simulation_dir, tmp_path):
        cache_dir = tmp_path / "cache"
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(
            simulation_dir, converter, fields=["pressure"], cache_dir=cache_dir
        )
        _ = ds[0]  # trigger caching
        # Cache dir should have a .pt file
        pt_files = list(cache_dir.rglob("*.pt"))
        assert len(pt_files) == 1

    def test_cache_hit(self, simulation_dir, tmp_path):
        cache_dir = tmp_path / "cache"
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(
            simulation_dir, converter, fields=["pressure"], cache_dir=cache_dir
        )
        sample1 = ds[0]
        sample2 = ds[0]  # should load from cache
        torch.testing.assert_close(sample1["x"], sample2["x"])

    def test_cache_invalidation(self, simulation_dir, tmp_path):
        """Different converter config should use different cache key."""
        cache_dir = tmp_path / "cache"

        ds1 = SimulationDataset(
            simulation_dir,
            RegularGridConverter(resolution=8),
            fields=["pressure"],
            cache_dir=cache_dir,
        )
        _ = ds1[0]

        ds2 = SimulationDataset(
            simulation_dir,
            RegularGridConverter(resolution=16),
            fields=["pressure"],
            cache_dir=cache_dir,
        )
        _ = ds2[0]

        # Should have 2 different cache subdirs
        subdirs = [d for d in cache_dir.iterdir() if d.is_dir()]
        assert len(subdirs) == 2


class TestSplit:
    def test_split_ratios(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(simulation_dir, converter, fields=["pressure"])
        train, val, test = ds.split(train=0.8, val=0.1, test=0.1)
        assert len(train) + len(val) + len(test) == 10
        assert len(train) == 8
        assert len(val) == 1
        assert len(test) == 1

    def test_split_deterministic(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(simulation_dir, converter, fields=["pressure"])
        train1, _, _ = ds.split(seed=42)
        train2, _, _ = ds.split(seed=42)
        assert len(train1) == len(train2)

    def test_split_no_overlap(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(simulation_dir, converter, fields=["pressure"])
        train, val, test = ds.split()

        train_files = set(train._files)
        val_files = set(val._files)
        test_files = set(test._files)
        assert not train_files & val_files
        assert not train_files & test_files
        assert not val_files & test_files


    def test_split_group_by(self, tmp_path, unit_cube_tet_mesh):
        """group_by should keep related files in the same split."""
        import meshio

        sim_dir = tmp_path / "grouped"
        sim_dir.mkdir()
        # Create files: sim_A_t0, sim_A_t1, sim_B_t0, sim_B_t1, sim_C_t0, sim_C_t1
        for group in ["A", "B", "C"]:
            for t in range(2):
                mesh = meshio.Mesh(
                    points=unit_cube_tet_mesh.points,
                    cells=unit_cube_tet_mesh.cells,
                    point_data={"pressure": unit_cube_tet_mesh.point_data["pressure"]},
                )
                meshio.vtu.write(str(sim_dir / f"sim_{group}_t{t}.vtu"), mesh)

        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(sim_dir, converter, fields=["pressure"])
        # group_by captures the sim ID (A, B, or C)
        train, val, test = ds.split(
            train=0.34, val=0.33, test=0.33, group_by=r"sim_([A-Z])"
        )

        # Each group has 2 files, total 6 files across 3 groups
        assert len(train) + len(val) + len(test) == 6

        # Check that grouped files stay together
        for subset in [train, val, test]:
            if len(subset) > 0:
                groups_in_subset = set()
                for f in subset._files:
                    # Extract group letter
                    import re
                    m = re.search(r"sim_([A-Z])", f.stem)
                    if m:
                        groups_in_subset.add(m.group(1))
                # Each file of a group should be present
                for g in groups_in_subset:
                    count = sum(1 for f in subset._files if f"sim_{g}" in f.stem)
                    assert count == 2, f"Group {g} split across subsets"


class TestDataLoader:
    def test_batching(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(
            simulation_dir, converter, fields=["pressure"]
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=2)
        batch = next(iter(loader))
        assert batch["x"].shape == (2, 1, 8, 8, 8)

    def test_transform(self, simulation_dir):
        converter = RegularGridConverter(resolution=8)

        def normalize(sample):
            sample["x"] = (sample["x"] - sample["x"].mean()) / (
                sample["x"].std() + 1e-8
            )
            return sample

        ds = SimulationDataset(
            simulation_dir, converter, fields=["pressure"], transform=normalize
        )
        sample = ds[0]
        assert abs(sample["x"].mean().item()) < 0.1
