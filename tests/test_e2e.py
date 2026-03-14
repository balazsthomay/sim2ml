"""End-to-end integration tests."""

import torch

from sim2ml.converters.grid import RegularGridConverter
from sim2ml.dataset import SimulationDataset
from sim2ml.reader import SimulationReader


class TestEndToEndFNO:
    def test_read_convert_dataset_dataloader(self, simulation_dir):
        """Full pipeline: VTU files → grid → Dataset → DataLoader → batch shapes."""
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(
            simulation_dir, converter, fields=["pressure", "velocity"]
        )

        loader = torch.utils.data.DataLoader(ds, batch_size=3)
        batch = next(iter(loader))

        # B=3, C=4 (pressure=1 + velocity=3), spatial=8x8x8
        assert batch["x"].shape == (3, 4, 8, 8, 8)
        assert batch["mask"].shape == (3, 8, 8, 8)
        assert batch["x"].dtype == torch.float32
        assert not torch.isnan(batch["x"]).any()

    def test_single_file_read_convert(self, simulation_dir):
        """Read a single VTU → convert to grid → verify."""
        reader = SimulationReader()
        files = sorted(simulation_dir.glob("*.vtu"))
        result = reader.read(files[0])

        converter = RegularGridConverter(resolution=16)
        grid = converter.convert(result, fields=["pressure"])

        assert grid.data.shape == (1, 16, 16, 16)
        assert grid.field_names == ["pressure"]
        assert "pressure" in grid.channel_map

    def test_cached_pipeline(self, simulation_dir, tmp_path):
        """Verify caching works across dataset iterations."""
        cache_dir = tmp_path / "e2e_cache"
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(
            simulation_dir,
            converter,
            fields=["pressure"],
            cache_dir=cache_dir,
        )

        # First pass: compute and cache
        for i in range(len(ds)):
            _ = ds[i]

        # Second pass: load from cache (should be identical)
        for i in range(len(ds)):
            sample = ds[i]
            assert sample["x"].shape == (1, 8, 8, 8)

        # Verify cache files exist
        pt_files = list(cache_dir.rglob("*.pt"))
        assert len(pt_files) == 10

    def test_split_and_iterate(self, simulation_dir):
        """Split dataset and iterate each subset."""
        converter = RegularGridConverter(resolution=8)
        ds = SimulationDataset(
            simulation_dir, converter, fields=["pressure"]
        )
        train, val, test = ds.split(train=0.8, val=0.1, test=0.1)

        for subset_name, subset in [("train", train), ("val", val), ("test", test)]:
            for i in range(len(subset)):
                sample = subset[i]
                assert sample["x"].shape == (1, 8, 8, 8), (
                    f"Bad shape in {subset_name}[{i}]"
                )
