"""PyTorch Dataset for simulation data with lazy loading and caching."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from sim2ml._types import GridResult
from sim2ml.converters._base import BaseConverter
from sim2ml.reader import SimulationReader


class SimulationDataset(Dataset):
    """PyTorch Dataset wrapping a directory of simulation files.

    Supports lazy loading, on-disk caching, and train/val/test splitting.
    Works with any converter that extends BaseConverter.
    """

    def __init__(
        self,
        root: str | Path,
        converter: BaseConverter,
        fields: list[str] | None = None,
        file_pattern: str = "*.vtu",
        cache_dir: str | Path | None = None,
        transform: callable | None = None,
    ) -> None:
        self._root = Path(root)
        self._converter = converter
        self._fields = fields
        self._transform = transform
        self._reader = SimulationReader()

        # Discover files
        self._files = sorted(self._root.glob(file_pattern))
        if not self._files:
            raise FileNotFoundError(
                f"No files matching '{file_pattern}' in {self._root}"
            )

        # Setup cache
        self._cache_dir: Path | None = None
        if cache_dir is not None:
            cache_key = self._compute_cache_key()
            self._cache_dir = Path(cache_dir) / cache_key
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Try cache first
        cached = self._load_from_cache(idx)
        if cached is not None:
            sample = cached
        else:
            sample = self._convert_file(idx)
            self._save_to_cache(idx, sample)

        if self._transform is not None:
            sample = self._transform(sample)
        return sample

    def split(
        self,
        train: float = 0.8,
        val: float = 0.1,
        test: float = 0.1,
        seed: int = 42,
        group_by: str | None = None,
    ) -> tuple[SimulationDataset, SimulationDataset, SimulationDataset]:
        """Split dataset into train/val/test subsets.

        Args:
            group_by: Regex pattern to extract group key from filename.
                      Files with the same group stay in the same split.
                      E.g., r"sim_(\\d+)" groups by simulation ID.
        """
        assert abs(train + val + test - 1.0) < 1e-6, "Ratios must sum to 1.0"

        rng = np.random.default_rng(seed)

        if group_by is not None:
            groups = self._group_files(group_by)
            group_keys = list(groups.keys())
            rng.shuffle(group_keys)
            n = len(group_keys)
            n_train = int(n * train)
            n_val = int(n * val)

            train_files = []
            val_files = []
            test_files = []
            for i, key in enumerate(group_keys):
                if i < n_train:
                    train_files.extend(groups[key])
                elif i < n_train + n_val:
                    val_files.extend(groups[key])
                else:
                    test_files.extend(groups[key])
        else:
            indices = np.arange(len(self._files))
            rng.shuffle(indices)
            n = len(indices)
            n_train = int(n * train)
            n_val = int(n * val)

            train_files = [self._files[i] for i in indices[:n_train]]
            val_files = [self._files[i] for i in indices[n_train : n_train + n_val]]
            test_files = [self._files[i] for i in indices[n_train + n_val :]]

        return (
            self._subset(sorted(train_files)),
            self._subset(sorted(val_files)),
            self._subset(sorted(test_files)),
        )

    def _group_files(self, pattern: str) -> dict[str, list[Path]]:
        """Group files by regex pattern match on stem."""
        groups: dict[str, list[Path]] = {}
        for f in self._files:
            match = re.search(pattern, f.stem)
            key = match.group(0) if match else f.stem
            groups.setdefault(key, []).append(f)
        return groups

    def _subset(self, files: list[Path]) -> SimulationDataset:
        """Create a new dataset with a subset of files."""
        ds = object.__new__(SimulationDataset)
        ds._root = self._root
        ds._converter = self._converter
        ds._fields = self._fields
        ds._transform = self._transform
        ds._reader = self._reader
        ds._files = files
        ds._cache_dir = self._cache_dir
        return ds

    def _convert_file(self, idx: int) -> dict[str, torch.Tensor]:
        """Read and convert a single simulation file."""
        result = self._reader.read(self._files[idx])
        converted = self._converter.convert(result, self._fields)

        if isinstance(converted, GridResult):
            return {
                "x": torch.from_numpy(converted.data),
                "mask": torch.from_numpy(converted.mask),
            }
        # Support other converter types returning different structures
        return converted

    def _compute_cache_key(self) -> str:
        """SHA256 hash of converter config + fields for cache invalidation."""
        config = {
            "converter": self._converter.config,
            "fields": self._fields,
        }
        raw = json.dumps(config, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _cache_path(self, idx: int) -> Path | None:
        if self._cache_dir is None:
            return None
        stem = self._files[idx].stem
        return self._cache_dir / f"{stem}.pt"

    def _load_from_cache(self, idx: int) -> dict[str, torch.Tensor] | None:
        path = self._cache_path(idx)
        if path is not None and path.exists():
            return torch.load(path, weights_only=True)
        return None

    def _save_to_cache(self, idx: int, sample: dict[str, torch.Tensor]) -> None:
        path = self._cache_path(idx)
        if path is not None:
            torch.save(sample, path)
