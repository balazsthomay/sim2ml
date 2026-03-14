# sim2ml

Convert CFD/FEM simulation outputs into ML-ready formats for neural operator architectures.

`sim2ml` bridges the gap between raw simulation data (VTK, CGNS, Exodus, STL) and the tensor layouts that FNOs, GNOs, and point-cloud transformers expect. It builds on [meshio](https://github.com/nschloe/meshio) for file I/O — the value-add is everything after reading: field interpolation onto uniform grids, mesh-to-graph conversion, point cloud extraction with downsampling, PyTorch Dataset integration with lazy loading and caching, and data validation.

## Why this exists

Every physics-ML team rebuilds the same glue code: read simulation files, interpolate unstructured meshes onto regular grids, extract graph topology, wrangle fields into tensors, wrap everything in a DataLoader. `sim2ml` does all of this in a composable pipeline:

```
simulation file  ──>  SimulationReader  ──>  Converter  ──>  SimulationDataset  ──>  DataLoader
    (VTU, CGNS, ...)      (normalize)       (grid/graph/      (lazy load,          (batched
                                             pointcloud)       cache, split)         tensors)
```

## Installation

Requires Python 3.12+ and a Rust toolchain (for the compiled extension).

```bash
git clone https://github.com/yourusername/sim2ml.git
cd sim2ml
uv sync
```

The build system ([maturin](https://www.maturin.rs/)) compiles the Rust extension automatically during `uv sync`.

## Quick start

### Read a simulation file

```python
from sim2ml import SimulationReader

reader = SimulationReader()
result = reader.read("simulation.vtu")

print(f"{result.num_points} nodes, {result.num_cells} cells, {result.mesh_dim}D")
print(f"Fields: {list(result.point_fields.keys())}")
print(f"Bounds: {result.bounds}")
```

### Convert to a regular grid (for FNOs)

```python
from sim2ml.converters import RegularGridConverter

converter = RegularGridConverter(resolution=64)
grid = converter.convert(result, fields=["pressure", "velocity"])

print(grid.data.shape)       # (4, 64, 64, 64) — channels-first
print(grid.mask.shape)       # (64, 64, 64) — True inside domain
print(grid.channel_map)      # {'pressure': slice(0, 1), 'velocity': slice(1, 4)}
```

### Convert to a graph (for GNOs)

```python
from sim2ml.converters import GraphConverter

converter = GraphConverter()
data = converter.convert(result, fields=["pressure", "velocity"])

print(data.x.shape)          # (N, 4) node features
print(data.edge_index.shape) # (2, E) undirected edges
print(data.pos.shape)        # (N, 3) node positions
print(data.edge_attr.shape)  # (E, 4) [dx, dy, dz, length]
```

### Convert to a point cloud (for transformers)

```python
from sim2ml.converters import PointCloudConverter

converter = PointCloudConverter(downsample="fps", num_points=4096, k_neighbors=16)
pc = converter.convert(result, fields=["pressure"])

print(pc.positions.shape)    # (4096, 3)
print(pc.features.shape)     # (4096, 1)
print(pc.neighbors.shape)    # (4096, 16) k-NN indices
```

### Full pipeline: directory of simulations to DataLoader

```python
import torch
from sim2ml.converters import RegularGridConverter
from sim2ml.dataset import SimulationDataset

dataset = SimulationDataset(
    root="./simulations/",
    converter=RegularGridConverter(resolution=64),
    fields=["pressure", "velocity"],
    cache_dir="./cache/",
)

train, val, test = dataset.split(train=0.8, val=0.1, test=0.1)
loader = torch.utils.data.DataLoader(train, batch_size=4)

for batch in loader:
    x = batch["x"]       # (4, 4, 64, 64, 64)
    mask = batch["mask"]  # (4, 64, 64, 64)
    # feed into FNO...
```

Cache files are keyed by a SHA256 hash of the converter config — changing resolution or fields automatically invalidates the cache.

### Validate data quality

```python
from sim2ml.validation import Validator

validator = Validator()
report = validator.validate(result)

print(report.summary())  # [PASS] 0 errors, 1 warnings, 0 info
for issue in report.issues:
    print(f"  [{issue.severity}] {issue.message}")
```

Checks: NaN/Inf values, degenerate cells, field range outliers (>10σ), orphan nodes, duplicate points.

## CLI

```bash
# Convert a directory of VTU files to FNO-ready tensors
sim2ml convert ./simulations/ --target fno --resolution 64 --output ./converted/

# Validate simulation data
sim2ml validate ./simulations/ --report report.json

# Profile field statistics across a dataset
sim2ml profile ./simulations/ --fields pressure velocity --output stats.json
```

## Architecture

### Converters

| Converter | Target architecture | Output format |
|-----------|-------------------|---------------|
| `RegularGridConverter` | FNO | `GridResult` — (C, \*spatial) channels-first tensor + domain mask |
| `GraphConverter` | GNO | `torch_geometric.Data` — node features, edge index, edge attributes |
| `PointCloudConverter` | Transformers | `PointCloudResult` — positions, features, optional k-NN neighbors |

All converters implement `BaseConverter` and are injected into `SimulationDataset` — the dataset doesn't know which format it's producing, keeping the pipeline open for extension.

### Performance

The two CPU-bound hot paths are implemented in Rust via [pyo3](https://pyo3.rs):

| Operation | Python | Rust | Speedup |
|-----------|--------|------|---------|
| Edge extraction (50K nodes, 335K tets) | 880ms | 44ms | 20x |
| Farthest point sampling (50K points, K=1000) | 420ms | 70ms | 6x |

Grid interpolation uses scipy's `Delaunay` + `LinearNDInterpolator` (C/Fortran) with a single triangulation reused across all fields, and nearest-neighbor fallback for points outside the convex hull.

### Relationship to the ecosystem

- **meshio** handles file I/O — sim2ml handles everything after `meshio.read()`
- **neuraloperator** expects channels-first tensors in `.pt` dicts — sim2ml produces exactly that
- **PyTorch Geometric** defines the `Data` format — sim2ml constructs valid `Data` objects from mesh topology
- **PyVista** is visualization-focused with heavy VTK deps — sim2ml is lightweight and ML-focused

## Supported formats

Any format meshio supports: **VTU**, **VTK**, **CGNS**, **Exodus**, **STL**, **GMSH**, **MED**, **XDMF**, and more.

**Note:** OpenFOAM native format is not supported by meshio. Use `foamToVTK` to convert OpenFOAM results to VTU first.

## Development

```bash
uv sync                    # install deps + compile Rust
uv run pytest              # run tests (114 tests, 97% coverage)
uv run sim2ml --help       # test CLI
```

Requires a Rust toolchain (`rustup install stable`).