"""Converters for transforming simulation data to ML-ready formats."""

from sim2ml.converters.grid import RegularGridConverter
from sim2ml.converters.pointcloud import PointCloudConverter

__all__ = [
    "RegularGridConverter",
    "PointCloudConverter",
]

# GraphConverter requires optional torch_geometric
try:
    from sim2ml.converters.graph import GraphConverter

    __all__.append("GraphConverter")
except ImportError:
    pass
