"""Optional dependency guards."""

from __future__ import annotations


def require_torch_geometric() -> None:
    """Raise a helpful ImportError if torch_geometric is not installed."""
    try:
        import torch_geometric  # noqa: F401
    except ImportError:
        raise ImportError(
            "torch_geometric is required for graph conversion but is not installed. "
            "Install it with: uv add torch-geometric"
        ) from None
