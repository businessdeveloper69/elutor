"""Core modules for tree packing."""

from core.tree_shape import (
    get_canonical_tree_vertices,
    SCALE_FACTOR,
)
from core.polygon_geometry import TreePolygon

# PackingSolution requires pandas for CSV I/O; don't hard-require it on import.
try:
    from core.solution import PackingSolution
except ModuleNotFoundError:  # pragma: no cover
    PackingSolution = None  # type: ignore

__all__ = [
    "get_canonical_tree_vertices",
    "SCALE_FACTOR",
    "TreePolygon",
    "PackingSolution",
]
