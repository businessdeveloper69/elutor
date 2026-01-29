"""core.polygon_geometry

Polygon geometry operations: rotation, collision detection, bounds checking.

This repository targets Kaggle's Santa 2025 tree packing challenge.

Design goal: be robust even in minimal execution environments.
- Prefer Shapely when available (fast, well-tested).
- Fall back to a pure-Python SAT (Separating Axis Theorem) implementation when
  Shapely is not installed.

Public API in this module:
- rotate_polygon(vertices, angle_deg, center)
- polygons_intersect(poly1, poly2)
- polygon_in_square(poly, s)

Additionally we keep compatibility helpers used by the current algorithms:
- TreePolygon (a positioned tree)
- compute_bounding_square(trees)
- build_spatial_index / get_nearby_trees (Shapely-only; safe no-ops otherwise)
"""

import math
from decimal import Decimal
from typing import Iterable, List, Optional, Sequence, Tuple

from core.tree_shape import SCALE_FACTOR, get_canonical_tree_vertices

# Optional Shapely acceleration
try:
    from shapely import affinity  # type: ignore
    from shapely.geometry import Polygon  # type: ignore
    from shapely.ops import unary_union  # type: ignore
    from shapely.strtree import STRtree  # type: ignore

    _HAS_SHAPELY = True
except ModuleNotFoundError:  # pragma: no cover
    affinity = None  # type: ignore
    Polygon = None  # type: ignore
    unary_union = None  # type: ignore
    STRtree = None  # type: ignore
    _HAS_SHAPELY = False


class TreePolygon:
    """A single positioned and rotated Christmas tree polygon.

    This is a *logical* tree placed at (x, y) with rotation angle_deg.

    - In Shapely mode we also keep a cached `polygon` geometry (scaled) for fast
      intersection queries.
    - In fallback mode, intersection queries are performed via SAT over the
      rotated vertices.

    Coordinates:
    - x, y are unscaled Decimal coordinates (same as submission).
    - angle is in degrees.
    """

    def __init__(
        self,
        x: Decimal = Decimal("0"),
        y: Decimal = Decimal("0"),
        angle: Decimal = Decimal("0"),
    ):
        self.x = Decimal(str(x))
        self.y = Decimal(str(y))
        self.angle = Decimal(str(angle))

        self._base_vertices: List[Tuple[Decimal, Decimal]] = get_canonical_tree_vertices()
        self._vertices: Optional[List[Tuple[Decimal, Decimal]]] = None

        # Shapely cached geometry (scaled) if available.
        self.polygon = None
        self._update_geometry()

    def set_position(self, x: Decimal, y: Decimal, angle: Decimal) -> None:
        self.x = Decimal(str(x))
        self.y = Decimal(str(y))
        self.angle = Decimal(str(angle))
        self._update_geometry()

    def _update_geometry(self) -> None:
        # Update rotated/translated vertices (unscaled).
        rotated = rotate_polygon(
            self._base_vertices,
            float(self.angle),
            center=(0.0, 0.0),
        )
        self._vertices = [
            (Decimal(str(vx)) + self.x, Decimal(str(vy)) + self.y) for vx, vy in rotated
        ]

        if not _HAS_SHAPELY:
            self.polygon = None
            return

        # Shapely geometry uses scaled float coordinates.
        scaled = [
            (float(vx * SCALE_FACTOR), float(vy * SCALE_FACTOR)) for vx, vy in self._vertices
        ]
        self.polygon = Polygon(scaled)

    def get_vertices(self) -> List[Tuple[Decimal, Decimal]]:
        if self._vertices is None:
            self._update_geometry()
        return list(self._vertices or [])

    def get_bounds(self) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
        verts = self.get_vertices()
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        return (min(xs), min(ys), max(xs), max(ys))


def rotate_polygon(
    vertices: Sequence[Tuple[Decimal, Decimal]] | Sequence[Tuple[float, float]],
    angle_deg: float,
    center: Tuple[float, float] = (0.0, 0.0),
) -> List[Tuple[float, float]]:
    """Rotate a polygon by `angle_deg` around `center`.

    Args:
        vertices: Iterable of (x, y) points.
        angle_deg: Degrees counter-clockwise.
        center: Rotation center.

    Returns:
        Rotated vertices as float tuples.
    """
    cx, cy = center
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)

    out: List[Tuple[float, float]] = []
    for x, y in vertices:
        xf = float(x)
        yf = float(y)
        dx = xf - cx
        dy = yf - cy
        out.append((cx + c * dx - s * dy, cy + s * dx + c * dy))
    return out


def _dot(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def _project_polygon(axis: Tuple[float, float], poly: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    ax, ay = axis
    min_p = float("inf")
    max_p = -float("inf")
    for x, y in poly:
        p = _dot(ax, ay, x, y)
        if p < min_p:
            min_p = p
        if p > max_p:
            max_p = p
    return min_p, max_p


def _axes_for_polygon(poly: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    # For each edge, take perpendicular as a separating axis.
    axes: List[Tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        ex = x2 - x1
        ey = y2 - y1
        # perpendicular
        ax = -ey
        ay = ex
        norm = math.hypot(ax, ay)
        if norm == 0:
            continue
        axes.append((ax / norm, ay / norm))
    return axes


def _sat_intersect(poly1: Sequence[Tuple[float, float]], poly2: Sequence[Tuple[float, float]]) -> bool:
    # SAT for convex polygons; our tree is not strictly convex but SAT over all edges
    # is still a good conservative test for simple polygons used in this challenge.
    # (If needed, polygon can be triangulated; kept simple here.)
    for axis in _axes_for_polygon(poly1) + _axes_for_polygon(poly2):
        min1, max1 = _project_polygon(axis, poly1)
        min2, max2 = _project_polygon(axis, poly2)
        if max1 < min2 or max2 < min1:
            return False
    return True


def polygons_intersect(poly1: TreePolygon, poly2: TreePolygon) -> bool:
    """Return True iff polygons overlap (touching is allowed).

    - Shapely mode: uses intersects() but excludes touches().
    - Fallback mode: SAT intersection test; since SAT cannot robustly detect
      "touching" vs "overlap" for non-convex polygons, we treat any SAT
      intersection as overlap.
    """
    if poly1 is poly2:
        return False

    if _HAS_SHAPELY and poly1.polygon is not None and poly2.polygon is not None:
        if not poly1.polygon.intersects(poly2.polygon):
            return False
        return not poly1.polygon.touches(poly2.polygon)

    p1 = [(float(x), float(y)) for x, y in poly1.get_vertices()]
    p2 = [(float(x), float(y)) for x, y in poly2.get_vertices()]
    return _sat_intersect(p1, p2)


def polygon_in_square(poly: TreePolygon | Sequence[Tuple[float, float]] | Sequence[Tuple[Decimal, Decimal]], s: float | Decimal) -> bool:
    """Check if a polygon is fully inside the centered square [-s/2, s/2]^2."""
    side = float(s)
    half = side / 2.0

    if isinstance(poly, TreePolygon):
        verts = [(float(x), float(y)) for x, y in poly.get_vertices()]
    else:
        verts = [(float(x), float(y)) for x, y in poly]

    for x, y in verts:
        if x < -half or x > half or y < -half or y > half:
            return False
    return True


def trees_in_square(trees: List[TreePolygon], side_length: Decimal) -> bool:
    """Compatibility helper: check all trees in a centered square of side_length."""
    for t in trees:
        if not polygon_in_square(t, side_length):
            return False
    return True


def compute_bounding_square(trees: List[TreePolygon]) -> Decimal:
    """Return side length of the minimal centered square containing all trees.

    We compute the global bounding box over all tree vertices and take
    `max(width, height)`.
    """
    if not trees:
        return Decimal("0")

    min_x = Decimal("Infinity")
    min_y = Decimal("Infinity")
    max_x = Decimal("-Infinity")
    max_y = Decimal("-Infinity")

    for t in trees:
        bx0, by0, bx1, by1 = t.get_bounds()
        if bx0 < min_x:
            min_x = bx0
        if by0 < min_y:
            min_y = by0
        if bx1 > max_x:
            max_x = bx1
        if by1 > max_y:
            max_y = by1

    width = max_x - min_x
    height = max_y - min_y
    return width if width >= height else height


def trees_fit_in_square(trees: List[TreePolygon], side_length: Decimal) -> bool:
    """Compatibility wrapper used by existing optimizers."""
    return trees_in_square(trees, side_length)


def build_spatial_index(trees: List[TreePolygon]):
    """Build a spatial index (Shapely STRtree) when available.

    Returns None when Shapely is not available.
    """
    if not _HAS_SHAPELY:
        return None
    polys = [t.polygon for t in trees if t.polygon is not None]
    return STRtree(polys)


def get_nearby_trees(
    trees: List[TreePolygon],
    query_tree: TreePolygon,
    index,
) -> List[int]:
    """Return indices of trees that might collide with query_tree.

    In Shapely mode we use STRtree.query(). Without Shapely we return all indices
    (safe but slower).
    """
    if not _HAS_SHAPELY or index is None or query_tree.polygon is None:
        return list(range(len(trees)))

    # STRtree.query returns indices in Shapely 2.x.
    try:
        candidates = index.query(query_tree.polygon)
        return list(candidates)
    except Exception:
        return list(range(len(trees)))


if __name__ == "__main__":
    # Quick sanity tests (works with or without Shapely)
    tree = TreePolygon(Decimal("0"), Decimal("0"), Decimal("45"))
    rotated = rotate_polygon(get_canonical_tree_vertices(), 45.0, (0.0, 0.0))
    assert len(rotated) == len(get_canonical_tree_vertices())
    assert not polygons_intersect(tree, tree)
    assert polygon_in_square(tree, 10.0)
    print("ok")
