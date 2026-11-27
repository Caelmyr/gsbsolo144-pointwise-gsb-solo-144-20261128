"""Extract measured isotherms without crossing pixels lacking raw support."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .radiometry import surface_from_frame
from .spatial import read_polygon
from .values import InputError, rounded, sequence, value_range


CELL_VERTICES = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
SEGMENT_LIMIT = 18000
POLYLINE_POINTS_LIMIT = 2100


@dataclass(frozen=True)
class Curve:
    axes: np.ndarray
    closed: bool
    length_px: float


def _edges_at(level, values):
    high = values >= level
    crossings = {}
    for side, (a, b) in enumerate(EDGES):
        if high[a] != high[b]:
            denominator = values[b] - values[a]
            if abs(denominator) < 1e-10:
                continue
            t = (level - values[a]) / denominator
            point = CELL_VERTICES[a] + t * (CELL_VERTICES[b] - CELL_VERTICES[a])
            crossings[side] = point
    return high, crossings


def _segments(values, threshold):
    high, edges = _edges_at(threshold, values)
    if len(edges) == 2:
        return [tuple(edges.values())]
    if len(edges) != 4:
        return []
    centered = values - threshold
    diagonal = centered[0] * centered[2] - centered[1] * centered[3]
    centre_high = (diagonal >= 0) == high[0]
    if centre_high == high[0]:
        return [(edges[0], edges[1]), (edges[2], edges[3])]
    return [(edges[0], edges[3]), (edges[1], edges[2])]


def _as_key(position):
    return tuple(np.round(position, decimals=5))


def graph_contours(image, supported, iso):
    cell_exists = supported[:-1, :-1] & supported[:-1, 1:] & supported[1:, :-1] & supported[1:, 1:]
    a, b, c, d = image[:-1, :-1], image[:-1, 1:], image[1:, 1:], image[1:, :-1]
    first = np.minimum(np.minimum(a, b), np.minimum(c, d))
    last = np.maximum(np.maximum(a, b), np.maximum(c, d))
    rows, columns = np.nonzero(cell_exists & (first < iso) & (iso <= last))
    if len(rows) > SEGMENT_LIMIT:
        raise InputError("The isotherm crosses too many pixels. Select a smaller or smoother patch.")
    edges = set()
    points = defaultdict(set)
    for y, x in zip(rows, columns, strict=True):
        corners = np.array([a[y, x], b[y, x], c[y, x], d[y, x]])
        for start, stop in _segments(corners, iso):
            u, v = _as_key(start + [x, y]), _as_key(stop + [x, y])
            if u == v:
                continue
            item = tuple(sorted((u, v)))
            if item in edges:
                continue
            edges.add(item)
            points[u].add(v)
            points[v].add(u)
    return points, edges


def _walk_contour(points, remaining, start, second):
    current = second
    curve = [start, second]
    remaining.discard(tuple(sorted((start, current))))
    while current != start:
        choices = [candidate for candidate in points[current] if tuple(sorted((current, candidate))) in remaining]
        if len(choices) != 1:
            return curve
        end = choices[0]
        remaining.discard(tuple(sorted((current, end))))
        curve.append(end)
        current = end
    return curve


def contours(image, support, iso, minimum):
    connected, todo = graph_contours(image, support, iso)
    result = []
    for point, nearby in sorted(connected.items()):
        if len(nearby) == 2:
            continue
        for neighbour in sorted(nearby):
            if tuple(sorted((point, neighbour))) in todo:
                result.append(_walk_contour(connected, todo, point, neighbour))
    while todo:
        u, v = min(todo)
        result.append(_walk_contour(connected, todo, u, v))
    features = []
    for curve in result:
        vertices = np.asarray(curve, dtype=float)
        length = float(np.linalg.norm(np.diff(vertices, axis=0), axis=1).sum())
        if length >= minimum:
            features.append(Curve(vertices, curve[0] == curve[-1], length))
    return sorted(features, key=lambda feature: -feature.length_px)


def _sample_lines(curves, frame, level):
    markers = np.zeros(frame.shape, dtype=bool)
    result = []
    scale = frame.metadata.mm_per_pixel
    height, width = frame.shape
    available = POLYLINE_POINTS_LIMIT
    for curve in curves[:24]:
        pixels = np.rint(curve.axes).astype(int)
        x = np.clip(pixels[:, 0], 0, width - 1)
        y = np.clip(pixels[:, 1], 0, height - 1)
        markers[y, x] = True
        if available > 1:
            limit = min(60, available)
            indices = np.linspace(0, len(curve.axes) - 1, min(len(curve.axes), limit)).astype(int)
            geometry = curve.axes[indices].tolist()
            available -= len(indices)
        else:
            geometry = []
        result.append(
            {"level_c": level, "length_mm": rounded(curve.length_px * scale, 2),
             "closed": curve.closed, "path": geometry, "vertices": len(curve.axes)}
        )
    return markers, result


def draw_isotherms(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    plane, valid = surface_from_frame(frame)
    nominal = sequence(params.get("levels", [12.0, 16.0, 20.0]), "Contour temperatures", 1, 5)
    levels = sorted(set(value_range(item, "Contour temperature", -100, 150) for item in nominal))
    width = value_range(params.get("smoothing", 0.85), "Contour smoothing (pixels)", 0, 8)
    minimum = value_range(params.get("minimum_length", 8), "Minimum contour length (pixels)", 1, 1600)
    if width:
        mass = gaussian_filter(valid.astype(float), width, mode="constant")
        sums = gaussian_filter(np.where(valid, plane, 0.0), width, mode="constant")
        blurred = np.divide(sums, mass, out=np.zeros_like(sums), where=mass > 0.5)
        allowed = valid & selected & (mass >= 0.79)
    else:
        blurred = plane
        allowed = valid & selected
    marked = np.zeros(frame.shape, dtype=bool)
    rows = []
    metrics = []
    for level in levels:
        shapes = contours(blurred, allowed, level, minimum)
        highlight, detail = _sample_lines(shapes, frame, level)
        marked |= highlight
        rows.extend(detail)
        metrics.append(
            {
                "level_c": level, "paths": len(shapes), "closed_paths": sum(curve.closed for curve in shapes),
                "total_m": rounded(sum(curve.length_px for curve in shapes) * frame.metadata.mm_per_pixel / 1000, 6),
            }
        )
    total = sum(item["paths"] for item in metrics)
    return {
        "title": "Thermal contour paths",
        "annotation": outline.tolist(),
        "statistics": {"level_count": len(levels), "detected_paths": total, "supported_pixels": int(allowed.sum())},
        "levels": metrics,
        "paths": rows,
        "legend": "Isotherms stop at unsupported measurements. Each path is traced at the selected temperature.",
    }, {"main": np.where(allowed, blurred, np.nan), "support": allowed, "path": marked}
