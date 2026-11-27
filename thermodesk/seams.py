"""Recheck stitched-layout isotherm seam crossings against both measured captures."""

from dataclasses import dataclass

import numpy as np

from .contours import Curve, _sample_lines, contours
from .mosaic import _cut_anchor, assembled_surface, tile_set
from .spatial import sample
from .values import integer, rounded, value_range


@dataclass(frozen=True)
class Crossing:
    point: tuple
    segments: tuple


def _seam_segments(dominant, contributors):
    shared = contributors >= 2
    segments = []
    change = (dominant[:, :-1] != dominant[:, 1:]) & shared[:, :-1] & shared[:, 1:]
    for y, x in zip(*np.nonzero(change)):
        segments.append(((x + 0.5, y - 0.5), (x + 0.5, y + 0.5)))
    change = (dominant[:-1, :] != dominant[1:, :]) & shared[:-1, :] & shared[1:, :]
    for y, x in zip(*np.nonzero(change)):
        segments.append(((x - 0.5, y + 0.5), (x + 0.5, y + 0.5)))
    return segments


def _cells_of(a, b, pad=1e-9):
    x0, x1 = sorted((a[0], b[0]))
    y0, y1 = sorted((a[1], b[1]))
    return (
        (cx, cy)
        for cx in range(int(np.floor(x0 - pad)), int(np.floor(x1 + pad)) + 1)
        for cy in range(int(np.floor(y0 - pad)), int(np.floor(y1 + pad)) + 1)
    )


def _seam_index(segments):
    index = {}
    for number, (a, b) in enumerate(segments):
        for cell in _cells_of(a, b):
            index.setdefault(cell, []).append(number)
    return index


def _crossing_point(p, q, a, b):
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    denominator = rx * sy - ry * sx
    if abs(denominator) < 1e-12:
        return None
    dx, dy = a[0] - p[0], a[1] - p[1]
    along = (dx * sy - dy * sx) / denominator
    across = (dx * ry - dy * rx) / denominator
    if -1e-9 <= along <= 1 + 1e-9 and -1e-9 <= across <= 1 + 1e-9:
        return (p[0] + along * rx, p[1] + along * ry)
    return None


def _polyline_crossings(axes, segments, index):
    hits = []
    for segment_id in range(len(axes) - 1):
        p, q = axes[segment_id], axes[segment_id + 1]
        seen = set()
        for cell in _cells_of(p, q, pad=1e-6):
            for number in index.get(cell, ()):
                if number in seen:
                    continue
                seen.add(number)
                point = _crossing_point(p, q, *segments[number])
                if point is not None:
                    hits.append((segment_id, point))
    merged = []
    for segment_id, point in hits:
        if merged and segment_id - merged[-1].segments[-1] <= 2:
            last = merged[-1]
            if abs(point[0] - last.point[0]) <= 1.0 and abs(point[1] - last.point[1]) <= 1.0:
                count = len(last.segments)
                mean = ((last.point[0] * count + point[0]) / (count + 1),
                        (last.point[1] * count + point[1]) / (count + 1))
                merged[-1] = Crossing(mean, last.segments + (segment_id,))
                continue
        merged.append(Crossing(point, (segment_id,)))
    return merged


def _window_crossing(plane, level, point, radius, segments, index):
    height, width = plane.shape
    left = max(0, int(np.floor(point[0] - radius)))
    right = min(width, int(np.ceil(point[0] + radius)) + 1)
    top = max(0, int(np.floor(point[1] - radius)))
    bottom = min(height, int(np.ceil(point[1] + radius)) + 1)
    patch = plane[top:bottom, left:right]
    measured = np.isfinite(patch)
    if np.count_nonzero(measured) < 4:
        return None
    best = None
    for curve in contours(patch, measured, level, 0):
        shifted = curve.axes + [left, top]
        for found in _polyline_crossings(shifted, segments, index):
            hit = found.point
            distance = float(np.hypot(hit[0] - point[0], hit[1] - point[1]))
            if distance <= radius and (best is None or distance < best[0]):
                best = (distance, hit)
    return None if best is None else best[1]


def _warm_side(plane, point, normal, delta=1.5):
    probes = np.array([
        [point[0] + delta * normal[0], point[1] + delta * normal[1]],
        [point[0] - delta * normal[0], point[1] - delta * normal[1]],
    ])
    values, _ = sample(plane, np.isfinite(plane), probes, 1.0)
    if not np.all(np.isfinite(values)):
        return None
    difference = values[0] - values[1]
    if abs(difference) < 1e-9:
        return 0
    return 1 if difference > 0 else -1


def _split_open(axes, cuts):
    pieces = []
    start = 0
    for cut in sorted(cuts):
        if cut < start:
            continue
        piece = axes[start : cut + 1]
        if len(piece) >= 2:
            pieces.append(piece)
        start = cut + 1
    tail = axes[start:]
    if len(tail) >= 2:
        pieces.append(tail)
    return pieces


def _split_closed(axes, cuts):
    unique = len(axes) - 1
    cut_set = {cut % unique for cut in cuts}
    start = (min(cut_set) + 1) % unique
    order = [(start + step) % unique for step in range(unique)]
    pieces = []
    current = [axes[order[0]]]
    for step in range(1, unique):
        if (start + step - 1) % unique in cut_set:
            if len(current) >= 2:
                pieces.append(np.asarray(current))
            current = []
        current.append(axes[order[step]])
    if len(current) >= 2:
        pieces.append(np.asarray(current))
    return pieces


def _verify(crossing, curve, planes, level, radius, tolerance, segments, index):
    segment_id = crossing.segments[len(crossing.segments) // 2]
    tangent = curve.axes[segment_id + 1] - curve.axes[segment_id]
    length = float(np.hypot(tangent[0], tangent[1]))
    normal = (-tangent[1] / length, tangent[0] / length) if length else (0.0, 0.0)
    crossings = [_window_crossing(plane, level, crossing.point, radius, segments, index) for plane in planes]
    first, second = crossings
    if first is None and second is None:
        return None, None, None, "neither capture draws a measured crossing in this overlap segment"
    if first is None:
        return None, None, None, "the first capture draws no measured crossing in this overlap segment"
    if second is None:
        return None, None, None, "the second capture draws no measured crossing in this overlap segment"
    distance = float(np.hypot(first[0] - second[0], first[1] - second[1]))
    if distance > tolerance:
        return first, second, distance, "the two measured crossings are too far apart"
    sides = [_warm_side(plane, crossing.point, normal) for plane in planes]
    if sides[0] is None or sides[1] is None:
        return first, second, distance, "measured pixels are missing next to the seam"
    if sides[0] == 0 or sides[0] != sides[1]:
        return first, second, distance, "the captures disagree on the high-temperature side"
    return first, second, distance, None


def seam_contours(reference, moving, params):
    shift_x = integer(params.get("shift_x", 0), "Horizontal shift (px)", -1000, 1000)
    shift_y = integer(params.get("shift_y", 0), "Vertical shift (px)", -1000, 1000)
    level = value_range(params.get("level_c", 16.0), "Contour temperature", -100, 150)
    radius = value_range(params.get("window_px", 12), "Crossing window (px)", 4, 60)
    tolerance = value_range(params.get("crossing_tolerance_px", 1.0), "Crossing tolerance (px)", 0, 3)
    minimum = value_range(params.get("minimum_length", 8), "Minimum contour length (pixels)", 1, 1600)
    tiles = tile_set([reference, moving], {"tiles": [{"x": 0, "y": 0}, {"x": shift_x, "y": shift_y}]})
    assembly = assembled_surface(tiles, params)
    low_x, low_y = assembly.low_x, assembly.low_y
    segments = _seam_segments(assembly.dominant, assembly.contributors)
    index = _seam_index(segments)
    planes = [assembly.series[0], assembly.series[1]]
    curves = contours(assembly.combined, assembly.fully_valid, level, 0)
    kept = []
    removed = []
    rows = []
    for curve in curves:
        crossings = _polyline_crossings(curve.axes, segments, index)
        cuts = []
        for crossing in crossings:
            first, second, distance, problem = _verify(
                crossing, curve, planes, level, radius, tolerance, segments, index
            )
            anchor = (crossing.point[0] + low_x, crossing.point[1] + low_y)
            rows.append(
                {
                    "x": rounded(anchor[0]), "y": rounded(anchor[1]),
                    "first_intersection": None if first is None else [rounded(first[0] + low_x), rounded(first[1] + low_y)],
                    "second_intersection": None if second is None else [rounded(second[0] + low_x), rounded(second[1] + low_y)],
                    "intersection_distance_px": None if distance is None else rounded(distance),
                    "decision": "broken" if problem else "connected",
                    "reason": problem or "both captures draw the same crossing from measured pixels with the same warm side",
                }
            )
            if problem:
                cuts.extend(crossing.segments)
                removed.extend((curve.axes[k], curve.axes[k + 1]) for k in crossing.segments)
        if not cuts:
            pieces = [curve.axes]
            closed = curve.closed
        elif curve.closed:
            pieces = _split_closed(curve.axes, cuts)
            closed = False
        else:
            pieces = _split_open(curve.axes, cuts)
            closed = False
        for piece in pieces:
            length = float(np.linalg.norm(np.diff(piece, axis=0), axis=1).sum())
            if length >= minimum:
                kept.append(Curve(piece + [low_x, low_y], closed and len(pieces) == 1, length))
    kept.sort(key=lambda curve: -curve.length_px)
    markers, paths = _sample_lines(kept, reference, level)
    blocked = np.zeros(reference.shape, dtype=bool)
    height, width = reference.shape
    for a, b in removed:
        for point in (a, b):
            col, row = int(round(point[0] + low_x)), int(round(point[1] + low_y))
            if 0 <= col < width and 0 <= row < height:
                blocked[row, col] = True
    slice_for_anchor = lambda array: _cut_anchor(array, low_x, low_y, reference.shape)
    broken = sum(1 for row in rows if row["decision"] == "broken")
    report = {
        "title": "Seam contour recheck",
        "statistics": {
            "level_c": level, "crossings": len(rows), "connected": len(rows) - broken, "broken": broken,
            "kept_paths": len(kept), "seam_segments": len(segments),
            "shared_pixels": int(np.count_nonzero(assembly.contributors >= 2)),
            "shift_x_px": shift_x, "shift_y_px": shift_y,
        },
        "crossings": rows,
        "paths": paths,
        "legend": "An isotherm segment crossing the tile seam stays connected only where both captures independently "
                  "draw the same crossing from measured pixels and agree on the warm side; other crossings are cut. "
                  "Contours inside a single capture are unaffected. Coordinates use the anchor capture grid.",
    }
    arrays = {
        "main": slice_for_anchor(assembly.combined), "support": slice_for_anchor(assembly.fully_valid),
        "path": markers, "blocked": blocked,
    }
    return report, arrays
