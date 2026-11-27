"""Trace cold thermal bridges independently of the wall's broad gradient."""

from collections import defaultdict, deque
import heapq
from math import hypot

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter, gaussian_filter1d, label

from .radiometry import surface_from_frame
from .regions import square_metres
from .spatial import compass_angle, read_polygon
from .values import InputError, integer, rounded, value_range


def local_warm_reference(temperature, valid, radius):
    weighted = gaussian_filter(np.where(valid, temperature, 0.0), radius, mode="constant", cval=0)
    weight = gaussian_filter(valid.astype(float), radius, mode="constant", cval=0)
    centre = np.divide(weighted, weight, out=np.zeros_like(weight), where=weight > 0.4)
    return centre, weight > 0.4


def cross_components(evidence, cold, min_pixels):
    structure = np.ones((3, 3), dtype=bool)
    closed = binary_closing(cold, structure=structure, border_value=0) & evidence
    labels, num = label(cold | closed, structure=structure)
    counts = np.bincount(labels.ravel(), minlength=num + 1)
    count = 0
    ids = []
    order = np.argsort(-counts, kind="stable")
    for key in order:
        if key > 0 and counts[key] >= min_pixels:
            count += 1
            if len(ids) < 24:
                ids.append(int(key))
    return labels, ids, count


def median_width(image_points, axis, mm_per_px):
    normal = np.array([-axis[1], axis[0]])
    axial_pos = image_points @ axis
    normal_pos = image_points @ normal
    stations = np.floor(axial_pos - axial_pos.min()).astype(int)
    width = []
    for item in np.unique(stations):
        local = normal_pos[stations == item]
        width.append(float(np.max(local) - np.min(local) + 1))
    return float(np.median(width) * mm_per_px)


def _principal_direction(positions, weights):
    centre = np.average(positions, axis=0, weights=weights)
    centred = positions - centre
    cov = (centred.T * weights) @ centred / weights.sum()
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    major = eigenvectors[:, -1]
    if major[1] < 0:
        major = -major
    ratio = np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1e-6))
    return centre, major, ratio


def read_bridges(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    temps, valid = surface_from_frame(frame)
    radius = value_range(params.get("background_radius_px", 10.0), "Wall background radius", 2, 64)
    min_depth = value_range(params.get("threshold_c", 1.4), "Minimum cold depression", 0.1, 25)
    min_pixels = integer(params.get("minimum_area", 15), "Minimum bridge pixels", 3, 15000)
    min_linear = value_range(params.get("linearity", 1.5), "Minimum length-to-width ratio", 1, 20)
    model, model_support = local_warm_reference(temps, valid, radius)
    measured = selected & valid & model_support
    anomaly = np.where(measured, model - temps, np.nan)
    candidate = measured & (anomaly > min_depth)
    identities, ids, component_count = cross_components(measured, candidate, min_pixels)
    report = []
    highlight = np.zeros(temps.shape, dtype=bool)
    kept = np.zeros(temps.shape, dtype=np.int16)
    mm_per_px = frame.metadata.mm_per_pixel
    for identity in ids:
        component = candidate & (identities == identity)
        ys, xs = np.nonzero(component)
        if len(xs) < min_pixels:
            continue
        positions = np.column_stack([xs, ys])
        values = anomaly[component]
        centre, main_axis, linearity = _principal_direction(positions, values)
        if linearity < min_linear:
            continue
        axial = (positions - centre) @ main_axis
        endpoints = np.vstack([centre + axial.min() * main_axis, centre + axial.max() * main_axis])
        width_mm = median_width(positions, main_axis, mm_per_px)
        length_mm = (axial.max() - axial.min() + 1) * mm_per_px
        key = len(report) + 1
        kept[component] = key
        highlight |= component
        report.append(
            {
                "bridge": key,
                "pixels": int(component.sum()),
                "length_mm": rounded(length_mm, 2),
                "width_mm": rounded(width_mm, 2),
                "azimuth_deg": rounded(compass_angle(*main_axis) % 180, 2),
                "median_depression_c": rounded(np.median(values)),
                "centre": centre.tolist(),
                "endpoints": endpoints.tolist(),
                "area_m2": rounded(square_metres(len(xs), mm_per_px), 6),
            }
        )
    return {
        "title": "Cold bridge tracing",
        "annotation": vertices.tolist(),
        "statistics": {
            "measured_pixels": int(measured.sum()),
            "candidate_components": component_count,
            "reported_bridges": len(report),
            "threshold_c": min_depth,
        },
        "bridges": report,
        "legend": "Positive values are colder than the surrounding thermal background.",
    }, {"main": anomaly, "support": measured, "bridges": highlight, "labels": kept, "local_background": model}


def discrete_topology(weights, threshold):
    """Return connected active pixels and the total number of incident neighbours."""
    active = weights >= threshold
    neighbours = np.zeros(active.shape, dtype=np.int8)
    padded = np.pad(active, 1, constant_values=False)
    height, width = active.shape
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) != (1, 1):
                neighbours += padded[dy : dy + height, dx : dx + width]
    return active, neighbours


def preferred_path(weights, active, start, finish):
    height, width = active.shape
    TODO = [(0.0, start)]
    cost = {start: 0.0}
    parents = {}
    steps = [(dx, dy, hypot(dx, dy)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy]
    while TODO:
        current, (x, y) = heapq.heappop(TODO)
        if current > cost[(x, y)]:
            continue
        if (x, y) == finish:
            nodes = [(x, y)]
            while nodes[-1] in parents:
                nodes.append(parents[nodes[-1]])
            return nodes[::-1]
        for dx, dy, length in steps:
            u, v = x + dx, y + dy
            if not (0 <= u < width and 0 <= v < height and active[v, u]):
                continue
            if dx and dy and not (active[y, u] or active[v, x]):
                continue
            adjusted = current + length / max(0.2, (weights[y, x] + weights[v, u]) / 2)
            if adjusted >= cost.get((u, v), float("inf")):
                continue
            parents[(u, v)] = (x, y)
            cost[(u, v)] = adjusted
            heapq.heappush(TODO, (adjusted, (u, v)))
    return []


def trace_between_markers(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    radius = value_range(params.get("background_radius_px", 7.0), "Wall background radius", 1, 30)
    threshold = value_range(params.get("threshold_c", 0.45), "Minimum cold depression", 0.05, 10)
    data, valid = surface_from_frame(frame)
    base, base_supported = local_warm_reference(data, valid, radius)
    measured = valid & base_supported & selected
    residual = np.where(measured, base - data, 0)
    active, incident = discrete_topology(residual, threshold)
    if active.sum() > 40000:
        raise InputError("Narrow the search region or increase the required depression.")
    pins = params.get("markers")
    if not pins or len(pins) != 2:
        raise InputError("Set exactly two endpoints in the selected patch.")
    marked = []
    for i, (x, y) in enumerate(pins, 1):
        px = integer(x, f"Endpoint {i} x", 0, frame.shape[1] - 1)
        py = integer(y, f"Endpoint {i} y", 0, frame.shape[0] - 1)
        if not active[py, px]:
            raise InputError("Both endpoints must lie on supported cold pixels.")
        marked.append((px, py))
    trail = preferred_path(residual, active, *marked)
    output = np.zeros(frame.shape, dtype=bool)
    if trail:
        columns, rows = np.asarray(trail).T
        output[rows, columns] = True
    points = np.asarray(trail).reshape(-1, 2)
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum() * frame.metadata.mm_per_pixel)
    return {
        "title": "Continuous cold path",
        "annotation": vertices.tolist(),
        "statistics": {
            "length_mm": rounded(length),
            "path_pixels": len(points),
            "connected": bool(trail),
            "branch_pixels": int(np.count_nonzero(output & (incident >= 4))),
            "average_depression_c": rounded(np.mean(residual[output])) if trail else None,
        },
        "geometry": points.tolist(),
    }, {"main": np.where(measured, residual, np.nan), "support": measured, "path": output}
