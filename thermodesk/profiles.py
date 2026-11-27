"""Cross-section thermometry along an ordered wall trace."""

import numpy as np

from .radiometry import surface_from_frame
from .spatial import along_line, image_points, sample
from .values import InputError, finite_list, rounded, value_range


def _contiguous(mask):
    padded = np.concatenate([[False], mask, [False]])
    jumps = np.diff(padded.astype(int))
    return zip(np.flatnonzero(jumps > 0), np.flatnonzero(jumps < 0), strict=True)


def band_profile(temperatures, valid, pixels, tangents, half_band_px, support_limit):
    if half_band_px <= 0.01:
        values, support = sample(temperatures, valid, pixels, support_limit)
        return values, support, np.isfinite(values).astype(float), np.full(values.shape, np.nan)
    side_count = min(int(np.ceil(half_band_px)) + 1, 32)
    distances = np.linspace(-half_band_px, half_band_px, 2 * side_count + 1)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    coordinates = pixels[:, None, :] + normals[:, None, :] * distances[None, :, None]
    values, support = sample(temperatures, valid, coordinates, support_limit)
    finite = np.isfinite(values)
    coverage = np.count_nonzero(finite, axis=1) / len(distances)
    weighted = np.where(finite, support, 0.0)
    denominator = weighted.sum(axis=1)
    avg = np.divide(
        np.where(finite, values * weighted, 0).sum(axis=1),
        denominator,
        out=np.full(coverage.shape, np.nan),
        where=denominator > 0,
    )
    standard = np.sqrt(np.divide(
        np.where(finite, (values - avg[:, None]) ** 2 * weighted, 0).sum(axis=1),
        denominator,
        out=np.full(coverage.shape, np.nan),
        where=denominator > 0,
    ))
    return np.where(coverage >= support_limit, avg, np.nan), support.mean(axis=1), coverage, standard


def _edges(temperatures, distances, keep, min_gradient):
    results = []
    for lo, hi in _contiguous(keep):
        if hi - lo < 3:
            continue
        derivative = np.gradient(temperatures[lo:hi], distances[lo:hi])
        new_points = np.argsort(-np.abs(derivative), kind="stable")
        selected = set()
        for idx in new_points:
            gradient = derivative[idx]
            if abs(gradient) < min_gradient:
                break
            if any(abs(idx - other) < 3 for other in selected):
                continue
            selected.add(int(idx))
            results.append(
                {
                    "distance_mm": rounded(distances[lo + idx], 2),
                    "gradient_c_per_m": rounded(gradient * 1000, 2),
                    "temperature_c": rounded(temperatures[lo + idx]),
                    "direction": "warming" if gradient > 0 else "cooling",
                }
            )
            if len(selected) == 6:
                break
    return sorted(results, key=lambda row: -abs(row["gradient_c_per_m"]))[:10]


def trace_profile(frame, params):
    height, width = frame.shape
    suggested = [[width * 0.15, height * 0.4], [width * 0.85, height * 0.4]]
    verts = image_points(params.get("points") or suggested, frame.shape, "Trace points", 2, 24)
    scale = frame.metadata.mm_per_pixel
    pitch_mm = value_range(params.get("pitch_mm", scale), "Profile spacing (mm)", 0.1, 1000)
    half_width_mm = value_range(params.get("half_width_mm", 0), "Profile half-width (mm)", 0, 1000)
    required = value_range(params.get("support_limit", 0.98), "Profile support limit", 0.5, 1.0)
    edge_detect = value_range(params.get("gradient_c_per_m", 4), "Edge gradient threshold", 0, 2000)
    data, valid = surface_from_frame(frame)
    trajectory = along_line(verts, pitch_mm / scale, scale)
    temp, support, coverage, spread = band_profile(
        data, valid, trajectory.pixels, trajectory.tangents, half_width_mm / scale, required
    )
    keep = np.isfinite(temp)
    if not np.any(keep):
        minimum = maximum = mean = None
    else:
        minimum = rounded(temp[keep].min())
        maximum = rounded(temp[keep].max())
        mean = rounded(np.mean(temp[keep]))
    distances = trajectory.distances
    weak = []
    for start, end in _contiguous(~keep):
        weak.append({"start_mm": rounded(distances[start]), "end_mm": rounded(distances[end - 1]), "samples": int(end - start)})
    report = {
        "title": "Trace temperature profile",
        "statistics": {
            "length_mm": rounded(trajectory.length),
            "usable_samples": int(keep.sum()),
            "samples": int(len(keep)),
            "minimum_c": minimum,
            "maximum_c": maximum,
            "mean_c": mean,
            "meets_support": bool(np.mean(keep) >= required),
        },
        "annotation": verts.tolist(),
        "profile": {
            "distance_mm": finite_list(distances),
            "surface_c": finite_list(temp),
            "valid_support": finite_list(support),
            "strip_coverage": finite_list(coverage),
            "spread_c": finite_list(spread),
            "segment_index": trajectory.segment.tolist(),
            "x": finite_list(trajectory.pixels[:, 0]),
            "y": finite_list(trajectory.pixels[:, 1]),
        },
        "gradient_events": _edges(temp, distances, keep, edge_detect / 1000),
        "unsupported_spans": weak,
        "legend": "Distances follow the drawn polyline.",
    }
    return report, {"main": data, "support": valid}


def marker_cross_section(frame, params):
    params = dict(params)
    centres = image_points(params.get("markers"), frame.shape, "Cross-section markers", 2, 2)
    axis = centres[1] - centres[0]
    magnitude = np.linalg.norm(axis)
    if magnitude < 1:
        raise InputError("The cross-section markers must be separated by at least one pixel.")
    unit = axis / magnitude
    perpendicular = np.array([-unit[1], unit[0]])
    span = value_range(params.get("span_mm", 60), "Cross-section span (mm)", 1, 2000)
    shift = perpendicular * span / (2 * frame.metadata.mm_per_pixel)
    centre = centres.mean(axis=0)
    params["points"] = [list(centre - shift), list(centre + shift)]
    report, arrays = trace_profile(frame, params)
    report["title"] = "Perpendicular cross-section"
    report["markers"] = centres.tolist()
    return report, arrays
