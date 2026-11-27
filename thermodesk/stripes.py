"""Detector-line bias checks based on nearby radiometric support."""

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .radiometry import robust_location, surface_from_frame
from .spatial import read_polygon
from .values import InputError, integer, member, rounded, value_range


def _nanmedian(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _oriented(data, valid, selected, axis):
    if axis == "columns":
        return data.T, valid.T, selected.T
    return data, valid, selected


def _baseline(strip, overlap, reach):
    width = 2 * reach + 1
    first = gaussian_filter1d(np.where(overlap, strip, 0), reach / 2, axis=0, mode="nearest", truncate=2)
    second = gaussian_filter1d(overlap.astype(float), reach / 2, axis=0, mode="nearest", truncate=2)
    smoothed = np.divide(first, second, out=np.zeros_like(first), where=second > 0.2)
    supported = second > 0.2
    local = median_filter(smoothed, size=(width, 1), mode="nearest")
    return local, supported


def line_offsets(data, valid, selected, radius, minimum_rows, average_floor):
    patch = valid & selected
    if np.count_nonzero(patch) < 8:
        raise InputError("Select a reference area with sufficient valid pixels.")
    background, support = _baseline(data, valid, radius)
    residual = np.where(patch & support, data - background, np.nan)
    line = _nanmedian(residual, axis=1)
    line_dispersion = 1.4826 * _nanmedian(np.abs(residual - line[:, None]), axis=1)
    sizes = (patch & support).sum(axis=1)
    reliable = np.isfinite(line) & (sizes >= minimum_rows) & (line_dispersion <= average_floor)
    if not np.any(reliable):
        raise InputError("No detector line has consistent enough reference samples.")
    center = np.median(line[reliable])
    shifted = np.where(reliable, line - center, 0.0)
    return shifted, reliable, sizes, line_dispersion


def band_diagnosis(frame, params):
    points, selection = read_polygon(params.get("points"), frame.shape)
    axis = member(params.get("axis", "rows"), ("rows", "columns"), "Detector axis")
    base, valid = surface_from_frame(frame)
    data, keep, selected = _oriented(base, valid, selection, axis)
    reach = integer(params.get("radius", 5), "Background radius", 2, 18)
    min_supported = integer(params.get("minimum_samples", 12), "Samples per line", 4, max(4, data.shape[1]))
    deviation = value_range(params.get("max_dispersion", 0.65), "Maximum within-line dispersion", 0.05, 10)
    threshold = value_range(params.get("minimum_c", 0.42), "Minimum line deviation", 0.05, 10)
    shift, reliable, size, scatter = line_offsets(np.nan_to_num(data), keep, selected, reach, min_supported, deviation)
    correction = np.where(reliable & (np.abs(shift) >= threshold), shift, 0)
    active = np.flatnonzero(correction)
    output = np.where(keep, data - correction[:, None], np.nan)
    highlights = keep & (correction[:, None] != 0)
    rows = []
    for n in range(len(shift)):
        if reliable[n] or size[n]:
            rows.append(
                {
                    "line": n,
                    "reference_samples": int(size[n]),
                    "eligible": bool(reliable[n]),
                    "proposed_c": rounded(shift[n]),
                    "applied_c": rounded(correction[n]),
                    "dispersion_c": rounded(scatter[n]),
                }
            )
    if axis == "columns":
        output, highlights = output.T, highlights.T
    centre, spread = robust_location(shift[reliable])
    return {
        "title": "Detector stripe review",
        "statistics": {
            "eligible_lines": int(reliable.sum()),
            "flagged_lines": int(len(active)),
            "baseline_c": rounded(centre),
            "between_line_spread_c": rounded(spread),
            "flagged_area_pixels": int(highlights.sum()),
        },
        "axis": axis,
        "annotation": points.tolist(),
        "lines": rows,
        "legend": "A line is changed only when its reference support is consistent within the field limit.",
    }, {"main": output, "support": valid, "selection": selection, "correction": highlights, "original": base}


def blocked_detector(frame, params):
    points, selection = read_polygon(params.get("points"), frame.shape)
    min_missing = value_range(params.get("missing_fraction", 0.7), "Missing fraction threshold", 0.2, 1)
    coverage = frame.valid & selection
    report = {}
    selections = {}
    for name, axis in (("horizontal", 1), ("vertical", 0)):
        measurement = coverage.sum(axis=axis)
        total = selection.sum(axis=axis)
        ratio = np.divide(measurement, total, out=np.ones_like(total, dtype=float), where=total > 0)
        blocked = (1 - ratio >= min_missing) & (total > 0)
        indices = np.flatnonzero(blocked)
        report[name] = [
            {"line": int(k), "valid_pixels": int(measurement[k]), "potential_pixels": int(total[k]), "coverage": rounded(ratio[k])}
            for k in indices
        ]
        selections[name] = blocked[:, None] if axis == 1 else blocked[None, :]
    mask = selection & (selections["horizontal"] | selections["vertical"])
    return {
        "title": "Missing detector coverage",
        "statistics": {
            "selected_pixels": int(selection.sum()),
            "valid_pixels": int(coverage.sum()),
            "blocked_rows": len(report["horizontal"]),
            "blocked_columns": len(report["vertical"]),
        },
        "lines": report,
        "annotation": points.tolist(),
    }, {"main": frame.apparent, "support": frame.valid, "selection": selection, "blocked": mask}
