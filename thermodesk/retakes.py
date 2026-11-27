"""Discrete whole-pixel re-shoot registration with ambiguous second-frame marks.

Two facade thermal frames of the same window row are typically separated by a
small whole-pixel translation.  When matching mullions by hand, a single
reference point can plausibly correspond to more than one measured pixel in the
second frame.  Every accepted correspondence must nevertheless share one
common shift, and one measured pixel in the second frame can never be assigned
to two reference marks.

This module evaluates a user-supplied set of discrete horizontal shifts only,
checks the common measured coverage of a circled wall section and records
re-shoot conclusions for previously saved spot locations.  A conclusion is only
recorded when *every* still-usable shift reads the second original frame and the
temperature differences stay on the same side of the threshold; conflicting or
unsampled evidence is reported as undetermined rather than hidden behind the
chosen first-screen overlay.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .radiometry import surface_from_frame
from .spatial import read_polygon, warp
from .values import InputError, integer, mapping, rounded, sequence, value_range


MAX_SHIFT_STEPS = 25
MAX_MARKERS = 18
MAX_CHECK_POINTS = 60
MAX_SHIFT_PX = 1024

# Shifts whose marker geometry cannot reach this residual are rejected outright.
DEFAULT_TOLERANCE_PX = 2.0


@dataclass(frozen=True)
class AmbiguousMarker:
    reference: tuple[float, float]
    candidates: tuple[tuple[int, int], ...]


def _whole_point(value, label, shape):
    coords = sequence(value, label, 2, 2)
    x = integer(coords[0], f"{label} x", 0, shape[1] - 1)
    y = integer(coords[1], f"{label} y", 0, shape[0] - 1)
    return x, y


def ambiguous_markers(payload, reference_shape, secondary_shape):
    """Parse reference marks with one or several whole-pixel second candidates."""
    records = sequence(payload, "Registration markers", 2, MAX_MARKERS)
    parsed = []
    for index, item in enumerate(records, start=1):
        item = mapping(item, "Registration marker")
        reference = item.get("reference")
        if reference is None:
            raise InputError(f"Registration marker {index} needs a reference position.")
        ref = _whole_point(reference, f"Marker {index} reference", reference_shape)
        raw_candidates = item.get("secondary_candidates")
        if raw_candidates is None:
            single = item.get("secondary")
            if single is None:
                raise InputError(f"Marker {index} needs a second position or candidate positions.")
            raw_candidates = [single]
        candidate_records = sequence(raw_candidates, f"Marker {index} candidates", 1, 4)
        candidates = tuple(
            dict.fromkeys(
                _whole_point(candidate, f"Marker {index} candidate", secondary_shape)
                for candidate in candidate_records
            )
        )
        parsed.append(AmbiguousMarker(ref, candidates))
    references = [mark.reference for mark in parsed]
    if len(set(references)) != len(references):
        raise InputError("Two reference marks occupy the same reference pixel.")
    return parsed


def shift_steps(payload):
    """The discrete horizontal whole-pixel shifts that may be tried on site."""
    raw = sequence(payload, "Shift steps (px)", 1, MAX_SHIFT_STEPS)
    steps = []
    for index, item in enumerate(raw, start=1):
        steps.append(integer(item, f"Shift step {index}", -MAX_SHIFT_PX, MAX_SHIFT_PX))
    steps = list(dict.fromkeys(steps))
    return sorted(steps)


def _assignment(markers, shift_x, tolerance):
    """Solve the shared-shift bipartite assignment for one candidate shift.

    Rows are reference marks, columns are distinct measured pixels of the
    second frame.  A mark can claim at most one pixel and one pixel cannot be
    claimed twice.  Pixels farther than the marker tolerance are forbidden.
    """
    columns = sorted({candidate for mark in markers for candidate in mark.candidates})
    column_index = {point: idx for idx, point in enumerate(columns)}
    cost = np.full((len(markers), len(columns)), 1e6, dtype=float)
    allowed = np.zeros_like(cost, dtype=bool)
    for row, mark in enumerate(markers):
        expected = (mark.reference[0] - shift_x, mark.reference[1])
        for candidate in mark.candidates:
            residual = float(np.hypot(candidate[0] - expected[0], candidate[1] - expected[1]))
            if residual <= tolerance + 1e-9:
                col = column_index[candidate]
                allowed[row, col] = True
                cost[row, col] = residual
    row_ind, col_ind = linear_sum_assignment(cost)
    if not np.all(allowed[row_ind, col_ind]):
        return None
    chosen = [None] * len(markers)
    residuals = np.zeros(len(markers))
    used = set()
    for row, col in zip(row_ind, col_ind, strict=True):
        point = columns[col]
        if point in used:
            return None
        used.add(point)
        chosen[row] = point
        residuals[row] = cost[row, col]
    return chosen, residuals, columns


def _coverage_of(reprojected, valid0, selection):
    present = selection & valid0 & np.isfinite(reprojected)
    selected_count = int(selection.sum())
    tested = int(present.sum())
    coverage = tested / selected_count if selected_count else 0.0
    return present, tested, selected_count, coverage


def _check_points(payload, reference_shape):
    records = sequence(payload, "Re-shoot check points", 1, MAX_CHECK_POINTS)
    points = []
    seen = set()
    for index, item in enumerate(records, start=1):
        if isinstance(item, dict):
            position = item.get("point", item.get("position"))
            if position is None and item.get("x") is not None:
                position = [item.get("x"), item.get("y", 0)]
            radius = item.get("radius", 0)
            label = item.get("title", f"Point {index}")
        else:
            position = item
            radius = 0
            label = f"Point {index}"
        x, y = _whole_point(position, f"Check point {index}", reference_shape)
        radius = integer(radius, f"Check point {index} radius", 0, 30)
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            raise InputError(f"Check point {index} label must be text of up to 80 characters.")
        key = (x, y, radius)
        if key in seen:
            raise InputError(f"Check point {index} duplicates another point and reading radius.")
        seen.add(key)
        points.append({"label": label.strip(), "x": x, "y": y, "radius": radius})
    return points


def _disk_values(temperature, valid, x, y, radius):
    height, width = temperature.shape
    rows = slice(max(0, y - radius), min(height, y + radius + 1))
    cols = slice(max(0, x - radius), min(width, x + radius + 1))
    y_grid, x_grid = np.ogrid[rows.start:rows.stop, cols.start:cols.stop]
    disk = (x_grid - x) ** 2 + (y_grid - y) ** 2 <= radius ** 2
    kept = valid[rows, cols] & disk & np.isfinite(temperature[rows, cols])
    return temperature[rows, cols][kept], int(kept.sum())


def _verdict(delta, threshold):
    if not np.isfinite(delta):
        return "missing"
    if delta >= threshold:
        return "warmer"
    if delta <= -threshold:
        return "colder"
    return "within"

def _retake_conclusions(check_points, options, reference, moving, threshold):
    ref_temp, ref_valid = surface_from_frame(reference)
    mov_temp, mov_valid = surface_from_frame(moving)
    conclusions = []
    for point in check_points:
        x, y, radius = point["x"], point["y"], point["radius"]
        base_values, base_count = _disk_values(ref_temp, ref_valid, x, y, radius)
        if not base_count:
            conclusions.append(
                {
                    "label": point["label"], "x": x, "y": y, "radius_px": radius,
                    "reference_median_c": None, "conclusion": "undetermined",
                    "reason": "The reference capture has no valid sample inside this reading radius.",
                    "readings": [],
                }
            )
            continue
        reference_median = float(np.median(base_values))
        readings = []
        verdicts = []
        missing_shifts = []
        for option in options:
            shift = option["shift_x"]
            sx, sy = x - shift, y
            if not (0 <= sx < moving.shape[1] and 0 <= sy < moving.shape[0]):
                second_median = np.nan
                sample_count = 0
            else:
                values, sample_count = _disk_values(mov_temp, mov_valid, sx, sy, radius)
                second_median = float(np.median(values)) if sample_count else np.nan
            delta = second_median - reference_median if sample_count else np.nan
            verdict = _verdict(delta, threshold) if sample_count else "missing"
            readings.append(
                {
                    "shift_x": shift, "second_x": sx if sample_count else None,
                    "second_y": sy if sample_count else None,
                    "second_median_c": rounded(second_median), "sample_pixels": sample_count,
                    "difference_c": rounded(delta), "verdict": verdict,
                }
            )
            if verdict == "missing":
                missing_shifts.append(shift)
            else:
                verdicts.append(verdict)
        if missing_shifts:
            conclusion = "undetermined"
            reason = (
                "No re-shoot conclusion: the second original frame is missing a sample "
                f"for shift(s) {', '.join(map(str, missing_shifts))} px."
            )
        elif len(set(verdicts)) == 1:
            only = verdicts[0]
            conclusion = {"warmer": "exceeded_warmer", "colder": "exceeded_colder", "within": "within_limit"}[only]
            reason = {
                "exceeded_warmer": f"Every usable shift reads at least {threshold:g} °C warmer than the reference.",
                "exceeded_colder": f"Every usable shift reads at least {threshold:g} °C colder than the reference.",
                "within_limit": f"Every usable shift stays within the ±{threshold:g} °C threshold.",
            }[conclusion]
        else:
            conclusion = "undetermined"
            reason = "No re-shoot conclusion: the usable shifts disagree about the threshold side."
        conclusions.append(
            {
                "label": point["label"], "x": x, "y": y, "radius_px": radius,
                "reference_median_c": rounded(reference_median),
                "conclusion": conclusion, "reason": reason, "readings": readings,
            }
        )
    return conclusions


def discrete_registration(reference, moving, params):
    """Evaluate every allowed whole-pixel shift and return the usable ones."""
    markers = ambiguous_markers(
        params.get("markers"), reference.shape, moving.shape
    )
    steps = shift_steps(params.get("shift_steps"))
    tolerance = value_range(
        params.get("marker_tolerance_px", DEFAULT_TOLERANCE_PX), "Marker tolerance (px)", 0.0, 30.0
    )
    required_cover = value_range(
        params.get("minimum_cover", 0.55), "Required paired coverage", 0.05, 1.0
    )
    support_limit = value_range(
        params.get("support_limit", 0.98), "Warp interpolation support", 0.5, 1.0
    )
    threshold = value_range(params.get("delta_c", 0.8), "Difference threshold", 0.05, 140.0)
    boundary, selection = read_polygon(params.get("points"), reference.shape)
    if int(selection.sum()) == 0:
        raise InputError("Circle the wall section to check so its common measured coverage can be tested.")

    ref_temp, ref_valid = surface_from_frame(reference)
    mov_temp, mov_valid = surface_from_frame(moving)
    selected_count = int(selection.sum())

    options = []
    rejected = []
    for shift_x in steps:
        matrix = np.eye(3)
        matrix[0, 2] = float(shift_x)
        assignment = _assignment(markers, shift_x, tolerance)
        if assignment is None:
            rejected.append(
                {"shift_x": shift_x, "eligible": False,
                 "reason": "No shared-shift pairing fits every mark without reusing a second-frame pixel."}
            )
            continue
        chosen, residuals, _ = assignment
        reprojected, _ = warp(mov_temp, mov_valid, matrix, reference.shape, support_limit)
        present, tested, _, coverage = _coverage_of(reprojected, ref_valid, selection)
        rms = float(np.sqrt(np.mean(residuals ** 2)))
        cover_ok = coverage >= required_cover and tested >= 4
        fit_markers = []
        for mark, point, residual in zip(markers, chosen, residuals, strict=True):
            fit_markers.append(
                {
                    "reference": list(mark.reference), "second": list(point),
                    "projected": [point[0] + shift_x, point[1]],
                    "residual_px": rounded(residual), "usable": True,
                }
            )
        record = {
            "shift_x": shift_x, "eligible": cover_ok,
            "marker_rms_px": rounded(rms), "marker_max_px": rounded(float(residuals.max())),
            "inliers": len(markers), "matched_pixels": tested,
            "selected_pixels": selected_count, "coverage": rounded(coverage, 5),
            "matrix": matrix.tolist(), "fit_markers": fit_markers,
            "reprojected": reprojected, "present": present,
        }
        if cover_ok:
            options.append(record)
        else:
            rejected.append(
                {
                    "shift_x": shift_x, "eligible": False,
                    "marker_rms_px": record["marker_rms_px"], "coverage": record["coverage"],
                    "matched_pixels": tested, "selected_pixels": selected_count,
                    "reason": "The circled wall section does not reach the required common measured coverage.",
                }
            )

    if not options:
        details = "; ".join(f"{item['shift_x']} px: {item['reason']}" for item in rejected)
        raise InputError("No discrete shift satisfies both the marker pairing and wall coverage. " + details)

    best_fit = min(item["marker_rms_px"] for item in options)
    best_cover = max(item["coverage"] for item in options)
    for item in options:
        tradeoffs = []
        if item["marker_rms_px"] > best_fit:
            tradeoffs.append(
                f"marker fit is {item['marker_rms_px']:g} px RMS versus the best {best_fit:g} px"
            )
        if item["coverage"] < best_cover:
            tradeoffs.append(
                f"wall coverage is {item['coverage'] * 100:.1f}% versus the best {best_cover * 100:.1f}%"
            )
        item["tradeoff"] = "Best available marker fit and wall coverage." if not tradeoffs else "; ".join(tradeoffs)

    requested = params.get("primary_shift")
    if requested is not None:
        primary_shift = integer(requested, "First-screen shift", -MAX_SHIFT_PX, MAX_SHIFT_PX)
        if not any(item["shift_x"] == primary_shift for item in options):
            raise InputError("The chosen first-screen shift is not among the still-usable shift options.")
    else:
        primary_shift = sorted(options, key=lambda item: (item["marker_rms_px"], -item["coverage"], abs(item["shift_x"])))[0][
            "shift_x"
        ]

    check_payload = params.get("check_points")
    check_points = _check_points(check_payload, reference.shape) if check_payload else []
    public_options = [
        {key: value for key, value in item.items() if key not in ("reprojected", "present")}
        for item in options
    ]
    retake = (
        _retake_conclusions(check_points, public_options, reference, moving, threshold)
        if check_points else []
    )

    primary = next(item for item in options if item["shift_x"] == primary_shift)
    primary_reprojected = primary["reprojected"]
    primary_present = primary["present"]
    statistics = {
        "model": "translation", "shift_mode": "discrete_whole_pixel",
        "shift_steps_px": steps, "usable_shifts_px": [item["shift_x"] for item in options],
        "primary_shift_px": primary_shift, "marker_count": len(markers),
        "primary_marker_rms_px": primary["marker_rms_px"],
        "primary_coverage": primary["coverage"],
        "primary_matched_pixels": primary["matched_pixels"],
        "wall_selected_pixels": selected_count, "required_coverage": required_cover,
        "difference_threshold_c": threshold,
        "best_marker_rms_px": best_fit, "best_coverage": best_cover,
        "retake_points": len(retake),
        "undetermined_points": sum(1 for item in retake if item["conclusion"] == "undetermined"),
    }
    report = {
        "title": "Discrete re-shoot registration",
        "statistics": statistics,
        "shift_options": public_options,
        "rejected_shifts": rejected,
        "retake_conclusions": retake,
        "matrix": primary["matrix"],
        "fit_markers": primary["fit_markers"],
        "annotation": boundary.tolist(),
        "legend": (
            "Each usable shift pairs every mark with one second-frame pixel under one common whole-pixel "
            "translation. The primary shift drives the first-screen overlay; every other usable shift is retained."
        ),
    }
    arrays = {
        "main": primary_reprojected,
        "support": primary_present,
        "reference": ref_temp,
        "selection": selection,
    }
    return report, arrays


def uses_discrete_shifts(params):
    """True only when a request explicitly supplies discrete shift steps."""
    if not isinstance(params, dict):
        return False
    steps = params.get("shift_steps")
    return isinstance(steps, (list, tuple)) and len(steps) > 0
