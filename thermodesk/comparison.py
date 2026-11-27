"""Spatial registration, residual checks and paired thermal statistics."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .radiometry import robust_location, surface_from_frame
from .retakes import discrete_registration, uses_discrete_shifts
from .spatial import apply_transform, image_points, polygon_area, read_polygon, warp
from .values import InputError, mapping, rounded, sequence, value_range


@dataclass(frozen=True)
class Registration:
    matrix: np.ndarray
    inliers: np.ndarray
    residuals: np.ndarray
    model: str
    design_condition: float


def _model_and_count(mode):
    if mode == "translation":
        return mode, 1
    if mode == "rigid":
        return mode, 2
    if mode == "affine":
        return mode, 3
    raise InputError("Choose translation, rigid or affine registration.")


def markers(payload, reference_shape, secondary_shape, minimum):
    records = sequence(payload, "Registration markers", minimum, 18)
    ordered = [mapping(item, "Registration marker") for item in records]
    reference = image_points([mark.get("reference") for mark in ordered], reference_shape, "Reference position", minimum, 18)
    secondary = image_points([mark.get("secondary") for mark in ordered], secondary_shape, "Second position", minimum, 18)
    return reference, secondary


def _normalize(points):
    mean = points.mean(axis=0)
    distances = np.linalg.norm(points - mean, axis=1)
    scale = np.sqrt(2) / max(float(np.mean(distances)), 1e-8)
    matrix = np.array([[scale, 0, -scale * mean[0]], [0, scale, -scale * mean[1]], [0, 0, 1]])
    return apply_transform(points, matrix), matrix


def fit_transform(reference, second, model):
    transform = np.eye(3)
    if model == "translation":
        transform[:2, 2] = np.mean(reference - second, axis=0)
        return transform, 1.0
    if model == "rigid":
        reference_centre = reference.mean(axis=0)
        source_centre = second.mean(axis=0)
        a = reference - reference_centre
        b = second - source_centre
        if np.linalg.norm(a) < 0.5 or np.linalg.norm(b) < 0.5:
            raise InputError("Rigid markers must be separated in both frames.")
        covariance = b.T @ a
        u, s, vh = np.linalg.svd(covariance)
        reflection = np.eye(2)
        reflection[1, 1] = np.linalg.det(vh.T @ u.T)
        rotation = vh.T @ reflection @ u.T
        transform[:2, :2] = rotation
        transform[:2, 2] = reference_centre - rotation @ source_centre
        return transform, 1.0 if s[0] > 0 else float("inf")
    source_norm, source_matrix = _normalize(second)
    ref_norm, ref_matrix = _normalize(reference)
    system = np.column_stack([source_norm, np.ones(len(second))])
    coeff, _, rank, sigma = np.linalg.lstsq(system, ref_norm, rcond=None)
    condition = float(sigma[0] / max(sigma[-1], 1e-15))
    if rank < 3 or condition > 10000:
        raise InputError("Affine markers cannot all be on the same line.")
    transform[:2, :] = coeff.T
    transform = np.linalg.inv(ref_matrix) @ transform @ source_matrix
    linear = transform[:2, :2]
    if not 0.01 <= np.linalg.det(linear) <= 100 or np.linalg.cond(linear) > 35:
        raise InputError("The markers imply a flipped or impractically stretched frame.")
    return transform, condition


def fit_robust(reference, source, model, tolerance):
    _, minimum = _model_and_count(model)
    count = len(reference)
    indices = np.arange(count)
    candidates = [indices]
    if count > minimum:
        candidates.extend(np.array(take) for take in combinations(indices, minimum))
    winner = None
    score = None
    for subset in candidates:
        try:
            matrix, _ = fit_transform(reference[subset], source[subset], model)
        except InputError:
            continue
        error = np.linalg.norm(apply_transform(source, matrix) - reference, axis=1)
        keep = error <= tolerance
        total = int(np.count_nonzero(keep))
        if total < minimum:
            continue
        rank = (-total, float(np.sum(np.minimum(error, tolerance) ** 2)))
        if score is None or rank < score:
            winner = keep
            score = rank
    if winner is None:
        raise InputError("There are no geometrically consistent marks within the tolerance.")
    matrix, condition = fit_transform(reference[winner], source[winner], model)
    error = np.linalg.norm(apply_transform(source, matrix) - reference, axis=1)
    keep = error <= tolerance
    if int(keep.sum()) < minimum:
        raise InputError("One or more usable markers moved out of tolerance during the fit.")
    return Registration(matrix, keep, error, model, condition)


def fit_registration(ref_frame, moving_frame, params):
    method, minimum = _model_and_count(params.get("model", "translation"))
    tolerance = value_range(params.get("marker_tolerance_px", 2.0), "Marker tolerance (px)", 0.1, 30)
    request = params.get("markers")
    if request is None and method == "translation":
        shift_x = value_range(params.get("shift_x", 0), "Horizontal translation", -1000, 1000)
        shift_y = value_range(params.get("shift_y", 0), "Vertical translation", -1000, 1000)
        matrix = np.eye(3)
        matrix[:2, 2] = shift_x, shift_y
        info = {"markers": [], "model": method, "rms_px": None, "inliers": 0, "design_condition": 1.0}
        return matrix, info
    reference, secondary = markers(request, ref_frame.shape, moving_frame.shape, minimum)
    registration = fit_robust(reference, secondary, method, tolerance)
    joined = []
    projected = apply_transform(secondary, registration.matrix)
    for ref, mov, mapped, error, inside in zip(
        reference, secondary, projected, registration.residuals, registration.inliers, strict=True
    ):
        joined.append(
            {
                "reference": ref.tolist(),
                "second": mov.tolist(),
                "projected": mapped.tolist(),
                "residual_px": rounded(error),
                "usable": bool(inside),
            }
        )
    errors = registration.residuals[registration.inliers]
    summary = {
        "model": method,
        "rms_px": rounded(np.sqrt(np.mean(errors ** 2))),
        "inliers": int(registration.inliers.sum()),
        "design_condition": rounded(registration.design_condition, 2),
        "markers": joined,
    }
    return registration.matrix, summary


def _corners(shape):
    h, w = shape
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def registration_report(reference, moving, params):
    if uses_discrete_shifts(params):
        return discrete_registration(reference, moving, params)
    matrix, registration = fit_registration(reference, moving, params)
    temp0, valid0 = surface_from_frame(reference)
    temp1, valid1 = surface_from_frame(moving)
    support = value_range(params.get("support_limit", 0.98), "Warp interpolation support", 0.5, 1)
    reprojected, weight = warp(temp1, valid1, matrix, reference.shape, support)
    valid_overlay = np.isfinite(reprojected) & valid0
    registration["shared_pixels"] = int(valid_overlay.sum())
    registration["reference_valid_pixels"] = int(valid0.sum())
    registration["reference_cover_pct"] = rounded(valid_overlay.sum() * 100 / max(1, valid0.sum()))
    old = _corners(moving.shape)
    new = apply_transform(old, matrix)
    registration["map_scale_area"] = rounded(polygon_area(new) / polygon_area(old))
    registration["determinant"] = rounded(np.linalg.det(matrix[:2, :2]), 5)
    return {
        "title": "Image registration",
        "statistics": {k: v for k, v in registration.items() if k != "markers"},
        "fit_markers": registration["markers"],
        "matrix": matrix.tolist(),
        "annotation": new.tolist(),
        "legend": "Positive horizontal and vertical shifts move the second frame right and down in the reference grid.",
    }, {"main": reprojected, "support": valid_overlay, "reference": temp0, "weights": weight}


def _discrete_primary(params):
    """Return the chosen whole-pixel translation when a discrete run is reused."""
    if not (isinstance(params, dict) and params.get("shift_options") is not None):
        return None
    primary = params.get("primary_shift")
    if primary is None:
        raise InputError("Reuse a saved discrete registration to obtain its first-screen shift.")
    primary = int(primary)
    for option in params["shift_options"]:
        if option.get("shift_x") == primary:
            matrix = np.eye(3)
            matrix[0, 2] = float(primary)
            return matrix
    raise InputError("The first-screen shift is not among the retained usable shifts.")


def paired_difference(reference, moving, params):
    discrete_matrix = _discrete_primary(params)
    if discrete_matrix is not None:
        matrix = discrete_matrix
        registration = {"inliers": None, "rms_px": None, "markers": []}
    else:
        matrix, registration = fit_registration(reference, moving, params)
    bounds, selected = read_polygon(params.get("points"), reference.shape)
    sample0, valid0 = surface_from_frame(reference)
    sample1, valid1 = surface_from_frame(moving)
    reprojected, actual_support = warp(sample1, valid1, matrix, reference.shape)
    present = selected & valid0 & np.isfinite(reprojected)
    delta = np.where(present, reprojected - sample0, np.nan)
    required = value_range(params.get("minimum_cover", 0.55), "Required paired coverage", 0.05, 1)
    threshold = value_range(params.get("delta_c", 0.8), "Difference threshold", 0.05, 140)
    warm = present & (delta >= threshold)
    cold = present & (delta <= -threshold)
    tested = int(present.sum())
    selected_count = int(selected.sum())
    if selected_count == 0:
        raise InputError("The comparison region contains no pixel centres.")
    coverage = tested / selected_count
    median, spread = robust_location(delta[present]) if tested else (np.nan, np.nan)
    suitable = coverage >= required and tested >= 4
    message = "The compared samples meet the coverage threshold." if suitable else "Too few matching measured samples in the drawn area."
    return {
        "title": "Paired temperature difference",
        "statistics": {
            "median_difference_c": rounded(median),
            "robust_spread_c": rounded(spread),
            "selected_pixels": selected_count,
            "matched_pixels": tested,
            "positive_pixels": int(warm.sum()),
            "negative_pixels": int(cold.sum()),
            "coverage": rounded(coverage, 5),
            "marker_inliers": registration["inliers"],
            "marker_residual_px": registration["rms_px"],
        },
        "matrix": matrix.tolist(),
        "fit_markers": registration["markers"],
        "annotation": bounds.tolist(),
        "decision": {"usable": bool(suitable), "reason": message},
        "legend": "Positive difference means the registered second capture is warmer.",
    }, {
        "main": delta, "support": present, "reference": sample0, "moving": reprojected,
        "selection": selected, "warm": warm, "cold": cold, "warp_support": actual_support,
    }


def overlay_payload(reference, moving, params):
    discrete_matrix = _discrete_primary(params)
    if discrete_matrix is not None:
        transform = discrete_matrix
        info = {"markers": []}
    else:
        transform, info = fit_registration(reference, moving, params)
    primary, primary_valid = surface_from_frame(reference)
    temp, temp_valid = surface_from_frame(moving)
    registered, _ = warp(temp, temp_valid, transform, reference.shape)
    supported = np.isfinite(registered)
    weight = value_range(params.get("weight", 0.5), "Second image opacity", 0, 1)
    mixture = np.where(
        primary_valid & supported, (1 - weight) * primary + weight * registered, np.where(primary_valid, primary, registered)
    )
    return {
        "title": "Thermal frame overlay",
        "matrix": transform.tolist(),
        "fit_markers": info["markers"],
        "statistics": {
            "reference_only_pixels": int(np.count_nonzero(primary_valid & ~supported)),
            "second_only_pixels": int(np.count_nonzero(supported & ~primary_valid)),
            "common_pixels": int(np.count_nonzero(supported & primary_valid)),
            "second_weight": weight,
        },
    }, {"main": mixture, "support": supported | primary_valid, "second_support": supported, "primary_support": primary_valid}
