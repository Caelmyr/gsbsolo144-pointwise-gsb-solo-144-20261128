"""Bound surface readings when emissivity and reflected background are uncertain."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .radiometry import apparent_to_surface, surface_from_frame
from .regions import component_table, square_metres
from .spatial import read_polygon
from .values import InputError, rounded, value_range


@dataclass(frozen=True)
class CalibrationBounds:
    emissivity: tuple[float, float]
    reflected: tuple[float, float]
    transmission: tuple[float, float]
    indoor_air: float
    detector_error: float

    @classmethod
    def read(cls, frame, options):
        estimate = frame.metadata
        em_low = value_range(options.get("emissivity_low", max(0.15, estimate.emissivity - 0.04)), "Minimum emissivity", 0.15, 1)
        em_high = value_range(options.get("emissivity_high", min(1.0, estimate.emissivity + 0.03)), "Maximum emissivity", 0.15, 1)
        ref_low = value_range(options.get("reflected_low", max(-60.0, estimate.reflected_c - 2)), "Coolest reflected temperature", -60, 160)
        ref_high = value_range(options.get("reflected_high", min(160, estimate.reflected_c + 2)), "Warmest reflected temperature", -60, 160)
        tr_low = value_range(options.get("transmission_low", 0.95), "Minimum transmission", 0.2, 1.0)
        tr_high = value_range(options.get("transmission_high", 1.0), "Maximum transmission", 0.2, 1.0)
        if em_low > em_high or ref_low > ref_high or tr_low > tr_high:
            raise InputError("Each lower bound must be at or below its upper bound.")
        return cls(
            (em_low, em_high), (ref_low, ref_high), (tr_low, tr_high),
            value_range(options.get("air_c", estimate.indoor_c), "Air temperature", -60, 120),
            value_range(options.get("detector_error", 0.18), "Detector reading error", 0, 15),
        )


def plausible_range(frame, bounds):
    field = frame.apparent.astype(float)
    lower = np.full(frame.shape, np.inf)
    upper = np.full(frame.shape, -np.inf)
    complete = frame.valid.copy()
    alternatives = []
    seen = []
    options = product(
        sorted(set(bounds.emissivity)), sorted(set(bounds.reflected)),
        sorted(set(bounds.transmission)), sorted({-bounds.detector_error, bounds.detector_error})
    )
    for em, reflect, tr, departure in options:
        candidate = apparent_to_surface(field + departure, em, reflect, transmission=tr, air=bounds.indoor_air)
        defined = frame.valid & np.isfinite(candidate) & (candidate > -150) & (candidate < 300)
        complete &= defined
        lower = np.where(defined & (candidate < lower), candidate, lower)
        upper = np.where(defined & (candidate > upper), candidate, upper)
        sample = candidate[defined]
        alternatives.append({
            "emissivity": em, "reflected_c": reflect, "transmission": tr, "detector_offset_c": departure,
            "supported_pixels": int(defined.sum()), "median_c": rounded(np.median(sample)) if len(sample) else None,
        })
        seen.append(defined)
    collected = np.sum(seen, axis=0)
    return np.where(complete, lower, np.nan), np.where(complete, upper, np.nan), complete, collected, alternatives


def _risk_calculation(lower, upper, coverage, threshold, allowed):
    definitely_cold = coverage & (upper < threshold)
    definitely_above = coverage & (lower >= threshold)
    undecided = coverage & ~definitely_cold & ~definitely_above
    influenced = coverage & (upper - lower >= allowed)
    return definitely_cold, definitely_above, undecided, influenced


def _risk_rows(cold, above, undecided, width, scale):
    physical_regions = []
    for summary, mask in (
        ("always below the floor", cold), ("always above the floor", above), ("threshold crossed across plausible conditions", undecided)
    ):
        physical_regions.append(
            {"category": summary, "pixels": int(mask.sum()), "area_m2": rounded(square_metres(mask.sum(), scale), 7),
             "median_calibration_span_c": rounded(np.median(width[mask])) if np.any(mask) else None}
        )
    return physical_regions


def calibration_span(frame, params):
    polygon, selected = read_polygon(params.get("points"), frame.shape)
    bounds = CalibrationBounds.read(frame, params)
    threshold = value_range(params.get("temperature_floor", 14), "Comparison temperature", -80, 100)
    tolerance = value_range(params.get("span_limit", 1), "Significant temperature spread", 0.05, 30)
    lower, upper, valid, counts, trials = plausible_range(frame, bounds)
    kept = valid & selected
    cold, above, unsettled, wide = _risk_calculation(lower, upper, kept, threshold, tolerance)
    spread = np.where(kept, upper - lower, np.nan)
    used = spread[kept]
    scale = frame.metadata.mm_per_pixel
    table = _risk_rows(cold, above, unsettled, spread, scale)
    shapes, groups = component_table(unsettled, spread, scale)
    low, high = np.percentile(used, [10, 90]) if len(used) else (np.nan, np.nan)
    original, source_valid = surface_from_frame(frame)
    outward = kept & source_valid & ((original < lower) | (original > upper))
    return {
        "title": "Radiometric uncertainty bounds",
        "annotation": polygon.tolist(),
        "statistics": {
            "nominal_temperature_floor_c": threshold, "significant_spread_c": tolerance,
            "input_scenarios": len(trials), "supported_in_every_scenario": int(kept.sum()),
            "selected_without_full_bounds": int(np.count_nonzero(selected & ~kept)),
            "median_span_c": rounded(np.median(used)) if len(used) else None,
            "p10_span_c": rounded(low), "p90_span_c": rounded(high),
            "threshold_ambiguous_areas": groups, "nominal_outside_bounds_pixels": int(outward.sum()),
        },
        "temperatures": table,
        "ambiguous_zones": shapes,
        "scenarios": trials,
        "legend": "Temperatures are bracketed across the stated plausible calibration conditions. Unbounded pixels are not extrapolated.",
    }, {"main": spread, "support": kept, "cold": cold, "warm": above, "uncertain": unsettled,
        "selection": wide, "lower_surface_c": lower, "upper_surface_c": upper, "scenario_count": counts}


def part_error_budget(frame, params):
    centroid, selected = read_polygon(params.get("points"), frame.shape)
    bounds = CalibrationBounds.read(frame, params)
    original, support = surface_from_frame(frame)
    measured = selected & support
    scenarios = (
        ("emissivity", bounds.emissivity, frame.metadata.reflected_c, 1.0),
        ("reflected temperature", bounds.reflected, frame.metadata.emissivity, 1.0),
        ("atmospheric transmission", bounds.transmission, frame.metadata.emissivity, frame.metadata.reflected_c),
    )
    rows = []
    impacts = []
    for name, scope, reference, other in scenarios:
        values = []
        for candidate in scope:
            if name == "emissivity":
                cfg = (candidate, reference, other)
            elif name == "reflected temperature":
                cfg = (reference, candidate, other)
            else:
                cfg = (reference, other, candidate)
            values.append(apparent_to_surface(frame.apparent, cfg[0], cfg[1], transmission=cfg[2], air=bounds.indoor_air))
        low, high = values
        layer = np.where(measured & np.isfinite(low) & np.isfinite(high), np.abs(high - low), np.nan)
        impacts.append(layer)
        data = layer[np.isfinite(layer)]
        rows.append({
            "factor": name, "lower_input": scope[0], "upper_input": scope[1], "pixels": int(len(data)),
            "median_temperature_span_c": rounded(np.median(data)) if len(data) else None,
            "p90_temperature_span_c": rounded(np.percentile(data, 90)) if len(data) else None,
        })
    shared = np.all(np.isfinite(impacts), axis=0)
    leading = np.argmax(np.where(np.isfinite(impacts), impacts, -np.inf), axis=0) + 1
    dominant = np.where(shared, leading, 0)
    combined = np.max(np.where(np.isfinite(impacts), impacts, 0), axis=0)
    return {
        "title": "Calibration sensitivity budget",
        "annotation": centroid.tolist(),
        "statistics": {"supported_pixels": int(shared.sum()), "tested_factors": len(rows)},
        "factor_impact": rows,
        "legend": "Each source of calibration uncertainty is varied independently around the recorded camera values.",
    }, {"main": np.where(shared, combined, np.nan), "support": shared, "dominant_factor": dominant}
