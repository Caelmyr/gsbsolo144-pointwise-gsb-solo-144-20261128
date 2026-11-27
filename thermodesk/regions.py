"""Mask-aware regional thermal measurement and area bookkeeping."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import binary_erosion, label

from .radiometry import robust_location, surface_from_frame
from .spatial import read_polygon, distance_to_invalid
from .values import InputError, integer, value_range, rounded


@dataclass(frozen=True)
class PixelTally:
    requested: int
    valid: int
    below: int
    above: int
    equivalent_m2: float
    valid_m2: float
    perimeter_m: float


def square_metres(number, mm_per_pixel):
    return number * (mm_per_pixel / 1000.0) ** 2


def perimeter(mask, mm_per_pixel):
    padded = np.pad(mask.astype(np.int8), 1)
    edges = np.count_nonzero(np.diff(padded, axis=0)) + np.count_nonzero(np.diff(padded, axis=1))
    return float(edges * mm_per_pixel / 1000.0)


def temperature_distribution(values, limit_low, limit_high):
    if not len(values):
        return dict.fromkeys(("minimum_c", "maximum_c", "mean_c", "median_c", "mad_c", "low_quantile_c", "high_quantile_c"))
    median, spread = robust_location(values)
    low, high = np.percentile(values, [limit_low, limit_high])
    return {
        "minimum_c": rounded(values.min()),
        "maximum_c": rounded(values.max()),
        "mean_c": rounded(np.mean(values)),
        "median_c": rounded(median),
        "mad_c": rounded(spread),
        "low_quantile_c": rounded(low),
        "high_quantile_c": rounded(high),
    }


def component_table(valid, sample, mm_per_pixel, limit=8):
    components, count = label(valid)
    if count == 0:
        return [], 0
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    covered = sizes[1:].sum()
    rows = []
    ys, xs = np.nonzero(valid)
    identities = components[ys, xs]
    for identifier in np.argsort(-sizes, kind="stable")[: min(count, limit)]:
        if not sizes[identifier]:
            break
        locs = identities == identifier
        these_y, these_x = ys[locs], xs[locs]
        values = sample[these_y, these_x]
        rows.append(
            {
                "component": len(rows) + 1,
                "valid_pixels": int(sizes[identifier]),
                "percent_of_valid": rounded(100 * sizes[identifier] / covered, 1),
                "centre_x": rounded(these_x.mean()),
                "centre_y": rounded(these_y.mean()),
                "box": [int(these_x.min()), int(these_y.min()), int(these_x.max()), int(these_y.max())],
                "median_c": rounded(np.median(values)),
                "area_m2": rounded(square_metres(sizes[identifier], mm_per_pixel), 6),
            }
        )
    return rows, int(count)


def histogram(values, bounds, bins):
    start, end = bounds
    if start >= end:
        start, end = start - 0.5, end + 0.5
    counts, edges = np.histogram(values, bins=bins, range=(start, end))
    return [
        {"lo_c": rounded(lo), "hi_c": rounded(hi), "pixels": int(number)}
        for number, lo, hi in zip(counts, edges[:-1], edges[1:], strict=True)
    ]


def thermal_region(frame, params):
    polygon, selected = read_polygon(params.get("points"), frame.shape)
    bins = integer(params.get("bins", 12), "Histogram bins", 4, 48)
    min_cover = value_range(params.get("minimum_cover", 0.75), "Required valid coverage", 0.05, 1.0)
    low_quantile = value_range(params.get("low_quantile", 10), "Lower quantile", 0, 49)
    high_quantile = value_range(params.get("high_quantile", 90), "Upper quantile", 51, 100)
    low = value_range(params.get("cold_c", 12), "Cool threshold", -100, 150)
    high = value_range(params.get("warm_c", 19), "Warm threshold", -100, 150)
    if low >= high:
        raise InputError("The cool threshold must be below the warm threshold.")
    temperatures, valid = surface_from_frame(frame)
    coverage = selected & valid
    cold = coverage & (temperatures < low)
    warm = coverage & (temperatures > high)
    sample = temperatures[coverage]
    scale = frame.metadata.mm_per_pixel
    pixels = int(selected.sum())
    if pixels == 0:
        raise InputError("The selected polygon contains no detector pixels.")
    tally = PixelTally(
        pixels, int(coverage.sum()), int(cold.sum()), int(warm.sum()),
        square_metres(pixels, scale), square_metres(len(sample), scale),
        perimeter(selected, scale),
    )
    components, component_count = component_table(coverage, temperatures, scale)
    ratio = len(sample) / pixels
    limit = "No measured samples." if not len(sample) else "Coverage is below the requested limit."
    statistics = asdict(tally)
    statistics.update(temperature_distribution(sample, low_quantile, high_quantile))
    statistics.update(coverage=rounded(ratio, 5), component_count=component_count, meets_coverage=ratio >= min_cover)
    bins = histogram(sample, (float(sample.min()), float(sample.max())), bins) if len(sample) else []
    data = {
        "title": "Area temperature",
        "statistics": statistics,
        "annotation": polygon.tolist(),
        "components": components,
        "histogram": bins,
        "decision": {"usable": bool(len(sample) and ratio >= min_cover), "reason": "Region meets the coverage requirement." if ratio >= min_cover else limit},
    }
    arrays = {"main": temperatures, "support": valid, "selection": selected, "cold": cold, "warm": warm}
    return data, arrays


def valid_margin(frame, params):
    polygon, selected = read_polygon(params.get("points"), frame.shape)
    metres = frame.metadata.mm_per_pixel / 1000.0
    padding_mm = value_range(params.get("margin_mm", 10), "Minimum supported margin (mm)", 0, 10000)
    temperatures, valid = surface_from_frame(frame)
    combined = selected & valid
    mm = distance_to_invalid(combined, sampling=frame.metadata.mm_per_pixel)
    core = combined & (mm >= padding_mm)
    selected_border = selected & ~binary_erosion(selected)
    gap_border = selected_border & ~valid
    profile = {
        "selected_area_m2": rounded(selected.sum() * metres ** 2, 6),
        "usable_core_area_m2": rounded(core.sum() * metres ** 2, 6),
        "missing_boundary_fraction": rounded(gap_border.sum() / max(1, selected_border.sum()), 5),
        "maximum_margin_mm": rounded(mm[combined].max(), 3) if np.any(combined) else None,
    }
    table, count = component_table(core, temperatures, frame.metadata.mm_per_pixel)
    profile["core_components"] = count
    return {
        "title": "Detector support margin",
        "statistics": profile,
        "annotation": polygon.tolist(),
        "components": table,
    }, {"main": np.where(selected, mm, np.nan), "support": selected, "selection": core, "source_support": combined}
