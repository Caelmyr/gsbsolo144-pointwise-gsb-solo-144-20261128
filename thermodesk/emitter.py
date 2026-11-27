"""Inspect temperature uniformity on radiators and heated wall panels."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.stats import theilslopes

from .radiometry import robust_location, surface_from_frame
from .regions import component_table, square_metres
from .spatial import read_polygon
from .values import InputError, integer, member, rounded, value_range


@dataclass(frozen=True)
class Band:
    section: np.ndarray
    within: int
    observed: int
    midline_mm: float
    median: float
    variability: float

    def report(self):
        return {
            "expected": self.within, "measured": self.observed, "midline_mm": rounded(self.midline_mm, 2),
            "median_c": rounded(self.median), "dispersion_c": rounded(self.variability),
            "coverage": rounded(self.observed / max(1, self.within), 4),
        }


def _equal_bands(mask, physical_axis, count):
    y, x = np.nonzero(mask)
    values = x if physical_axis == "horizontal" else y
    if len(values) < 16:
        raise InputError("Select a heater surface with enough sampled pixels.")
    start = int(values.min())
    stop = int(values.max()) + 1
    if stop - start < count * 2:
        raise InputError("The selected heater is too narrow for the chosen number of zones.")
    axis = np.indices(mask.shape)[1 if physical_axis == "horizontal" else 0]
    stations = np.linspace(start, stop, count + 1)
    return stations, [(mask & (axis >= left) & (axis < right)) for left, right in pairwise(stations)]


def _measure_bands(field, support, stations, regions, scale, minimum):
    output = []
    for midpoint, region in zip((stations[:-1] + stations[1:]) / 2 - stations[0], regions, strict=True):
        cut = region & support
        count = int(region.sum())
        usable = cut.sum() >= max(5, count * minimum)
        values = field[cut]
        centre, dispersion = robust_location(values) if usable else (np.nan, np.nan)
        output.append(Band(cut, count, len(values), midpoint * scale, centre, dispersion))
    return output


def measure_emitter(frame, params):
    shape, selected = read_polygon(params.get("points"), frame.shape)
    if params.get("points") is None:
        raise InputError("Draw a boundary around the heated surface. Do not include the wall.")
    axis = member(params.get("axis", "horizontal"), ("horizontal", "vertical"), "Heater direction")
    segments = integer(params.get("segments", 8), "Heater zones", 3, 22)
    min_cover = value_range(params.get("coverage", 0.7), "Zone support", 0.1, 1)
    tolerance = value_range(params.get("delta_c", 1.6), "Cool zone depression", 0.1, 20)
    surface, valid = surface_from_frame(frame)
    scale = frame.metadata.mm_per_pixel
    stations, sections = _equal_bands(selected, axis, segments)
    bands = _measure_bands(surface, valid, stations, sections, scale, min_cover)
    supported = [band for band in bands if np.isfinite(band.median)]
    if len(supported) < 3:
        raise InputError("At least three heater zones need sufficient measurement support.")
    reference = float(np.median([item.median for item in supported]))
    uncommon = [band for band in supported if band.median <= reference - tolerance]
    flagged = np.any([band.section for band in uncommon], axis=0) if uncommon else np.zeros(frame.shape, dtype=bool)
    line = theilslopes([band.median for band in supported], [band.midline_mm / 1000 for band in supported])
    areas = selected & valid
    temperature_above_room = np.where(areas, surface - frame.metadata.indoor_c, np.nan)
    rows = [band.report() | {"zone": index, "cooler_than_reference": any(band is b for b in uncommon)}
            for index, band in enumerate(bands, 1)]
    return {
        "title": "Heated panel uniformity",
        "annotation": shape.tolist(),
        "axis": axis,
        "statistics": {
            "reference_c": rounded(reference), "supported_zones": len(supported), "cool_zones": len(uncommon),
            "temperature_trend_c_per_m": rounded(line.slope), "trend_low_c_per_m": rounded(line.low_slope),
            "trend_high_c_per_m": rounded(line.high_slope), "cool_area_m2": rounded(square_metres(flagged.sum(), scale), 6),
        },
        "zones": rows,
        "legend": "Temperature rise above the recorded room temperature. The marked cooler zones use the median of the supported surface zones.",
    }, {"main": temperature_above_room, "support": areas, "cold": flagged, "measured_c": surface}


def _warm_field(field, valid, radius):
    mass = gaussian_filter(valid.astype(float), radius, mode="constant")
    formed = gaussian_filter(np.where(valid, field, 0), radius, mode="constant")
    return np.divide(formed, mass, out=np.zeros_like(formed), where=mass >= 0.65), mass >= 0.65


def emitter_footprint(frame, params):
    outline, area = read_polygon(params.get("points"), frame.shape)
    radius = value_range(params.get("smoothing", 2.0), "Diffuse warmth radius (pixels)", 0.6, 14)
    rise = value_range(params.get("rise_c", 2.0), "Minimum temperature rise", 0.05, 40)
    size = integer(params.get("minimum_pixels", 20), "Minimum footprint pixels", 3, 5000)
    room = value_range(params.get("indoor_c", frame.metadata.indoor_c), "Room temperature", -50, 90)
    field, observed = surface_from_frame(frame)
    smoothed, smooth = _warm_field(field, observed, radius)
    measurable = smooth & observed & area
    lift = np.where(measurable, smoothed - room, np.nan)
    regions, _ = label(measurable & (lift >= rise), structure=np.ones((3, 3)))
    count = np.bincount(regions.ravel())
    usable = count >= size
    usable[0] = False
    retained = usable[regions]
    scale = frame.metadata.mm_per_pixel
    points, components = component_table(retained, lift, scale)
    return {
        "title": "Warm emitter footprint",
        "annotation": outline.tolist(),
        "statistics": {
            "warm_footprints": components, "measured_pixels": int(measurable.sum()),
            "footprint_area_m2": rounded(square_metres(retained.sum(), scale), 6),
            "max_rise_c": rounded(np.nanmax(lift)) if np.any(measurable) else None,
        },
        "footprints": points,
        "legend": "Screening footprint from smoothed surface temperature rise above room temperature.",
    }, {"main": lift, "support": measurable, "warm": retained}
