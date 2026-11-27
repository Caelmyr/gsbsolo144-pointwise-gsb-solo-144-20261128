"""Infrared estimates of indoor convective and radiative surface exchange."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import mean as component_mean, label

from .frame import Frame
from .radiometry import flux, robust_location, surface_from_frame
from .regions import square_metres
from .spatial import polygon_mask, polygon_vertices, read_polygon
from .values import InputError, mapping, member, rounded, sequence, value_range


STEFAN_BOLTZMANN = 5.670374419e-8
SURFACES = {"still wall": 2.5, "ceiling warm-side": 3.5, "floor warm-side": 1.7, "cross draft": 6.0}
MATERIALS = {"masonry": 0.94, "unpainted timber": 0.88, "painted metal": 0.92, "glass": 0.90, "polished metal": 0.35}


@dataclass(frozen=True)
class Boundary:
    air_c: float
    surrounding_c: float
    interior_emissivity: float
    coefficient: float
    thermometer_error: float
    longwave_error: float
    convection_error: float

    @classmethod
    def read(cls, frame, params):
        surface = member(params.get("boundary", "still wall"), SURFACES, "Surface air exposure")
        return cls(
            value_range(params.get("air_c", frame.metadata.indoor_c), "Indoor air temperature", -60, 90),
            value_range(params.get("surrounding_c", frame.metadata.reflected_c), "Surroundings temperature", -60, 120),
            value_range(params.get("emissivity", frame.metadata.emissivity), "Longwave emissivity", 0.15, 1.0),
            value_range(params.get("coefficient", SURFACES[surface]), "Convection coefficient", 0, 30),
            value_range(params.get("surface_error", 0.35), "Surface reading uncertainty", 0, 8),
            value_range(params.get("longwave_error", 0.65), "Surroundings uncertainty", 0, 15),
            value_range(params.get("coefficient_error", 1.0), "Convection uncertainty", 0, 10),
        )


def _estimate(temperature, boundary):
    difference = boundary.air_c - temperature
    convection = difference * boundary.coefficient
    radiative = boundary.interior_emissivity * STEFAN_BOLTZMANN * (flux(boundary.surrounding_c) - flux(temperature))
    return convection, radiative


def limits(temperature, boundaries):
    lower_surface = temperature - boundaries.thermometer_error
    upper_surface = temperature + boundaries.thermometer_error
    low_surroundings = boundaries.surrounding_c - boundaries.longwave_error
    high_surroundings = boundaries.surrounding_c + boundaries.longwave_error
    slow = max(0, boundaries.coefficient - boundaries.convection_error)
    fast = boundaries.coefficient + boundaries.convection_error
    low_delta = boundaries.air_c - upper_surface
    high_delta = boundaries.air_c - lower_surface
    low = np.minimum(low_delta * slow, low_delta * fast)
    high = np.maximum(high_delta * slow, high_delta * fast)
    radiation_low = boundaries.interior_emissivity * STEFAN_BOLTZMANN * (flux(low_surroundings) - flux(upper_surface))
    radiation_high = boundaries.interior_emissivity * STEFAN_BOLTZMANN * (flux(high_surroundings) - flux(lower_surface))
    return low + radiation_low, high + radiation_high


def exchange_estimate(frame, params):
    polygon, selected = read_polygon(params.get("points"), frame.shape)
    if not np.any(selected):
        raise InputError("Select a surface patch containing measured image pixels.")
    boundary = Boundary.read(frame, params)
    temperatures, valid = surface_from_frame(frame)
    allowed = valid & selected
    if not np.any(allowed):
        raise InputError("The patch has no valid infrared temperatures.")
    convective, radiative = _estimate(temperatures, boundary)
    total = convective + radiative
    lower, upper = limits(temperatures, boundary)
    significant = allowed & (lower > 0)
    reversed_flow = allowed & (upper < 0)
    ambiguous = allowed & ~significant & ~reversed_flow
    scale = frame.metadata.mm_per_pixel
    one = square_metres(1, scale)
    groups = []
    for name, mask in (("into surface", significant), ("out of surface", reversed_flow), ("uncertain sign", ambiguous)):
        count = int(mask.sum())
        groups.append(
            {"direction": name, "pixels": count, "area_m2": rounded(square_metres(count, scale), 6),
             "mean_w_m2": rounded(np.mean(total[mask])) if count else None}
        )
    report = {
        "title": "Indoor surface exchange",
        "annotation": polygon.tolist(),
        "statistics": {
            "measured_m2": rounded(square_metres(allowed.sum(), scale), 6),
            "support_fraction": rounded(allowed.sum() / selected.sum(), 5),
            "net_watts": rounded(total[allowed].sum() * one, 4),
            "conducted_convective_watts": rounded(convective[allowed].sum() * one, 4),
            "radiative_watts": rounded(radiative[allowed].sum() * one, 4),
            "mean_w_m2": rounded(total[allowed].mean()),
            "lower_watts": rounded(lower[allowed].sum() * one, 4),
            "upper_watts": rounded(upper[allowed].sum() * one, 4),
        },
        "directions": groups,
        "boundary_conditions": [
            {"quantity": "Indoor temperature", "value": boundary.air_c, "unit": "°C"},
            {"quantity": "Surroundings temperature", "value": boundary.surrounding_c, "unit": "°C"},
            {"quantity": "Air coefficient", "value": boundary.coefficient, "unit": "W/(m² K)"},
            {"quantity": "Surface emissivity", "value": boundary.interior_emissivity, "unit": "ratio"},
        ],
        "legend": "Positive estimates indicate heat supplied to this surface. A single image does not measure a building's heat-loss coefficient.",
    }
    return report, {
        "main": np.where(allowed, total, np.nan), "support": allowed, "warming": significant,
        "cooling": reversed_flow, "uncertain": ambiguous, "radiative": radiative,
        "convective": convective, "low": lower, "high": upper,
    }


def _material_selection(frame, raw):
    data = mapping(raw, "Material zone")
    declared = member(data.get("material"), MATERIALS, "Surface material")
    measured = value_range(data.get("emissivity", MATERIALS[declared]), "Material emissivity", 0.15, 1.0)
    outline = polygon_vertices(data.get("points"), frame.shape)
    mask = polygon_mask(outline, frame.shape)
    if not np.any(mask):
        raise InputError("A material zone contains no pixel centres.")
    return declared, measured, outline, mask


def material_map(frame, params):
    zones_parameters = sequence(params.get("regions"), "Material zones", 1, 12)
    base, valid = surface_from_frame(frame)
    assigned = np.zeros(frame.shape, dtype=bool)
    values = base.copy()
    usable = valid.copy()
    table = []
    for item in zones_parameters:
        declared, emissivity, outline, set_mask = _material_selection(frame, item)
        if np.any(assigned & set_mask):
            raise InputError("A detector pixel cannot be assigned to two material zones.")
        assigned |= set_mask
        regional, supported = surface_from_frame(frame, emissivity=emissivity)
        values[set_mask] = regional[set_mask]
        usable[set_mask] = supported[set_mask]
        keep = set_mask & supported
        measured = regional[keep]
        centre, dispersion = robust_location(measured) if len(measured) else (np.nan, np.nan)
        table.append(
            {
                "material": declared, "emissivity": emissivity, "covered_pixels": int(set_mask.sum()),
                "measured_pixels": int(keep.sum()), "median_c": rounded(centre), "dispersion_c": rounded(dispersion),
                "outline": outline.tolist(),
            }
        )
    delta = np.where(usable & valid & assigned, values - base, np.nan)
    affected = np.isfinite(delta)
    if np.any(affected):
        shift_middle, shift_spread = robust_location(delta[affected])
    else:
        shift_middle = shift_spread = np.nan
    return {
        "title": "Surface material map",
        "statistics": {
            "configured_zones": len(table), "configured_pixels": int(assigned.sum()),
            "measured_pixels": int(np.count_nonzero(assigned & usable)),
            "median_adjustment_c": rounded(shift_middle), "adjustment_spread_c": rounded(shift_spread),
        },
        "materials": table,
        "legend": "This plane applies the specified emissivity only inside each drawn material zone.",
    }, {"main": values, "support": usable, "selection": assigned, "adjustment": delta}


def window_reference(frame, params):
    polygon, selected = read_polygon(params.get("points"), frame.shape)
    chosen = value_range(params.get("transmission", 0.96), "Window transmission", 0.12, 1.0)
    window_c = value_range(params.get("window_c", frame.metadata.indoor_c), "Window temperature", -60, 100)
    expected = value_range(params.get("expected_c", frame.metadata.indoor_c), "Reference surface temperature", -60, 150)
    degree = value_range(params.get("tolerance_c", 0.65), "Meter agreement tolerance", 0.05, 12)
    corrected, valid = surface_from_frame(frame, transmission=chosen, air=window_c)
    baseline, original_valid = surface_from_frame(frame)
    keep = valid & original_valid & selected
    if int(keep.sum()) < 4:
        raise InputError("Choose a measurement window with at least four paired readings.")
    base_c, base_spread = robust_location(baseline[keep])
    adjusted, adjusted_spread = robust_location(corrected[keep])
    pass_meter = abs(adjusted - expected) <= degree
    return {
        "title": "IR window transmission check",
        "annotation": polygon.tolist(),
        "statistics": {
            "samples": int(keep.sum()), "reference_c": expected, "apparent_surface_c": rounded(base_c),
            "apparent_spread_c": rounded(base_spread), "corrected_surface_c": rounded(adjusted),
            "corrected_spread_c": rounded(adjusted_spread), "passes_agreement": pass_meter,
        },
        "decision": {"usable": pass_meter, "reason": "Corrected measurements agree with the reference." if pass_meter else "Corrected measurements differ from the reference by more than the tolerance."},
    }, {"main": corrected, "support": valid, "selection": keep, "before": baseline}
