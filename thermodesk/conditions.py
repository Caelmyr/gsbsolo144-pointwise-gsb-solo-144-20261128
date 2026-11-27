"""Dew point and weather-sensitive surface interpretation."""

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.ndimage import binary_dilation

from .radiometry import surface_from_frame
from .regions import component_table, square_metres
from .spatial import read_polygon
from .values import InputError, rounded, value_range


def dew_point(air_c, relative):
    a, b = 17.62, 243.12
    logarithm = log(relative / 100)
    fitted = (a * air_c) / (b + air_c) + logarithm
    return b * fitted / (a - fitted)


@dataclass(frozen=True)
class Room:
    air: float
    humidity: float
    air_error: float
    humidity_error: float
    thermometer_error: float

    @classmethod
    def read(cls, frame, params):
        return cls(
            value_range(params.get("indoor_c", frame.metadata.indoor_c), "Inside air temperature (°C)", -50, 80),
            value_range(params.get("humidity_pct", frame.metadata.humidity_pct), "Relative humidity", 2, 100),
            value_range(params.get("air_uncertainty_c", 0.5), "Inside air uncertainty (°C)", 0, 10),
            value_range(params.get("humidity_uncertainty_pct", 3.0), "Humidity uncertainty", 0, 20),
            value_range(params.get("surface_uncertainty_c", 0.6), "Surface uncertainty (°C)", 0, 10),
        )

    def limits(self):
        lowest = dew_point(self.air - self.air_error, max(1.0, self.humidity - self.humidity_error))
        highest = dew_point(self.air + self.air_error, min(100.0, self.humidity + self.humidity_error))
        return lowest, dew_point(self.air, self.humidity), highest


def _risk_masks(temperatures, supported, room, allowance):
    low, mid, high = room.limits()
    definite = supported & (temperatures + room.thermometer_error <= low + allowance)
    passable = supported & (temperatures - room.thermometer_error > high + allowance)
    possible = supported & ~definite & ~passable
    margin = np.where(supported, temperatures - mid - allowance, np.nan)
    return (definite, possible, passable), margin, (low, mid, high)


def _area_result(parts, base, scale):
    total = int(base.sum())
    return [
        {
            "category": title,
            "pixels": int(region.sum()),
            "area_m2": rounded(square_metres(region.sum(), scale), 6),
            "fraction_of_measured": rounded(region.sum() / total, 6) if total else None,
        }
        for title, region in zip(("very likely", "uncertain", "clear"), parts, strict=True)
    ]


def dew_map(frame, params):
    poly, selected = read_polygon(params.get("points"), frame.shape)
    room = Room.read(frame, params)
    margin = value_range(params.get("margin_c", 0), "Extra condensation margin (°C)", 0, 15)
    transmission = value_range(params.get("transmission", 1.0), "Atmospheric transmission", 0.2, 1)
    temperature, valid = surface_from_frame(frame, transmission=transmission, air=room.air)
    measured = valid & selected
    masks, delta, limits = _risk_masks(temperature, measured, room, margin)
    table = _area_result(masks, measured, frame.metadata.mm_per_pixel)
    definite, uncertainty, clear = masks
    joined = definite | uncertainty
    reach = binary_dilation(joined, iterations=1)
    edge = selected & ~valid & reach
    summary = {
        "dew_point_c": rounded(limits[1]),
        "lower_dew_point_c": rounded(limits[0]),
        "upper_dew_point_c": rounded(limits[-1]),
        "chosen_margin_c": margin,
        "unmeasured_pixels": int(np.count_nonzero(selected & ~valid)),
        "unmeasured_border_pixels": int(edge.sum()),
    }
    regions, _ = component_table(joined, temperature, frame.metadata.mm_per_pixel)
    return {
        "title": "Condensation risk",
        "statistics": summary,
        "areas": table,
        "components": regions,
        "annotation": poly.tolist(),
        "legend": "Surface temperature minus the indoor dew point and the chosen margin.",
    }, {
        "main": delta, "support": measured, "high_risk": definite, "uncertain": uncertainty,
        "clear": clear, "unmeasured_border": edge, "surface": temperature,
    }


def thermal_factor(frame, params):
    poly, selection = read_polygon(params.get("points"), frame.shape)
    indoor = value_range(params.get("indoor_c", frame.metadata.indoor_c), "Inside air temperature", -60, 100)
    outdoor = value_range(params.get("outdoor_c", frame.metadata.outdoor_c), "Outside air temperature", -60, 100)
    if indoor - outdoor < 2:
        raise InputError("A winter temperature factor needs at least a 2 °C indoor/outdoor temperature difference.")
    limit = value_range(params.get("minimum_factor", 0.7), "Minimum temperature factor", 0.1, 1.2)
    surface, valid = surface_from_frame(frame)
    calculated = (surface - outdoor) / (indoor - outdoor)
    supported = valid & selection
    eligible = supported & (calculated < limit)
    values = calculated[supported]
    median = np.median(values) if len(values) else np.nan
    decile = np.percentile(values, 10) if len(values) else np.nan
    scale = frame.metadata.mm_per_pixel
    table, _ = component_table(eligible, surface, scale)
    return {
        "title": "Winter temperature factor",
        "annotation": poly.tolist(),
        "statistics": {
            "indoor_c": indoor, "outdoor_c": outdoor, "median_factor": rounded(median, 5),
            "p10_factor": rounded(decile, 5), "limit": limit,
            "surface_area_m2": rounded(square_metres(supported.sum(), scale), 6),
            "sub_limit_area_m2": rounded(square_metres(eligible.sum(), scale), 6),
        },
        "components": table,
        "legend": "Surface temperature factor from the entered indoor and outdoor temperatures.",
    }, {"main": np.where(supported, calculated, np.nan), "support": supported, "below_limit": eligible}


def climate_comparison(frame, params):
    room = Room.read(frame, params)
    poly, selected = read_polygon(params.get("points"), frame.shape)
    alternatives = (5.0, 0.0, -5.0)
    thermal, valid = surface_from_frame(frame)
    tested = selected & valid
    outcomes = []
    for adjustment in alternatives:
        humidity = max(1.0, min(100.0, room.humidity + adjustment))
        scenario = Room(room.air, humidity, room.air_error, room.humidity_error, room.thermometer_error)
        masks, _, limits = _risk_masks(thermal, tested, scenario, 0)
        outcomes.append(
            {
                "relative_humidity_pct": rounded(humidity, 2),
                "dew_point_c": rounded(limits[1], 2),
                "definite_risk_pixels": int(masks[0].sum()),
                "possible_risk_pixels": int(masks[1].sum()),
            }
        )
    return {
        "title": "Humidity sensitivity",
        "annotation": poly.tolist(),
        "statistics": {"supported_pixels": int(tested.sum())},
        "scenarios": outcomes,
    }, {"main": thermal, "support": tested}
