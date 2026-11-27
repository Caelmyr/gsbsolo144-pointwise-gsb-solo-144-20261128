"""Apparent-to-surface temperature and detector calibration routines."""

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.ndimage import binary_dilation, convolve, median_filter

from .frame import Frame
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


KELVIN_ZERO = 273.15


def flux(celsius):
    kelvins = np.asarray(celsius, dtype=float) + KELVIN_ZERO
    return np.power(kelvins, 4)


def from_flux(values):
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.sqrt(values)) - KELVIN_ZERO


def apparent_to_surface(apparent, emissivity, reflected, *, transmission=1.0, air=20.0):
    apparent_flux = flux(apparent)
    air_flux = flux(air)
    reflected_flux = flux(reflected)
    corrected = (apparent_flux - (1.0 - transmission) * air_flux) / transmission
    emitted = (corrected - (1.0 - emissivity) * reflected_flux) / emissivity
    return from_flux(np.where(emitted > 0, emitted, np.nan))


def surface_from_frame(frame, *, emissivity=None, reflected=None, transmission=1.0, air=None):
    measurement = frame.metadata
    air = measurement.indoor_c if air is None else air
    emissivity = measurement.emissivity if emissivity is None else emissivity
    reflected = measurement.reflected_c if reflected is None else reflected
    adjusted = apparent_to_surface(frame.apparent, emissivity, reflected, transmission=transmission, air=air)
    valid = frame.valid & np.isfinite(adjusted) & (adjusted > -150) & (adjusted < 300)
    return np.where(valid, adjusted, np.nan), valid


def apparent_for_surface(surface, emissivity, reflected, transmission=1, air=20):
    mixture = emissivity * flux(surface) + (1.0 - emissivity) * flux(reflected)
    return from_flux(mixture * transmission + (1.0 - transmission) * flux(air))


def robust_location(values):
    centre = float(np.median(values))
    spread = float(1.4826 * np.median(np.abs(values - centre)))
    return centre, spread


def local_model(data, valid, radius):
    size = radius * 2 + 1
    footprint = np.ones((size, size), dtype=float)
    footprint[radius, radius] = 0
    sums = convolve(np.where(valid, data, 0), footprint, mode="constant")
    squared = convolve(np.where(valid, data ** 2, 0), footprint, mode="constant")
    counts = convolve(valid.astype(float), footprint, mode="constant")
    average = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    variance = np.divide(squared, counts, out=np.zeros_like(sums), where=counts > 0) - average ** 2
    return average, np.sqrt(np.maximum(variance, 0)), counts


@dataclass(frozen=True)
class OffsetCorrection:
    plane: np.ndarray
    measured: np.ndarray
    recovered: np.ndarray
    detected: np.ndarray
    residual: np.ndarray


def recover_spikes(apparent, valid, roi, radius=2, threshold=4.0, minimum=1.1):
    valid = valid & np.isfinite(apparent)
    contiguous = binary_dilation(~valid, iterations=1)
    structural = median_filter(np.where(valid, apparent, 0.0), size=radius * 2 + 1, mode="nearest")
    difference = np.where(valid & ~contiguous, apparent - structural, np.nan)
    noise, _, support = local_model(np.nan_to_num(difference), np.isfinite(difference), radius)
    local_avg, local_spread, count = local_model(apparent, valid, radius)
    detection_floor = np.maximum(threshold * (np.abs(noise) + 0.15), minimum)
    detected = (
        valid & roi & ~contiguous & (support >= 6) & (np.abs(difference) >= detection_floor)
        & (np.abs(apparent - local_avg) > 2.4 * np.maximum(local_spread, 0.05))
    )
    survivors = valid & ~detected
    prediction, dispersion, neighbour_count = local_model(apparent, survivors, radius)
    holes = roi & (~valid | detected)
    recovered = holes & (neighbour_count >= max(5, (radius * 2 + 1) ** 2 * 0.4)) & (dispersion < max(0.65, minimum))
    corrected = np.where(survivors, apparent, np.where(recovered, prediction, np.nan))
    residual = np.where(recovered & valid, corrected - apparent, np.nan)
    return OffsetCorrection(corrected, survivors, recovered, detected, residual)


def _range_payload(data):
    return {
        "minimum": rounded(np.min(data)) if len(data) else None,
        "maximum": rounded(np.max(data)) if len(data) else None,
        "median": rounded(np.median(data)) if len(data) else None,
    }


def bad_detector(frame, params):
    points, selection = read_polygon(params.get("points"), frame.shape)
    radius = integer(params.get("radius", 2), "Neighbour radius", 1, 4)
    threshold = value_range(params.get("threshold", 4.0), "Detection threshold", 1.0, 12.0)
    minimum = value_range(params.get("minimum", 1.1), "Minimum detector jump", 0.1, 20.0)
    result = recover_spikes(frame.apparent.astype(float), frame.valid, selection, radius, threshold, minimum)
    repaired = result.measured | result.recovered
    metadata = {
        "title": "Detector recovery",
        "statistics": {
            "selected_pixels": int(np.count_nonzero(selection)),
            "isolated_outliers": int(np.count_nonzero(result.detected)),
            "restored_pixels": int(np.count_nonzero(result.recovered)),
            "unrecoverable_pixels": int(np.count_nonzero(selection & ~repaired)),
        },
        "correction_c": _range_payload(result.residual[np.isfinite(result.residual)]),
        "annotation": points.tolist(),
        "sample_type": "Apparent temperature before emissivity adjustment",
    }
    return metadata, {"main": result.plane, "support": repaired, "recovery": result.recovered, "detected": result.detected}


@dataclass(frozen=True)
class ReferenceCheck:
    used_samples: int
    mean_observed_c: float
    expected_c: float
    error_c: float
    scatter_c: float
    trusted: bool


def reference_check(frame, params):
    points, selected = read_polygon(params.get("points"), frame.shape)
    temperatures, valid = surface_from_frame(frame)
    remaining = selected & valid
    expected = value_range(params.get("expected_c", 17.0), "Contact thermometer reading", -80, 120)
    tolerance = value_range(params.get("tolerance_c", 0.8), "Agreement tolerance", 0.02, 8.0)
    count = int(np.count_nonzero(remaining))
    if count < 4:
        raise InputError("Choose a calibration patch with at least four valid thermal samples.")
    observed, spread = robust_location(temperatures[remaining])
    error = observed - expected
    check = ReferenceCheck(count, observed, expected, error, spread, abs(error) <= tolerance and spread <= tolerance)
    report = {field: round(value, 4) if type(value) is float else value for field, value in asdict(check).items()}
    report["chief_limitation"] = "Temperature varies within the patch." if spread > tolerance else (
        "Median differs from the contact reading." if not check.trusted else "Patch matches the recorded contact reading."
    )
    return {
        "title": "Contact temperature check",
        "statistics": report,
        "annotation": points.tolist(),
        "tolerance_c": tolerance,
    }, {"main": temperatures, "support": valid, "calibration_patch": remaining}


def point_read(frame, x, y, aperture=0):
    temperatures, valid = surface_from_frame(frame)
    rows, cols = frame.shape
    x = integer(x, "Pixel column", 0, cols - 1)
    y = integer(y, "Pixel row", 0, rows - 1)
    radius = integer(aperture, "Spot radius", 0, 30)
    row_slice = slice(max(0, y - radius), min(rows, y + radius + 1))
    column_slice = slice(max(0, x - radius), min(cols, x + radius + 1))
    y_grid, x_grid = np.ogrid[row_slice.start : row_slice.stop, column_slice.start : column_slice.stop]
    disk = (x_grid - x) ** 2 + (y_grid - y) ** 2 <= radius ** 2
    valid_aperture = valid[row_slice, column_slice] & disk
    values = temperatures[row_slice, column_slice][valid_aperture]
    med, spread = robust_location(values) if len(values) else (math.nan, math.nan)
    return {
        "x": x,
        "y": y,
        "centre_c": rounded(temperatures[y, x]),
        "aperture_radius": radius,
        "valid": int(len(values)),
        "requested": int(disk.sum()),
        "median_c": rounded(med),
        "dispersion_c": rounded(spread),
    }


def quantize_plane(apparent, valid, measurement):
    counts = np.rint((apparent - measurement.encoded_offset) / measurement.encoded_scale)
    in_encoding = (counts >= 1) & (counts <= 65534) & np.isfinite(counts)
    return np.where(valid & in_encoding, counts, 0).astype(np.uint16)


def with_detector_repair(frame, correction):
    support = correction.measured | correction.recovered
    return Frame(np.where(support, correction.plane, 0), support, frame.metadata, frame.optical)
