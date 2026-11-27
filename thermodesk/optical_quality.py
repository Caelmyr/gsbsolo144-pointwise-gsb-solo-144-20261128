"""Estimate detector edge spread using an inclined thermal calibration target."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from .radiometry import robust_location, surface_from_frame
from .spatial import image_points, read_polygon
from .values import InputError, finite_list, integer, rounded, value_range


@dataclass(frozen=True)
class EdgeReference:
    centre: np.ndarray
    normal: np.ndarray
    width: float
    signed_distance: np.ndarray
    along: np.ndarray


def _edge_geometry(points, shape):
    h, w = shape
    p0, p1 = points
    edge = p1 - p0
    span = np.linalg.norm(edge)
    if span < 8.0:
        raise InputError("Mark a straight reference edge that extends across at least eight pixels.")
    tangent = edge / span
    orthogonal = np.array([-tangent[1], tangent[0]])
    y, x = np.indices((h, w), dtype=float)
    centre = (p0 + p1) / 2
    positions = np.stack([x - centre[0], y - centre[1]], axis=-1)
    normal_dist = positions @ orthogonal
    tangent_dist = positions @ tangent
    return EdgeReference(centre, orthogonal, float(span), normal_dist, tangent_dist)


def _section_averages(distance, temperature, width, oversampling):
    count = int(np.ceil(oversampling * width))
    boundaries = np.linspace(-width, width, 2 * count + 1)
    centres = (boundaries[1:] + boundaries[:-1]) / 2
    groups = np.clip(np.digitize(distance, boundaries) - 1, 0, len(centres) - 1)
    sections = np.full(len(centres), np.nan)
    frequency = np.bincount(groups, minlength=len(centres))
    active = np.flatnonzero(frequency >= 2)
    for key in active:
        sections[key] = np.median(temperature[groups == key])
    return centres, sections, frequency


def _smooth_spread(distances, values, counts, noise):
    supported = np.isfinite(values)
    defined = np.flatnonzero(supported)
    if len(defined) < 12:
        raise InputError("The target angle and length provide too few thermal samples across its edge.")
    if np.any(np.diff(defined) > 6):
        raise InputError("The edge spread has a coverage gap that cannot be interpolated reliably.")
    start, finish = defined[0], defined[-1]
    positions = distances[start : finish + 1]
    series = np.interp(positions, distances[supported], values[supported])
    position_count = counts[start : finish + 1]
    magnitude = min(2.5, max(0.55, noise / 0.08))
    smoothed = gaussian_filter1d(series, magnitude, mode="nearest")
    return positions, smoothed, position_count


def _monotonic_cross(distance, observations, lower, higher):
    if abs(higher - lower) < 1e-9:
        return None
    normalized = (observations - lower) / (higher - lower)
    envelope = np.maximum.accumulate(normalized)
    unique, first = np.unique(envelope, return_index=True)
    if len(unique) < 3 or unique[0] > 0.1 or unique[-1] < 0.9:
        return None
    crossings = np.interp([0.1, 0.5, 0.9], unique, distance[first])
    return [float(value) for value in crossings]


def _transfer(values, sample_distance):
    gradient = np.gradient(values, sample_distance)
    tapered = gradient * np.hanning(len(gradient))
    amplitude = np.abs(np.fft.rfft(tapered, n=256))
    norm = float(amplitude[0])
    freq = np.fft.rfftfreq(256, d=sample_distance)
    valid = freq <= 0.5
    if norm <= 1e-7:
        return freq[valid], np.full(int(valid.sum()), np.nan), None
    modulation = amplitude[valid] / norm
    first = np.flatnonzero(modulation <= 0.5)
    if not first.size or first[0] == 0:
        half = None
    else:
        upper_index = first[0]
        half = np.interp(0.5, modulation[upper_index - 1 : upper_index + 1][::-1], freq[upper_index - 1 : upper_index + 1][::-1])
    return freq[valid], modulation, half


def inspect_edge(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    markers = image_points(params.get("markers"), frame.shape, "Thermal calibration edge", 2, 2)
    edge = _edge_geometry(markers, frame.shape)
    width = value_range(params.get("half_width_px", 6.5), "Edge sampling half-width", 3, 26)
    density = integer(params.get("subsamples", 3), "Subpixel sampling", 2, 8)
    min_contrast = value_range(params.get("minimum_contrast_c", 1.4), "Minimum target contrast", 0.1, 40)
    field, supported = surface_from_frame(frame)
    tangent = np.abs(edge.along) < edge.width / 2
    band = np.abs(edge.signed_distance) <= width
    chosen = tangent & band & selected & supported
    if int(chosen.sum()) < 30:
        raise InputError("Choose a longer calibration edge with measured support on both sides.")
    near_side = chosen & (edge.signed_distance <= -width * 0.55)
    far_side = chosen & (edge.signed_distance >= width * 0.55)
    if min(near_side.sum(), far_side.sum()) < 8:
        raise InputError("Choose an edge whose cool and warm reference strips both have valid measurements.")
    lower, noise_a = robust_location(field[near_side])
    upper, noise_b = robust_location(field[far_side])
    if abs(upper - lower) < min_contrast:
        raise InputError("The marked target does not have enough measurable thermal contrast.")
    distance = edge.signed_distance[chosen]
    sampled = field[chosen]
    data, temp, populations = _section_averages(distance, sampled, width, density)
    positions, series, counts = _smooth_spread(data, temp, populations, (noise_a + noise_b) / 2)
    crossing = _monotonic_cross(positions, series, lower, upper)
    freq, modulation, half = _transfer(series, positions[1] - positions[0])
    rise = None if crossing is None else crossing[-1] - crossing[0]
    stats = {
        "reference_a_c": rounded(lower), "reference_b_c": rounded(upper), "edge_span_px": rounded(edge.width),
        "samples": int(chosen.sum()), "edge_width_px": rounded(rise) if rise is not None else None,
        "edge_width_mm": rounded(rise * frame.metadata.mm_per_pixel) if rise is not None else None,
        "mtf50_cycles_per_px": rounded(half, 5) if half is not None else None,
    }
    return {
        "title": "Thermal edge resolution",
        "annotation": vertices.tolist(),
        "markers": markers.tolist(),
        "statistics": stats,
        "profile": {
            "distance_px": finite_list(positions), "surface_c": finite_list(series),
            "samples": counts.astype(int).tolist(),
        },
        "modulation": [
            {"cycles_per_px": rounded(f, 5), "response": rounded(m, 5)}
            for f, m in zip(freq, modulation, strict=True)
        ],
        "legend": "Measured edge-spread and modulation estimates from a straight, high-contrast target.",
    }, {"main": field, "support": supported, "selection": chosen, "cold": near_side, "warm": far_side}
