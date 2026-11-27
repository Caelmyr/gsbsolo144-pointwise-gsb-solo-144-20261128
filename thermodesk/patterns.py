"""Thermal texture, edge transitions and local surface anomalies."""

import numpy as np
from scipy.ndimage import gaussian_filter, label, sobel

from .radiometry import robust_location, surface_from_frame
from .regions import component_table, square_metres
from .spatial import compass_angle, filled_components, read_polygon
from .values import InputError, finite_list, integer, rounded, value_range


def masked_blur(values, valid, sigma, support=0.6):
    view = gaussian_filter(np.where(valid, values, 0), sigma, mode="constant", cval=0)
    weights = gaussian_filter(valid.astype(float), sigma, mode="constant", cval=0)
    field = np.divide(view, weights, out=np.zeros_like(view), where=weights > 0)
    return field, weights > support


def gradient_tensor(gx, gy, support, width):
    first, use1 = masked_blur(gx * gx, support, width)
    last, use2 = masked_blur(gy * gy, support, width)
    crossed, use3 = masked_blur(gx * gy, support, width)
    eligible = support & use1 & use2 & use3
    weight = first + last
    orientation = (np.degrees(np.arctan2(2 * crossed, first - last)) / 2 + 90) % 180
    anisotropy = np.divide(
        np.sqrt((first - last) ** 2 + 4 * crossed ** 2), weight, out=np.zeros_like(weight), where=weight > 1e-12
    )
    return np.where(eligible, orientation, np.nan), np.where(eligible, anisotropy, np.nan)


def texture_direction(frame, params):
    polygon, target = read_polygon(params.get("points"), frame.shape)
    surface, valid = surface_from_frame(frame)
    resolution = value_range(params.get("smoothing", 2.0), "Gradient smoothing (pixels)", 0.75, 16)
    summarise = value_range(params.get("summary_radius", 3.5), "Local orientation radius (pixels)", 1.0, 35)
    minimum = value_range(params.get("confidence", 0.6), "Directional confidence", 0, 1)
    data, supported = masked_blur(surface, valid, resolution, 0.9)
    gx = sobel(data, axis=1, mode="nearest") / 8
    gy = sobel(data, axis=0, mode="nearest") / 8
    orientations, confidence = gradient_tensor(gx, gy, supported & valid, summarise)
    local = target & np.isfinite(orientations)
    directed = local & (confidence >= minimum) & (np.hypot(gx, gy) >= 0.01)
    directions = orientations[directed]
    axial_degrees = None
    consensus = None
    if directions.size:
        radians = np.radians(2 * directions)
        complex_arrow = np.mean(np.exp(1j * radians))
        consensus = min(1.0, float(abs(complex_arrow)))
        if consensus > 0.02:
            axial_degrees = rounded(np.degrees(np.angle(complex_arrow)) / 2 % 180)
    hist, bins = np.histogram(directions, np.linspace(0, 180, 13))
    fields = [{"from_degrees": lo, "to_degrees": hi, "pixels": int(n)} for lo, hi, n in zip(bins[:-1], bins[1:], hist, strict=True)]
    areas, count = component_table(directed, confidence, frame.metadata.mm_per_pixel)
    return {
        "title": "Aligned surface texture",
        "annotation": polygon.tolist(),
        "statistics": {
            "dominant_axis_deg": axial_degrees, "agreement": rounded(consensus) if consensus is not None else None,
            "analysed_pixels": int(local.sum()), "directional_pixels": int(directed.sum()), "patches": count,
        },
        "orientations": fields,
        "components": areas,
        "legend": "Axis runs along the visible texture. It is reported from 0° to 180°.",
    }, {"main": np.where(local, orientations, np.nan), "support": local, "selection": directed, "confidence": confidence}


def ribbon_edges(frame, params):
    polygon, selected = read_polygon(params.get("points"), frame.shape)
    temperature, valid = surface_from_frame(frame)
    scale = frame.metadata.mm_per_pixel
    radius = value_range(params.get("smoothing", 1.3), "Local smoothing (pixels)", 0.65, 8.0)
    threshold = value_range(params.get("minimum_gradient", 40.0), "Minimum temperature gradient (°C/m)", 2.0, 5000)
    limit = integer(params.get("minimum_size", 10), "Minimum component pixels", 2, 5000)
    baseline, coverage = masked_blur(temperature, valid, radius, support=0.85)
    x_grad = sobel(baseline, axis=1, mode="nearest") * 125 / scale
    y_grad = sobel(baseline, axis=0, mode="nearest") * 125 / scale
    magnitude = np.hypot(x_grad, y_grad)
    measured = coverage & valid & selected
    edges = measured & (magnitude >= threshold)
    kept, component, sizes = filled_components(edges, limit, connectivity=8)
    candidate = [int(i) for i in np.argsort(-sizes, kind="stable") if i and sizes[i] >= limit][:24]
    table = []
    for lookup in candidate:
        focus = component == lookup
        y, x = np.where(focus)
        values = magnitude[focus]
        mean_grads = np.asarray([np.mean(x_grad[focus]), np.mean(y_grad[focus])])
        direction = rounded(compass_angle(*mean_grads), 2) if np.linalg.norm(mean_grads) > 1e-7 else None
        table.append(
            {
                "edge": len(table) + 1, "pixels": int(values.size), "centroid": [rounded(x.mean()), rounded(y.mean())],
                "median_c_per_m": rounded(np.median(values), 2), "strongest_c_per_m": rounded(values.max(), 2),
                "warming_direction_deg": direction,
                "window": [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
            }
        )
    return {
        "title": "Surface transition bands",
        "annotation": polygon.tolist(),
        "statistics": {
            "edge_components": int(np.count_nonzero(sizes[1:] >= limit)), "transition_pixels": int(kept.sum()),
            "supported_pixels": int(measured.sum()), "threshold_c_per_m": threshold,
        },
        "bands": table,
        "legend": "Temperature-gradient magnitude after support-aware local smoothing.",
    }, {"main": np.where(measured, magnitude, np.nan), "support": measured, "selection": kept, "x_gradient": x_grad, "y_gradient": y_grad}


def patch_anomalies(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    temperature, valid = surface_from_frame(frame)
    local = value_range(params.get("background_px", 14), "Background scale (pixels)", 3, 65)
    detail = value_range(params.get("detail_px", 1.2), "Detail scale (pixels)", 0.7, 8)
    threshold = value_range(params.get("offset_c", 1.9), "Anomaly threshold", 0.15, 18)
    minimum = integer(params.get("minimum_pixels", 20), "Minimum zone pixels", 4, 24000)
    if detail >= local:
        raise InputError("Set the wall background scale larger than the detail scale.")
    detail_plane, detail_support = masked_blur(temperature, valid, detail, 0.78)
    average_plane, background_support = masked_blur(temperature, valid, local, 0.55)
    use = valid & selected & detail_support & background_support
    departure = np.where(use, detail_plane - average_plane, np.nan)
    warm, _, _ = filled_components(use & (departure >= threshold), minimum, connectivity=8)
    cool, _, _ = filled_components(use & (departure <= -threshold), minimum, connectivity=8)
    scale = frame.metadata.mm_per_pixel
    warmer, warmth = component_table(warm, departure, scale)
    cooler, coolness = component_table(cool, departure, scale)
    values = departure[use]
    median, spread = robust_location(values) if len(values) else (np.nan, np.nan)
    return {
        "title": "Local thermal anomalies",
        "annotation": vertices.tolist(),
        "statistics": {
            "normal_background_spread_c": rounded(spread),
            "warm_zone_count": warmth, "cool_zone_count": coolness, "median_difference_c": rounded(median),
            "warm_area_m2": rounded(square_metres(warm.sum(), scale), 6),
            "cool_area_m2": rounded(square_metres(cool.sum(), scale), 6),
        },
        "warm_zones": warmer, "cool_zones": cooler,
        "legend": "Difference from a local wall background, in degrees Celsius.",
    }, {"main": departure, "support": use, "warm": warm, "cold": cool, "reference": average_plane}
