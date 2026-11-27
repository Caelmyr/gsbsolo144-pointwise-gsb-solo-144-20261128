"""Pair visible structure and temperature without changing detector readings."""

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from .radiometry import surface_from_frame
from .render import heatmap, palette_rgb
from .spatial import polygon_mask, polygon_vertices, read_polygon
from .values import InputError, integer, mapping, rounded, sequence, value_range


def grayscale(rgb):
    return np.dot(rgb / 255, (0.2126, 0.7152, 0.0722))


def structural_relief(frame, params):
    if frame.optical is None:
        raise InputError("This operation needs an aligned visible reference image.")
    points, selection = read_polygon(params.get("points"), frame.shape)
    sigma = value_range(params.get("radius_px", 1.5), "Visible edge smoothing", 0.5, 15)
    threshold = value_range(params.get("edge_threshold", 0.12), "Visible edge threshold", 0.01, 2)
    pre = gaussian_filter(grayscale(frame.optical), sigma, mode="nearest")
    g_x = sobel(pre, axis=1, mode="nearest") / 4
    g_y = sobel(pre, axis=0, mode="nearest") / 4
    contrast = np.hypot(g_x, g_y)
    temperature, valid = surface_from_frame(frame)
    evidence = selection & valid
    structural = contrast >= threshold
    paired = evidence & structural
    stable = evidence & ~structural
    used = contrast[selection]
    return {
        "title": "Registered visible edges",
        "annotation": points.tolist(),
        "statistics": {
            "characterised_pixels": int(evidence.sum()), "edge_pixels_with_temperature": int(paired.sum()),
            "edge_pixels_without_temperature": int(np.count_nonzero(selection & ~valid & structural)),
            "measured_edge_median_c": rounded(np.median(temperature[paired])) if np.any(paired) else None,
            "measured_field_median_c": rounded(np.median(temperature[stable])) if np.any(stable) else None,
            "median_visible_edge_strength": rounded(np.median(used), 5) if len(used) else None,
        },
        "legend": "Visible edge support does not replace unmeasured thermal pixels.",
    }, {"main": np.where(evidence, temperature, np.nan), "support": evidence, "selection": paired, "optical_edge_strength": contrast}


def visible_thermal_image(frame, params):
    if frame.optical is None:
        raise InputError("No aligned visible image is stored with this capture.")
    tradeoff = value_range(params.get("thermal_weight", 0.66), "Thermal overlay opacity", 0, 1)
    surface, valid = surface_from_frame(frame)
    thermal, interval = heatmap(surface, valid, params)
    mixture = (1 - tradeoff) * frame.optical.astype(float) + tradeoff * thermal
    image = np.where(valid[..., None], np.rint(mixture), frame.optical)
    return image.astype(np.uint8), interval
