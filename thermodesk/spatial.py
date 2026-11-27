"""Pixel-centre coordinates, support masks and geometric sampling."""

from dataclasses import dataclass
from math import atan2, ceil, degrees

import numpy as np
from scipy.ndimage import distance_transform_edt, label, map_coordinates

from .values import InputError, point, sequence


def image_points(payload, shape, name, minimum=2, maximum=40):
    points = [point(item, name) for item in sequence(payload, name, minimum, maximum)]
    height, width = shape
    for x, y in points:
        if not (-0.5 <= x <= width - 0.5 and -0.5 <= y <= height - 0.5):
            raise InputError(f"{name} must lie within the image edges.")
    return np.asarray(points, dtype=np.float64)


def rectangle(payload, shape):
    corners = image_points(payload, shape, "Rectangle", 2, 2)
    start = np.ceil(corners.min(axis=0)).astype(int)
    end = np.floor(corners.max(axis=0)).astype(int) + 1
    if np.any(start >= end):
        raise InputError("The rectangle does not cover a pixel centre.")
    return slice(start[1], end[1]), slice(start[0], end[0])


def whole_frame(shape):
    height, width = shape
    return [[-0.5, -0.5], [width - 0.5, -0.5], [width - 0.5, height - 0.5], [-0.5, height - 0.5]]


def polygon_area(points):
    shifted = np.roll(points, -1, axis=0)
    return float(abs(np.sum(points[:, 0] * shifted[:, 1] - shifted[:, 0] * points[:, 1])) * 0.5)


def _on_segments(a, b, c):
    return np.all(np.minimum(a, b) - 1e-8 <= c) and np.all(c <= np.maximum(a, b) + 1e-8)


def _side(a, b, c):
    delta = b - a
    other = c - a
    cross = delta[0] * other[1] - delta[1] * other[0]
    if abs(cross) < 1e-8:
        return 0
    return 1 if cross > 0 else -1


def _intersects(a, b, c, d):
    s1, s2 = _side(a, b, c), _side(a, b, d)
    s3, s4 = _side(c, d, a), _side(c, d, b)
    if s1 * s2 < 0 and s3 * s4 < 0:
        return True
    return (
        (s1 == 0 and _on_segments(a, b, c))
        or (s2 == 0 and _on_segments(a, b, d))
        or (s3 == 0 and _on_segments(c, d, a))
        or (s4 == 0 and _on_segments(c, d, b))
    )


def polygon_vertices(payload, shape):
    points = image_points(payload, shape, "Polygon points", 3, 48)
    count = len(points)
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        if np.linalg.norm(a - b) < 1e-8:
            raise InputError("Two consecutive polygon points coincide.")
        for j in range(i + 2, count):
            if i == 0 and j == count - 1:
                continue
            c, d = points[j], points[(j + 1) % count]
            if _intersects(a, b, c, d):
                raise InputError("The boundary crosses itself.")
    if polygon_area(points) < 0.25:
        raise InputError("The polygon is too small to measure.")
    return points


def polygon_mask(points, shape):
    height, width = shape
    xmin, ymin = np.maximum(np.ceil(points.min(axis=0)).astype(int), [0, 0])
    xmax, ymax = np.minimum(np.floor(points.max(axis=0)).astype(int), [width - 1, height - 1])
    mask = np.zeros(shape, dtype=bool)
    if xmin > xmax or ymin > ymax:
        return mask
    y, x = np.ogrid[ymin : ymax + 1, xmin : xmax + 1]
    within = np.zeros((len(y), x.shape[1]), dtype=bool)
    boundary = np.zeros_like(within)
    for start, end in zip(points, np.roll(points, -1, axis=0), strict=True):
        dx, dy = end - start
        x0, y0 = start
        cross = dx * (y - y0) - dy * (x - x0)
        margin = max(abs(dx), abs(dy)) * 1e-8
        boundary |= (
            (np.abs(cross) <= margin)
            & (x >= min(x0, end[0]))
            & (x <= max(x0, end[0]))
            & (y >= min(y0, end[1]))
            & (y <= max(y0, end[1]))
        )
        if abs(dy) > 1e-10:
            passes = (y0 > y) != (end[1] > y)
            x_edge = x0 + (y - y0) * dx / dy
            within ^= passes & (x < x_edge)
    mask[ymin : ymax + 1, xmin : xmax + 1] = within | boundary
    return mask


def read_polygon(payload, shape):
    boundary = polygon_vertices(payload if payload is not None else whole_frame(shape), shape)
    return boundary, polygon_mask(boundary, shape)


def sample(image, valid, points, min_support=0.98):
    coords = np.asarray(points, dtype=float)
    axes = np.stack([coords[..., 1], coords[..., 0]], axis=0)
    image = np.asarray(image, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(image)
    numerator = map_coordinates(np.where(valid, image, 0), axes, order=1, mode="grid-constant", cval=0)
    support = map_coordinates(valid.astype(float), axes, order=1, mode="grid-constant", cval=0)
    data = np.full(support.shape, np.nan, dtype=float)
    np.divide(numerator, support, out=data, where=support >= min_support)
    return data, support


def image_grid(shape):
    height, width = shape
    y, x = np.indices((height, width), dtype=float)
    return np.stack([x, y], axis=-1)


def warp(image, valid, matrix, output_shape, min_support=0.98):
    try:
        backward = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise InputError("The transform cannot be inverted.") from exc
    grid = image_grid(output_shape)
    sampled = apply_transform(grid, backward)
    return sample(image, valid, sampled, min_support)


def apply_transform(points, matrix):
    linear = np.einsum("...k,jk->...j", points, matrix[:, :2]) + matrix[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        mapped = linear[..., :2] / linear[..., 2, np.newaxis]
    return np.where(np.isfinite(mapped), mapped, -1e8)


def distance_to_invalid(mask, sampling=1.0):
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    data = distance_transform_edt(padded, sampling=sampling)
    return data[1:-1, 1:-1]


def largest_component(mask, connectivity=4):
    structure = np.ones((3, 3), dtype=bool) if connectivity == 8 else None
    components, count = label(mask, structure=structure)
    if not count:
        return np.zeros_like(mask)
    counts = np.bincount(components.ravel(), minlength=count + 1)
    counts[0] = 0
    return components == np.argmax(counts)


def filled_components(mask, minimum, connectivity=4):
    structure = np.ones((3, 3), dtype=bool) if connectivity == 8 else None
    components, count = label(mask, structure=structure)
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    keep = sizes >= minimum
    keep[0] = False
    return keep[components], components, sizes


@dataclass(frozen=True)
class LineSamples:
    pixels: np.ndarray
    tangents: np.ndarray
    distances: np.ndarray
    segment: np.ndarray
    length: float


def along_line(vertices, pitch, mm_per_pixel, max_samples=3500):
    delta = np.diff(vertices, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if len(lengths) < 1 or np.any(lengths < 1e-6):
        raise InputError("A profile needs distinct consecutive vertices.")
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = cumulative[-1]
    count = int(ceil(total / pitch)) + 1
    if count > max_samples:
        raise InputError("The requested spacing creates too many profile samples.")
    distance = np.linspace(0, total, count)
    segment = np.minimum(np.searchsorted(cumulative, distance, side="right") - 1, len(lengths) - 1)
    directions = delta[segment] / lengths[segment, None]
    points = vertices[segment] + directions * (distance - cumulative[segment])[:, None]
    return LineSamples(points, directions, distance * mm_per_pixel, segment, total * mm_per_pixel)


def compass_angle(dx, dy):
    return (degrees(atan2(dx, -dy)) + 360.0) % 360.0
