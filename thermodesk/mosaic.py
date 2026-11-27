"""Assemble surveyed adjacent wall frames on a measured common grid."""

from dataclasses import dataclass

import numpy as np

from .radiometry import surface_from_frame
from .spatial import distance_to_invalid, image_grid, sample
from .values import InputError, mapping, member, rounded, sequence, value_range


@dataclass(frozen=True)
class Tile:
    image: np.ndarray
    valid: np.ndarray
    name: str
    offset: tuple[float, float]
    confidence: float


@dataclass(frozen=True)
class Assembly:
    low_x: int
    low_y: int
    extent: tuple
    series: np.ndarray
    weights: np.ndarray
    combined: np.ndarray
    fully_valid: np.ndarray
    dominant: np.ndarray
    inconsistent: np.ndarray
    contributors: np.ndarray
    disagreement: np.ndarray


def tile_set(frames, parameters):
    if not 2 <= len(frames) <= 12:
        raise InputError("The facade layout needs two to twelve capture tiles.")
    coordinates = sequence(parameters.get("tiles"), "Tile positions", len(frames), len(frames))
    reference = frames[0]
    search_limit = max(reference.shape) * 1.75
    target_scale = reference.metadata.mm_per_pixel
    results = []
    for frame, values in zip(frames, coordinates, strict=True):
        entry = mapping(values, "Tile position")
        if abs(frame.metadata.mm_per_pixel / target_scale - 1.0) > 0.02:
            raise InputError("Tiles must have comparable ground pixel scales (within two percent).")
        x = value_range(entry.get("x", 0), "Tile position x (px)", -search_limit, search_limit)
        y = value_range(entry.get("y", 0), "Tile position y (px)", -search_limit, search_limit)
        weight = value_range(entry.get("confidence", 1.0), "Frame confidence", 0.1, 1.0)
        data, support = surface_from_frame(frame)
        results.append(Tile(data, support, frame.metadata.name, (x, y), weight))
    if any(abs(value) > 1e-6 for value in results[0].offset):
        raise InputError("The anchor tile must remain at (0, 0).")
    return results


def wall_extent(tiles):
    boxes = []
    for tile in tiles:
        x, y = tile.offset
        height, width = tile.image.shape
        boxes.append((x, y, x + width, y + height))
    corners = np.asarray(boxes)
    min_x, min_y = np.floor(corners[:, :2].min(axis=0)).astype(int)
    max_x, max_y = np.ceil(corners[:, 2:].max(axis=0)).astype(int)
    full = (max_y - min_y, max_x - min_x)
    if max(full) > 1600 or np.prod(full) * len(tiles) > 8_000_000:
        raise InputError("The tile positions create an assembled surface too large for this workstation.")
    return min_x, min_y, full


def _axis_box(tile, min_x, min_y, assembled_shape):
    x, y = tile.offset
    height, width = tile.image.shape
    top = max(0, int(np.floor(y)) - min_y)
    bottom = min(assembled_shape[0], int(np.ceil(y + height)) - min_y)
    left = max(0, int(np.floor(x)) - min_x)
    right = min(assembled_shape[1], int(np.ceil(x + width)) - min_x)
    return slice(top, bottom), slice(left, right)


def _overlap_table(patches, include_at_least):
    data = []
    for i, main in enumerate(patches):
        for j, other in enumerate(patches[i + 1 :], i + 1):
            mutual = np.isfinite(main) & np.isfinite(other)
            count = int(mutual.sum())
            if count < include_at_least:
                continue
            comparison = other[mutual] - main[mutual]
            magnitude = np.percentile(np.abs(comparison), 90)
            data.append(
                {"first_tile": i + 1, "second_tile": j + 1, "paired_pixels": count,
                 "median_difference_c": rounded(np.median(comparison)), "p90_abs_difference_c": rounded(magnitude)}
            )
    return data


def _cut_anchor(array, x, y, size):
    return array[-y : -y + size[0], -x : -x + size[1]]


def _support_diagnostics(valid, patches, rejected):
    cross_count = np.sum(np.isfinite(patches), axis=0)
    usable_pixels = int(np.count_nonzero(valid))
    return {
        "assembled_pixels": int(valid.size),
        "measured_pixels": usable_pixels,
        "unmeasured_pixels": int(valid.size - usable_pixels),
        "shared_pixels": int(np.count_nonzero(cross_count >= 2)),
        "conflicting_pixels": int(np.count_nonzero(rejected)),
        "tiles": len(patches),
    }


def assembled_surface(tiles, params):
    low_x, low_y, extent = wall_extent(tiles)
    sampling = value_range(params.get("min_support", 0.98), "Required tile support", 0.5, 1)
    feather = value_range(params.get("feather_px", 10), "Feathering distance", 2, 90)
    conflict_c = value_range(params.get("max_conflict_c", 2.0), "Maximum temperature disagreement", 0.05, 30)
    policy = member(params.get("blend", "interior"), ("interior", "sharp"), "Blend policy")
    grid = image_grid(extent) + [low_x, low_y]
    planes = []
    confidences = []
    for tile in tiles:
        rows, cols = _axis_box(tile, low_x, low_y, extent)
        points = grid[rows, cols] - tile.offset
        data, support = sample(tile.image, tile.valid, points, sampling)
        radial = distance_to_invalid(tile.valid)
        distance, _ = sample(radial, tile.valid, points, sampling)
        normalised = (np.clip(np.nan_to_num(distance), 0.1, feather) / feather) * support * tile.confidence
        plane = np.full(extent, np.nan)
        weights = np.zeros(extent)
        plane[rows, cols] = data
        weights[rows, cols] = np.where(np.isfinite(data), normalised, 0)
        planes.append(plane)
        confidences.append(weights)
    series = np.stack(planes)
    weights = np.stack(confidences)
    valid = np.isfinite(series)
    top = np.max(np.where(valid, series, -np.inf), axis=0)
    bottom = np.min(np.where(valid, series, np.inf), axis=0)
    count = np.sum(valid, axis=0)
    disagreement = np.where(count >= 2, top - bottom, np.nan)
    inconsistent = disagreement > conflict_c
    best_source = np.argmax(weights, axis=0)
    best = np.take_along_axis(series, best_source[None, ...], axis=0)[0]
    if policy == "sharp":
        combined = best
    else:
        total = np.sum(weights, axis=0)
        blended = np.divide(
            np.sum(np.where(valid, series, 0) * weights, axis=0), total,
            out=np.full(extent, np.nan), where=total > 0,
        )
        combined = np.where(inconsistent, best, blended)
    fully_valid = np.isfinite(combined)
    return Assembly(low_x, low_y, extent, series, weights, combined, fully_valid, best_source, inconsistent, count, disagreement)


def assemble_wall(frames, params):
    tiles = tile_set(frames, params)
    assembly = assembled_surface(tiles, params)
    low_x, low_y, extent = assembly.low_x, assembly.low_y, assembly.extent
    series = assembly.series
    combined = assembly.combined
    fully_valid = assembly.fully_valid
    inconsistent = assembly.inconsistent
    count = assembly.contributors
    disagreement = assembly.disagreement
    best_source = assembly.dominant
    anchor = frames[0].shape
    slice_for_anchor = lambda array: _cut_anchor(array, low_x, low_y, anchor)
    report = {
        "title": "Stitched wall layout",
        "statistics": _support_diagnostics(fully_valid, series, inconsistent),
        "extent": {"left": int(low_x), "top": int(low_y), "width": int(extent[1]), "height": int(extent[0])},
        "tiles": [
            {"name": tile.name, "tile": i, "x": tile.offset[0], "y": tile.offset[1], "confidence": tile.confidence,
             "visible_support": int(np.isfinite(series[i - 1]).sum())}
            for i, tile in enumerate(tiles, 1)
        ],
        "overlaps": _overlap_table(series, 4),
        "legend": "The review image displays the anchor crop. Registered tile bounds and overlap findings describe the full layout.",
    }
    arrays = {
        "main": slice_for_anchor(combined), "support": slice_for_anchor(fully_valid),
        "uncertain": slice_for_anchor(inconsistent), "contributors": slice_for_anchor(count),
        "disagreement_c": slice_for_anchor(disagreement), "dominant_tile": slice_for_anchor(best_source.astype(int) + 1),
    }
    return report, arrays
