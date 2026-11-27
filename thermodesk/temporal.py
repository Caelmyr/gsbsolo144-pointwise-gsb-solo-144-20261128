"""Cross-capture temperature history and transient leakage maps."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import least_squares

from .radiometry import robust_location, surface_from_frame
from .regions import component_table, square_metres
from .spatial import read_polygon, warp
from .values import InputError, finite_list, instant, mapping, rounded, value_range, sequence


@dataclass(frozen=True)
class Epoch:
    stamp: str
    minutes: float
    temperature: np.ndarray
    valid: np.ndarray
    shift: tuple[float, float]


def registered_epochs(frames, params, count=3):
    if not count <= len(frames) <= 16:
        raise InputError(f"Select {count} to 16 timed captures.")
    shifts = sequence(params.get("shifts") or [{} for _ in frames], "Capture alignment", len(frames), len(frames))
    entries = []
    for frame, shift in zip(frames, shifts, strict=True):
        shift = mapping(shift, "Capture alignment")
        x = value_range(shift.get("x", 0), "Frame offset x", -1024, 1024)
        y = value_range(shift.get("y", 0), "Frame offset y", -1024, 1024)
        entries.append((instant(frame.metadata.captured_at), frame, x, y))
    entries.sort(key=lambda item: item[0])
    measurements = [item[0] for item in entries]
    if len(set(measurements)) != len(measurements):
        raise InputError("Temporal captures must use different timestamps.")
    reference_shape = frames[0].shape
    if np.prod(reference_shape) * len(frames) > 5_000_000:
        raise InputError("Select fewer frames or use smaller captures for the temporal analysis.")
    start = measurements[0]
    result = []
    for stamp, frame, x, y in entries:
        data, valid = surface_from_frame(frame)
        if data.shape != reference_shape or x or y:
            aligned, _ = warp(data, valid, np.array([[1, 0, x], [0, 1, y], [0, 0, 1]]), reference_shape)
            data = aligned
            valid = np.isfinite(data)
        result.append(Epoch(stamp.isoformat(), (stamp - start).total_seconds() / 60.0, data, valid, (x, y)))
    return result


def temperatures_at(region, epochs, min_support):
    requested = int(region.sum())
    if requested < 4:
        raise InputError("Select a surface patch with at least four pixels.")
    values = []
    for observation in epochs:
        include = region & observation.valid
        size = int(include.sum())
        coverage = size / requested
        if size and coverage >= min_support:
            median, spread = robust_location(observation.temperature[include])
        else:
            median, spread = np.nan, np.nan
        values.append((median, spread, size, coverage))
    return values


def model_cooling(minutes, medians, spread):
    usable = np.isfinite(medians)
    measured = medians[usable]
    time = minutes[usable]
    weights = 1 / np.maximum(0.15, spread[usable])
    if len(time) < 4 or time[-1] - time[0] < 0.5:
        return {"available": False, "reason": "Four usable captures spanning half a minute are needed."}, np.full_like(minutes, np.nan)
    if np.ptp(measured) < 0.15:
        return {"available": False, "reason": "The measured patch is essentially stable."}, np.full_like(minutes, np.nan)
    t0 = float(time[0])
    elapsed = time - t0
    initial = [float(measured[-1]), float(measured[0] - measured[-1]), max(0.1, elapsed[-1] / 2)]
    bound = max(0.2, float(elapsed[-1]) * 40)

    def predict(parameters, x):
        floor, departure, tau = parameters
        return floor + departure * np.exp(-np.maximum(x - t0, 0) / tau)

    fit = least_squares(
        lambda p: (predict(p, time) - measured) * weights,
        x0=initial, bounds=([-150, -300, 0.03], [300, 300, bound]), loss="soft_l1", max_nfev=400
    )
    floor, departure, tau = fit.x
    error = np.sqrt(np.mean((predict(fit.x, time) - measured) ** 2))
    quality = np.sum((predict(fit.x, time) - measured) ** 2) / np.sum((measured - np.mean(measured)) ** 2)
    return {
        "available": bool(fit.success and error < 1.5 and tau < bound * 0.995),
        "estimated_long_run_c": rounded(floor),
        "initial_departure_c": rounded(departure),
        "decay_minutes": rounded(tau, 2),
        "half_time_minutes": rounded(tau * np.log(2), 2),
        "rms_c": rounded(error),
        "variance_explained": rounded(1 - quality, 3),
        "direction": "cooling" if departure > 0 else "warming",
    }, predict(fit.x, minutes)


def cooling_history(frames, params):
    adjusted = registered_epochs(frames, params, 4)
    outline, region = read_polygon(params.get("points"), adjusted[0].valid.shape)
    min_cover = value_range(params.get("minimum_cover", 0.7), "Usable coverage", 0.2, 1)
    output = temperatures_at(region, adjusted, min_cover)
    median, spread, size, coverage = np.asarray(output).T
    minutes = np.asarray([sample.minutes for sample in adjusted])
    fit, curve = model_cooling(minutes, median, spread)
    valid = np.count_nonzero(np.isfinite(median))
    report = {
        "title": "Cooling history",
        "annotation": outline.tolist(),
        "statistics": {
            "captures": len(adjusted),
            "supported_captures": int(valid),
            "duration_minutes": rounded(minutes[-1], 2),
            "fit_is_usable": fit["available"],
        },
        "fit": fit,
        "values": [
            {
                "time": capture.stamp,
                "elapsed_min": rounded(capture.minutes),
                "median_c": rounded(estimate),
                "spread_c": rounded(dispersion),
                "sample_pixels": int(count),
                "coverage": rounded(keep, 4),
                "fit_c": rounded(expected),
                "offset": list(capture.shift),
            }
            for capture, estimate, dispersion, count, keep, expected in zip(
                adjusted, median, spread, size, coverage, curve, strict=True
            )
        ],
    }
    final = adjusted[-1]
    return report, {"main": final.temperature, "support": final.valid, "selection": region}


def _reliable_background(values, support, width):
    sums = gaussian_filter(np.where(support, values, 0), width, mode="constant")
    mass = gaussian_filter(support.astype(float), width, mode="constant")
    local = np.divide(sums, mass, out=np.zeros_like(sums), where=mass >= 0.45)
    return local, mass >= 0.45


def dynamic_leakage(frames, params):
    adjusted = registered_epochs(frames, params)
    polygon, selected = read_polygon(params.get("points"), adjusted[0].temperature.shape)
    min_temperature = value_range(params.get("drop_c", 1.0), "Minimum local cooling", 0.1, 35)
    background_width = value_range(params.get("reference_radius", 12), "Local reference radius (px)", 1.5, 48)
    persistence = value_range(params.get("persistence", 0.7), "Minimum event persistence", 0.15, 1)
    minimum = value_range(params.get("minimum_observation", 0.6), "Minimum capture coverage", 0.15, 1)
    supports = []
    depressions = []
    for epoch in adjusted:
        local, confidence = _reliable_background(epoch.temperature, epoch.valid, background_width)
        strong = confidence & epoch.valid & selected
        depressions.append(np.where(strong, local - epoch.temperature, 0))
        supports.append(strong)
    evidence = np.stack(supports, axis=0)
    difference = np.stack(depressions, axis=0)
    exceed = (difference >= min_temperature) & evidence
    seen = np.count_nonzero(evidence, axis=0)
    confirmed = np.count_nonzero(exceed, axis=0)
    eligible = seen >= max(2, len(adjusted) * minimum)
    observed_persistence = np.divide(confirmed, seen, out=np.zeros_like(seen, dtype=float), where=seen > 0)
    marked = eligible & (observed_persistence >= persistence)
    mean_drop = np.divide(np.sum(difference, axis=0), seen, out=np.zeros_like(seen, dtype=float), where=seen > 0)
    items, count = component_table(marked, mean_drop, frames[0].metadata.mm_per_pixel)
    total_selected = max(1, int(selected.sum()))
    table = [
        {
            "time": epoch.stamp,
            "minutes": rounded(epoch.minutes),
            "sample_support_pixels": int(used.sum()),
            "anomaly_pixels": int(flagged.sum()),
            "supported_fraction": rounded(used.sum() / total_selected),
        }
        for epoch, used, flagged in zip(adjusted, evidence, exceed, strict=True)
    ]
    return {
        "title": "Transient cold draft",
        "annotation": polygon.tolist(),
        "statistics": {
            "capture_count": len(adjusted),
            "eligible_pixels": int(eligible.sum()),
            "transient_components": count,
            "detected_m2": rounded(square_metres(marked.sum(), frames[0].metadata.mm_per_pixel), 6),
            "persistent_pixels": int(marked.sum()),
        },
        "captures": table,
        "components": items,
        "legend": "The map records the fraction of supported captures with local cooling.",
    }, {
        "main": np.where(eligible, observed_persistence, np.nan), "support": eligible,
        "anomaly": marked, "capture_support": seen, "average_departure": mean_drop,
    }


def pulse_change(frames, params):
    epochs = registered_epochs(frames, params, 2)
    vertices, selection = read_polygon(params.get("points"), epochs[0].temperature.shape)
    change_min = value_range(params.get("minimum_c", 0.6), "Minimum measurable temperature change", 0.1, 20)
    before = epochs[0]
    after = epochs[-1]
    supported = before.valid & after.valid & selection
    shift = np.where(supported, after.temperature - before.temperature, np.nan)
    warming = supported & (shift >= change_min)
    cooling = supported & (shift <= -change_min)
    if not np.any(supported):
        raise InputError("The first and last captures have no common measured support in this area.")
    exposure = max(0.000001, after.minutes - before.minutes)
    return {
        "title": "Temperature change rate",
        "annotation": vertices.tolist(),
        "statistics": {
            "duration_min": rounded(exposure, 5),
            "warming_pixels": int(warming.sum()),
            "cooling_pixels": int(cooling.sum()),
            "median_change_c": rounded(np.nanmedian(shift)),
            "median_c_per_min": rounded(np.nanmedian(shift) / exposure),
        },
        "begin": before.stamp,
        "end": after.stamp,
    }, {"main": shift / exposure, "support": supported, "cooling": cooling, "warming": warming}
