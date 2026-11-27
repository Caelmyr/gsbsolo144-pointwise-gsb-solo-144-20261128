"""Cross-capture temperature history and transient leakage maps."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import least_squares

from .radiometry import robust_location, surface_from_frame
from .regions import component_table, square_metres
from .spatial import filled_components, read_polygon, warp
from .values import InputError, finite_list, instant, integer, mapping, rounded, value_range, sequence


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


def _region_reading(region, observation, min_cover):
    requested = int(region.sum())
    if requested < 4:
        return np.nan, np.nan, 0, 0.0
    include = region & observation.valid
    size = int(include.sum())
    coverage = size / requested
    if size and coverage >= min_cover:
        median, spread = robust_location(observation.temperature[include])
    else:
        median, spread = np.nan, np.nan
    return median, spread, size, coverage


def _threshold_crossing(adjusted, medians, threshold):
    below = np.isfinite(medians) & (medians < threshold)
    block = {"crossing_c": rounded(threshold), "status": "not_observed"}
    if not np.any(below):
        note = "No measured reading fell below this temperature during the captured series."
        if np.any(~np.isfinite(medians)):
            note += " Unmeasured captures leave a crossing inside those gaps unconfirmable."
        block["note"] = note
        return block
    first = int(np.argmax(below))
    earlier = np.isfinite(medians[:first]) & (medians[:first] >= threshold)
    last_above = int(np.max(np.nonzero(earlier))) if np.any(earlier) else None
    block["first_below"] = adjusted[first].stamp
    block["first_below_min"] = rounded(adjusted[first].minutes)
    if last_above is not None and first == last_above + 1:
        block["status"] = "bracketed"
        block["bracket_start"] = adjusted[last_above].stamp
        block["bracket_end"] = adjusted[first].stamp
        block["bracket_start_min"] = rounded(adjusted[last_above].minutes)
        block["bracket_end_min"] = rounded(adjusted[first].minutes)
        block["note"] = "The crossing is bracketed by two adjacent measured captures."
    else:
        block["status"] = "unconfirmed"
        start = adjusted[last_above] if last_above is not None else adjusted[0]
        block["unconfirmed"] = [
            {
                "start": start.stamp,
                "end": adjusted[first].stamp,
                "start_min": rounded(start.minutes),
                "end_min": rounded(adjusted[first].minutes),
            }
        ]
        block["note"] = (
            "An unmeasured capture inside this span leaves the crossing time unconfirmed."
            if last_above is not None
            else "No earlier measured reading sits above the threshold, so the crossing may predate the first capture."
        )
    return block


def cooling_history(frames, params, trace=None):
    adjusted = registered_epochs(frames, params, 4)
    min_cover = value_range(params.get("minimum_cover", 0.7), "Usable coverage", 0.2, 1)
    threshold = params.get("crossing_c")
    threshold = None if threshold in (None, "") else value_range(threshold, "Crossing temperature", -80, 150)
    if trace is None:
        outline, region = read_polygon(params.get("points"), adjusted[0].valid.shape)
        output = temperatures_at(region, adjusted, min_cover)
        selection = region
    else:
        if len(trace) != len(adjusted):
            raise InputError("The saved cold trace does not line up with these captures.")
        output = [_region_reading(region, observation, min_cover) for region, observation in zip(trace, adjusted, strict=True)]
        if not any(np.isfinite(row[0]) for row in output):
            raise InputError("The saved cold trace has no sufficiently measured region in these captures.")
        selection = np.any(np.stack(trace), axis=0)
    median, spread, size, coverage = np.asarray(output).T
    minutes = np.asarray([sample.minutes for sample in adjusted])
    fit, curve = model_cooling(minutes, median, spread)
    valid = np.count_nonzero(np.isfinite(median))
    report = {
        "title": "Cooling history",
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
    if trace is None:
        report["annotation"] = outline.tolist()
    else:
        report["statistics"]["region_source"] = "saved cold trace"
    if threshold is not None:
        crossing = _threshold_crossing(adjusted, median, threshold)
        report["threshold"] = crossing
        report["profile"] = {"minutes": finite_list(minutes), "surface_c": finite_list(median)}
        report["statistics"]["crossing_c"] = rounded(threshold)
        report["statistics"]["crossing"] = crossing["status"]
        for row, estimate in zip(report["values"], median, strict=True):
            row["below_threshold"] = bool(np.isfinite(estimate) and estimate < threshold)
    final = adjusted[-1]
    return report, {"main": final.temperature, "support": final.valid, "selection": selection}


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


def _cold_detections(epochs, selected, drop_c, radius, minimum):
    detections = []
    supports = []
    depressions = []
    for epoch in epochs:
        local, confidence = _reliable_background(epoch.temperature, epoch.valid, radius)
        strong = confidence & epoch.valid & selected
        depression = np.where(strong, local - epoch.temperature, 0.0)
        keep, labels, _ = filled_components(strong & (depression >= drop_c), minimum, connectivity=8)
        found = []
        for identity in np.unique(labels[keep]):
            region = labels == identity
            weights = depression[region]
            rows, cols = np.nonzero(region)
            found.append(
                {
                    "mask": region,
                    "centre": (
                        float(np.average(cols, weights=weights)),
                        float(np.average(rows, weights=weights)),
                    ),
                    "pixels": int(region.sum()),
                    "median_c": float(np.median(epoch.temperature[region])),
                    "depression_c": float(np.mean(weights)),
                }
            )
        detections.append(found)
        supports.append(strong)
        depressions.append(depression)
    return detections, supports, depressions


def _step_between(first, second):
    return float(np.hypot(first[0] - second[0], first[1] - second[1]))


def _transit_clear(epoch, selected, start, end, first_leg, second_leg):
    rows, cols = np.indices(epoch.valid.shape, dtype=float)
    from_start = (cols - start[0]) ** 2 + (rows - start[1]) ** 2 <= first_leg ** 2
    to_end = (cols - end[0]) ** 2 + (rows - end[1]) ** 2 <= second_leg ** 2
    zone = selected & from_start & to_end
    return int(zone.sum()), bool(not np.any(zone & epoch.valid))


def _trace_links(epochs, detections, selected, speed_px):
    links = {}
    transit_zones = {}
    for index, found in enumerate(detections):
        for a, det in enumerate(found):
            options = []
            if index + 1 < len(epochs):
                reach = speed_px * (epochs[index + 1].minutes - epochs[index].minutes)
                for b, other in enumerate(detections[index + 1]):
                    step = _step_between(det["centre"], other["centre"])
                    if step <= reach:
                        options.append((False, step, index + 1, b, 0))
            if index + 2 < len(epochs):
                first_leg = speed_px * (epochs[index + 1].minutes - epochs[index].minutes)
                second_leg = speed_px * (epochs[index + 2].minutes - epochs[index + 1].minutes)
                for b, other in enumerate(detections[index + 2]):
                    step = _step_between(det["centre"], other["centre"])
                    if step <= first_leg + second_leg:
                        zone, clear = _transit_clear(
                            epochs[index + 1], selected, det["centre"], other["centre"], first_leg, second_leg
                        )
                        if clear:
                            options.append((True, step, index + 2, b, zone))
            if options:
                gap, _, target, b, zone = min(options, key=lambda item: (item[0], item[1]))
                links[(index, a)] = (target, b, gap)
                if gap:
                    transit_zones[(index, a)] = zone
    return links, transit_zones


def _chain_tracks(detections, links):
    claimed = set()
    tracks = []
    for index, found in enumerate(detections):
        for a in range(len(found)):
            if (index, a) in claimed:
                continue
            claimed.add((index, a))
            steps = [(index, a, False)]
            gaps = 0
            current = (index, a)
            while current in links:
                target, b, gap = links[current]
                if (target, b) in claimed or (gap and gaps):
                    break
                claimed.add((target, b))
                gaps += int(gap)
                steps.append((target, b, gap))
                current = (target, b)
            tracks.append(steps)
    return tracks


def _trace_candidates(tracks):
    candidates = []
    for steps in tracks:
        if len(steps) < 2:
            continue
        gaps = [pos for pos, step in enumerate(steps) if step[2]]
        candidates.append({"kind": "bridged" if gaps else "continuous", "steps": steps})
        for pos in gaps:
            before = steps[:pos]
            after = [(index, a, False) for index, a, _ in steps[pos:]]
            if len(before) >= 2:
                candidates.append({"kind": "segment", "steps": before})
            if len(after) >= 2:
                candidates.append({"kind": "segment", "steps": after})
    return candidates


def _candidate_summary(candidate, number, epochs):
    steps = candidate["steps"]
    first = epochs[steps[0][0]]
    last = epochs[steps[-1][0]]
    return {
        "candidate": number,
        "kind": candidate["kind"],
        "first_time": first.stamp,
        "last_time": last.stamp,
        "detections": len(steps),
        "span_minutes": rounded(last.minutes - first.minutes),
        "gap_crossing": any(step[2] for step in steps),
    }


def cold_trace(frames, params):
    epochs = registered_epochs(frames, params)
    polygon, selected = read_polygon(params.get("points"), epochs[0].temperature.shape)
    drop_c = value_range(params.get("drop_c", 1.0), "Minimum local cooling", 0.1, 35)
    radius = value_range(params.get("reference_radius", 12), "Local reference radius (px)", 1.5, 48)
    speed = value_range(params.get("max_speed_mm_min", 60), "Maximum trace speed", 0.1, 5000)
    minimum = integer(params.get("minimum_pixels", 4), "Minimum cold region", 2, 400)
    choice = integer(params.get("candidate", 0), "Trace candidate", 0, 64)
    scale = frames[0].metadata.mm_per_pixel
    detections, supports, depressions = _cold_detections(epochs, selected, drop_c, radius, minimum)
    links, transit_zones = _trace_links(epochs, detections, selected, speed / scale)
    candidates = _trace_candidates(_chain_tracks(detections, links))
    if not candidates:
        raise InputError("No cold regions chain across these captures at the entered speed limit.")
    summaries = [_candidate_summary(candidate, number + 1, epochs) for number, candidate in enumerate(candidates)]
    if choice and not 1 <= choice <= len(candidates):
        raise InputError(f"Trace candidate must be between 1 and {len(candidates)}.")
    if len(candidates) > 1 and not choice:
        listing = "; ".join(
            f"{row['candidate']}: {row['kind']} over {row['detections']} captures ({row['span_minutes']} min)"
            for row in summaries
        )
        raise InputError("Several cold traces match the speed limit. Set Trace candidate to pick the main finding: " + listing)
    picked = (choice or 1) - 1
    steps = candidates[picked]["steps"]
    union = np.zeros(selected.shape, dtype=bool)
    planes = [np.zeros(selected.shape, dtype=bool) for _ in epochs]
    rows = []
    largest_step = 0.0
    previous_det = None
    previous_key = None
    for epoch_index, det_index, follows_gap in steps:
        det = detections[epoch_index][det_index]
        planes[epoch_index] = det["mask"]
        union |= det["mask"]
        if previous_det is not None:
            largest_step = max(largest_step, _step_between(previous_det["centre"], det["centre"]) * scale)
        row = {
            "time": epochs[epoch_index].stamp,
            "elapsed_min": rounded(epochs[epoch_index].minutes),
            "centre_x": rounded(det["centre"][0]),
            "centre_y": rounded(det["centre"][1]),
            "pixels": det["pixels"],
            "median_c": rounded(det["median_c"]),
            "depression_c": rounded(det["depression_c"]),
            "follows_gap": bool(follows_gap),
        }
        if follows_gap and previous_key is not None:
            row["transit_unmeasured_pixels"] = transit_zones.get(previous_key, 0)
        rows.append(row)
        previous_det = det
        previous_key = (epoch_index, det_index)
    observed = np.count_nonzero(np.stack(supports), axis=0)
    mean_depression = np.divide(
        np.sum(np.stack(depressions), axis=0), observed,
        out=np.zeros(selected.shape, dtype=float), where=observed > 0,
    )
    report = {
        "title": "Cold trace tracking",
        "annotation": polygon.tolist(),
        "statistics": {
            "captures": len(epochs),
            "track_detections": len(rows),
            "track_span_minutes": rounded(epochs[steps[-1][0]].minutes - epochs[steps[0][0]].minutes),
            "gap_crossings": int(sum(1 for step in steps if step[2])),
            "candidates": len(candidates),
            "chosen_candidate": picked + 1,
            "largest_step_mm": rounded(largest_step, 1),
            "speed_limit_mm_min": rounded(speed),
        },
        "candidates": summaries,
        "track": rows,
        "legend": "Cold regions measured in the original captures are chained while their centres move no faster "
        "than the entered speed; one capture may be crossed only where the whole transit wall was unmeasured.",
    }
    arrays = {
        "main": np.where(observed > 0, mean_depression, np.nan),
        "support": observed > 0,
        "anomaly": union,
    }
    arrays.update({f"trace_{index}": plane for index, plane in enumerate(planes)})
    return report, arrays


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
