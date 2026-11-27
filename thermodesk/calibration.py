"""Joint camera and contact-meter calibration across several surface patches.

The camera offers only a few emissivity and reflected-temperature settings. Every
patch also carries one contact-meter reading with its own error. A single meter
zero offset must explain every patch that stays in the group, so the solver
intersects the per-patch zero intervals for each camera setting, and only allows
one patch to be set aside when no setting explains the whole group.
"""

from itertools import product

import numpy as np

from .radiometry import reference_check, robust_location, surface_from_frame
from .spatial import read_polygon
from .values import (
    InputError, boolean, integer, mapping, member, rounded, sequence, text_value, value_range,
)


MAX_PATCHES = 8
MAX_CAMERA_VALUES = 8
MAX_SETTINGS = 64
EPSILON = 1e-9


def _camera_values(payload, key, label, low, high, fallback):
    raw = payload.get(key, fallback)
    options = sequence(raw, label, 1, MAX_CAMERA_VALUES)
    return sorted({value_range(value, label, low, high) for value in options})


def _patches(frames, payload):
    if payload.get("patches") is None:
        raise InputError(
            "Add two to eight calibration patches under Additional parameters as JSON: each needs points, "
            "reading_c and error_c."
        )
    drafts = sequence(payload.get("patches"), "Calibration patches", 2, MAX_PATCHES)
    patches = []
    for number, draft in enumerate(drafts, 1):
        item = mapping(draft, "Calibration patch")
        if item.get("points") is None:
            raise InputError("Draw a polygon around every calibration patch.")
        index = integer(item.get("capture_index", 0), f"Patch {number} capture", 0, len(frames) - 1)
        boundary, selected = read_polygon(item["points"], frames[index].shape)
        reading = value_range(item.get("reading_c"), f"Patch {number} contact reading (°C)", -80, 120)
        error = value_range(item.get("error_c", 0.3), f"Patch {number} reading error (°C)", 0.01, 10)
        label = text_value(item.get("label") or f"Patch {number}", f"Patch {number} label", 40)
        patches.append(
            {
                "number": number, "label": label, "capture_index": index, "boundary": boundary,
                "selected": selected, "reading_c": reading, "error_c": error,
            }
        )
    labels = [patch["label"] for patch in patches]
    if len(set(labels)) != len(labels):
        raise InputError("Give every calibration patch a different label.")
    return patches


def _observations(frames, patches, emissivities, reflected_values):
    cache = {}
    for index in sorted({patch["capture_index"] for patch in patches}):
        for emissivity in emissivities:
            for reflected in reflected_values:
                cache[(index, emissivity, reflected)] = surface_from_frame(
                    frames[index], emissivity=emissivity, reflected=reflected, air=frames[index].metadata.indoor_c
                )
    observations = {}
    for emissivity in emissivities:
        for reflected in reflected_values:
            per_patch = []
            for patch in patches:
                temperatures, valid = cache[(patch["capture_index"], emissivity, reflected)]
                counted = patch["selected"] & valid & np.isfinite(temperatures)
                values = temperatures[counted]
                if len(values) < 4:
                    per_patch.append(None)
                    continue
                centre, spread = robust_location(values)
                per_patch.append({"observed_c": float(centre), "spread_c": float(spread), "samples": int(len(values))})
            observations[(emissivity, reflected)] = per_patch
    return observations


def _candidate(emissivity, reflected, patches, observed, used, dispersion_limit):
    lows = []
    highs = []
    for index in used:
        measurement = observed[index]
        if measurement is None or measurement["spread_c"] > dispersion_limit + EPSILON:
            return None
        reading, error = patches[index]["reading_c"], patches[index]["error_c"]
        lows.append(reading - measurement["observed_c"] - error)
        highs.append(reading - measurement["observed_c"] + error)
    low = max(lows)
    high = min(highs)
    if high - low < -EPSILON:
        return None
    temperatures = [observed[index]["observed_c"] for index in used]
    return {
        "emissivity": float(emissivity),
        "reflected_c": float(reflected),
        "zero_low_c": float(low),
        "zero_high_c": float(high),
        "zero_width_c": float(max(0.0, high - low)),
        "span_c": float(max(temperatures) - min(temperatures)),
        "max_reading_error_c": float(max(patches[index]["error_c"] for index in used)),
        "total_reading_error_c": float(sum(patches[index]["error_c"] for index in used)),
        "used": tuple(used),
        "dropped": tuple(index for index in range(len(patches)) if index not in used),
    }


def _feasible(patches, observed, emissivities, reflected_values, used, dispersion_limit):
    found = []
    for emissivity, reflected in product(emissivities, reflected_values):
        candidate = _candidate(
            emissivity, reflected, patches, observed[(emissivity, reflected)], used, dispersion_limit
        )
        if candidate is not None:
            found.append(candidate)
    return found


def _span_order(candidate):
    return (
        -candidate["span_c"], candidate["zero_width_c"], -candidate["max_reading_error_c"],
        candidate["emissivity"], candidate["reflected_c"],
    )


def _accuracy_order(candidate):
    return (
        candidate["max_reading_error_c"], candidate["total_reading_error_c"],
        -candidate["span_c"], candidate["zero_width_c"],
        candidate["emissivity"], candidate["reflected_c"],
    )


def _labels(patches, indices):
    return [patches[index]["label"] for index in indices]


def _machine(candidate, patches):
    return {
        "emissivity": rounded(candidate["emissivity"]),
        "reflected_c": rounded(candidate["reflected_c"]),
        "zero_low_c": rounded(candidate["zero_low_c"]),
        "zero_high_c": rounded(candidate["zero_high_c"]),
        "span_c": rounded(candidate["span_c"]),
        "max_reading_error_c": rounded(candidate["max_reading_error_c"]),
        "used_patches": _labels(patches, candidate["used"]),
        "dropped_patches": _labels(patches, candidate["dropped"]),
    }


def _setting_row(candidate, patches):
    row = _machine(candidate, patches)
    row["zero_range_c"] = "%.3f to %.3f" % (candidate["zero_low_c"], candidate["zero_high_c"])
    return row


def _patch_rows(patches, frames, selected):
    rows = []
    for index, patch in enumerate(patches):
        if selected is None:
            role = "not fitted"
        elif index in selected["used"]:
            role = "used"
        else:
            role = "dropped"
        rows.append(
            {
                "patch": patch["label"],
                "capture": frames[patch["capture_index"]].metadata.name,
                "contact_reading_c": rounded(patch["reading_c"]),
                "reading_error_c": rounded(patch["error_c"]),
                "capture_index": patch["capture_index"] + 1,
                "role": role,
            }
        )
    return rows


def _fit_rows(patches, frames, selected, observed, dispersion_limit):
    rows = []
    if selected is None:
        return rows
    for index, patch in enumerate(patches):
        measurement = observed[index]
        row = {
            "patch": patch["label"],
            "capture": frames[patch["capture_index"]].metadata.name,
            "contact_reading_c": rounded(patch["reading_c"]),
            "reading_error_c": rounded(patch["error_c"]),
            "observed_c": None, "scatter_c": None, "dispersion_ok": False,
            "implied_zero_low_c": None, "implied_zero_high_c": None,
            "decision": "used" if index in selected["used"] else "dropped",
        }
        if measurement is not None:
            row["observed_c"] = rounded(measurement["observed_c"])
            row["scatter_c"] = rounded(measurement["spread_c"])
            row["dispersion_ok"] = bool(measurement["spread_c"] <= dispersion_limit + EPSILON)
            row["implied_zero_low_c"] = rounded(patch["reading_c"] - measurement["observed_c"] - patch["error_c"])
            row["implied_zero_high_c"] = rounded(patch["reading_c"] - measurement["observed_c"] + patch["error_c"])
        rows.append(row)
    return rows


def _summary(subsets, patches):
    rows = []
    for removed, found in subsets.items():
        if not found:
            continue
        span_best = min(found, key=_span_order)
        accuracy_best = min(found, key=_accuracy_order)
        rows.append(
            {
                "dropped_patch": patches[removed]["label"] if removed is not None else "None",
                "dropped_reading_error_c": rounded(patches[removed]["error_c"]) if removed is not None else None,
                "feasible_settings": len(found),
                "largest_span_c": rounded(span_best["span_c"]),
                "largest_span_zero_range_c": _span_range_text(span_best),
                "largest_span_used": _labels(patches, span_best["used"]),
                "smallest_max_error_c": rounded(accuracy_best["max_reading_error_c"]),
                "smallest_max_error_zero_range_c": _span_range_text(accuracy_best),
                "smallest_max_error_used": _labels(patches, accuracy_best["used"]),
            }
        )
    return sorted(rows, key=lambda row: (row["dropped_patch"] != "None", row["dropped_patch"]))


def _span_range_text(candidate):
    return "%.3f to %.3f" % (candidate["zero_low_c"], candidate["zero_high_c"])


def group_calibration(frames, params):
    patches = _patches(frames, params)
    emissivities = _camera_values(params, "emissivity_options", "Emissivity option", 0.15, 1.0, (0.95,))
    reflected_values = _camera_values(
        params, "reflected_options", "Reflected temperature option (°C)", -60, 150, (16.0,)
    )
    dispersion_limit = value_range(
        params.get("dispersion_limit_c", 0.8), "Within-patch dispersion limit (°C)", 0.02, 8
    )
    allow_drop = boolean(params.get("allow_drop", True), "Allow dropping one patch")
    choice = member(params.get("choice", "span"), ("span", "accuracy"), "Calibration priority")
    raw_forced = params.get("drop_patch")
    forced = text_value(raw_forced, "Patch to drop", 40, required=False) if raw_forced is not None else ""
    observations = _observations(frames, patches, emissivities, reflected_values)

    every = tuple(range(len(patches)))
    full = _feasible(patches, observations, emissivities, reflected_values, every, dispersion_limit)
    subsets = {None: full}
    if (not full or forced) and allow_drop and len(patches) >= 3:
        for removed in every:
            used = tuple(index for index in every if index != removed)
            found = _feasible(patches, observations, emissivities, reflected_values, used, dispersion_limit)
            if found:
                subsets[removed] = found

    feasible_subsets = {removed: found for removed, found in subsets.items() if found}
    pool = [item for found in feasible_subsets.values() for item in found]
    span_best = min(pool, key=_span_order) if pool else None
    accuracy_best = min(pool, key=_accuracy_order) if pool else None
    conflict = bool(
        span_best is not None and accuracy_best is not None and span_best["dropped"] != accuracy_best["dropped"]
    )

    if not pool:
        status = "inconsistent"
        selected = None
        settings = []
    else:
        if forced:
            names = {patch["label"]: index for index, patch in enumerate(patches)}
            if forced not in names:
                raise InputError("Choose a patch label that exists in this group.")
            removed = names[forced]
            if removed not in feasible_subsets:
                raise InputError("No camera setting explains the remaining patches when that patch is dropped.")
            selected = min(feasible_subsets[removed], key=_accuracy_order if choice == "accuracy" else _span_order)
            status = "consistent" if removed is None else "one_dropped"
        else:
            selected = accuracy_best if choice == "accuracy" else span_best
            status = "consistent" if not selected["dropped"] else "one_dropped"
        settings = sorted(
            feasible_subsets[selected["dropped"][0] if selected["dropped"] else None],
            key=lambda item: (item["emissivity"], item["reflected_c"], item["zero_low_c"]),
        )

    if status == "consistent":
        verdict_text = (
            f"One shared contact-meter zero explains every patch under {len(settings)} "
            "feasible camera setting(s)."
        )
    elif status == "one_dropped":
        dropped = ", ".join(_labels(patches, selected["dropped"]))
        verdict_text = (
            f"No camera setting explains all patches. Dropping {dropped} leaves {len(settings)} "
            "feasible camera setting(s) with one shared meter zero."
        )
        if conflict:
            verdict_text += (
                f" Priority conflict: the largest span ({span_best['span_c']:.2f} °C) drops "
                f"{', '.join(_labels(patches, span_best['dropped']))}, while the smallest reading error "
                f"(max {accuracy_best['max_reading_error_c']:.2f} °C) drops "
                f"{', '.join(_labels(patches, accuracy_best['dropped']))}."
            )
    else:
        verdict_text = (
            "No camera setting with at most one patch set aside explains this group; "
            "check the contact readings, the camera options or the patch shapes."
        )

    if selected is None:
        reference = frames[0]
        plane, valid = surface_from_frame(reference)
        used_mask = np.zeros(reference.shape, dtype=bool)
        dropped_mask = np.zeros(reference.shape, dtype=bool)
        for patch in patches:
            if patch["capture_index"] == 0:
                dropped_mask |= patch["selected"] & valid
    else:
        reference = frames[0]
        plane, valid = surface_from_frame(
            reference, emissivity=selected["emissivity"], reflected=selected["reflected_c"],
            air=reference.metadata.indoor_c,
        )
        used_mask = np.zeros(reference.shape, dtype=bool)
        dropped_mask = np.zeros(reference.shape, dtype=bool)
        for index, patch in enumerate(patches):
            if patch["capture_index"] != 0:
                continue
            mask = patch["selected"] & valid
            if index in selected["used"]:
                used_mask |= mask
            else:
                dropped_mask |= mask

    calibration = {
        "source": "contact-calibration",
        "status": status,
        "priority": choice,
        "dispersion_limit_c": rounded(dispersion_limit),
        "selected": _machine(selected, patches) if selected is not None else None,
        "settings": [
            {
                "emissivity": rounded(item["emissivity"]),
                "reflected_c": rounded(item["reflected_c"]),
                "zero_low_c": rounded(item["zero_low_c"]),
                "zero_high_c": rounded(item["zero_high_c"]),
            }
            for item in settings
        ],
        "tradeoff": {
            "conflict": conflict,
            "largest_span_dropped": _labels(patches, span_best["dropped"]) if span_best is not None else [],
            "largest_span_c": rounded(span_best["span_c"]) if span_best is not None else None,
            "smallest_error_dropped": _labels(patches, accuracy_best["dropped"]) if accuracy_best is not None else [],
            "smallest_max_error_c": rounded(accuracy_best["max_reading_error_c"]) if accuracy_best is not None else None,
        },
    }

    report = {
        "title": "Contact group calibration",
        "statistics": {
            "patches": len(patches),
            "camera_settings_tested": len(emissivities) * len(reflected_values),
            "status": status,
            "priority": choice,
            "selected_emissivity": rounded(selected["emissivity"]) if selected is not None else None,
            "selected_reflected_c": rounded(selected["reflected_c"]) if selected is not None else None,
            "selected_zero_low_c": rounded(selected["zero_low_c"]) if selected is not None else None,
            "selected_zero_high_c": rounded(selected["zero_high_c"]) if selected is not None else None,
            "selected_zero_width_c": rounded(selected["zero_width_c"]) if selected is not None else None,
            "selected_span_c": rounded(selected["span_c"]) if selected is not None else None,
            "dropped_patches": len(selected["dropped"]) if selected is not None else 0,
            "feasible_camera_settings": len(settings),
            "tradeoff_conflict": conflict,
        },
        "verdict": status,
        "verdict_text": verdict_text,
        "patches": _patch_rows(patches, frames, selected),
        "fits": _fit_rows(
            patches, frames, selected,
            observations[(selected["emissivity"], selected["reflected_c"])],
            dispersion_limit,
        )
        if selected is not None
        else [],
        "settings": [_setting_row(item, patches) for item in settings],
        "drop_options": _summary(feasible_subsets, patches),
        "calibration": calibration,
        "decision": {
            "usable": status != "inconsistent",
            "reason": (
                "A camera setting and one shared meter zero explain the kept patches."
                if status != "inconsistent"
                else "No camera setting with at most one patch set aside explains this contact group."
            ),
        },
        "legend": (
            "One contact-meter zero offset applies to every used patch. Camera settings are applied to "
            "the whole group; only one patch may be set aside when the full group conflicts."
        ),
    }
    arrays = {
        "main": np.where(valid, plane, np.nan),
        "support": valid,
        "calibration_patch": used_mask,
        "dropped_patch": dropped_mask,
    }
    return report, arrays


def _saved_settings(params):
    calibration = mapping(params.get("calibration"), "Saved calibration")
    raw = sequence(calibration.get("settings"), "Saved calibration settings", 1, MAX_SETTINGS)
    settings = []
    for number, entry in enumerate(raw, 1):
        item = mapping(entry, "Saved calibration setting")
        emissivity = value_range(item.get("emissivity"), f"Saved setting {number} emissivity", 0.15, 1.0)
        reflected = value_range(
            item.get("reflected_c"), f"Saved setting {number} reflected temperature (°C)", -60, 150
        )
        low = value_range(item.get("zero_low_c"), f"Saved setting {number} zero range low (°C)", -500, 500)
        high = value_range(item.get("zero_high_c"), f"Saved setting {number} zero range high (°C)", -500, 500)
        if high < low:
            raise InputError("A saved calibration zero range has its bounds inverted.")
        settings.append(
            {
                "emissivity": emissivity, "reflected_c": reflected,
                "zero_low_c": low, "zero_high_c": high,
            }
        )
    source = text_value(calibration.get("source", ""), "Calibration source label", 64, required=False)
    return source, sorted(settings, key=lambda item: (item["emissivity"], item["reflected_c"], item["zero_low_c"]))


def _overall(cases):
    outcomes = {case["verdict"] for case in cases}
    if outcomes == {"all"}:
        return "all"
    if outcomes == {"none"}:
        return "none"
    return "partial"


def _overall_text(verdict, cases):
    if verdict == "all":
        return "Every saved camera setting and every offset in its feasible zero range passes."
    if verdict == "none":
        if all(case["used_samples"] < 4 for case in cases):
            return "The region has fewer than four valid measured pixels under every saved camera setting."
        if any(case["dispersion_exceeds_tolerance"] for case in cases):
            return "No saved setting passes because the within-region dispersion exceeds the tolerance."
        return "No saved camera setting has a zero offset that brings this reading within tolerance."
    return "Only part of the saved camera settings or zero ranges passes this reading."


def calibrated_reference_check(frame, params):
    """Run the original contact check, or test it against a saved group calibration."""
    if params.get("calibration") is None:
        return reference_check(frame, params)
    points, selected = read_polygon(params.get("points"), frame.shape)
    expected = value_range(params.get("expected_c", 17.0), "Contact thermometer reading", -80, 120)
    tolerance = value_range(params.get("tolerance_c", 0.8), "Agreement tolerance", 0.02, 8.0)
    source, settings = _saved_settings(params)
    cases = []
    planes = []
    for setting in settings:
        temperatures, valid = surface_from_frame(
            frame, emissivity=setting["emissivity"], reflected=setting["reflected_c"],
            air=frame.metadata.indoor_c,
        )
        remaining = selected & valid & np.isfinite(temperatures)
        count = int(np.count_nonzero(remaining))
        case = {
            "emissivity": rounded(setting["emissivity"]),
            "reflected_c": rounded(setting["reflected_c"]),
            "saved_zero_low_c": rounded(setting["zero_low_c"]),
            "saved_zero_high_c": rounded(setting["zero_high_c"]),
            "used_samples": count,
            "observed_c": None,
            "error_c": None,
            "scatter_c": None,
            "passing_zero_low_c": None,
            "passing_zero_high_c": None,
            "verdict": "none",
            "note": "",
            "dispersion_exceeds_tolerance": False,
        }
        if count < 4:
            case["note"] = "Fewer than four valid samples in this region."
            cases.append(case)
            planes.append((np.where(valid, temperatures, np.nan), valid, remaining))
            continue
        observed, spread = robust_location(temperatures[remaining])
        zero_needed_low = expected - observed - tolerance
        zero_needed_high = expected - observed + tolerance
        low = max(zero_needed_low, setting["zero_low_c"])
        high = min(zero_needed_high, setting["zero_high_c"])
        dispersion_fails = spread > tolerance + EPSILON
        case["observed_c"] = rounded(observed)
        case["error_c"] = rounded(observed - expected)
        case["scatter_c"] = rounded(spread)
        case["dispersion_exceeds_tolerance"] = bool(dispersion_fails)
        if dispersion_fails:
            case["note"] = "Within-region dispersion exceeds the tolerance."
        elif high - low < -EPSILON:
            case["note"] = "No saved zero offset brings the reading within tolerance."
        elif low <= setting["zero_low_c"] + EPSILON and high >= setting["zero_high_c"] - EPSILON:
            case["verdict"] = "all"
            case["passing_zero_low_c"] = rounded(setting["zero_low_c"])
            case["passing_zero_high_c"] = rounded(setting["zero_high_c"])
        else:
            case["verdict"] = "some"
            case["passing_zero_low_c"] = rounded(low)
            case["passing_zero_high_c"] = rounded(high)
        cases.append(case)
        planes.append((np.where(valid, temperatures, np.nan), valid, remaining))

    verdict = _overall(cases)
    main, valid, remaining = planes[0]
    first = cases[0]
    report = {
        "title": "Contact temperature check",
        "statistics": {
            "used_samples": first["used_samples"],
            "mean_observed_c": first["observed_c"],
            "expected_c": rounded(expected),
            "error_c": first["error_c"],
            "scatter_c": first["scatter_c"],
            "trusted": verdict == "all",
            "chief_limitation": _overall_text(verdict, cases),
            "calibration_verdict": verdict,
            "calibration_cases": len(cases),
            "fully_passing_cases": sum(case["verdict"] == "all" for case in cases),
            "partly_passing_cases": sum(case["verdict"] == "some" for case in cases),
            "reported_emissivity": first["emissivity"],
            "reported_reflected_c": first["reflected_c"],
        },
        "annotation": points.tolist(),
        "tolerance_c": tolerance,
        "verdict": verdict,
        "verdict_text": _overall_text(verdict, cases),
        "calibration_source": source,
        "calibration_cases": cases,
        "decision": {
            "usable": verdict != "none",
            "reason": _overall_text(verdict, cases),
        },
        "legend": (
            "Each saved camera setting keeps its own feasible contact-meter zero range; one zero "
            "applies to the whole reading and must satisfy both temperature deviation and dispersion."
        ),
    }
    arrays = {"main": main, "support": valid, "calibration_patch": remaining}
    return report, arrays
