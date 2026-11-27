"""Workbench operation metadata, dispatch and numerical reproduction."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import bridges, calorimetry, comparison, conditions, contours, emitter, mosaic, optical_quality, overlays, patterns, profiles, quality, radiometry, regions, render, stripes, temporal, uncertainty
from .store import BrokenEvidence, hash_data, json_text
from .values import InputError, mapping, record_id, sequence


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    minimum: int
    maximum: int
    drawing: str
    handler: object
    defaults: dict
    layer: str | None
    unit: str

    def public(self):
        return {
            "title": self.title, "group": self.group, "minimum": self.minimum,
            "maximum": self.maximum, "drawing": self.drawing, "defaults": self.defaults,
            "layer": self.layer, "unit": self.unit,
        }


TOOLS = OrderedDict([
    ("region", Operation("Area temperature", "Measurement", 1, 1, "polygon", regions.thermal_region,
                         {"minimum_cover": 0.75, "cold_c": 12, "warm_c": 19}, "selection", "°C")),
    ("profile", Operation("Trace profile", "Measurement", 1, 1, "line", profiles.trace_profile,
                          {"pitch_mm": 4, "half_width_mm": 0, "support_limit": 0.98}, None, "°C")),
    ("margin", Operation("Support margin", "Measurement", 1, 1, "polygon", regions.valid_margin,
                         {"margin_mm": 12}, "selection", "mm")),
    ("cross-section", Operation("Perpendicular section", "Measurement", 1, 1, "pair", profiles.marker_cross_section,
                                {"span_mm": 120, "pitch_mm": 4}, None, "°C")),
    ("palette", Operation("Scale clipping", "Capture quality", 1, 1, "none", render.histogram_review,
                          {"palette": "ember", "low": 12, "high": 24}, None, "°C")),
    ("stripe", Operation("Stripe review", "Capture quality", 1, 1, "polygon", stripes.band_diagnosis,
                         {"axis": "rows", "minimum_c": 0.42, "radius": 5}, "correction", "°C")),
    ("missing", Operation("Missing scan lines", "Capture quality", 1, 1, "polygon", stripes.blocked_detector,
                           {"missing_fraction": 0.7}, "blocked", "°C apparent")),
    ("detector", Operation("Detector recovery", "Capture quality", 1, 1, "polygon", radiometry.bad_detector,
                            {"radius": 2, "minimum": 1.1}, "recovery", "°C apparent")),
    ("contact", Operation("Contact meter check", "Capture quality", 1, 1, "polygon", radiometry.reference_check,
                          {"expected_c": 17, "tolerance_c": 0.8}, "calibration_patch", "°C")),
    ("registration", Operation("Image registration", "Compare captures", 2, 2, "none", comparison.registration_report,
                               {"model": "translation", "shift_x": 0, "shift_y": 0}, None, "°C")),
    ("difference", Operation("Temperature difference", "Compare captures", 2, 2, "polygon", comparison.paired_difference,
                             {"model": "translation", "shift_x": 0, "shift_y": 0, "minimum_cover": 0.55}, "selection", "Δ°C")),
    ("overlay", Operation("Frame overlay", "Compare captures", 2, 2, "none", comparison.overlay_payload,
                          {"model": "translation", "shift_x": 0, "shift_y": 0, "weight": 0.5}, None, "°C")),
    ("dew", Operation("Condensation map", "Envelope", 1, 1, "polygon", conditions.dew_map,
                     {"margin_c": 0, "humidity_uncertainty_pct": 3}, "uncertain", "Δ°C to dew point")),
    ("winter", Operation("Winter factor", "Envelope", 1, 1, "polygon", conditions.thermal_factor,
                        {"minimum_factor": 0.7}, "below_limit", "ratio")),
    ("humidity", Operation("Humidity sensitivity", "Envelope", 1, 1, "polygon", conditions.climate_comparison,
                          {"humidity_uncertainty_pct": 3}, None, "°C")),
    ("bridge", Operation("Cold bridges", "Envelope", 1, 1, "polygon", bridges.read_bridges,
                        {"background_radius_px": 10, "threshold_c": 1.4, "minimum_area": 15}, "bridges", "Δ°C")),
    ("bridge-path", Operation("Continuous cold path", "Envelope", 1, 1, "pair", bridges.trace_between_markers,
                             {"background_radius_px": 7, "threshold_c": 0.45}, "path", "Δ°C")),
    ("cooling", Operation("Cooling history", "Timed survey", 4, 16, "polygon", temporal.cooling_history,
                         {"minimum_cover": 0.7, "crossing_c": "", "trace_result": ""}, "selection", "°C")),
    ("leakage", Operation("Cold draft persistence", "Timed survey", 3, 16, "polygon", temporal.dynamic_leakage,
                         {"drop_c": 1, "persistence": 0.7}, "anomaly", "ratio")),
    ("drift", Operation("Cold trace tracking", "Timed survey", 3, 15, "polygon", temporal.cold_trace,
                        {"drop_c": 1, "reference_radius": 12, "max_speed_mm_min": 60, "minimum_pixels": 4,
                         "candidate": 0}, "anomaly", "Δ°C")),
    ("warming", Operation("Change rate", "Timed survey", 2, 16, "polygon", temporal.pulse_change,
                         {"minimum_c": 0.6}, "warming", "°C/min")),
    ("heat-exchange", Operation("Indoor surface exchange", "Envelope", 1, 1, "polygon", calorimetry.exchange_estimate,
                                {"coefficient": 2.5}, "uncertain", "W/m²")),
    ("material", Operation("Surface material map", "Capture quality", 1, 1, "none", calorimetry.material_map,
                            {}, "selection", "°C")),
    ("ir-window", Operation("IR window check", "Capture quality", 1, 1, "polygon", calorimetry.window_reference,
                             {"transmission": 0.96, "expected_c": 17, "tolerance_c": 0.65}, "selection", "°C")),
    ("texture", Operation("Aligned surface texture", "Envelope", 1, 1, "polygon", patterns.texture_direction,
                           {"smoothing": 2.0, "confidence": 0.6}, "selection", "degrees")),
    ("transition", Operation("Surface transition bands", "Envelope", 1, 1, "polygon", patterns.ribbon_edges,
                              {"minimum_gradient": 40, "smoothing": 1.3}, "selection", "°C/m")),
    ("anomalies", Operation("Local thermal anomalies", "Envelope", 1, 1, "polygon", patterns.patch_anomalies,
                             {"offset_c": 1.9, "background_px": 14}, "warm", "Δ°C")),
    ("mosaic", Operation("Stitched wall layout", "Compare captures", 2, 12, "none", mosaic.assemble_wall,
                          {"feather_px": 10, "max_conflict_c": 2}, "uncertain", "°C")),
    ("flatness", Operation("Flat target consistency", "Capture quality", 1, 1, "polygon", quality.flatness_grid,
                            {"cell_px": 24, "max_deviation_c": 0.35}, "uncertain", "Δ°C")),
    ("focus", Operation("Thermal focus field", "Capture quality", 1, 1, "polygon", quality.focus_grid,
                         {"cell_px": 32, "minimum_structure_c": 0.32}, "uncertain", "ratio")),
    ("symmetry", Operation("Opposite-side contrast", "Envelope", 1, 1, "polygon", quality.symmetry_check,
                            {"delta_c": 0.65, "radius_px": 4}, "uncertain", "Δ°C")),
    ("edge-resolution", Operation("Thermal edge resolution", "Capture quality", 1, 1, "pair", optical_quality.inspect_edge,
                                   {"half_width_px": 6.5, "minimum_contrast_c": 1.4}, "selection", "°C")),
    ("emitter", Operation("Heated panel uniformity", "Envelope", 1, 1, "polygon", emitter.measure_emitter,
                           {"segments": 8, "delta_c": 1.6}, "cold", "Δ°C to room")),
    ("footprint", Operation("Warm emitter footprint", "Envelope", 1, 1, "polygon", emitter.emitter_footprint,
                             {"rise_c": 2}, "warm", "Δ°C to room")),
    ("contour", Operation("Thermal contour paths", "Measurement", 1, 1, "polygon", contours.draw_isotherms,
                           {"smoothing": 0.85, "minimum_length": 8}, "path", "°C")),
    ("calibration-span", Operation("Radiometric uncertainty bounds", "Capture quality", 1, 1, "polygon", uncertainty.calibration_span,
                                    {"temperature_floor": 14, "span_limit": 1}, "uncertain", "Δ°C uncertainty")),
    ("calibration-budget", Operation("Calibration sensitivity budget", "Capture quality", 1, 1, "polygon", uncertainty.part_error_budget,
                                      {"detector_error": 0.18}, None, "Δ°C uncertainty")),
    ("visible-edges", Operation("Registered visible edges", "Compare captures", 1, 1, "polygon", overlays.structural_relief,
                                 {"edge_threshold": 0.12}, "selection", "°C")),
])


def known_operation(name):
    if not isinstance(name, str) or name not in TOOLS:
        raise InputError("Choose an available measurement operation.")
    return TOOLS[name]


def _trace_regions(store, workspace_id, handles, frames, options):
    reference = options.get("trace_result")
    if reference in (None, ""):
        return None
    handle = store.find_result(record_id(reference, "result"))
    if handle.workspace_id != workspace_id:
        raise InputError("The saved cold trace belongs to a different survey.")
    if handle.operation != "drift":
        raise InputError("The referenced finding is not a saved cold trace.")
    if set(handle.captures) != {item.id for item in handles}:
        raise InputError("Reopening a cold trace requires the same captures the trace was saved with.")
    planes = store.load_result_arrays(handle)
    regions = []
    for index in range(len(frames)):
        plane = planes.get(f"trace_{index}")
        if plane is None or plane.shape != frames[0].shape:
            raise BrokenEvidence("The saved cold trace planes do not match these captures.")
        regions.append(np.asarray(plane, dtype=bool))
    return regions


def compute(store, workspace_id, operation, capture_ids, parameters):
    tool = known_operation(operation)
    frame_ids = [
        record_id(item, "capture")
        for item in sequence(capture_ids, "Selected captures", tool.minimum, tool.maximum)
    ]
    if len(set(frame_ids)) != len(frame_ids):
        raise InputError("Choose different captures for this comparison.")
    handles = [store.find_capture(key, workspace_id) for key in frame_ids]
    frames = [store.load_frame(handle) for handle in handles]
    options = dict(tool.defaults)
    options.update(mapping(parameters, "Measurement parameters"))
    if tool.maximum > 2:
        if operation == "cooling":
            report, arrays = tool.handler(frames, options, _trace_regions(store, workspace_id, handles, frames, options))
        else:
            report, arrays = tool.handler(frames, options)
    else:
        report, arrays = tool.handler(*frames, options)
    if np.asarray(arrays["main"]).shape != frames[0].shape:
        raise RuntimeError("An operation returned a plane outside its reference coordinate grid.")
    report["unit"] = tool.unit
    report["default_layer"] = tool.layer
    source = [
        {"id": handle.id, "name": handle.measurement.name, "capture_time": handle.measurement.captured_at}
        for handle in handles
    ]
    report["captures"] = source
    return handles, options, report, arrays


def compare_planes(expected, current):
    features = []
    for name in sorted(set(expected) | set(current)):
        a = expected.get(name)
        b = current.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            features.append({"plane": name, "match": False, "reason": "Plane dimensions, data type or name changed."})
        elif np.array_equal(a, b, equal_nan=True):
            features.append({"plane": name, "match": True, "size": list(a.shape)})
        else:
            finite = np.isfinite(a) & np.isfinite(b)
            unequal_support = np.count_nonzero(np.isfinite(a) != np.isfinite(b))
            deviation = np.abs(a[finite].astype(float) - b[finite].astype(float))
            features.append(
                {
                    "plane": name, "match": False, "max_abs_change": float(deviation.max()) if len(deviation) else None,
                    "different_support": int(unequal_support), "size": list(a.shape),
                }
            )
    return features


def reproduce(store, result):
    store.verify_result_sources(result)
    expected = store.load_result_arrays(result)
    _, _, report, arrays = compute(store, result.workspace_id, result.operation, result.captures, result.params)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": hash_data(json_text(report).encode()),
        "stored_report_hash": hash_data(json_text(result.report).encode()),
        "compared_planes": files,
    }
