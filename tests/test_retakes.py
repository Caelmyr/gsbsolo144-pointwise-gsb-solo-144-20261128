"""Behaviour checks for discrete whole-pixel re-shoot registration.

Run from the repository root with: python -I tests/test_retakes.py
The frames are generated inside this script; no untrusted input is read.
"""

import sys
import traceback

import numpy as np

from thermodesk.comparison import overlay_payload, paired_difference
from thermodesk.frame import Frame, Measurement
from thermodesk.retakes import discrete_registration
from thermodesk.values import InputError


def metadata(name):
    return Measurement.read(
        {
            "captured_at": "2026-11-20T10:00:00+00:00",
            "camera": "test", "reflected_c": 16.0, "indoor_c": 20.0,
            "outdoor_c": 4.0, "humidity_pct": 50.0, "mm_per_pixel": 4.0,
        },
        name=name,
    )


def make_frames(height=60, width=80, shift_x=2, *, warm_delta=1.5, hole_at=None, second_invalid=None):
    rng = np.random.default_rng(7)
    base = 18.0 + 0.02 * np.arange(width)[None, :] + 0.01 * np.arange(height)[:, None]
    base += rng.normal(0, 0.02, base.shape)
    valid = np.ones((height, width), dtype=bool)
    valid[:2, :] = valid[-2:, :] = False
    valid[:, :2] = valid[:, -2:] = False
    moved = np.roll(base, shift_x, axis=1)
    second_valid = valid.copy()
    # Re-shoot warming on the right half.
    moved[:, width // 2:] += warm_delta
    if hole_at is not None:
        hx, hy, hr = hole_at
        yy, xx = np.ogrid[:height, :width]
        disk = (xx - hx) ** 2 + (yy - hy) ** 2 <= hr ** 2
        moved[disk] = 0.0
        valid[disk] = False
        second_valid[disk] = False
    if second_invalid is not None:
        x0, x1, y0, y1 = second_invalid
        moved[y0:y1, x0:x1] = 0.0
        second_valid[y0:y1, x0:x1] = False
    ref = Frame(base.astype(np.float32), valid, metadata("day 1"))
    sec = Frame(moved.astype(np.float32), second_valid, metadata("day 2"))
    return ref, sec


def wall_polygon():
    return [[10, 12], [70, 12], [70, 48], [10, 48]]


def base_params(**overrides):
    params = {
        "shift_steps": [0, 1, 2, 3],
        # Each marker offers the exact day-2 pixel for the true shift (+2) plus
        # decoy mullion pixels spaced away so only the true shift has zero residual.
        "markers": [
            {"reference": [20, 20], "secondary_candidates": [[18, 20], [16, 20], [22, 20]]},
            {"reference": [40, 30], "secondary_candidates": [[38, 30], [36, 30], [42, 30]]},
        ],
        "points": wall_polygon(),
        "minimum_cover": 0.55,
        "delta_c": 0.8,
        "check_points": [
            {"title": "warm spot", "x": 60, "y": 30, "radius": 2},
            {"title": "left spot", "x": 25, "y": 30, "radius": 1},
        ],
    }
    params.update(overrides)
    return params


def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)


def test_true_shift_wins_and_all_usable_retained():
    ref, sec = make_frames(shift_x=2)
    report, arrays = discrete_registration(ref, sec, base_params())
    stats = report["statistics"]
    assert_true(stats["primary_shift_px"] == 2, f"primary should be the true shift, got {stats['primary_shift_px']}")
    assert_true(stats["usable_shifts_px"] == [0, 1, 2, 3], f"all four geometrically plausible shifts retained, got {stats['usable_shifts_px']}")
    option_2 = next(o for o in report["shift_options"] if o["shift_x"] == 2)
    assert_true(option_2["marker_rms_px"] == 0.0, "true shift should pair with zero residual")
    assert_true(
        all(o["marker_rms_px"] > 0 for o in report["shift_options"] if o["shift_x"] != 2),
        "decoy shifts must keep a visible residual",
    )
    seconds = [tuple(m["second"]) for m in option_2["fit_markers"]]
    assert_true(len(set(seconds)) == len(seconds), "one second-frame pixel must not serve two marks")
    assert_true(option_2["fit_markers"][0]["second"] == [18, 20], "expected candidate (18,20) at shift 2")
    assert_true(arrays["main"].shape == ref.shape, "array plane must match reference grid")
    assert_true(arrays["support"].dtype == bool, "support plane must be boolean")


def test_shared_shift_and_no_double_assignment():
    ref, sec = make_frames(shift_x=1)
    # Both marks could individually accept pixel (30,30) region candidates, forcing the assignment to avoid reuse.
    params = base_params(markers=[
        {"reference": [31, 30], "secondary_candidates": [[30, 30], [29, 30]]},
        {"reference": [32, 30], "secondary_candidates": [[31, 30], [30, 30]]},
    ])
    report, _ = discrete_registration(ref, sec, params)
    primary = next(o for o in report["shift_options"] if o["shift_x"] == report["statistics"]["primary_shift_px"])
    seconds = [tuple(m["second"]) for m in primary["fit_markers"]]
    assert_true(len(set(seconds)) == 2, f"duplicate second pixel assignment: {seconds}")


def test_coverage_failure_rejects_shift():
    # A rightward second-frame shift samples source pixels further to the LEFT
    # (source point = reference point - shift). An unsupported strip on the left
    # of the second frame therefore removes wall support as the shift grows.
    ref, sec = make_frames(shift_x=3, second_invalid=(2, 47, 12, 48))
    params = base_params(
        shift_steps=[0, 1, 2, 3],
        markers=[
            {"reference": [20, 20], "secondary_candidates": [[17, 20], [15, 20], [21, 20]]},
            {"reference": [40, 30], "secondary_candidates": [[37, 30], [35, 30], [41, 30]]},
        ],
        points=[[40, 12], [75, 12], [75, 48], [40, 48]],
        minimum_cover=0.85,
    )
    report, _ = discrete_registration(ref, sec, params | {"minimum_cover": 0.77})
    retained = {o["shift_x"]: o["coverage"] for o in report["shift_options"]}
    assert_true(3 not in retained and 2 not in retained, f"shifts reaching the strip must be rejected, retained {retained}")
    rejected_reasons = " ".join(r.get("reason", "") for r in report["rejected_shifts"])
    assert_true("coverage" in rejected_reasons, "coverage-driven rejection must explain the missing wall samples")
    assert_true(report["shift_options"], "the better-covered shifts must remain usable")
    report_all, _ = discrete_registration(ref, sec, params | {"minimum_cover": 0.05})
    coverages = {o["shift_x"]: o["coverage"] for o in report_all["shift_options"]}
    assert_true(
        all(coverages[s] >= coverages.get(s + 1, 0.0) for s in coverages),
        "coverage should not improve as the shift grows into the unsupported strip",
    )


def test_all_shifts_fail_raises_with_reasons():
    ref, sec = make_frames(shift_x=2)
    params = base_params(shift_steps=[8, 9])
    try:
        discrete_registration(ref, sec, params)
    except InputError as exc:
        assert_true("No discrete shift" in str(exc), str(exc))
        return
    raise AssertionError("expected InputError when no shift is usable")


def test_retake_conclusion_conflict_is_undetermined():
    # A sharp one-pixel hot column sits at second-frame x=58. Depending on the
    # shift, the reference check point at x=58 reads that column (shift 0), its
    # neighbour (shift 1) or misses it entirely (shifts 2-3), so the usable
    # shifts disagree about the threshold side.
    ref, _ = make_frames(shift_x=2, warm_delta=0.0)
    moved = ref.apparent.copy()
    moved[:, 58] += 1.4
    sec = Frame(moved.astype(np.float32), ref.valid, metadata("day 2 stripe"))
    params = base_params(
        shift_steps=[0, 1, 2],
        markers=[
            {"reference": [20, 20], "secondary_candidates": [[18, 20], [19, 20], [20, 20]]},
            {"reference": [40, 30], "secondary_candidates": [[38, 30], [39, 30], [40, 30]]},
        ],
        check_points=[{"title": "edge point", "x": 58, "y": 30, "radius": 0}],
        delta_c=0.8,
    )
    report, _ = discrete_registration(ref, sec, params)
    conclusion = report["retake_conclusions"][0]
    verdicts = {r["verdict"] for r in conclusion["readings"]}
    assert_true(len(verdicts) > 1, f"the crafted column must split the shift verdicts, got {verdicts}")
    assert_true(conclusion["conclusion"] == "undetermined", "disagreeing shifts must be undetermined")
    assert_true("disagree" in conclusion["reason"], conclusion["reason"])


def test_missing_sample_is_undetermined():
    # Punch a hole in the second frame exactly where shift 2 samples the warm spot.
    ref, sec = make_frames(shift_x=2, warm_delta=1.5, hole_at=(58, 30, 2))
    report, _ = discrete_registration(ref, sec, base_params())
    warm = next(c for c in report["retake_conclusions"] if c["label"] == "warm spot")
    assert_true(warm["conclusion"] == "undetermined", f"missing sample must be undetermined, got {warm['conclusion']}")
    assert_true("missing" in warm["reason"].lower(), warm["reason"])
    readings = {r["shift_x"]: r for r in warm["readings"]}
    assert_true(readings[2]["sample_pixels"] == 0 and readings[2]["verdict"] == "missing", "shift 2 should read missing")


def test_unanimous_exceedance_records_conclusion():
    ref, sec = make_frames(shift_x=2, warm_delta=1.5)
    report, _ = discrete_registration(ref, sec, base_params())
    warm = next(c for c in report["retake_conclusions"] if c["label"] == "warm spot")
    assert_true(
        warm["conclusion"] == "exceeded_warmer",
        f"all usable shifts warmer beyond threshold should conclude exceeded, got {warm['conclusion']}",
    )
    assert_true(all(r["verdict"] == "warmer" for r in warm["readings"]), "every retained shift must read warmer")
    left = next(c for c in report["retake_conclusions"] if c["label"] == "left spot")
    assert_true(left["conclusion"] == "within_limit", "unchanged region should stay within the limit")


def test_primary_override_must_be_usable():
    ref, sec = make_frames(shift_x=2)
    try:
        discrete_registration(ref, sec, base_params(primary_shift=99))
    except InputError as exc:
        assert_true("first-screen shift" in str(exc).lower(), str(exc))
        return
    raise AssertionError("rejected shift cannot be selected as the first-screen overlay")


def test_tradeoff_text_distinguishes_fit_and_coverage():
    ref, sec = make_frames(shift_x=2)
    report, _ = discrete_registration(ref, sec, base_params())
    texts = {o["shift_x"]: o["tradeoff"] for o in report["shift_options"]}
    assert_true(any("fit" in t for t in texts.values()), "trade-off must explain marker fit loss")
    assert_true(report["statistics"]["best_marker_rms_px"] is not None, "best fit statistic must be present")


def test_difference_and_overlay_reuse_primary_shift():
    ref, sec = make_frames(shift_x=2, warm_delta=1.5)
    report, _ = discrete_registration(ref, sec, base_params())
    reuse = {
        "primary_shift": report["statistics"]["primary_shift_px"],
        "shift_options": report["shift_options"],
        "points": wall_polygon(),
        "delta_c": 0.8,
    }
    difference, _ = paired_difference(ref, sec, reuse)
    assert_true(difference["matrix"][0][2] == 2.0, "difference must use the retained primary shift")
    overlay, arrays = overlay_payload(ref, sec, reuse | {"weight": 0.5})
    assert_true(overlay["matrix"][0][2] == 2.0, "overlay must use the retained primary shift")
    assert_true(arrays["main"].shape == ref.shape, "overlay plane must match the reference grid")
    try:
        paired_difference(ref, sec, reuse | {"primary_shift": 99})
    except InputError:
        pass
    else:
        raise AssertionError("unknown primary shift must be rejected")


def test_legacy_registration_path_unchanged():
    ref, sec = make_frames(shift_x=2)
    params = {"model": "translation", "shift_x": 2, "shift_y": 0}
    from thermodesk.comparison import registration_report
    legacy, legacy_arrays = registration_report(ref, sec, params)
    assert_true(legacy["matrix"][0][2] == 2.0, "legacy explicit translation must still work")
    assert_true("shift_options" not in legacy, "legacy path must not gain discrete payloads")
    assert_true(legacy_arrays["main"].shape == ref.shape, "legacy plane must match the reference grid")


def test_validation_rules():
    ref, sec = make_frames(shift_x=2)
    # Non-integer shift steps are refused.
    try:
        discrete_registration(ref, sec, base_params(shift_steps=[1, 1.5]))
    except InputError:
        pass
    else:
        raise AssertionError("fractional shift steps must be rejected")
    # A marker with no candidates is refused.
    bad = base_params(markers=[{"reference": [20, 20]}, {"reference": [40, 30], "secondary": [[38, 30]]}])
    try:
        discrete_registration(ref, sec, bad)
    except InputError:
        pass
    else:
        raise AssertionError("marker without a second position must be rejected")
    # A malformed wall polygon is refused in discrete mode.
    try:
        discrete_registration(ref, sec, base_params(points=[[10, 12], [20, 12]]))
    except InputError:
        pass
    else:
        raise AssertionError("discrete registration requires a circled wall section polygon")


def main():
    tests = [
        test_true_shift_wins_and_all_usable_retained,
        test_shared_shift_and_no_double_assignment,
        test_coverage_failure_rejects_shift,
        test_all_shifts_fail_raises_with_reasons,
        test_retake_conclusion_conflict_is_undetermined,
        test_missing_sample_is_undetermined,
        test_unanimous_exceedance_records_conclusion,
        test_primary_override_must_be_usable,
        test_tradeoff_text_distinguishes_fit_and_coverage,
        test_difference_and_overlay_reuse_primary_shift,
        test_legacy_registration_path_unchanged,
        test_validation_rules,
    ]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:  # noqa: BLE001 - test harness reports every failure
            failures += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
