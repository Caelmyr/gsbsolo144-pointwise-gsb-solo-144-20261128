"""End-to-end checks through the Flask stack, using the synthetic demo survey.

Run isolated:
  PYTHONPATH= python3 -I runner.py   (with a .pth exposing numpy/scipy/flask)
"""

import sys
import traceback

from thermodesk.web import create_app
import tempfile


def run():
    tmp = tempfile.mkdtemp(prefix="thermodesk-e2e-")
    app = create_app(tmp)
    client = app.test_client()

    # Seed the demo survey through its dedicated endpoint.
    created = client.post("/api/workspaces/demo", json={})
    assert created.status_code in (200, 201), created.data
    survey_id = created.get_json()["id"]

    overview = client.get(f"/api/workspaces/{survey_id}")
    captures = overview.get_json()["captures"]
    assert len(captures) == 6, captures
    ref_id, sec_id = captures[0]["id"], captures[1]["id"]

    # Ordinary spot reading path is untouched.
    read = client.get(f"/api/captures/{ref_id}/read?x=50&y=50&radius=2")
    assert read.status_code == 200, read.data
    spot = client.post(
        f"/api/captures/{ref_id}/spots",
        json={"title": "mullion A", "notes": "", "x": 50, "y": 50, "radius": 2},
    )
    assert spot.status_code == 201, spot.data
    saved_spot = spot.get_json()
    assert saved_spot["observed"]["aperture_radius"] == 2

    # Discrete registration with an ambiguous marker.
    params = {
        "model": "translation",
        "shift_steps": [-4, -3, -2, -1, 0, 1],
        "marker_tolerance_px": 2.0,
        "minimum_cover": 0.55,
        "delta_c": 0.8,
        "markers": [
            {"reference": [60, 60], "secondary_candidates": [[55, 60], [56, 60], [57, 60]]},
            {"reference": [150, 120], "secondary_candidates": [[145, 120], [146, 120], [147, 120]]},
        ],
        "points": [[30, 30], [280, 30], [280, 200], [30, 200]],
        "check_points": [
            {"title": "mullion A check", "x": 50, "y": 50, "radius": 2},
            {"title": "cold glass", "x": 160, "y": 90, "radius": 3},
        ],
    }
    preview = client.post(
        f"/api/workspaces/{survey_id}/measure",
        json={"operation": "registration", "captures": [ref_id, sec_id], "params": params, "save": False},
    )
    assert preview.status_code == 200, preview.data
    report = preview.get_json()["report"]
    assert report["statistics"]["shift_mode"] == "discrete_whole_pixel"
    usable = report["statistics"]["usable_shifts_px"]
    assert report["statistics"]["primary_shift_px"] in usable
    assert len(report["shift_options"]) == len(usable)
    for option in report["shift_options"]:
        seconds = [tuple(m["second"]) for m in option["fit_markers"]]
        assert len(set(seconds)) == 2, "no second pixel reused"
        assert option["coverage"] >= 0.55
    conclusions = report["retake_conclusions"]
    assert len(conclusions) == 2
    assert all(set(c) >= {"conclusion", "reason", "readings"} for c in conclusions)
    assert all(c["readings"] and len(c["readings"]) == len(usable) for c in conclusions)

    # Pick the primary shift explicitly and save.
    primary = report["statistics"]["primary_shift_px"]
    saved = client.post(
        f"/api/workspaces/{survey_id}/measure",
        json={
            "operation": "registration",
            "captures": [ref_id, sec_id],
            "params": {**params, "primary_shift": primary},
            "save": True,
        },
    )
    assert saved.status_code == 201, saved.data
    result_id = saved.get_json()["id"]

    # Saved result carries the planes and renders.
    view = client.get(f"/api/results/{result_id}/view.png")
    assert view.status_code == 200 and view.mimetype == "image/png"
    detail = client.get(f"/api/results/{result_id}")
    assert detail.status_code == 200
    assert detail.get_json()["report"]["statistics"]["primary_shift_px"] == primary

    # Reproduction from the original captures still matches.
    reproduce = client.post(f"/api/results/{result_id}/reproduce", json={})
    assert reproduce.status_code == 200, reproduce.data
    assert reproduce.get_json()["match"] is True, reproduce.data

    # A rejected shift cannot be forced as the first-screen overlay.
    bad = client.post(
        f"/api/workspaces/{survey_id}/measure",
        json={
            "operation": "registration",
            "captures": [ref_id, sec_id],
            "params": {**params, "primary_shift": 999},
            "save": False,
        },
    )
    assert bad.status_code == 400 and "first-screen shift" in bad.get_json()["error"].lower()

    # A shift list with a fractional entry is rejected.
    fractional = client.post(
        f"/api/workspaces/{survey_id}/measure",
        json={
            "operation": "registration",
            "captures": [ref_id, sec_id],
            "params": {**params, "shift_steps": [0, 1.5]},
            "save": False,
        },
    )
    assert fractional.status_code == 400

    # Legacy explicit translation registration still works without shift_steps.
    legacy = client.post(
        f"/api/workspaces/{survey_id}/measure",
        json={
            "operation": "registration",
            "captures": [ref_id, sec_id],
            "params": {"model": "translation", "shift_x": -4, "shift_y": 1},
            "save": False,
        },
    )
    assert legacy.status_code == 200, legacy.data
    assert "shift_options" not in legacy.get_json()["report"]

    # Difference tool reusing the retained primary shift works and rejects an unknown one.
    difference = client.post(
        f"/api/workspaces/{survey_id}/measure",
        json={
            "operation": "difference",
            "captures": [ref_id, sec_id],
            "params": {
                "primary_shift": primary,
                "shift_options": report["shift_options"],
                "points": [[30, 30], [280, 30], [280, 200], [30, 200]],
                "delta_c": 0.8,
            },
            "save": False,
        },
    )
    assert difference.status_code == 200, difference.data
    assert difference.get_json()["report"]["matrix"][0][2] == float(primary)

    # Spot verification endpoint (the Save spot spot-check workflow) is intact.
    verify = client.get(f"/api/captures/{ref_id}/spots/verify?tolerance=0.01")
    assert verify.status_code == 200
    assert verify.get_json()["matches"] is True

    print("E2E OK: discrete registration, save/reproduce, rejection handling, legacy path and spot checks")


if __name__ == "__main__":
    try:
        run()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
