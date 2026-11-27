"""Local Flask workbench for loading, measuring and reviewing infrared surveys."""

from io import BytesIO
from pathlib import Path
import os
import json
import re

from flask import Flask, g, jsonify, make_response, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from .archive import create_exchange, public_check, verify_exchange
from .demo import TRAINING_LABEL, TRAINING_SOURCE, survey_frames
from .export import capture_uploads, encoded_csv, fields_for, graphic, grid_csv
from .frame import Measurement, from_upload
from .fieldreport import field_sheets
from .intake import commit_capture_batch, example_manifest, stage_capture_batch
from .overlays import visible_thermal_image
from .restore import create_restored_survey, receipt
from .spot_sheet import make_spot_sheet, recorded_spot_check
from .survey_index import GROUPS, REVIEW_OPTIONS, event_timeline, search_saved
from .operations import TOOLS, compute, known_operation, reproduce
from .radiometry import point_read
from .render import LAYERS, PALETTES, measurement_image, png_bytes, result_image
from .reviews import change_status, review_directory
from .provenance import test_transport
from .store import BrokenEvidence, MissingRecord, StaleRecord, WorkspaceStore
from .values import InputError, boolean, integer, mapping, sequence, text_value


STATIC = Path(__file__).resolve().parent.parent / "static"


def settings():
    return {key: request.args[key] for key in ("palette", "low", "high") if key in request.args}


def payload():
    return mapping(request.get_json(silent=True), "Request input")


def field(name, description, *, required=False):
    upload = request.files.get(name)
    if upload is None or not upload.filename:
        if required:
            raise InputError(f"Choose {description}.")
        return None
    return upload.stream


def image_response(rgb, used=None):
    response = make_response(png_bytes(rgb))
    response.mimetype = "image/png"
    response.headers["Cache-Control"] = "no-store"
    if used is not None:
        response.headers["X-Display-Lower"] = f"{used.low:.5g}"
        response.headers["X-Display-Upper"] = f"{used.high:.5g}"
        response.headers["X-Unmeasured"] = str(used.unsupported)
    return response


def download(data, mime, name):
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name).strip("-")[:115] or "evidence"
    return send_file(BytesIO(data), mimetype=mime, as_attachment=True, download_name=safe)


def create_app(data_root=None):
    app = Flask(__name__, static_folder=str(STATIC), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 63 * 1024**2
    app.config["MAX_FORM_MEMORY_SIZE"] = 600 * 1024
    app.config["MAX_FORM_PARTS"] = 30
    store = WorkspaceStore(data_root or os.getenv("THERMODESK_DATA", "data"))

    @app.after_request
    def shape_response(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.errorhandler(InputError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(MissingRecord)
    def missing(error):
        return jsonify(error=error.args[0]), 404

    @app.errorhandler(StaleRecord)
    def changed(error):
        return jsonify(error=str(error)), 409

    @app.errorhandler(BrokenEvidence)
    def broken(error):
        return jsonify(error=str(error)), 422

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="The selected upload exceeds the allowed request size."), 413

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ready", service="thermodesk")

    @app.get("/api/tools")
    def tools():
        return jsonify(tools={key: tool.public() for key, tool in TOOLS.items()}, palettes=list(PALETTES))

    @app.get("/api/workspaces")
    def workspaces():
        return jsonify(workspaces=store.workspaces())

    @app.post("/api/workspaces")
    def workspace_create():
        data = payload()
        return jsonify(store.create_workspace(data.get("title"), data.get("location", ""))), 201

    @app.post("/api/workspaces/demo")
    def demo():
        workspace = store.create_demo(TRAINING_SOURCE, TRAINING_LABEL, "Interior wall, synthetic training data", survey_frames())
        return jsonify(workspace)

    @app.get("/api/workspaces/<workspace_id>")
    def workspace_read(workspace_id):
        overview = store.find_workspace(workspace_id)
        captures = store.list_captures(workspace_id)
        return jsonify(workspace=overview, captures=[handle.public() for handle in captures])

    @app.put("/api/workspaces/<workspace_id>")
    def workspace_update(workspace_id):
        data = payload()
        title = text_value(data.get("title"), "Survey title", 100)
        location = text_value(data.get("location", ""), "Location", 150, required=False)
        revision = integer(data.get("revision"), "Survey revision", 1, 100000)
        tags = [text_value(tag, "Label", 38) for tag in sequence(data.get("tags", []), "Labels", 0, 14)]
        return jsonify(store.update_workspace(workspace_id, title, location, list(dict.fromkeys(tags)), revision))

    @app.post("/api/workspaces/<workspace_id>/captures")
    def capture_upload(workspace_id):
        store.find_workspace(workspace_id)
        thermal = field("detector", "a 16-bit detector PNG or TIFF", required=True)
        mask = field("support", "a grayscale detector-support mask")
        visible = field("visible", "an aligned visible image")
        frame = from_upload(thermal, dict(request.form), support_upload=mask, optical_upload=visible)
        return jsonify(store.add_capture(workspace_id, frame).public()), 201

    @app.get("/api/captures/<capture_id>")
    def capture_information(capture_id):
        item = store.find_capture(capture_id)
        return jsonify(item.public())

    @app.post("/api/captures/<capture_id>/calibrate")
    def capture_calibration(capture_id):
        old = store.find_capture(capture_id)
        body = payload()
        metadata = old.measurement.payload()
        allowed = {"name", "camera", "indoor_c", "outdoor_c", "humidity_pct", "reflected_c", "emissivity", "mm_per_pixel", "notes"}
        metadata.update({key: value for key, value in body.items() if key in allowed})
        return jsonify(store.revise_calibration(capture_id, Measurement.read(metadata, synthetic=old.measurement.synthetic)).public()), 201

    @app.get("/api/captures/<capture_id>/view.png")
    def capture_view(capture_id):
        handle = store.find_capture(capture_id)
        frame = store.load_frame(handle)
        mode = request.args.get("view", "surface")
        if mode == "overlay":
            plane, used = visible_thermal_image(frame, settings() | ({"thermal_weight": request.args["thermal_weight"]} if "thermal_weight" in request.args else {}))
            return image_response(plane, used)
        if mode == "visible":
            if frame.optical is None:
                raise MissingRecord("This capture has no aligned visible image.")
            return image_response(frame.optical)
        if mode not in ("apparent", "surface"):
            raise InputError("Choose surface, apparent or visible viewing.")
        plane, used = measurement_image(frame, settings(), apparent=mode == "apparent")
        return image_response(plane, used)

    @app.get("/api/captures/<capture_id>/data/<name>")
    def capture_export(capture_id, name):
        handle = store.find_capture(capture_id)
        originals = capture_uploads(store.load_frame(handle))
        if name not in originals:
            raise MissingRecord("The selected data file does not exist in this capture.")
        return download(originals[name], "image/png", "thermodesk-" + name)

    @app.get("/api/captures/<capture_id>/spots")
    def spot_list(capture_id):
        return jsonify(spots=store.spot_readings(capture_id))

    @app.get("/api/captures/<capture_id>/read")
    def on_hover_read(capture_id):
        capture = store.find_capture(capture_id)
        frame = store.load_frame(capture)
        return jsonify(point_read(frame, request.args.get("x"), request.args.get("y"), request.args.get("radius", 0)))

    @app.post("/api/captures/<capture_id>/spots")
    def store_spot(capture_id):
        data = payload()
        capture = store.find_capture(capture_id)
        title = text_value(data.get("title", ""), "Spot name", 80)
        notes = text_value(data.get("notes", ""), "Spot notes", 500, required=False)
        observation = point_read(store.load_frame(capture), data.get("x"), data.get("y"), data.get("radius", 0))
        if not observation["valid"]:
            raise InputError("The selected spot has no valid radiometric samples.")
        return jsonify(store.add_spot(capture, title, notes, observation)), 201

    @app.post("/api/workspaces/<workspace_id>/measure")
    def measure(workspace_id):
        store.find_workspace(workspace_id)
        data = payload()
        operation = data.get("operation")
        frames, params, report, arrays = compute(
            store, workspace_id, operation, data.get("captures"), data.get("params", {})
        )
        save = boolean(data.get("save", False), "Save result")
        if save:
            result = store.create_result(workspace_id, operation, frames, params, report, arrays)
            return jsonify(result.public()), 201
        return jsonify(operation=operation, report=report, params=params)

    @app.get("/api/workspaces/<workspace_id>/results")
    def evidence_list(workspace_id):
        return jsonify(results=store.list_results(workspace_id))

    @app.get("/api/results/<result_id>")
    def evidence_read(result_id):
        result = store.find_result(result_id)
        store.verify_result_sources(result)
        state = review_directory(store, result)
        return jsonify(result.public() | {"review": state, "tables": fields_for(result.report), "restore_receipt": receipt(store, result)})

    @app.get("/api/results/<result_id>/view.png")
    def evidence_view(result_id):
        result = store.find_result(result_id)
        arrays = store.load_result_arrays(result)
        requested = request.args.get("layer")
        layer = result.report.get("default_layer") if requested is None else requested
        if layer == "none":
            layer = None
        if layer is not None and layer not in LAYERS:
            raise InputError("Select a supported evidence layer.")
        plane, used = result_image(arrays, settings(), layer)
        return image_response(plane, used)

    @app.get("/api/results/<result_id>/layers")
    def evidence_layers(result_id):
        result = store.find_result(result_id)
        arrays = store.load_result_arrays(result)
        return jsonify(layers=[key for key in arrays if key in LAYERS and arrays[key].dtype.kind == "b"])

    @app.post("/api/results/<result_id>/reproduce")
    def evidence_reproduce(result_id):
        return jsonify(reproduce(store, store.find_result(result_id)))

    @app.post("/api/results/<result_id>/review")
    def evidence_review(result_id):
        return jsonify(change_status(store, result_id, payload())), 201

    @app.get("/api/results/<result_id>/table.csv")
    def evidence_table(result_id):
        result = store.find_result(result_id)
        table = request.args.get("name", "statistics")
        rows = encoded_csv(result.report, table)
        return download(rows, "text/csv", result.operation + "-" + table + ".csv")

    @app.get("/api/results/<result_id>/grid.csv")
    def evidence_grid(result_id):
        result = store.find_result(result_id)
        rows = grid_csv(store.load_result_arrays(result), request.args.get("window"))
        return download(rows, "text/csv", f"{result.operation}-grid.csv")

    @app.get("/api/results/<result_id>/plate.png")
    def evidence_plate(result_id):
        result = store.find_result(result_id)
        layer = request.args.get("layer", result.report.get("default_layer"))
        if layer == "none":
            layer = None
        if layer is not None and layer not in LAYERS:
            raise InputError("Select a supported evidence layer.")
        plate = graphic(result, store.load_result_arrays(result), settings(), layer)
        return download(plate, "image/png", result.operation + "-plate.png")

    @app.post("/api/workspaces/<workspace_id>/exchange")
    def exchange_create(workspace_id):
        workspace = store.find_workspace(workspace_id)
        data = payload()
        include = boolean(data.get("include_captures", True), "Include source frames")
        encoded = create_exchange(store, workspace, data.get("results"), include)
        return download(encoded, "application/zip", f"thermodesk-{workspace_id[:8]}.zip")

    @app.post("/api/exchange/verify")
    def exchange_verify():
        zipstream = field("bundle", "an evidence ZIP", required=True)
        return jsonify(public_check(verify_exchange(zipstream)))

    @app.get("/api/intake/example.json")
    def intake_example():
        data = json.dumps(example_manifest(), ensure_ascii=False, indent=2).encode("utf-8")
        return download(data, "application/json", "captures.json")

    @app.post("/api/workspaces/<workspace_id>/intake/preview")
    def prepare_intake(workspace_id):
        store.find_workspace(workspace_id)
        source = field("bundle", "a batch capture ZIP", required=True)
        group = stage_capture_batch(source)
        return jsonify(group.report())

    @app.post("/api/workspaces/<workspace_id>/intake/commit")
    def commit_intake(workspace_id):
        store.find_workspace(workspace_id)
        source = field("bundle", "a batch capture ZIP", required=True)
        group = stage_capture_batch(source)
        if request.form.get("checksum") != group.checksum:
            raise InputError("Preview this capture ZIP before writing it to the survey.")
        return jsonify(commit_capture_batch(store, workspace_id, group))

    @app.post("/api/workspaces/<workspace_id>/field-sheet.pdf")
    def field_report(workspace_id):
        survey = store.find_workspace(workspace_id)
        data = field_sheets(store, survey, payload())
        return download(data, "application/pdf", "thermodesk-field-sheet.pdf")

    @app.get("/api/workspaces/<workspace_id>/timeline")
    def timeline(workspace_id):
        return jsonify(event_timeline(store, workspace_id))

    @app.get("/api/workspaces/<workspace_id>/findings")
    def search_findings(workspace_id):
        store.find_workspace(workspace_id)
        result = search_saved(store, workspace_id, request.args)
        return jsonify(result | {"groups": GROUPS, "review_options": REVIEW_OPTIONS})

    @app.post("/api/exchange/restore")
    def exchange_restore():
        stream = field("bundle", "an evidence ZIP containing the original capture planes", required=True)
        raw = stream.read(60 * 1024**2 + 1)
        return jsonify(create_restored_survey(store, raw, request.form.get("survey_title"))), 201

    @app.get("/api/captures/<capture_id>/transport-check")
    def transport_capture(capture_id):
        capture = store.find_capture(capture_id)
        frame = store.load_frame(capture)
        return jsonify(test_transport(frame, request.args.get("tolerance", 0.02)))

    @app.get("/api/captures/<capture_id>/spot-sheet.png")
    def spot_sheet(capture_id):
        capture = store.find_capture(capture_id)
        observations = store.spot_readings(capture_id)
        data = make_spot_sheet(store.load_frame(capture), observations, request.args.get("radius", 12))
        return download(data, "image/png", "thermodesk-spots.png")

    @app.get("/api/captures/<capture_id>/spots/verify")
    def spot_reproduce(capture_id):
        capture = store.find_capture(capture_id)
        observations = store.spot_readings(capture_id)
        data = recorded_spot_check(store.load_frame(capture), observations, request.args.get("tolerance", 0.001))
        return jsonify(data)

    return app


def main():
    bind = os.getenv("THERMODESK_BIND", "0.0.0.0")
    port = int(os.getenv("THERMODESK_PORT", "8080"))
    create_app().run(host=bind, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
