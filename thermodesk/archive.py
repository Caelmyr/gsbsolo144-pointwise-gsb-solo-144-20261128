"""Build and verify portable inspection evidence without unpacking to disk."""

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, LargeZipFile, ZIP_DEFLATED, ZipFile

import numpy as np

from .frame import Measurement, unpack_frame
from .numeric_archive import check_headers
from .operations import known_operation
from .store import FRAME_BLOB_LIMIT, RESULT_BLOB_LIMIT, BrokenEvidence, hash_data, json_text, reference_hash, unpack_arrays
from .values import InputError, mapping, record_id, sequence, text_value


CAPTURE_FILE = re.compile(r"capture/[0-9a-f]{32}\.npz\Z")
RESULT_FILE = re.compile(r"result/[0-9a-f]{32}\.(json|npz)\Z")
SCHEMA = "thermodesk-envelope-exchange-v1"
OUTPUT_MAX = 60 * 1024**2
FILE_MAX = 44 * 1024**2
TOTAL_MAX = 95 * 1024**2
MEMBER_MAX = 92
CONTENT_TYPE = {"manifest.json", "survey.json"}


@dataclass
class Bundle:
    survey: dict
    payload: dict
    claims: list
    captures: dict
    results: dict
    members: dict


def metadata_blob(payload):
    return json_text(payload).encode("utf-8")


def archive_name(filename):
    path = PurePosixPath(filename)
    return not path.is_absolute() and (
        filename in CONTENT_TYPE or CAPTURE_FILE.fullmatch(filename) or RESULT_FILE.fullmatch(filename)
    )


def packed_result(result, reviews):
    data = result.public()
    data["reviews"] = reviews
    return data


def choose_results(store, workspace, result_ids):
    ids = [record_id(rid, "result") for rid in sequence(result_ids, "Selected results", 1, 24)]
    if len(set(ids)) != len(ids):
        raise InputError("Select each result only once.")
    chosen = [store.find_result(rid) for rid in ids]
    for result in chosen:
        if result.workspace_id != workspace["id"]:
            raise InputError("One of the selected results belongs to another survey.")
    return chosen


def with_trace_dependencies(store, workspace, results):
    chosen = {result.id: result for result in results}
    for result in list(chosen.values()):
        reference = result.params.get("trace_result") if result.operation == "cooling" else None
        if reference and reference not in chosen:
            handle = store.find_result(record_id(reference, "result"))
            if handle.workspace_id != workspace["id"]:
                raise InputError("A saved cold trace referenced by the selection belongs to another survey.")
            chosen[reference] = handle
    if len(chosen) > 24:
        raise InputError("The selection and its referenced cold traces exceed one export bundle.")
    return list(chosen.values())


def _write_manifest(writer, files, captured, records, survey):
    listing = [{"path": name, "sha256": hash_data(data), "size": len(data)} for name, data in files.items()]
    payload = {
        "schema": SCHEMA,
        "workspace_id": survey["id"],
        "survey_path": "survey.json",
        "captures": [item.public() for item in captured.values()],
        "results": records,
        "files": listing,
    }
    writer.writestr("manifest.json", metadata_blob(payload))
    for name, info in files.items():
        writer.writestr(name, info)


def create_exchange(store, workspace, selected, include_frames):
    results = with_trace_dependencies(store, workspace, choose_results(store, workspace, selected))
    captured = {}
    records = []
    files = {"survey.json": metadata_blob(workspace)}
    current_size = len(files["survey.json"])
    for result in results:
        sources = store.verify_result_sources(result)
        for handle in sources:
            captured[handle.id] = handle
        array_data = store.blobs.read(result.array_hash, RESULT_BLOB_LIMIT)
        report_data = metadata_blob(packed_result(result, store.review_history(result.id)))
        current_size += len(array_data) + len(report_data)
        if current_size > TOTAL_MAX:
            raise InputError("Choose fewer or smaller findings for one export bundle.")
        data_path = f"result/{result.id}.npz"
        info_path = f"result/{result.id}.json"
        files[data_path] = array_data
        files[info_path] = report_data
        records.append({
            "id": result.id, "report": info_path, "observations": data_path,
            "fingerprint": result.fingerprint, "captures": result.captures,
        })
    if include_frames:
        for capture_id, handle in captured.items():
            data = store.blobs.read(handle.frame_hash, FRAME_BLOB_LIMIT)
            current_size += len(data)
            if current_size > TOTAL_MAX:
                raise InputError("Choose fewer findings when bundling the original capture planes.")
            files[f"capture/{capture_id}.npz"] = data
    if len(files) >= MEMBER_MAX:
        raise InputError("This evidence bundle has too many files.")
    buffer = BytesIO()
    with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        _write_manifest(archive, files, captured, records, workspace)
    data = buffer.getvalue()
    if len(data) > OUTPUT_MAX:
        raise InputError("The exported bundle is larger than the allowed transport size.")
    return data


def _json(content, description):
    def strict_null(value):
        raise InputError(f"The {description} contains an invalid JSON number.")

    try:
        result = json.loads(content, parse_constant=strict_null)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise InputError(f"The {description} is not a valid JSON object.") from exc
    return mapping(result, description)


def _flat_inventory(book):
    entries = book.infolist()
    if not 2 <= len(entries) <= MEMBER_MAX:
        raise InputError("The bundle does not contain a supported collection of evidence files.")
    names = Counter(entry.filename for entry in entries)
    if max(names.values()) != 1:
        raise InputError("The bundle includes repeated path names.")
    expanded = 0
    observed = {}
    for entry in entries:
        name = entry.filename
        if entry.is_dir() or not archive_name(name):
            raise InputError("The bundle includes an unsupported member path.")
        if entry.flag_bits & 1:
            raise InputError("Encrypted evidence bundles cannot be verified.")
        if entry.file_size < 1 or entry.file_size > FILE_MAX:
            raise InputError("An evidence member exceeds the verification size limit.")
        expanded += entry.file_size
        if expanded > TOTAL_MAX:
            raise InputError("The uncompressed evidence exceeds the verification size limit.")
        observed[name] = entry
    if "manifest.json" not in observed:
        raise InputError("The evidence bundle has no manifest.")
    return observed


def _verified_members(book, manifest, members):
    group = sequence(manifest.get("files"), "Bundle file claims", 1, MEMBER_MAX - 1)
    contents = {}
    checked = []
    for raw in group:
        entry = mapping(raw, "Bundle file claim")
        name = entry.get("path")
        if not isinstance(name, str) or name == "manifest.json" or name not in members or name in contents:
            raise InputError("The file listing repeats or references an unavailable member.")
        item = members[name]
        if item.file_size != entry.get("size"):
            raise InputError("The archived member size does not match its manifest.")
        data = book.read(item)
        digest = hash_data(data)
        if digest != entry.get("sha256"):
            raise InputError("An evidence checksum differs from the manifest.")
        contents[name] = data
        checked.append({"path": name, "sha256": digest, "size": len(data)})
    if len(contents) != len(members) - 1:
        raise InputError("The archive contains unlisted evidence files.")
    return checked, contents


def _measurement(raw):
    row = mapping(raw, "Archived capture")
    identity = record_id(row.get("id"), "archived capture")
    node = mapping(row.get("measurement"), "Archived camera metadata")
    restored = Measurement.read(node, synthetic=node.get("synthetic") is True)
    if restored.payload() != node:
        raise InputError("The archived capture metadata is not in its published form.")
    return identity, row, restored


def _planes_of_capture(contents, identity, row, metadata):
    plane_name = f"capture/{identity}.npz"
    if plane_name not in contents:
        return None
    raw = contents[plane_name]
    if hash_data(raw) != row.get("frame_hash"):
        raise InputError("An archived capture does not match its claimed detector plane.")
    _npz_budget(raw, 3, 9 * 1024**2)
    check_headers(raw)
    try:
        frame = unpack_frame(BytesIO(raw), metadata)
    except (ValueError, KeyError, OSError) as exc:
        raise InputError("The capture plane or detector mask cannot be read.") from exc
    if (row.get("height"), row.get("width")) != frame.shape or int(frame.valid.sum()) != row.get("valid_count"):
        raise InputError("The archived original differs in size or support from its capture record.")
    return plane_name


def _capture_summary(manifest, contents, workspace_id):
    captures = {}
    checked = set()
    for raw in sequence(manifest.get("captures"), "Original capture claims", 1, 36):
        identity, row, metadata = _measurement(raw)
        if row.get("workspace_id") != workspace_id or identity in captures:
            raise InputError("The manifest includes a duplicate or unrelated original capture.")
        match = _planes_of_capture(contents, identity, row, metadata)
        if match:
            checked.add(match)
        captures[identity] = (row, metadata, bool(match))
    return captures, checked


def _npz_budget(data, members, uncompressed):
    try:
        with ZipFile(BytesIO(data)) as arrays:
            entries = arrays.infolist()
            if not 1 <= len(entries) <= members or sum(item.file_size for item in entries) > uncompressed:
                raise InputError("The numeric evidence exceeds the inspected array budget.")
            names = [item.filename for item in entries]
            if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*\.npy", name) for name in names):
                raise InputError("The numeric evidence names are not supported.")
            if any(item.flag_bits & 1 for item in entries):
                raise InputError("Encrypted numeric evidence cannot be verified.")
    except BadZipFile as exc:
        raise InputError("The numeric evidence is not readable.") from exc


def _binding(capture_id, row, metadata):
    return {
        "id": capture_id, "frame_hash": row.get("frame_hash"),
        "measurement_hash": hash_data(metadata_blob(metadata.payload())),
    }


def _check_result_claim(claim, workspace_id, contents, captures):
    result_id = record_id(claim.get("id"), "archived result")
    report_path, observations_path = f"result/{result_id}.json", f"result/{result_id}.npz"
    if claim.get("report") != report_path or claim.get("observations") != observations_path:
        raise InputError("The result paths do not identify the declared result.")
    if report_path not in contents or observations_path not in contents:
        raise InputError("The manifest omits a required result member.")
    report = _json(contents[report_path], "archived result")
    if report.get("workspace_id") != workspace_id or report.get("id") != result_id:
        raise InputError("The result does not identify its original survey.")
    operation = report.get("operation")
    tool = known_operation(operation)
    listed = report.get("captures")
    frames = [record_id(value, "capture") for value in sequence(listed, "Result capture bindings", tool.minimum, tool.maximum)]
    if claim.get("captures") != frames or len(set(frames)) != len(frames) or any(key not in captures for key in frames):
        raise InputError("An archived result does not refer to the declared capture list.")
    digests = [_binding(key, captures[key][0], captures[key][1]) for key in frames]
    if digests != report.get("source"):
        raise InputError("An archived result is bound to different original evidence.")
    raw = contents[observations_path]
    matrix_hash = hash_data(raw)
    if matrix_hash != report.get("array_hash"):
        raise InputError("The archived numeric result differs from its claimed hash.")
    _npz_budget(raw, 18, 58 * 1024**2)
    check_headers(raw)
    try:
        arrays = unpack_arrays(raw)
    except BrokenEvidence as exc:
        raise InputError("The numeric evidence arrays are unreadable.") from exc
    first, _, _ = captures[frames[0]]
    shape = (first["height"], first["width"])
    if not {"main", "support"} <= arrays.keys() or any(plane.shape != shape for plane in arrays.values()):
        raise InputError("The result grid does not share its source capture dimensions.")
    if arrays["support"].dtype != bool or np.any(~np.isfinite(arrays["main"][arrays["support"]])):
        raise InputError("The archived valid support includes unusable values.")
    params = mapping(report.get("params"), "Archived result parameters")
    evidence = mapping(report.get("report"), "Archived report content")
    own_hash = reference_hash(operation, digests, params, evidence, matrix_hash)
    if report.get("fingerprint") != own_hash or claim.get("fingerprint") != own_hash:
        raise InputError("The archived result fingerprint no longer matches the sources and measurements.")
    return result_id, report, {report_path, observations_path}


def verify_exchange(upload):
    contents = upload.read(OUTPUT_MAX + 1) if hasattr(upload, "read") else upload
    if not 0 < len(contents) <= OUTPUT_MAX:
        raise InputError("Select a nonempty evidence ZIP of at most 60 MiB.")
    try:
        with ZipFile(BytesIO(contents)) as archive:
            entries = _flat_inventory(archive)
            manifest = _json(archive.read(entries["manifest.json"]), "exchange manifest")
            if manifest.get("schema") != SCHEMA:
                raise InputError("This bundle schema is not supported.")
            checks, members = _verified_members(archive, manifest, entries)
    except (BadZipFile, LargeZipFile, OSError, NotImplementedError, RuntimeError) as exc:
        raise InputError("The evidence ZIP cannot be read.") from exc
    key = record_id(manifest.get("workspace_id"), "survey")
    name = manifest.get("survey_path")
    if name != "survey.json" or name not in members:
        raise InputError("The bundle has no listed survey record.")
    survey = _json(members[name], "survey record")
    if survey.get("id") != key:
        raise InputError("The archived survey does not match the evidence manifest.")
    text_value(survey.get("title"), "Archived survey title", 100)
    captures, expected = _capture_summary(manifest, members, key)
    results = {}
    for entry in sequence(manifest.get("results"), "Result claims", 1, 24):
        identity, report, used = _check_result_claim(mapping(entry, "Result manifest"), key, members, captures)
        if identity in results:
            raise InputError("The bundle lists a result more than once.")
        results[identity] = report
        expected |= used
    if set(members) != expected | {name}:
        raise InputError("An archived evidence file has no matching result or source claim.")
    return Bundle(survey, manifest, checks, captures, results, members)


def public_check(bundle):
    originals = [
        {"id": identity, "name": data.name, "original_included": included, "frame_hash": payload.get("frame_hash")}
        for identity, (payload, data, included) in bundle.captures.items()
    ]
    results = [
        {"id": identity, "title": item["report"].get("title"), "fingerprint": item["fingerprint"]}
        for identity, item in bundle.results.items()
    ]
    return {"verified": True, "survey": bundle.survey["title"], "files": bundle.claims, "originals": originals, "results": results}
