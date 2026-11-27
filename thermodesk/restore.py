"""Restore portable read-only evidence into a new, separately reviewed survey."""

from contextlib import closing
from io import BytesIO
import json
from uuid import uuid4

from .archive import verify_exchange
from .frame import unpack_frame
from .store import RESULT_BLOB_LIMIT, hash_data, json_text, now_iso, pack_arrays, reference_hash, unpack_arrays
from .values import InputError, text_value


RESTORE_TABLE = """
CREATE TABLE IF NOT EXISTS restored_package(
  digest TEXT NOT NULL, workspace_id TEXT NOT NULL REFERENCES workspace(id),
  source_workspace TEXT NOT NULL, received_at TEXT NOT NULL,
  PRIMARY KEY(digest,workspace_id)
);
"""
RESULT_TABLE = """
CREATE TABLE IF NOT EXISTS restored_result(
    result_id TEXT PRIMARY KEY REFERENCES result(id),
    source_id TEXT NOT NULL, source_fingerprint TEXT NOT NULL, source_reviews TEXT NOT NULL
);
"""


def _prepare_originals(store, workspace, package):
    originals = {}
    for original_id, (row, measurement, attached) in package.captures.items():
        location = "capture/" + original_id + ".npz"
        if not attached or location not in package.members:
            raise InputError("Restore requires the original detector planes for every included measurement.")
        payload = package.members[location]
        certain = unpack_frame(BytesIO(payload), measurement)
        data = store._capture_fields(workspace, certain)
        if data[2] != row["frame_hash"]:
            raise InputError("Repacking an archived original did not preserve its detector evidence.")
        originals[original_id] = (data, measurement, row)
    return originals


def _replace_source(report, by_origin, reviewed):
    context = dict(report)
    sources = context.get("captures")
    if not isinstance(sources, list):
        raise InputError("This archive has an unrecognized capture history.")
    new = []
    source_ids = []
    for term in sources:
        old = term.get("id")
        if old in by_origin:
            data, measurement, _ = by_origin[old]
            source_ids.append(old)
            new.append({"id": data[0], "name": measurement.name, "capture_time": measurement.captured_at})
    if source_ids != reviewed["captures"]:
        raise InputError("The archived report and result use different capture histories.")
    context["captures"] = new
    return context


def _result_rows(store, workspace_id, imported, by_origin):
    rows = []
    origins = []
    reassigned = {source_result: uuid4().hex for source_result in imported.results}
    for source_result, record in imported.results.items():
        meta = _replace_source(record["report"], by_origin, record)
        params = record["params"]
        if record["operation"] == "cooling" and isinstance(params, dict):
            reference = params.get("trace_result")
            if reference in reassigned:
                params = dict(params, trace_result=reassigned[reference])
        references = []
        result_capture_ids = []
        for source in record["source"]:
            data, _, row = by_origin[source["id"]]
            result_capture_ids.append(data[0])
            references.append({"id": data[0], "frame_hash": row["frame_hash"], "measurement_hash": source["measurement_hash"]})
        stamp = now_iso()
        saved = reassigned[source_result]
        raw_file = imported.members[f"result/{source_result}.npz"]
        archive_hash = store.blobs.put(raw_file, RESULT_BLOB_LIMIT)
        fingerprint = reference_hash(record["operation"], references, params, meta, archive_hash)
        row = (
            saved, workspace_id, record["operation"], json_text(result_capture_ids), json_text(params),
            json_text(meta), archive_hash, stamp, json_text(references), fingerprint,
        )
        rows.append(row)
        origins.append({
            "restored_result": saved, "source_result": source_result, "source_fingerprint": record["fingerprint"],
            "received_fingerprint": fingerprint, "source_reviews": record.get("reviews", []),
        })
    return rows, origins


def create_restored_survey(store, payload, label):
    archive = verify_exchange(payload)
    title = text_value(label or archive.survey["title"] + " (received)", "Restored survey name", 100)
    target = uuid4().hex
    stamp = now_iso()
    originals = _prepare_originals(store, target, archive)
    result_rows, origins = _result_rows(store, target, archive, originals)
    source_digest = hash_data(payload)
    with store.transaction() as db:
        store._create_workspace(db, target, title, "Restored thermal inspection evidence", stamp)
        db.execute(RESTORE_TABLE)
        db.execute(RESULT_TABLE)
        db.execute("INSERT INTO restored_package VALUES (?,?,?,?)", (source_digest, target, archive.survey["id"], stamp))
        db.executemany("INSERT INTO capture VALUES (?,?,?,?,?,?,?,?,?)", [row[0] for row in originals.values()])
        db.executemany("INSERT INTO result VALUES (?,?,?,?,?,?,?,?,?,?)", result_rows)
        for origin in origins:
            db.execute(
                "INSERT INTO restored_result VALUES (?,?,?,?)",
                (origin["restored_result"], origin["source_result"], origin["source_fingerprint"], json_text(origin["source_reviews"])),
            )
    return {
        "survey": store.find_workspace(target),
        "captures": len(originals), "results": len(result_rows),
        "received_source": archive.survey["title"], "checksum": source_digest,
    }


def receipt(store, result):
    with closing(store.connect()) as conn:
        exists = conn.execute("SELECT name FROM sqlite_master WHERE name='restored_result'").fetchone()
        if exists is None:
            return None
        row = conn.execute("SELECT * FROM restored_result WHERE result_id=?", (result.id,)).fetchone()
    if row is None:
        return None
    return {
        "source_id": row["source_id"], "source_fingerprint": row["source_fingerprint"],
        "source_reviews": json.loads(row["source_reviews"]),
    }
