"""Import detector capture cards and raw images from a portable survey ZIP."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

from .archive import _json as load_json_doc
from .frame import Frame, Measurement, from_upload
from .store import CAPTURE_LIMIT, hash_data, json_text
from .values import InputError, mapping, record_id, sequence, text_value


TEMPLATE_FIELDS = {
    "name": "South bay 02",
    "captured_at": "2026-01-14T15:30:00+00:00",
    "camera": "Site camera",
    "emissivity": 0.95,
    "reflected_c": 16,
    "indoor_c": 20,
    "outdoor_c": 4,
    "humidity_pct": 55,
    "mm_per_pixel": 4,
    "encoded_scale": 0.01,
    "encoded_offset": -100,
    "notes": "",
}
MANIFEST = "captures.json"
PACKAGE_SCHEMA = "thermodesk-intake-v1"
SUPPORTED_NAMES = re.compile(r"[A-Za-z0-9][A-Za-z0-9_/-]{1,130}\.(?:png|tif|tiff|jpe?g)\Z", re.IGNORECASE)
MAX_COMPRESSED = 40 * 1024**2
MAX_DECODED = 56 * 1024**2
MAX_FILE = 14 * 1024**2
MAX_FRAMES = 16


@dataclass(frozen=True)
class Intake:
    title: str
    checksum: str
    files: tuple
    frames: tuple
    originals: tuple

    def report(self):
        return {
            "title": self.title,
            "checksum": self.checksum,
            "count": len(self.frames),
            "files": list(self.files),
            "captures": [
                {
                    "name": frame.metadata.name, "captured_at": frame.metadata.captured_at,
                    "width": frame.shape[1], "height": frame.shape[0], "measured_pixels": int(frame.valid.sum()),
                    "optical": frame.optical is not None, "detector": files["detector"], "support": files["support"],
                }
                for frame, files in zip(self.frames, self.originals, strict=True)
            ],
        }


def example_manifest():
    return {
        "schema": PACKAGE_SCHEMA,
        "label": "West wall capture cards",
        "captures": [
            {
                "metadata": dict(TEMPLATE_FIELDS),
                "detector": "planes/bay02.png",
                "support": "planes/bay02-mask.png",
                "visible": "planes/bay02-visual.jpg",
            }
        ],
    }


def bytes_of(source):
    data = source.read(MAX_COMPRESSED + 1) if hasattr(source, "read") else source
    if not data or len(data) > MAX_COMPRESSED:
        raise InputError("Choose a nonempty capture ZIP of at most 40 MiB.")
    return data


def _file_path(filename):
    chosen = PurePosixPath(filename)
    return bool(SUPPORTED_NAMES.fullmatch(filename)) and filename == chosen.as_posix() and not chosen.is_absolute() and ".." not in chosen.parts


def _files(archive):
    items = archive.infolist()
    if not 2 <= len(items) <= 1 + MAX_FRAMES * 3:
        raise InputError("The intake archive must contain a manifest and between 1 and 48 images.")
    names = Counter(item.filename for item in items)
    if any(n > 1 for n in names.values()) or MANIFEST not in names:
        raise InputError("The intake archive has a repeated image or no capture manifest.")
    output = {}
    expanded = 0
    for item in items:
        filename = item.filename
        if filename != MANIFEST and not _file_path(filename):
            raise InputError("A capture image uses an unsupported archive path.")
        if item.flag_bits & 1 or item.is_dir():
            raise InputError("The archive cannot contain encrypted files or directory entries.")
        maximum = 250000 if filename == MANIFEST else MAX_FILE
        if not 0 < item.file_size <= maximum:
            raise InputError("A capture archive member exceeds the permitted size.")
        expanded += item.file_size
        if expanded > MAX_DECODED:
            raise InputError("This archive contains more than 56 MiB of expanded source images.")
        output[filename] = item
    return output


def _image_field(key, value, members, consumed, archive, required=False):
    if value is None and not required:
        return None, None
    if not isinstance(value, str) or not _file_path(value) or value not in members:
        raise InputError(f"A listed {key} image is missing or unsupported.")
    if value in consumed:
        raise InputError("Every image member must belong to exactly one capture field.")
    data = archive.read(members[value])
    consumed.add(value)
    return data, value


def _read_capture(record, members, seen, archive):
    payload = mapping(record, "Capture entry")
    metadata = mapping(payload.get("metadata"), "Capture metadata")
    if "captured_at" not in metadata:
        raise InputError("Each capture entry needs its original capture timestamp.")
    detector, detector_path = _image_field("detector", payload.get("detector"), members, seen, archive, required=True)
    support, support_path = _image_field("support mask", payload.get("support"), members, seen, archive)
    optical, optical_path = _image_field("visible", payload.get("visible"), members, seen, archive)
    try:
        capture = from_upload(detector, metadata, support_upload=support, optical_upload=optical)
    except InputError as exc:
        raise InputError(f"Capture {detector_path}: {exc}") from exc
    return capture, {"detector": detector_path, "support": support_path, "visible": optical_path}


def stage_capture_batch(upload):
    data = bytes_of(upload)
    try:
        archive = ZipFile(BytesIO(data))
    except (BadZipFile, OSError) as exc:
        raise InputError("The uploaded capture ZIP is unreadable.") from exc
    with archive:
        members = _files(archive)
        try:
            manifest = load_json_doc(archive.read(members[MANIFEST]), "capture manifest")
        except (BadZipFile, RuntimeError, OSError, NotImplementedError) as exc:
            raise InputError("The capture manifest could not be read from the archive.") from exc
        if manifest.get("schema") != PACKAGE_SCHEMA:
            raise InputError("This capture archive has an unsupported intake schema.")
        title = text_value(manifest.get("label", ""), "Capture group label", 100)
        raw_frames = sequence(manifest.get("captures"), "Capture entries", 1, MAX_FRAMES)
        assigned = {MANIFEST}
        detected = []
        paths = []
        shape_budget = 0
        for draft in raw_frames:
            try:
                frame, originals = _read_capture(draft, members, assigned, archive)
            except (BadZipFile, RuntimeError, OSError, NotImplementedError) as exc:
                raise InputError("A capture image could not be read from the archive.") from exc
            height, width = frame.shape
            shape_budget += height * width
            if shape_budget > 5_000_000:
                raise InputError("Use fewer images in one archive to stay within the measurement size limit.")
            paths.append(originals)
            detected.append(frame)
        if assigned != set(members):
            raise InputError("The intake archive contains unlisted images.")
        return Intake(title, hash_data(data), tuple(sorted(assigned)), tuple(detected), tuple(paths))


def commit_capture_batch(store, workspace_id, batch):
    target = record_id(workspace_id, "survey")
    store.find_workspace(target)
    candidate_ids = [store._capture_fields(target, frame) for frame in batch.frames]
    with store.transaction() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS capture_intake("
            "workspace_id TEXT NOT NULL REFERENCES workspace(id), file_hash TEXT NOT NULL, ids TEXT NOT NULL, "
            "UNIQUE(workspace_id,file_hash))"
        )
        reused = conn.execute("SELECT ids FROM capture_intake WHERE workspace_id=? AND file_hash=?", (target, batch.checksum)).fetchone()
        if reused is not None:
            ids = json.loads(reused["ids"])
            repeat = True
        else:
            existing = conn.execute("SELECT count(*) FROM capture WHERE workspace_id=?", (target,)).fetchone()[0]
            if existing + len(candidate_ids) > CAPTURE_LIMIT:
                raise InputError("This group would exceed the survey's capture limit. Open a separate survey.")
            ids = [item[0] for item in candidate_ids]
            conn.executemany("INSERT INTO capture VALUES (?,?,?,?,?,?,?,?,?)", candidate_ids)
            conn.execute("INSERT INTO capture_intake VALUES (?,?,?)", (target, batch.checksum, json_text(ids)))
            repeat = False
    return {
        "previously_imported": repeat,
        "checksum": batch.checksum,
        "captures": [store.find_capture(item, target).public() for item in ids],
    }
