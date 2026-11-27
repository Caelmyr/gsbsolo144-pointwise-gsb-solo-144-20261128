"""Find thermal evidence across the local survey, including its review trail."""

from collections import Counter
from contextlib import closing
import json
import unicodedata

from .operations import TOOLS
from .store import _from_capture, _from_result
from .values import InputError, instant, integer, member, text_value


REVIEW_OPTIONS = ("any", "unreviewed", "verified", "retake", "note")
ORDERING = ("newest", "oldest", "capture count", "tool")
GROUPS = ("All",) + tuple(dict.fromkeys(tool.group for tool in TOOLS.values()))


def normalised(text):
    return unicodedata.normalize("NFKC", str(text)).casefold()


def keywords(value):
    requested = text_value(value, "Search words", 130, required=False)
    words = normalised(requested).split()
    if len(words) > 8:
        raise InputError("Search for no more than eight keywords at once.")
    return tuple(dict.fromkeys(words))


def _listed_results(store, survey):
    with closing(store.connect()) as conn:
        records = conn.execute(
            """
            SELECT result.*, review.reviewer, review.status, review.note, review.recorded_at
            FROM result
            LEFT JOIN review ON review.result_id=result.id
                  AND review.revision=(SELECT max(revision) FROM review r WHERE r.result_id=result.id)
            WHERE result.workspace_id=?
            ORDER BY result.created_at, result.id
            """,
            (survey,),
        ).fetchall()
    return records


def _summary(record, capture_lookup):
    card = _from_result(record)
    times = []
    cameras = []
    entry_names = []
    for key in card.captures:
        source = capture_lookup.get(key)
        if source:
            frame = source.measurement
            times.append(instant(frame.captured_at))
            cameras.append(frame.camera)
            entry_names.append(frame.name)
    earliest = min(times).isoformat() if times else None
    latest = max(times).isoformat() if times else None
    return {
        "id": card.id,
        "title": card.report.get("title", card.operation),
        "operation": card.operation,
        "group": TOOLS[card.operation].group if card.operation in TOOLS else "Saved",
        "created_at": card.created_at,
        "status": record["status"] or "unreviewed",
        "reviewed_at": record["recorded_at"],
        "reviewer": record["reviewer"] or "",
        "review_note": record["note"] or "",
        "capture_names": entry_names,
        "cameras": sorted(set(cam for cam in cameras if cam)),
        "capture_count": len(card.captures),
        "first_capture": earliest,
        "last_capture": latest,
        "reading_summary": card.report.get("statistics", {}),
    }


def _match_dates(record, begin, end):
    first = record.get("first_capture")
    last = record.get("last_capture")
    if begin is None and end is None:
        return True
    if first is None or last is None:
        return False
    return (begin is None or instant(last) >= begin) and (end is None or instant(first) <= end)


def _query_match(candidate, words):
    searchable = [
        candidate[key] for key in ["title", "operation", "group", "reviewer", "review_note", "status"]
    ]
    searchable.extend(candidate["capture_names"])
    searchable.extend(candidate["cameras"])
    normalized = normalised(" ".join(searchable))
    return all(word in normalized for word in words)


def _ordered(records, sort_by):
    if sort_by == "oldest":
        return sorted(records, key=lambda row: (row["created_at"], row["title"], row["id"]))
    if sort_by == "capture count":
        return sorted(records, key=lambda row: (-row["capture_count"], row["title"], row["id"]))
    if sort_by == "tool":
        return sorted(records, key=lambda row: (row["group"], row["title"], row["id"]))
    return sorted(records, key=lambda row: (row["created_at"], row["id"]), reverse=True)


def search_saved(store, survey, options):
    review = member(options.get("review", "any"), REVIEW_OPTIONS, "Finding review")
    group = member(options.get("group", "All"), GROUPS, "Measurement group")
    words = keywords(options.get("query", ""))
    sort_by = member(options.get("sort", "newest"), ORDERING, "Display sorting")
    begin = instant(options["start"], "Oldest capture") if options.get("start") else None
    end = instant(options["end"], "Newest capture") if options.get("end") else None
    if begin is not None and end is not None and begin > end:
        raise InputError("The earliest capture must be earlier than the latest capture.")
    limit = integer(options.get("limit", 24), "Returned findings", 1, 96)
    offset = integer(options.get("offset", 0), "Skip findings", 0, 96)
    capture_lookup = {item.id: item for item in store.list_captures(survey)}
    candidates = [_summary(row, capture_lookup) for row in _listed_results(store, survey)]
    candidates = [
        item for item in candidates
        if (group == "All" or item["group"] == group) and _match_dates(item, begin, end) and _query_match(item, words)
    ]
    facets = dict(Counter(item["status"] for item in candidates))
    if review != "any":
        candidates = [item for item in candidates if item["status"] == review]
    chosen = _ordered(candidates, sort_by)[offset : offset + limit]
    return {
        "count": len(candidates), "offset": offset,
        "review_counts": {state: facets.get(state, 0) for state in REVIEW_OPTIONS if state != "any"},
        "items": chosen,
    }


def event_timeline(store, survey):
    workspace = store.find_workspace(survey)
    selected = store.list_captures(survey)
    by_day = {}
    for item in selected:
        data = item.measurement
        stamp = instant(data.captured_at)
        day = stamp.date().isoformat()
        if day not in by_day:
            by_day[day] = {
                "day": day, "first_capture": stamp.isoformat(), "last_capture": stamp.isoformat(), "items": [],
                "synthetic_only": data.synthetic, "pixels_measured": 0, "pixel_slots": 0,
            }
        period = by_day[day]
        period["last_capture"] = stamp.isoformat()
        period["pixels_measured"] += item.valid_count
        period["pixel_slots"] += item.width * item.height
        period["synthetic_only"] &= data.synthetic
        period["items"].append({"name": data.name, "capture_id": item.id, "timestamp": stamp.isoformat(), "camera": data.camera})
    for day in by_day.values():
        day["valid_fraction"] = round(day["pixels_measured"] / day["pixel_slots"], 5)
    return {"survey": workspace["title"], "capture_count": len(selected), "timeline": list(by_day.values())}
