"""Temperature plane, report, and numeric sample exports."""

import csv
from io import BytesIO, StringIO

import numpy as np
from PIL import Image

from .radiometry import quantize_plane
from .render import png_bytes, result_image, result_plate
from .values import InputError, rounded


MAX_GRID_ROWS = 250000
REPORT_COLUMNS_LIMIT = 54
REPORT_ROWS_LIMIT = 7000


def _safe_cell(value):
    if value is None:
        return ""
    if isinstance(value, str) and value and value[0] in "=+@\t\r\n":
        return "'" + value
    if isinstance(value, str) and value.startswith("-") and len(value) > 1 and not value[1].isdigit():
        return "'" + value
    return value


def _csv(headings, rows):
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(headings)
    writer.writerows(tuple(_safe_cell(value) for value in record) for record in rows)
    return out.getvalue().encode("utf-8-sig")


def encoded_csv(report, table):
    if table == "statistics":
        combined = report.get("statistics", {})
        return _csv(("measure", "value"), combined.items())
    rows = report.get(table)
    if table == "profile" and isinstance(rows, dict):
        headings = [key for key, entries in rows.items() if isinstance(entries, list)]
        if not headings:
            raise InputError("This result has no line profile.")
        return _csv(headings, zip(*(rows[key] for key in headings), strict=True))
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise InputError("This result does not contain the requested export table.")
    if len(rows) > REPORT_ROWS_LIMIT:
        raise InputError("This result table contains too many rows to export.")
    fields = list(dict.fromkeys(key for record in rows for key in record if key.isascii()))
    if len(fields) > REPORT_COLUMNS_LIMIT:
        raise InputError("This result table contains too many columns to export.")
    cells = (
        [data if not isinstance(data, (list, dict)) else str(data) for data in [row.get(key) for key in fields]]
        for row in rows
    )
    return _csv(fields, cells)


def crop_array(arrays, region):
    height, width = arrays["main"].shape
    if region is None:
        return arrays, (0, 0)
    try:
        left, top, right, bottom = map(int, region.split(","))
    except (AttributeError, ValueError) as exc:
        raise InputError("Enter the export window as left,top,right,bottom.") from exc
    if not 0 <= left < right <= width or not 0 <= top < bottom <= height:
        raise InputError("The export window lies outside the saved measurement.")
    return {key: values[top:bottom, left:right] for key, values in arrays.items()}, (left, top)


def grid_csv(arrays, region=None):
    captured, (left, top) = crop_array(arrays, region)
    matrix = captured["main"]
    support = captured["support"]
    if matrix.size > MAX_GRID_ROWS:
        raise InputError("Choose a smaller export window for the numeric grid.")
    rows = (
        (x + left, y + top, "measured" if present else "unsupported", rounded(float(value), 5) if present else None)
        for y, (line, keep) in enumerate(zip(matrix, support, strict=True))
        for x, (value, present) in enumerate(zip(line, keep, strict=True))
    )
    return _csv(("column", "row", "support", "value"), rows)


def graphic(result, arrays, configuration, layer):
    rendered, used = result_image(arrays, configuration, layer)
    primary = result.report.get("captures", [{}])[0]
    summary = "%s / %s / unsupported %s" % (
        primary.get("name", "Survey capture"), result.report.get("unit", "measurement"), used.unsupported
    )
    sheet = result_plate(rendered, used, configuration.get("palette", "ember"), result.report["title"], summary)
    return png_bytes(sheet)


def capture_uploads(frame):
    counts = quantize_plane(frame.apparent, frame.valid, frame.metadata)
    png = BytesIO()
    Image.fromarray(counts).save(png, format="PNG")
    items = {"detector.png": png.getvalue(), "support.png": png_bytes(frame.valid.astype(np.uint8) * 255)}
    if frame.optical is not None:
        items["visible.png"] = png_bytes(frame.optical)
    return items


def fields_for(report):
    fields = ["statistics"]
    for key, item in report.items():
        if key == "profile" and isinstance(item, dict) and all(isinstance(column, list) for column in item.values()):
            fields.append(key)
        elif isinstance(item, list) and item and isinstance(item[0], dict):
            fields.append(key)
    return fields
