"""Create a visual contact sheet of recorded spot checks and sample shapes."""

from dataclasses import dataclass
from io import BytesIO
from math import ceil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .radiometry import surface_from_frame
from .render import heatmap, measurement_image, png_bytes
from .values import InputError, integer, rounded, value_range


SHEET_INK = (32, 47, 45)
SHEET_TEXT = (78, 95, 87)
SHEET_PALE = (247, 246, 238)


@dataclass(frozen=True)
class SampleView:
    x: int
    y: int
    value: float
    crop: np.ndarray
    selected: tuple
    original_support: int


def _clip(center, half_width, length):
    return slice(max(0, center - half_width), min(length, center + half_width + 1))


def sample_view(frame, spot, half_width, threshold=0):
    chart, supported = surface_from_frame(frame)
    site = spot["observed"]
    x, y = site["x"], site["y"]
    rows = _clip(y, half_width, frame.shape[0])
    cols = _clip(x, half_width, frame.shape[1])
    y_grid, x_grid = np.indices((rows.stop - rows.start, cols.stop - cols.start))
    radial = (x_grid + cols.start - x) ** 2 + (y_grid + rows.start - y) ** 2
    keep = radial <= site["aperture_radius"] ** 2
    crop = chart[rows, cols]
    valid = supported[rows, cols] & np.isfinite(crop)
    visual, _ = heatmap(crop, valid, {"palette": "ember"})
    value = np.median(crop[keep & valid]) if np.any(keep & valid) else np.nan
    local = (x - cols.start, y - rows.start)
    return SampleView(x, y, value, visual, local, int(np.count_nonzero(keep & valid)))


def _font(size):
    return ImageFont.load_default(size=size)


def _render_sample(view, title, selected, width=250, height=199):
    tile = Image.new("RGB", (width, height), SHEET_PALE)
    brush = ImageDraw.Draw(tile)
    scale = max(1, min(6, (width - 22) // view.crop.shape[1], (height - 81) // view.crop.shape[0]))
    image = Image.fromarray(view.crop)
    poster = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
    px = max(8, (width - poster.width) // 2)
    py = 34
    tile.paste(poster, (px, py))
    x, y = px + (view.selected[0] + 0.5) * scale, py + (view.selected[1] + 0.5) * scale
    span = max(3, scale * 0.75)
    brush.line((x - span, y, x + span, y), fill=(78, 240, 164), width=2)
    brush.line((x, y - span, x, y + span), fill=(78, 240, 164), width=2)
    brush.text((10, 8), title[:31], fill=SHEET_INK, font=_font(16))
    observed = "Unmeasured" if not np.isfinite(view.value) else f"{view.value:.3g} °C"
    brush.text((10, height - 43), f"Pixel {view.x},{view.y} · {observed}", fill=SHEET_INK, font=_font(14))
    brush.text((10, height - 22), f"{view.original_support} measured samples · Radius {selected} px", fill=SHEET_TEXT, font=_font(13))
    return tile


def make_spot_sheet(frame, readings, size):
    if not readings:
        raise InputError("Save at least one spot reading before creating a contact sheet.")
    half_width = integer(size, "Crop radius", 6, 28)
    chosen = readings[:12]
    columns = min(3, len(chosen))
    rows = int(ceil(len(chosen) / columns))
    width, height = 250, 199
    sheet = Image.new("RGB", (30 + columns * width, 78 + rows * height), (236, 237, 226))
    draw = ImageDraw.Draw(sheet)
    draw.text((15, 11), "Recorded spot thermometry", fill=SHEET_INK, font=_font(25))
    draw.text((15, 43), frame.metadata.name[:75], fill=SHEET_TEXT, font=_font(15))
    for idx, reading in enumerate(chosen):
        view = sample_view(frame, reading, half_width)
        card = _render_sample(view, reading["title"], reading["observed"]["aperture_radius"])
        sheet.paste(card, (15 + idx % columns * width, 65 + (idx // columns) * height))
    return png_bytes(np.asarray(sheet))


def recorded_spot_check(frame, readings, deviation):
    tolerance = value_range(deviation, "Reproduction tolerance (°C)", 0.0001, 15.0)
    report = []
    for item in readings:
        observed = item["observed"]
        half_width = min(31, max(6, observed["aperture_radius"] + 1))
        view = sample_view(frame, item, half_width)
        stored = observed["median_c"]
        delta = None if stored is None or not np.isfinite(view.value) else view.value - stored
        reviewed = delta is not None and abs(delta) <= tolerance + 0.0005 and observed["valid"] == view.original_support
        report.append(
            {"id": item["id"], "label": item["title"], "stored_median_c": stored, "recomputed_c": rounded(view.value),
             "recomputed_samples": view.original_support, "stored_samples": observed["valid"], "matches": reviewed}
        )
    return {"matches": all(item["matches"] for item in report), "tolerance_c": tolerance, "items": report}
