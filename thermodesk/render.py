"""Readably render thermal planes, selected evidence and detector support."""

from dataclasses import dataclass
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from .radiometry import surface_from_frame
from .values import InputError, rounded, value_range


PALETTES = {
    "ember": (
        (0.0, (17, 9, 33)), (0.17, (48, 25, 91)), (0.35, (101, 29, 106)), (0.56, (171, 46, 82)),
        (0.71, (221, 81, 48)), (0.86, (249, 163, 62)), (1, (252, 245, 173)),
    ),
    "icefire": (
        (0, (10, 41, 83)), (0.16, (23, 104, 163)), (0.35, (97, 180, 222)), (0.5, (245, 246, 241)),
        (0.66, (235, 163, 147)), (0.83, (187, 58, 69)), (1, (91, 10, 33)),
    ),
    "gray": ((0.0, (22, 23, 25)), (0.5, (138, 141, 150)), (1, (251, 252, 254))),
    "moss": (
        (0, (10, 24, 26)), (0.24, (18, 67, 62)), (0.43, (22, 112, 83)), (0.62, (75, 153, 94)),
        (0.84, (171, 192, 105)), (1, (249, 239, 167)),
    ),
}

LAYERS = {
    "selection": (90, 224, 210), "cold": (98, 184, 249), "warm": (251, 117, 79),
    "high_risk": (241, 132, 94), "uncertain": (238, 193, 75), "clear": (98, 195, 155),
    "unmeasured_border": (211, 133, 218), "recovery": (103, 231, 201),
    "detected": (246, 154, 93), "correction": (107, 203, 222),
    "path": (154, 244, 176), "bridges": (151, 236, 211), "anomaly": (235, 168, 87),
    "calibration_patch": (144, 212, 251), "below_limit": (220, 158, 115), "blocked": (228, 136, 210),
    "cooling": (84, 154, 235), "warming": (234, 112, 89), "source_support": (163, 192, 147),
    "dropped_patch": (233, 141, 158),
}


@dataclass(frozen=True)
class RenderRange:
    low: float
    high: float
    below: int
    inside: int
    above: int
    unsupported: int

    def payload(self):
        return {
            "minimum": rounded(self.low),
            "maximum": rounded(self.high),
            "below": self.below,
            "within": self.inside,
            "above": self.above,
            "unsupported": self.unsupported,
        }


def render_limits(matrix, valid, low=None, high=None, *, symmetric=False):
    supported = valid & np.isfinite(matrix)
    if not np.any(supported):
        automatic = (0.0, 1.0)
    else:
        automatic = np.percentile(matrix[supported], [2, 98])
    minimum = float(automatic[0]) if low in ("", None) else value_range(low, "Palette lower limit", -10000, 10000)
    maximum = float(automatic[1]) if high in ("", None) else value_range(high, "Palette upper limit", -10000, 10000)
    if symmetric and low in ("", None) and high in ("", None):
        extent = max(abs(minimum), abs(maximum), 0.025)
        minimum, maximum = -extent, extent
    if maximum - minimum < 0.0001:
        if low not in ("", None) and high not in ("", None):
            raise InputError("The upper palette limit has to exceed the lower limit.")
        centre = (minimum + maximum) * 0.5
        minimum, maximum = centre - 0.05, centre + 0.05
    total = int(supported.sum())
    below = int(np.count_nonzero(supported & (matrix < minimum)))
    above = int(np.count_nonzero(supported & (matrix > maximum)))
    return RenderRange(minimum, maximum, below, total - below - above, above, int(supported.size - total))


def palette_rgb(scale, palette_name):
    try:
        control = PALETTES[palette_name]
    except KeyError as exc:
        raise InputError("Choose an available thermal palette.") from exc
    positions, colors = zip(*control, strict=True)
    channels = [np.interp(scale, positions, values) for values in zip(*colors, strict=True)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def heatmap(matrix, valid, settings=None):
    opts = settings or {}
    values = matrix.astype(float, copy=False)
    valid = valid.astype(bool, copy=False) & np.isfinite(values)
    palette = opts.get("palette", "ember")
    interval = render_limits(values, valid, opts.get("low"), opts.get("high"), symmetric=palette == "icefire")
    scaled = np.clip((np.where(valid, values, interval.low) - interval.low) / (interval.high - interval.low), 0, 1)
    rgb = palette_rgb(scaled, palette)
    y, x = np.indices(matrix.shape)
    invalid = ((x // 4 + y // 4) % 2) != 0
    rgb[~valid & invalid] = (64, 77, 91)
    rgb[~valid & ~invalid] = (37, 44, 52)
    return rgb, interval


def decorate_layer(image, mask, color, *, fill=0.13, outline=0.82):
    edge = mask & ~binary_erosion(mask)
    output = image.astype(float)
    output[mask] = (1 - fill) * output[mask] + fill * np.array(color)
    output[edge] = (1 - outline) * output[edge] + outline * np.array(color)
    return np.rint(output).astype(np.uint8)


def result_image(arrays, options=None, layer=None):
    image, used = heatmap(arrays["main"], arrays["support"], options)
    if layer and layer in LAYERS:
        mask = arrays.get(layer)
        if mask is None or mask.shape != image.shape[:2] or mask.dtype != bool:
            raise InputError("This result has no selected evidence overlay.")
        image = decorate_layer(image, mask, LAYERS[layer])
    return image, used


def measurement_image(frame, settings, *, apparent=False):
    plane, valid = (frame.apparent, frame.valid) if apparent else surface_from_frame(frame)
    return heatmap(plane, valid, settings)


def png_bytes(image):
    out = BytesIO()
    Image.fromarray(image).save(out, format="PNG", optimize=False)
    return out.getvalue()


def legend_ticks(minimum, maximum, maximum_ticks=6):
    extent = maximum - minimum
    if extent < 1e-7:
        return [minimum]
    ideal = extent / (maximum_ticks - 1)
    power = 10 ** math.floor(math.log10(ideal))
    interval = next(v * power for v in (1, 2, 2.5, 5, 10) if v * power >= ideal)
    starts = math.ceil(minimum / interval) * interval
    return list(np.arange(starts, maximum + interval * 1e-6, interval))


def result_plate(image, interval, palette_name, title, detail):
    core = Image.fromarray(image)
    ratio = max(1.0, min(4.0, 720.0 / core.width))
    core = core.resize((round(core.width * ratio), round(core.height * ratio)), Image.Resampling.NEAREST)
    body = Image.new("RGB", (max(440, core.width) + 40, core.height + 150), (248, 248, 242))
    body.paste(core, (20, 56))
    draw = ImageDraw.Draw(body)
    font = ImageFont.load_default()
    draw.text((20, 15), title[:95], fill=(18, 28, 34), font=font)
    draw.text((20, 34), detail[:110], fill=(68, 82, 87), font=font)
    ramp_width = min(body.width - 40, 450)
    ramp = palette_rgb(np.linspace(0, 1, ramp_width), palette_name)
    ramp = np.repeat(ramp[None, :, :], 16, axis=0)
    bar_top = core.height + 80
    body.paste(Image.fromarray(ramp), (20, bar_top))
    for value in legend_ticks(interval.low, interval.high):
        x = int((ramp_width - 1) * (value - interval.low) / (interval.high - interval.low)) + 20
        draw.line((x, bar_top + 16, x, bar_top + 22), fill=(21, 30, 36))
        draw.text((x, bar_top + 26), f"{value:g}", fill=(21, 30, 36), font=font, anchor="mt")
    return np.asarray(body)


def histogram_review(frame, params):
    data, valid = surface_from_frame(frame)
    rgb, interval = heatmap(data, valid, params)
    lower = valid & (data < interval.low)
    upper = valid & (data > interval.high)
    good = valid & ~lower & ~upper
    bounds = np.linspace(interval.low, interval.high, 14)
    hist, edges = np.histogram(data[good], bins=bounds)
    values = [
        {"minimum_c": float(lo), "maximum_c": float(hi), "pixels": int(count)}
        for lo, hi, count in zip(edges[:-1], edges[1:], hist, strict=True)
    ]
    return {
        "title": "Palette clipping review",
        "statistics": interval.payload(),
        "distribution": values,
        "palette": params.get("palette", "ember"),
        "legend": "The color scale can be clipped without changing original temperature measurements.",
    }, {"main": data, "support": valid, "cold": lower, "warm": upper}
