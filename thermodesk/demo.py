"""Synthetic indoor envelope survey for local training and intake checks."""

from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from .frame import Frame, Measurement
from .radiometry import apparent_for_surface


TRAINING_LABEL = "West stairwell · synthetic survey"
TRAINING_SOURCE = "synthetic_west_stairwell_v1"
SPEC = [
    ("West stair · T0", 0, 0, 0), ("West stair · T4", 4, -3, 2),
    ("West stair · T8", 8, 2, 1), ("West stair · T14", 14, 0, -2),
    ("West stair · T22", 22, 1, 0), ("West stair · retake", 38, -4, 1),
]


def _soft_rectangle(x, y, left, top, width, height, edge=1.8):
    sides = np.minimum.reduce([x - left, left + width - x, y - top, top + height - y])
    return np.clip(sides / edge + 0.5, 0, 1)


def _beam(x, y, a, b, width):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    scale = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / (dx ** 2 + dy ** 2), 0, 1)
    distance = (x - (a[0] + scale * dx)) ** 2 + (y - (a[1] + scale * dy)) ** 2
    return np.exp(-distance / (2 * width ** 2))


def _gauss(x, y, at, scale):
    return np.exp(-((x - at[0]) / scale[0]) ** 2 / 2 - ((y - at[1]) / scale[1]) ** 2 / 2)


def _field(x, y, minutes):
    surface = 18.8 + 0.003 * x - 0.0085 * y + 0.16 * np.sin(x / 19.2)
    glass = _soft_rectangle(x, y, 94, 37, 138, 102)
    near_glass = _soft_rectangle(x, y, 87, 32, 152, 118)
    bottom_wall = _soft_rectangle(x, y, 0, 184, 320, 54)
    radiator = _soft_rectangle(x, y, 137, 166, 146, 41)
    surface -= glass * 4.4
    surface -= (near_glass - glass) * 2.2
    surface += bottom_wall * 0.55
    surface += radiator * (1.6 + 12.5 * np.exp(-minutes / 8.4))
    surface -= 4.8 * _beam(x, y, (25, 32), (27, 204), 3.1)
    surface -= 2.0 * _beam(x, y, (26, 152), (125, 151), 2.3)
    surface -= 3.5 * _beam(x, y, (243, 40), (251, 153), 2.5)
    surface -= 2.1 * _beam(x, y, (246, 150), (296, 176), 2.6)
    cold_draft = _gauss(x, y, (239 - 0.3 * minutes, 167 + 0.3 * minutes), (18, 7))
    surface -= (2.8 + 0.65 * np.sin(minutes / 6)) * cold_draft
    damp_wall = _gauss(x, y, (62, 193), (22, 18))
    surface -= 3.6 * damp_wall
    return surface, glass, near_glass, radiator


def _visible(x, y, glass, frame, radiator, rng):
    panel = np.tile(np.array([171, 154, 133], dtype=float), (*x.shape, 1))
    brick = (np.mod(y, 10) < 1.1) | (np.mod(x + (np.floor(y / 10) % 2) * 18, 36) < 1.2)
    panel[brick] -= (28, 21, 14)
    grain = gaussian_filter(rng.normal(0, 7, x.shape), 0.6) + x / 37 - y / 24
    panel += grain[..., None]
    panel = panel * (1 - frame[..., None]) + frame[..., None] * np.array([96, 97, 91])
    reflection = 13 * np.cos((x + y * 0.65) / 22)
    panel = panel * (1 - glass[..., None]) + glass[..., None] * (np.array([59, 88, 103]) + reflection[..., None])
    mullions = (np.abs(x - 164) < 2) | (np.abs(y - 91) < 1.5)
    panel[mullions & (glass > 0.5)] = [142, 149, 142]
    fins = np.where(np.mod(x, 7) < 1.6, 211, 181)
    radiator_rgb = np.stack([fins, fins + 3, fins - 2], axis=-1)
    panel = panel * (1 - radiator[..., None]) + radiator[..., None] * radiator_rgb
    return np.uint8(np.clip(panel, 0, 255))


def survey_frames():
    height, width = 234, 320
    y, x = np.indices((height, width), dtype=float)
    at = datetime(2026, 1, 14, 15, 30, tzinfo=timezone.utc)
    for index, (name, minutes, offset_x, offset_y) in enumerate(SPEC):
        rng = np.random.default_rng(540 + index)
        surface, glass, near_glass, radiator = _field(x, y, minutes)
        optical = _visible(x, y, glass, near_glass, radiator, rng)
        shifted = shift(surface, shift=(offset_y, offset_x), order=1, mode="nearest")
        visible = np.stack([shift(optical[..., channel], shift=(offset_y, offset_x), order=0, mode="nearest") for channel in range(3)], axis=-1)
        apparent = apparent_for_surface(shifted, 0.95, 16.3).astype(float)
        apparent += rng.normal(0, 0.065, apparent.shape)
        for row, bias in [(23, 1.45), (114, -1.16), (166, 0.84)]:
            apparent[row, :] += bias
        mask = np.ones(apparent.shape, dtype=bool)
        mask[:2] = mask[-2:] = False
        mask[:, :2] = mask[:, -2:] = False
        mask[59:109, 161:165] = False
        mask[111:117, 43:69] = False
        if index % 2 == 1:
            mask[182:210, 75:81 + index] = False
        if index == 5:
            apparent -= 0.5
            mask[84:143, 219:228] = False
        rejected = rng.random(apparent.shape) < 0.002
        mask &= ~rejected
        points = np.nonzero(rng.random(apparent.shape) < 0.00045)
        apparent[points] += rng.choice([-4.2, 5.6], size=len(points[0]))
        text = "Software-generated exercise. Each capture includes known synthetic imaging artifacts."
        notes = f"{text} Nominal shift {offset_x:+d}, {offset_y:+d} pixels relative to T0."
        metadata = Measurement.read(
            {
                "captured_at": (at + timedelta(minutes=minutes)).isoformat(),
                "camera": "Thermal training plane (synthetic)",
                "reflected_c": 16.3,
                "indoor_c": 20.2,
                "outdoor_c": 3.5,
                "humidity_pct": 61.0,
                "mm_per_pixel": 4.0,
                "notes": notes,
            },
            name=name,
            synthetic=True,
        )
        yield Frame(np.where(mask, apparent, 0).astype(np.float32), mask, metadata, visible)
