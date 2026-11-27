"""Validated transport values shared by the inspection operations."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from math import isfinite
import re

import numpy as np


class InputError(ValueError):
    """A field in a request or in user-supplied observation data is invalid."""


def value_range(value, label, low=None, high=None, *, inclusive=True):
    if isinstance(value, bool):
        raise InputError(f"{label} must be numeric.")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InputError(f"{label} must be numeric.") from exc
    if not isfinite(result):
        raise InputError(f"{label} must be finite.")
    below = result < low if inclusive and low is not None else low is not None and result <= low
    above = result > high if inclusive and high is not None else high is not None and result >= high
    if below or above:
        lower = f"{low:g}" if low is not None else "−∞"
        upper = f"{high:g}" if high is not None else "∞"
        raise InputError(f"{label} must be within {lower} to {upper}.")
    return result


def integer(value, label, low, high):
    result = value_range(value, label, low, high)
    if result != int(result):
        raise InputError(f"{label} must be a whole number.")
    return int(result)


def text_value(value, label, length, *, required=True):
    if not isinstance(value, str):
        raise InputError(f"{label} must be text.")
    result = value.strip()
    if required and not result:
        raise InputError(f"Enter {label.lower()}.")
    if len(result) > length or any(ord(char) < 32 and char not in "\n\t" for char in result):
        raise InputError(f"{label} can contain up to {length} characters.")
    return result


def mapping(value, label):
    if not isinstance(value, Mapping):
        raise InputError(f"{label} must be an object.")
    return value


def sequence(value, label, low, high):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise InputError(f"{label} must be a list.")
    if not low <= len(value) <= high:
        raise InputError(f"{label} must contain {low} to {high} items.")
    return value


def member(value, options, label):
    if not isinstance(value, str) or value not in options:
        listing = ", ".join(str(option) for option in options)
        raise InputError(f"{label} must be one of {listing}.")
    return value


_ID = re.compile(r"[0-9a-f]{32}\Z")


def record_id(value, label="record"):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise InputError(f"The {label} identifier is invalid.")
    return value


def instant(value, name="Capture time"):
    if not isinstance(value, str) or len(value) > 42:
        raise InputError(f"{name} must be an ISO timestamp with a timezone.")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InputError(f"{name} must be an ISO timestamp with a timezone.") from exc
    if result.utcoffset() is None:
        raise InputError(f"{name} must include a timezone.")
    return result.astimezone(timezone.utc)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def boolean(value, label):
    if not isinstance(value, bool):
        raise InputError(f"{label} must be true or false.")
    return value


def finite_list(values, digits=3):
    values = np.asanyarray(values).reshape(-1)
    return [round(float(x), digits) if np.isfinite(x) else None for x in values]


def rounded(value, digits=3):
    return round(float(value), digits) if np.isfinite(value) else None


def point(value, label):
    coords = sequence(value, label, 2, 2)
    return (
        value_range(coords[0], f"{label} x", -10000, 10000),
        value_range(coords[1], f"{label} y", -10000, 10000),
    )
