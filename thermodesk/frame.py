"""Decode temperature planes and preserve detector support and calibration."""

from dataclasses import dataclass, replace, asdict
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .values import InputError, instant, mapping, now_iso, text_value, value_range


MAX_WIDTH = 1024
MAX_HEIGHT = 1024
MAX_PIXELS = 750_000
IMAGE_MODES = {"I;16", "I;16L", "I;16B", "I"}
PREVIEW_FORMATS = {"PNG", "JPEG", "TIFF"}


@dataclass(frozen=True)
class Measurement:
    name: str
    captured_at: str
    camera: str
    emissivity: float
    reflected_c: float
    indoor_c: float
    outdoor_c: float
    humidity_pct: float
    mm_per_pixel: float
    encoded_scale: float
    encoded_offset: float
    notes: str
    synthetic: bool = False

    @classmethod
    def read(cls, data, *, name=None, synthetic=False):
        data = mapping(data, "Capture fields")
        stamp = instant(data.get("captured_at") or now_iso()).isoformat(timespec="seconds")
        return cls(
            name=text_value(name or data.get("name", ""), "Capture name", 100),
            captured_at=stamp,
            camera=text_value(data.get("camera", ""), "Camera label", 80, required=False),
            emissivity=value_range(data.get("emissivity", 0.95), "Emissivity", 0.15, 1.0),
            reflected_c=value_range(data.get("reflected_c", 16.0), "Reflected temperature", -60, 150),
            indoor_c=value_range(data.get("indoor_c", 20.0), "Indoor temperature", -60, 100),
            outdoor_c=value_range(data.get("outdoor_c", 4.0), "Outdoor temperature", -60, 100),
            humidity_pct=value_range(data.get("humidity_pct", 50.0), "Relative humidity", 1, 100),
            mm_per_pixel=value_range(data.get("mm_per_pixel", 4.0), "Scale (mm/px)", 0.02, 5000),
            encoded_scale=value_range(data.get("encoded_scale", 0.01), "Input scale", 0.00001, 1.0),
            encoded_offset=value_range(data.get("encoded_offset", -100), "Input offset", -300, 200),
            notes=text_value(data.get("notes", ""), "Capture notes", 800, required=False),
            synthetic=synthetic,
        )

    def payload(self):
        return asdict(self)


@dataclass(frozen=True)
class Frame:
    apparent: np.ndarray
    valid: np.ndarray
    metadata: Measurement
    optical: np.ndarray | None = None

    @property
    def shape(self):
        return self.apparent.shape

    def crop(self, rows, cols):
        rgb = None if self.optical is None else self.optical[rows, cols]
        return Frame(self.apparent[rows, cols], self.valid[rows, cols], self.metadata, rgb)

    def with_measurement(self, measurement):
        return replace(self, metadata=measurement)


def validate_dims(width, height):
    if width < 8 or height < 8:
        raise InputError("Thermal images must be at least 8 × 8 pixels.")
    if width > MAX_WIDTH or height > MAX_HEIGHT or width * height > MAX_PIXELS:
        raise InputError("The image exceeds the inspection size limit.")


def _open(raw, description):
    raw = raw.read() if hasattr(raw, "read") else raw
    if not raw:
        raise InputError(f"Choose a {description}.")
    try:
        image = Image.open(BytesIO(raw))
        if getattr(image, "n_frames", 1) != 1:
            raise InputError("Use a single image per field.")
        return image
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InputError(f"The {description} is unreadable.") from exc


def detector_counts(raw):
    with _open(raw, "detector image") as image:
        validate_dims(*image.size)
        if image.format not in {"PNG", "TIFF"} or image.mode not in IMAGE_MODES:
            raise InputError("Use a single-channel 16-bit temperature PNG or TIFF.")
        try:
            counts = np.array(image, dtype=np.int32)
        except (OSError, ValueError) as exc:
            raise InputError("The detector samples are unreadable.") from exc
    if counts.ndim != 2 or np.any((counts < 0) | (counts > 65535)):
        raise InputError("Detector samples must be unsigned 16-bit values.")
    return counts


def support_mask(raw, shape):
    with _open(raw, "support mask") as image:
        if image.format not in {"PNG", "TIFF"} or image.size[::-1] != shape:
            raise InputError("Supply a PNG/TIFF support mask with the detector dimensions.")
        if image.mode not in {"1", "L"}:
            raise InputError("The support mask must be 1-bit or 8-bit grayscale.")
        try:
            values = np.asarray(image.convert("L"))
        except (OSError, ValueError) as exc:
            raise InputError("The support mask is unreadable.") from exc
    return values >= 128


def optical_image(raw, shape):
    with _open(raw, "visible image") as image:
        if image.format not in PREVIEW_FORMATS:
            raise InputError("Use a visible JPG, PNG or TIFF image.")
        if max(image.size) > 2048 or np.prod(image.size) > 2_500_000:
            raise InputError("The visible image exceeds the supported size limit.")
        try:
            aligned = ImageOps.exif_transpose(image)
            if aligned.size[::-1] != shape:
                raise InputError("The visible image must already share the thermal grid dimensions.")
            return np.array(aligned.convert("RGB"), dtype=np.uint8)
        except (OSError, ValueError) as exc:
            if isinstance(exc, InputError):
                raise
            raise InputError("The visible image is unreadable.") from exc


def from_upload(counts_upload, data, *, support_upload=None, optical_upload=None):
    metadata = Measurement.read(data)
    counts = detector_counts(counts_upload)
    inside_range = (counts > 0) & (counts < 65535)
    apparent = np.asarray(counts * metadata.encoded_scale + metadata.encoded_offset, dtype=np.float32)
    plausible = (apparent > -150) & (apparent < 300)
    valid = inside_range & plausible
    if support_upload is not None:
        valid &= support_mask(support_upload, counts.shape)
    if not np.any(valid):
        raise InputError("No valid temperature samples remain with the supplied scale and masks.")
    optical = optical_image(optical_upload, counts.shape) if optical_upload is not None else None
    return Frame(np.where(valid, apparent, 0), valid, metadata, optical)


def pack_frame(frame, output):
    archive = {
        "apparent": np.asarray(frame.apparent, dtype=np.float32),
        "valid": np.asarray(frame.valid, dtype=bool),
    }
    if frame.optical is not None:
        archive["optical"] = np.asarray(frame.optical, dtype=np.uint8)
    np.savez_compressed(output, **archive)


def unpack_frame(input_file, measurement):
    with np.load(input_file, allow_pickle=False) as data:
        apparent = data["apparent"].astype(np.float32)
        valid = data["valid"].astype(bool)
        optical = data["optical"].astype(np.uint8) if "optical" in data.files else None
    if apparent.ndim != 2 or apparent.shape != valid.shape:
        raise OSError("Stored temperature plane and detector mask disagree.")
    validate_dims(apparent.shape[1], apparent.shape[0])
    if optical is not None and optical.shape != (*apparent.shape, 3):
        raise OSError("Stored visible frame dimensions are invalid.")
    if np.any(~np.isfinite(apparent[valid])):
        raise OSError("Stored radiometry contains a non-finite valid reading.")
    return Frame(apparent, valid, measurement, optical)
