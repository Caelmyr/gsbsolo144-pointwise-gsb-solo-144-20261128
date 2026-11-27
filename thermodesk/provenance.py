"""Audit exact source-plane round trips for field capture transport."""

from io import BytesIO

import numpy as np

from .export import capture_uploads
from .frame import from_upload
from .radiometry import surface_from_frame
from .store import hash_data
from .values import InputError, rounded, value_range


def test_transport(frame, tolerance):
    allowed = value_range(tolerance, "Maximum transport temperature difference", 0.0001, 20)
    attachments = capture_uploads(frame)
    restored = from_upload(
        attachments["detector.png"], frame.metadata.payload(),
        support_upload=attachments["support.png"], optical_upload=attachments.get("visible.png"),
    )
    before, supported = surface_from_frame(frame)
    after, recovered = surface_from_frame(restored)
    paired = supported & recovered
    disappeared = supported & ~recovered
    unrequested = recovered & ~supported
    changes = np.abs(before[paired] - after[paired])
    position = None
    if changes.size:
        by_change = int(np.argmax(changes))
        offsets = np.argwhere(paired)
        top = offsets[by_change]
        position = [int(top[1]), int(top[0])]
    peak = rounded(changes.max(), 6) if len(changes) else None
    optical_agrees = frame.optical is None or np.array_equal(frame.optical, restored.optical)
    previews = []
    for filename, data in attachments.items():
        previews.append({"filename": filename, "size": len(data), "sha256": hash_data(data)})
    return {
        "within_transport_limit": bool(
            len(changes) and np.max(changes) <= allowed and optical_agrees and not np.any(disappeared) and not np.any(unrequested)
        ),
        "acceptance_c": allowed,
        "paired_pixels": int(paired.sum()),
        "lost_pixels": int(disappeared.sum()),
        "additional_pixels": int(unrequested.sum()),
        "max_abs_change_c": peak,
        "maximum_change_at": position,
        "mean_change_c": rounded(changes.mean(), 6) if len(changes) else None,
        "original_mask_match": bool(np.array_equal(frame.valid, restored.valid)),
        "visible_pixels_match": bool(optical_agrees),
        "export_members": previews,
    }
