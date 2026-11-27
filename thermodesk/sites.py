"""Single-capture provenance for reading sites marked across a two-frame overlap."""

from dataclasses import dataclass

import numpy as np

from .radiometry import surface_from_frame
from .spatial import polygon_mask, polygon_vertices
from .values import InputError, boolean, integer, mapping, member, rounded, sequence, text_value


STRATEGIES = ("maximize", "critical_first")


@dataclass(frozen=True)
class ReadingSite:
    name: str
    boundary: np.ndarray
    mask: np.ndarray
    critical: bool
    pixels: int
    area_mm2: float


def _reading_sites(payload, shape, mm_per_pixel):
    if payload is None:
        raise InputError("Mark three or four reading sites as JSON in the advanced parameters.")
    records = sequence(payload, "Reading sites", 3, 4)
    sites = []
    for index, record in enumerate(records, 1):
        entry = mapping(record, "Reading site")
        name = text_value(entry.get("name") or f"Site {index}", "Site name", 60)
        boundary = polygon_vertices(entry.get("points"), shape)
        critical = boolean(entry.get("critical", False), "Critical flag")
        mask = polygon_mask(boundary, shape)
        sites.append(
            ReadingSite(name, boundary, mask, critical, int(mask.sum()), round(float(mask.sum()) * mm_per_pixel ** 2, 1))
        )
    return sites


def _clusters(masks):
    parents = list(range(len(masks)))

    def find(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    shared_pairs = 0
    for first in range(len(masks)):
        for second in range(first + 1, len(masks)):
            if np.any(masks[first] & masks[second]):
                shared_pairs += 1
                root_a, root_b = find(first), find(second)
                if root_a != root_b:
                    parents[root_a] = root_b
    groups = {}
    for node in range(len(masks)):
        groups.setdefault(find(node), []).append(node)
    return list(groups.values()), shared_pairs


def _assign_sources(sites, measured, strategy, clusters):
    priority = None
    if strategy == "critical_first":
        marked = [index for index, site in enumerate(sites) if site.critical]
        if not marked:
            raise InputError("Mark one reading site as critical to use the critical-first strategy.")
        priority = max(marked, key=lambda index: sites[index].pixels)
    assignment = [None] * len(sites)
    for group in clusters:
        kept_by = {source: [index for index in group if measured[index][source]] for source in (0, 1)}
        options = [0, 1]
        if priority in group and any(measured[priority]):
            options = [source for source in options if measured[priority][source]]
        choice = max(options, key=lambda source: (len(kept_by[source]), -source))
        for index in kept_by[choice]:
            assignment[index] = choice
    return assignment, priority


def reading_sites(reference, moving, params):
    shift_x = integer(params.get("shift_x", 0), "Horizontal shift (px)", -1000, 1000)
    shift_y = integer(params.get("shift_y", 0), "Vertical shift (px)", -1000, 1000)
    strategy = member(params.get("strategy", "maximize"), STRATEGIES, "Source strategy")
    sites = _reading_sites(params.get("sites"), reference.shape, reference.metadata.mm_per_pixel)
    temp_first, valid_first = surface_from_frame(reference)
    temp_second, valid_second = surface_from_frame(moving)
    height, width = moving.shape
    measured = []
    mapped = []
    for site in sites:
        rows, cols = np.nonzero(site.mask)
        other_x, other_y = cols - shift_x, rows - shift_y
        inside = (other_x >= 0) & (other_x < width) & (other_y >= 0) & (other_y < height)
        full_second = bool(inside.all()) and bool(valid_second[other_y[inside], other_x[inside]].all())
        measured.append([bool(valid_first[site.mask].all()), full_second])
        mapped.append((other_y, other_x))
    clusters, shared_pairs = _clusters([site.mask for site in sites])
    assignment, priority = _assign_sources(sites, measured, strategy, clusters)
    names = (reference.metadata.name, moving.metadata.name)
    main = np.full(reference.shape, np.nan)
    origin = np.zeros(reference.shape, dtype=int)
    kept_mask = np.zeros(reference.shape, dtype=bool)
    unkept_mask = np.zeros(reference.shape, dtype=bool)
    for index, site in enumerate(sites):
        source = assignment[index]
        if source is None:
            unkept_mask |= site.mask
            continue
        if source == 0:
            values = temp_first[site.mask]
        else:
            other_y, other_x = mapped[index]
            values = temp_second[other_y, other_x]
        main[site.mask] = values
        origin[site.mask] = source + 1
        kept_mask |= site.mask
    rows = []
    for index, site in enumerate(sites):
        source = assignment[index]
        coverage = [label for label, full in zip(("first capture", "second capture"), measured[index]) if full]
        if source is not None:
            status = "kept"
            provenance = names[source]
            reason = f"Whole site measured by the {('first', 'second')[source]} capture; saved from that capture only."
        else:
            status = "no complete-site evidence"
            provenance = None
            if not any(measured[index]):
                reason = "No single capture measures the whole site; the two captures are never mixed."
            else:
                reason = "Shares wall pixels with kept sites from the other capture, which does not measure this site whole."
        rows.append(
            {
                "site": site.name, "critical": bool(site.critical), "pixels": site.pixels,
                "area_mm2": rounded(site.area_mm2, 1),
                "fully_measured_by": " + ".join(coverage) if coverage else "none",
                "status": status, "source": provenance, "reason": reason,
            }
        )
    kept = sum(1 for source in assignment if source is not None)
    report = {
        "title": "Overlap reading sites",
        "statistics": {
            "sites": len(sites), "kept": kept, "not_preserved": len(sites) - kept,
            "shared_pixel_pairs": shared_pairs, "strategy": strategy,
            "priority_site": sites[priority].name if priority is not None else None,
            "shift_x_px": shift_x, "shift_y_px": shift_y,
            "kept_pixels": int(kept_mask.sum()),
        },
        "sites": rows,
        "legend": "Each kept site is saved from the single capture that measured it completely. "
                  "Sites without whole-site evidence stay unmeasured instead of mixing the two captures.",
    }
    arrays = {
        "main": main, "support": kept_mask & np.isfinite(main),
        "clear": kept_mask, "uncertain": unkept_mask, "origin": origin,
    }
    return report, arrays
