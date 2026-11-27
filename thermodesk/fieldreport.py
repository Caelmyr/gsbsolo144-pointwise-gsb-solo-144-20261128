"""Create inspector handoff sheets with source positions and review state."""

from dataclasses import dataclass
from io import BytesIO
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render import result_image
from .store import hash_data
from .values import InputError, boolean, member, record_id, sequence, text_value


PALE = (249, 246, 237)
TITLE = (22, 33, 30)
DETAIL = (74, 86, 81)
LINE = (198, 207, 193)
ACCENT = (57, 110, 87)
AMBER = (133, 78, 36)
LAYOUTS = {"Letter": (1020, 1320), "A4": (992, 1404)}
BOUNDARY = 54
PAPER_DPI = 120


@dataclass(frozen=True)
class SheetOptions:
    title: str
    assessor: str
    site: str
    require_verified: bool
    size: str
    reference: str

    @classmethod
    def read(cls, data):
        return cls(
            text_value(data.get("title", "Envelope inspection"), "Report title", 100),
            text_value(data.get("assessor", ""), "Inspector", 70, required=False),
            text_value(data.get("site", ""), "Site reference", 100, required=False),
            boolean(data.get("verified_only", False), "Verified findings only"),
            member(data.get("paper", "A4"), LAYOUTS, "Report paper"),
            text_value(data.get("reference", ""), "Job reference", 100, required=False),
        )


def format_scalar(value):
    if value is None:
        return "Not measurable"
    if type(value) is bool:
        return "Yes" if value else "No"
    if isinstance(value, (list, dict)):
        return ""
    return str(value)


class Paper:
    def __init__(self, options):
        self.width, self.height = LAYOUTS[options.size]
        self.image = Image.new("RGB", (self.width, self.height), PALE)
        self.pen = ImageDraw.Draw(self.image)
        self.margin = BOUNDARY
        self.right = self.width - BOUNDARY
        self.bottom = self.height - BOUNDARY
        self.y = self.margin

    def put(self, text, size, color=TITLE, x=None):
        font = ImageFont.load_default(size=size)
        self.pen.text((self.margin if x is None else x, self.y), str(text), fill=color, font=font)

    def paragraphs(self, text, size=16, color=DETAIL, width=None):
        max_width = self.right - self.margin if width is None else width
        font = ImageFont.load_default(size=size)
        queue = str(text).split()
        line = ""
        while queue:
            word = queue.pop(0)
            sample = (line + " " + word).strip()
            if font.getlength(sample) > max_width and line:
                self.put(line, size, color)
                self.y += size + 6
                line = word
            else:
                line = sample
        if line:
            self.put(line, size, color)
            self.y += size + 6

    def rule(self):
        self.pen.line((self.margin, self.y, self.right, self.y), fill=LINE, width=2)
        self.y += 12

    def picture(self, data, max_height):
        region = Image.fromarray(data)
        ratio = min((self.right - self.margin) / region.width, max_height / region.height)
        view = region.resize((round(region.width * ratio), round(region.height * ratio)), Image.Resampling.NEAREST)
        placement = (self.margin + (self.right - self.margin - view.width) // 2, self.y)
        self.image.paste(view, placement)
        self.y += view.height + 13

    def table(self, lines, heading="Selected readings", units=""):
        self.put(heading, 17, ACCENT)
        self.y += 28
        label_x = self.margin + 11
        value_x = int((self.margin + self.right) * 0.59)
        for key, value in lines:
            self.pen.line((self.margin, self.y - 3, self.right, self.y - 3), fill=LINE, width=1)
            title = str(key).replace("_", " ").capitalize()
            self.put(title, 14, DETAIL, x=label_x)
            self.put(value if units == "" else value + " " + units, 16, TITLE, x=value_x)
            self.y += 21
        self.y += 6

    def footer(self, page, total, reference):
        self.y = self.bottom
        self.rule()
        self.put(f"{reference or 'ThermoDesk evidence'}  ·  Page {page} of {total}", 14, DETAIL)


def _history(store, result, required):
    rows = store.review_history(result.id)
    latest = rows[-1] if rows else None
    if required and (latest is None or latest["status"] != "verified"):
        raise InputError("The selection contains a finding whose review state is not verified.")
    return latest


def _reading_rows(report):
    result = []
    for name, value in report.get("statistics", {}).items():
        item = format_scalar(value)
        if item and len(item) <= 34:
            result.append((name, item))
    return result[:9]


def _site_summary(paper, workspace, options):
    paper.put("THERMAL SURVEY FIELD SHEET", 17, ACCENT)
    paper.y += 32
    paper.paragraphs(options.title, 39, TITLE)
    paper.y += 12
    paper.paragraphs(options.site or workspace["location"] or workspace["title"])
    if options.reference:
        paper.paragraphs(f"Job reference {options.reference}")
    if options.assessor:
        paper.paragraphs(f"Prepared by {options.assessor}")
    paper.y += 11
    paper.rule()


def _cover(store, workspace, options, findings, reviews, total):
    paper = Paper(options)
    _site_summary(paper, workspace, options)
    verified = sum(row is not None and row["status"] == "verified" for row in reviews)
    paper.table(
        [("survey", workspace["title"][:42]), ("saved findings", str(len(findings))),
         ("verified findings", str(verified)), ("captured inputs", str(len({key for r in findings for key in r.captures})))],
        "Evidence included",
    )
    paper.paragraphs("All values correspond to the saved image inputs and review state at the time of export.")
    paper.y += 20
    paper.put("Findings", 22, TITLE)
    paper.y += 36
    for k, (item, review) in enumerate(zip(findings, reviews, strict=True), 2):
        state = "unreviewed" if review is None else review["status"]
        paper.paragraphs(f"Page {k}  ·  {item.report['title']}  ·  {state}")
    paper.footer(1, total, options.reference)
    return paper.image


def _result_page(store, options, result, review, index, total):
    paper = Paper(options)
    paper.put("SAVED MEASUREMENT", 17, ACCENT)
    paper.y += 28
    paper.paragraphs(result.report["title"], 34, TITLE)
    paper.y += 5
    paper.paragraphs(f"{result.created_at} · {result.report.get('unit', 'measurement')}", 16)
    records = result.report.get("captures", [])
    captions = " / ".join(item.get("name", "") for item in records)
    paper.paragraphs(captions[:150], 14)
    paper.y += 12
    map_rgb, interval = result_image(
        store.load_result_arrays(result),
        {"palette": "ember"},
        result.report.get("default_layer"),
    )
    paper.picture(map_rgb, max_height=430)
    paper.paragraphs(f"Displayed range {interval.low:.3g} to {interval.high:.3g}. Dark checkers mark unsupported readings.", 13)
    if _reading_rows(result.report):
        paper.table(_reading_rows(result.report))
    if review is not None:
        summary = f"{review['status'].title()} · {review['reviewer']} · {review['recorded_at']}"
        if review["note"]:
            summary += " · " + review["note"][:180]
        paper.paragraphs(summary, 14, ACCENT if review["status"] == "verified" else AMBER)
    else:
        paper.paragraphs("The finding has no recorded inspection decision.", 14, AMBER)
    paper.y += 5
    paper.paragraphs(f"Evidence fingerprint {result.fingerprint}", 12)
    paper.footer(index, total, options.reference)
    return paper.image


def field_sheets(store, workspace, payload):
    options = SheetOptions.read(payload)
    expected = [
        record_id(key, "result") for key in sequence(payload.get("results"), "Field sheet results", 1, 12)
    ]
    if len(set(expected)) != len(expected):
        raise InputError("Choose each field sheet result once.")
    selected = [store.find_result(key) for key in expected]
    reviews = []
    for result in selected:
        if result.workspace_id != workspace["id"]:
            raise InputError("A result does not belong to the selected survey.")
        store.verify_result_sources(result)
        reviews.append(_history(store, result, options.require_verified))
    count = len(selected) + 1
    first = _cover(store, workspace, options, selected, reviews, count)
    pages = [
        _result_page(store, options, result, review, index, count)
        for index, (result, review) in enumerate(zip(selected, reviews, strict=True), 2)
    ]
    output = BytesIO()
    first.save(output, "PDF", resolution=PAPER_DPI, save_all=True, append_images=pages, title=options.title)
    return output.getvalue()
