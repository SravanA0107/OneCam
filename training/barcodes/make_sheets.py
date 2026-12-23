"""Draw the printable A4 label sheets (vector Code 128) in assets/barcodes/ and check that they decode.

    python -m training.barcodes.make_sheets
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pypdfium2
import zxingcpp
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas

from app.config import REPO_ROOT
from training.barcodes.payloads import DEMO_PAYLOADS, LARGE_PAYLOADS, UNSEEN_DAMAGED, UNSEEN_PAYLOADS, UNSEEN_SMALL
from training.barcodes.symbology import modules, runs

PAGE_W, PAGE_H = A4
LABEL_W, LABEL_H = 92 * mm, 56 * mm
COLUMNS = (10 * mm, 108 * mm)
QUIET = 10  # modules on each side


def draw_bars(c: Canvas, payload: str, centre: float, y: float, height: float, module: float) -> tuple[float, float]:
    """Returns the left edge and the width of the bars."""
    pattern = modules("code128", payload)
    width = module * len(pattern)
    left = centre - width / 2
    for start, n in runs(pattern):
        c.rect(left + start * module, y, n * module, height, stroke=0, fill=1)
    return left, width


def small_label(c: Canvas, x: float, y: float, heading: str, payload: str, width_mm: float = 70, note: str = "",
                damaged: bool = False) -> None:
    c.setLineWidth(1.2)
    c.rect(x, y, LABEL_W, LABEL_H)
    c.setLineWidth(0.4)
    c.line(x + 3 * mm, y + LABEL_H - 10 * mm, x + LABEL_W - 3 * mm, y + LABEL_H - 10 * mm)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(x + 4 * mm, y + LABEL_H - 7.5 * mm, heading)
    c.setFont("Helvetica", 6.5)
    c.drawRightString(x + LABEL_W - 4 * mm, y + LABEL_H - 7.5 * mm, "CODE 128  |  ONECAM DEMO")
    module = max(0.33 * mm, width_mm * mm / len(modules("code128", payload)))
    left, width = draw_bars(c, payload, x + LABEL_W / 2, y + 13 * mm, 18 * mm, module)
    if damaged:  # a grey box over the middle of the bars
        c.setFillGray(0.55)
        c.rect(left + 0.33 * width, y + 11.5 * mm, 0.36 * width, 21 * mm, stroke=0, fill=1)
        c.setFillGray(0)
    c.setFont("Courier-Bold", 11)
    c.drawCentredString(x + LABEL_W / 2, y + 7.5 * mm, payload)
    c.setFont("Helvetica-Oblique", 6.5)
    c.drawCentredString(x + LABEL_W / 2, y + 3 * mm, note)


def header(c: Canvas, title: str, subtitle: str) -> None:
    c.setFont("Helvetica-Bold", 15)
    c.drawString(10 * mm, PAGE_H - 15 * mm, title)
    c.setFont("Helvetica", 8.5)
    c.drawString(10 * mm, PAGE_H - 21 * mm, subtitle)
    c.setFont("Helvetica", 7)
    c.drawRightString(PAGE_W - 10 * mm, 8 * mm, "Print at 100% / actual size (no 'fit to page'). Matte paper preferred.")


def demo_sheet(path: Path) -> None:
    c = Canvas(str(path), pagesize=A4)
    header(c, "OneCam - Demo Barcode Sheet (Code 128)",
           "Live-demo payloads. Never used in training data. Cut out or hold the sheet in view of the camera.")
    for i, (heading, payload) in enumerate(DEMO_PAYLOADS):
        x = COLUMNS[i % 2] if i < 4 else (PAGE_W - LABEL_W) / 2
        small_label(c, x, PAGE_H - 30 * mm - LABEL_H - i // 2 * 82 * mm, heading, payload)
    c.save()


def unseen_sheet(path: Path) -> None:
    c = Canvas(str(path), pagesize=A4)
    header(c, "OneCam - Unseen Barcode Test Sheet (Code 128)",
           "Held-out payloads (never in any training split) + one small label + one damaged label (expected UNREADABLE).")
    labels = [(*label, 70) for label in UNSEEN_PAYLOADS]
    labels += [(*UNSEEN_SMALL, 40, "small label: ~40 mm barcode"),
               (*UNSEEN_DAMAGED, 70, "damaged/occluded: expected UNREADABLE (detect yes, decode no)", True)]
    for i, label in enumerate(labels):
        small_label(c, COLUMNS[i % 2], PAGE_H - 28 * mm - LABEL_H - i // 2 * 63 * mm, *label)
    c.save()


def large_sheet(path: Path) -> None:
    """Two pages of five labels with bars as wide as the page allows, for reading by a 720p camera."""
    c = Canvas(str(path), pagesize=A4)
    w, h = 190 * mm, 50 * mm
    for i, (heading, payload) in enumerate(LARGE_PAYLOADS):
        if i == 5:
            c.showPage()
        x, y = (PAGE_W - w) / 2, PAGE_H - 14 * mm - h - i % 5 * 54 * mm
        c.setLineWidth(0.6)
        c.setDash(3, 3)
        c.rect(x, y, w, h)
        c.setDash()
        c.setFont("Helvetica-Bold", 11)
        c.drawString(x + 4 * mm, y + h - 6.5 * mm, heading)
        module = (w - 6 * mm) / (len(modules("code128", payload)) + 2 * QUIET)
        draw_bars(c, payload, PAGE_W / 2, y + 11 * mm, 30 * mm, module)
        c.setFont("Courier-Bold", 15)
        c.drawCentredString(PAGE_W / 2, y + 4 * mm, payload)
    c.save()


def decoded(pdf: Path) -> set[str]:
    pages = [np.array(page.render(scale=300 / 72).to_pil().convert("L")) for page in pypdfium2.PdfDocument(str(pdf))]
    return {code.text for page in pages for code in zxingcpp.read_barcodes(page)}


SHEETS = {
    "onecam_10_barcodes.pdf": (large_sheet, LARGE_PAYLOADS),
    "onecam_demo_sheet.pdf": (demo_sheet, DEMO_PAYLOADS),
    "onecam_unseen_test_sheet.pdf": (unseen_sheet, [*UNSEEN_PAYLOADS, UNSEEN_SMALL]),  # without the damaged label
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "assets" / "barcodes")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (draw, payloads) in SHEETS.items():
        draw(a.out / name)
        values = {p for _, p in payloads}
        assert decoded(a.out / name) == values, f"{name} does not decode to its values"
        print(f"{name}: {len(values)} labels decode")


if __name__ == "__main__":
    main()
