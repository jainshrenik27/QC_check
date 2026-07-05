"""
generate_t2_report.py
───────────────────────
Generates a PDF report from t2_metadata.json — one section per T2 series
folder, showing DICOM parameters, pass/fail status, and sample images.

Usage
─────
  python generate_t2_report.py --json t2_results/t2_metadata.json --output t2_report.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

from reportlab.lib              import colors
from reportlab.lib.enums        import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes    import A4
from reportlab.lib.styles       import ParagraphStyle
from reportlab.lib.units        import mm
from reportlab.platypus         import (
    BaseDocTemplate, Frame, HRFlowable, Image, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

try:
    import pydicom
    from PIL import Image as PILImage
    _IMG = True
except ImportError:
    _IMG = False


# ─────────────────────────────────────────────────────────────────────────────
# Colours
# ─────────────────────────────────────────────────────────────────────────────

C_NAVY    = colors.HexColor("#1e3a5f")
C_GREEN   = colors.HexColor("#16a34a")
C_GREEN_LT= colors.HexColor("#dcfce7")
C_AMBER   = colors.HexColor("#d97706")
C_AMBER_LT= colors.HexColor("#fef3c7")
C_RED     = colors.HexColor("#dc2626")
C_RED_LT  = colors.HexColor("#fee2e2")
C_GRAY    = colors.HexColor("#6b7280")
C_GRAY_LT = colors.HexColor("#f3f4f6")
C_WHITE   = colors.white
C_BLACK   = colors.HexColor("#111827")
C_BORDER  = colors.HexColor("#e5e7eb")
C_DARK    = colors.HexColor("#0d1117")


def make_styles():
    return {
        "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14,
                              textColor=C_NAVY, spaceBefore=14, spaceAfter=6),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11,
                              textColor=C_BLACK, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9,
                                textColor=C_BLACK, leading=13),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8,
                                 textColor=C_GRAY, leading=11),
        "error": ParagraphStyle("error", fontName="Helvetica-Bold", fontSize=9,
                                 textColor=C_RED, leading=13),
        "warning": ParagraphStyle("warning", fontName="Helvetica-Bold", fontSize=9,
                                   textColor=C_AMBER, leading=13),
        "success": ParagraphStyle("success", fontName="Helvetica-Bold", fontSize=9,
                                   textColor=C_GREEN, leading=13),
        "table_header": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=9,
                                        textColor=C_WHITE, alignment=TA_CENTER),
        "table_cell": ParagraphStyle("tc", fontName="Helvetica", fontSize=9,
                                      textColor=C_BLACK, alignment=TA_LEFT),
    }


def tier_colour(tier: str):
    return {
        "Good":       (C_GREEN, C_GREEN_LT),
        "Acceptable": (C_AMBER, C_AMBER_LT),
        "Stop":       (C_RED,   C_RED_LT),
    }.get(tier, (C_GRAY, C_GRAY_LT))


def param_quality_colour(name: str, value) -> colors.Color:
    if value is None:
        return C_GRAY
    ranges = {
        "TR_ms":             ((3000,4000),(2500,4500)),
        "TE_ms":             ((100,120),  (70,140)),
        "slice_thickness_mm":((3,5),      (2,6)),
        "nex":               ((2,999),    (1.5,999)),
    }
    if name not in ranges:
        return C_BLACK
    try:
        v = float(value)
        g_min,g_max = ranges[name][0]
        a_min,a_max = ranges[name][1]
        if g_min <= v <= g_max:   return C_GREEN
        elif a_min <= v <= a_max: return C_AMBER
        else:                     return C_RED
    except Exception:
        return C_BLACK


def load_dicom_images(series_path: str, n: int = 5) -> list:
    if not _IMG:
        return []
    root  = Path(series_path)
    files = []
    for f in root.rglob("*"):
        if f.is_file() and (f.suffix.lower() == ".dcm" or f.suffix == "") and f.name != ".DS_Store":
            files.append(f)
    files = sorted(files)
    if not files:
        return []

    idxs   = np.linspace(0, len(files)-1, min(n, len(files)), dtype=int)
    images = []
    for i in idxs:
        try:
            ds     = pydicom.dcmread(str(files[i]))
            pixels = ds.pixel_array.astype(float)
            pixels = (pixels - pixels.min()) / (pixels.max() - pixels.min() + 1e-9) * 255
            pil    = PILImage.fromarray(pixels.astype(np.uint8)).convert("L")
            pil    = pil.resize((160, 160), PILImage.LANCZOS)
            buf    = BytesIO()
            pil.save(buf, format="PNG")
            buf.seek(0)
            images.append(Image(buf, width=32*mm, height=32*mm))
        except Exception:
            pass
    return images


def header_footer(canvas, doc, styles):
    canvas.saveState()
    W, H = A4
    canvas.setFillColor(C_NAVY)
    canvas.rect(0, H - 18*mm, W, 18*mm, fill=1, stroke=0)
    canvas.setFillColor(C_WHITE)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(15*mm, H - 11*mm, "Spine AI Pipeline — T2 Series Metadata Report")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(W - 15*mm, H - 11*mm, f"Page {doc.page}")
    canvas.setStrokeColor(C_BORDER)
    canvas.line(15*mm, 12*mm, W - 15*mm, 12*mm)
    canvas.setFillColor(C_GRAY)
    canvas.setFont("Helvetica", 7)
    canvas.drawCentredString(W/2, 8*mm, "Confidential — For Clinical Use Only")
    canvas.restoreState()


def status_badge(tier: str) -> Table:
    fg, bg = tier_colour(tier)
    cell = Paragraph(f"<b>{tier.upper()}</b>", ParagraphStyle(
        "b", fontName="Helvetica-Bold", fontSize=11, textColor=C_WHITE, alignment=TA_CENTER,
    ))
    t = Table([[cell]], colWidths=[40*mm], rowHeights=[9*mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), fg),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ("ROUNDEDCORNERS", [4]),
    ]))
    return t


def build_report(series_list: list, output_path: str):
    styles = make_styles()
    W, H   = A4
    margin = 15*mm

    doc = BaseDocTemplate(output_path, pagesize=A4,
                           leftMargin=margin, rightMargin=margin,
                           topMargin=22*mm, bottomMargin=18*mm)
    frame = Frame(margin, 18*mm, W-2*margin, H-40*mm, id="main")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame],
                          onPage=lambda c,d: header_footer(c,d,styles))])

    story = []
    story.append(Spacer(1, 6*mm))

    title_table = Table(
        [[Paragraph("Spine AI Pipeline", ParagraphStyle("t", fontName="Helvetica-Bold",
                                                          fontSize=18, textColor=C_WHITE)),
          Paragraph("T2 Series — Metadata Validation Report", ParagraphStyle(
              "s", fontName="Helvetica", fontSize=12, textColor=colors.HexColor("#93c5fd")))]],
        colWidths=[W-2*margin],
    )
    title_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), C_NAVY),
        ("PADDING",    (0,0), (-1,-1), 12),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(title_table)
    story.append(Spacer(1, 6*mm))

    total  = len(series_list)
    passed = sum(1 for s in series_list if s["passed"])
    failed = total - passed
    good   = sum(1 for s in series_list if s["tier"] == "Good")
    accept = sum(1 for s in series_list if s["tier"] == "Acceptable")
    stop   = sum(1 for s in series_list if s["tier"] == "Stop")
    total_images = sum(s.get("n_dcm_files", 0) for s in series_list)

    summary_data = [[
        Paragraph(f"<b>{total}</b><br/>T2 Series", ParagraphStyle("sc", fontName="Helvetica-Bold",
                  fontSize=13, textColor=C_NAVY, alignment=TA_CENTER)),
        Paragraph(f"<b>{total_images}</b><br/>Total Images", ParagraphStyle("sc2", fontName="Helvetica-Bold",
                  fontSize=13, textColor=C_NAVY, alignment=TA_CENTER)),
        Paragraph(f"<b>{passed}</b><br/>Pass", ParagraphStyle("sc3", fontName="Helvetica-Bold",
                  fontSize=13, textColor=C_GREEN, alignment=TA_CENTER)),
        Paragraph(f"<b>{failed}</b><br/>Fail", ParagraphStyle("sc4", fontName="Helvetica-Bold",
                  fontSize=13, textColor=C_RED, alignment=TA_CENTER)),
        Paragraph(f"<b>{accept}</b><br/>Acceptable", ParagraphStyle("sc5", fontName="Helvetica-Bold",
                  fontSize=13, textColor=C_AMBER, alignment=TA_CENTER)),
        Paragraph(f"<b>{stop}</b><br/>Stop", ParagraphStyle("sc6", fontName="Helvetica-Bold",
                  fontSize=13, textColor=C_RED, alignment=TA_CENTER)),
    ]]
    cw = (W-2*margin)/6
    summary_table = Table(summary_data, colWidths=[cw]*6)
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), C_GRAY_LT),
        ("BOX",        (0,0), (-1,-1), 0.5, C_BORDER),
        ("INNERGRID",  (0,0), (-1,-1), 0.5, C_BORDER),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING",(0,0),(-1,-1), 8),
        ("ROUNDEDCORNERS",[4]),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 6*mm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER))
    story.append(Spacer(1, 4*mm))

    for idx, s in enumerate(series_list):
        story.append(Paragraph(f"T2 Series {idx+1} of {total}: {s['folder_name']}", styles["h1"]))

        p = s.get("dicom_params", {})
        info_data = [[
            Paragraph("<b>Patient ID</b>", styles["small"]),
            Paragraph(s.get("patient_id","N/A"), styles["body"]),
            Paragraph("<b>Series Desc</b>", styles["small"]),
            Paragraph(s.get("series_desc","N/A"), styles["body"]),
            Paragraph("<b>Images</b>", styles["small"]),
            Paragraph(str(s.get("n_dcm_files",0)), styles["body"]),
        ],[
            Paragraph("<b>Scanner</b>", styles["small"]),
            Paragraph(f"{p.get('manufacturer','')} {p.get('scanner_model','')}", styles["body"]),
            Paragraph("<b>Body Part</b>", styles["small"]),
            Paragraph(p.get("body_part","N/A"), styles["body"]),
            Paragraph("<b>Sequence</b>", styles["small"]),
            Paragraph(p.get("sequence_name","N/A"), styles["body"]),
        ]]
        cw2 = [(W-2*margin)/6]*6
        info_table = Table(info_data, colWidths=cw2)
        info_table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,-1), C_GRAY_LT),
            ("BOX",       (0,0),(-1,-1), 0.5, C_BORDER),
            ("INNERGRID", (0,0),(-1,-1), 0.5, C_BORDER),
            ("VALIGN",    (0,0),(-1,-1), "MIDDLE"),
            ("TOPPADDING",(0,0),(-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ("LEFTPADDING",(0,0),(-1,-1), 6),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 4*mm))

        badge_row = [[
            status_badge(s["tier"]),
            Paragraph(
                "; ".join(s["errors"]) if s["errors"] else "All checks passed",
                styles["error"] if s["errors"] else styles["success"],
            ),
        ]]
        badge_table = Table(badge_row, colWidths=[45*mm, W-2*margin-50*mm])
        badge_table.setStyle(TableStyle([
            ("VALIGN", (0,0),(-1,-1), "MIDDLE"),
            ("LEFTPADDING",(1,0),(1,0), 8),
        ]))
        story.append(badge_table)
        story.append(Spacer(1, 4*mm))

        story.append(Paragraph("MRI Acquisition Parameters", styles["h2"]))
        param_rows = [[
            Paragraph("Parameter", styles["table_header"]),
            Paragraph("Value", styles["table_header"]),
            Paragraph("Recommended", styles["table_header"]),
            Paragraph("Accepted", styles["table_header"]),
            Paragraph("Status", styles["table_header"]),
        ]]
        param_defs = [
            ("TR",              "TR_ms",             "ms", "3000–4000", "2500–4500"),
            ("TE",              "TE_ms",             "ms", "100–120",   "70–140"),
            ("Slice Thickness", "slice_thickness_mm","mm", "3–5",       "2–6"),
            ("NEX / Averages",  "nex",               "",   "≥ 2.0",    "≥ 1.5"),
        ]
        row_colors = []
        for label, key, unit, rec, acc in param_defs:
            val = p.get(key)
            val_str = f"{val} {unit}".strip() if val is not None else "NOT FOUND"
            col = param_quality_colour(key, val)
            if col == C_GREEN:   status_str, row_bg = "Good", C_GREEN_LT
            elif col == C_AMBER: status_str, row_bg = "Acceptable", C_AMBER_LT
            elif col == C_RED:   status_str, row_bg = "FAIL", C_RED_LT
            else:                status_str, row_bg = "—", C_WHITE
            row_colors.append(row_bg)
            param_rows.append([
                Paragraph(label, styles["table_cell"]),
                Paragraph(val_str, ParagraphStyle("pv", fontName="Helvetica-Bold", fontSize=9, textColor=col)),
                Paragraph(rec, styles["table_cell"]),
                Paragraph(acc, styles["table_cell"]),
                Paragraph(status_str, ParagraphStyle("ps", fontName="Helvetica-Bold", fontSize=9, textColor=col)),
            ])

        col_ws = [40*mm, 35*mm, 35*mm, 35*mm, 25*mm]
        ptable = Table(param_rows, colWidths=col_ws)
        ptable.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0), C_NAVY),
            ("TEXTCOLOR", (0,0),(-1,0), C_WHITE),
            ("BOX",       (0,0),(-1,-1), 0.5, C_BORDER),
            ("INNERGRID", (0,0),(-1,-1), 0.5, C_BORDER),
            ("ALIGN",     (0,0),(-1,-1), "CENTER"),
            ("VALIGN",    (0,0),(-1,-1), "MIDDLE"),
            ("TOPPADDING",(0,0),(-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), row_colors),
        ]))
        story.append(ptable)
        story.append(Spacer(1, 4*mm))

        if s.get("warnings"):
            story.append(Paragraph("Warnings", styles["h2"]))
            for w in s["warnings"]:
                story.append(Paragraph(f"!  {w}", styles["warning"]))
            story.append(Spacer(1, 3*mm))

        story.append(Paragraph("Sample Images", styles["h2"]))
        images = load_dicom_images(s["series_path"], n=5)
        if images:
            img_table = Table([images], colWidths=[(W-2*margin)/len(images)]*len(images))
            img_table.setStyle(TableStyle([
                ("ALIGN",  (0,0),(-1,-1), "CENTER"),
                ("VALIGN", (0,0),(-1,-1), "MIDDLE"),
                ("BOX",    (0,0),(-1,-1), 0.5, C_BORDER),
                ("INNERGRID",(0,0),(-1,-1), 0.5, C_BORDER),
                ("BACKGROUND",(0,0),(-1,-1), C_DARK),
                ("TOPPADDING",(0,0),(-1,-1), 4),
                ("BOTTOMPADDING",(0,0),(-1,-1), 4),
                ("ROUNDEDCORNERS",[4]),
            ]))
            story.append(img_table)
        else:
            story.append(Paragraph("Could not load sample images.", styles["small"]))

        if idx < total - 1:
            story.append(PageBreak())

    doc.build(story)
    print(f"PDF saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate PDF report for T2-only metadata results")
    parser.add_argument("--json",   required=True)
    parser.add_argument("--output", default="t2_metadata_report.pdf")
    args = parser.parse_args()

    with open(args.json, encoding="utf-8") as f:
        series_list = json.load(f)

    print(f"Loaded {len(series_list)} T2 series from {args.json}")
    build_report(series_list, args.output)


if __name__ == "__main__":
    main()