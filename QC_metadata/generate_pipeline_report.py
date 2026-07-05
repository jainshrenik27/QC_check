"""
generate_pipeline_report.py
────────────────────────────
Generates a professional PDF report from spine pipeline validation results.
Includes DICOM images, parameter tables, and per-level validation results.

Usage
─────
  python generate_pipeline_report.py --json pipeline_validation/pipeline_validation.json \
                                     --output pipeline_report.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

# ── ReportLab imports ─────────────────────────────────────────────────────────
from reportlab.lib              import colors
from reportlab.lib.enums        import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes    import A4
from reportlab.lib.styles       import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units        import mm, cm
from reportlab.platypus         import (
    BaseDocTemplate, Frame, HRFlowable, Image, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.platypus.flowables import KeepTogether

# ── Optional: pydicom + PIL for DICOM image rendering ────────────────────────
try:
    import pydicom
    from PIL import Image as PILImage
    _IMG = True
except ImportError:
    _IMG = False


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────

C_DARK      = colors.HexColor("#0d1117")
C_NAVY      = colors.HexColor("#1e3a5f")
C_BLUE      = colors.HexColor("#2563eb")
C_BLUE_LT   = colors.HexColor("#dbeafe")
C_GREEN     = colors.HexColor("#16a34a")
C_GREEN_LT  = colors.HexColor("#dcfce7")
C_AMBER     = colors.HexColor("#d97706")
C_AMBER_LT  = colors.HexColor("#fef3c7")
C_RED       = colors.HexColor("#dc2626")
C_RED_LT    = colors.HexColor("#fee2e2")
C_GRAY      = colors.HexColor("#6b7280")
C_GRAY_LT   = colors.HexColor("#f3f4f6")
C_WHITE     = colors.white
C_BLACK     = colors.HexColor("#111827")
C_BORDER    = colors.HexColor("#e5e7eb")


# ─────────────────────────────────────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────────────────────────────────────

def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", fontName="Helvetica-Bold", fontSize=22,
            textColor=C_WHITE, alignment=TA_LEFT, spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="Helvetica", fontSize=11,
            textColor=colors.HexColor("#93c5fd"), alignment=TA_LEFT,
        ),
        "h1": ParagraphStyle(
            "h1", fontName="Helvetica-Bold", fontSize=14,
            textColor=C_NAVY, spaceBefore=14, spaceAfter=6,
            borderPad=4,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="Helvetica-Bold", fontSize=11,
            textColor=C_BLACK, spaceBefore=10, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", fontName="Helvetica", fontSize=9,
            textColor=C_BLACK, leading=14, spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "small", fontName="Helvetica", fontSize=8,
            textColor=C_GRAY, leading=12,
        ),
        "mono": ParagraphStyle(
            "mono", fontName="Courier", fontSize=8,
            textColor=C_BLACK, leading=12,
        ),
        "error": ParagraphStyle(
            "error", fontName="Helvetica-Bold", fontSize=9,
            textColor=C_RED, leading=13,
        ),
        "warning": ParagraphStyle(
            "warning", fontName="Helvetica-Bold", fontSize=9,
            textColor=C_AMBER, leading=13,
        ),
        "success": ParagraphStyle(
            "success", fontName="Helvetica-Bold", fontSize=9,
            textColor=C_GREEN, leading=13,
        ),
        "badge_stop": ParagraphStyle(
            "badge_stop", fontName="Helvetica-Bold", fontSize=10,
            textColor=C_WHITE, alignment=TA_CENTER,
        ),
        "badge_good": ParagraphStyle(
            "badge_good", fontName="Helvetica-Bold", fontSize=10,
            textColor=C_WHITE, alignment=TA_CENTER,
        ),
        "table_header": ParagraphStyle(
            "table_header", fontName="Helvetica-Bold", fontSize=9,
            textColor=C_WHITE, alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "table_cell", fontName="Helvetica", fontSize=9,
            textColor=C_BLACK, alignment=TA_LEFT,
        ),
        "footer": ParagraphStyle(
            "footer", fontName="Helvetica", fontSize=7,
            textColor=C_GRAY, alignment=TA_CENTER,
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DICOM image loader
# ─────────────────────────────────────────────────────────────────────────────

def load_dicom_images(study_path: str, n: int = 5) -> list:
    """Load n evenly-spaced DICOM slices as ReportLab Image flowables."""
    if not _IMG:
        return []

    root  = Path(study_path)
    files = []
    for f in root.rglob("*"):
        if f.is_file() and (f.suffix.lower() == ".dcm" or f.suffix == ""):
            files.append(f)
    files = sorted(files)

    if not files:
        return []

    idxs    = np.linspace(0, len(files)-1, min(n, len(files)), dtype=int)
    images  = []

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
            images.append(Image(buf, width=40*mm, height=40*mm))
        except Exception:
            pass

    return images


# ─────────────────────────────────────────────────────────────────────────────
# Header / Footer
# ─────────────────────────────────────────────────────────────────────────────

def header_footer(canvas, doc, styles):
    canvas.saveState()
    W, H = A4

    # Header bar
    canvas.setFillColor(C_NAVY)
    canvas.rect(0, H - 18*mm, W, 18*mm, fill=1, stroke=0)
    canvas.setFillColor(C_WHITE)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(15*mm, H - 11*mm, "Spine AI Pipeline — Validation Report")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(W - 15*mm, H - 11*mm, f"Page {doc.page}")

    # Footer line
    canvas.setStrokeColor(C_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(15*mm, 12*mm, W - 15*mm, 12*mm)
    canvas.setFillColor(C_GRAY)
    canvas.setFont("Helvetica", 7)
    canvas.drawCentredString(
        W / 2, 8*mm,
        "Confidential — For Clinical Use Only"
    )
    canvas.restoreState()


# ─────────────────────────────────────────────────────────────────────────────
# Helper builders
# ─────────────────────────────────────────────────────────────────────────────

def tier_colour(tier: str):
    return {
        "Good":       (C_GREEN,    C_GREEN_LT),
        "Acceptable": (C_AMBER,    C_AMBER_LT),
        "Stop":       (C_RED,      C_RED_LT),
    }.get(tier, (C_GRAY, C_GRAY_LT))


def tier_icon(tier: str) -> str:
    return {"Good": "GOOD", "Acceptable": "ACCEPTABLE", "Stop": "STOP / FAIL"}.get(tier, tier)


def status_badge(tier: str, styles: dict) -> Table:
    fg, bg = tier_colour(tier)
    text   = tier_icon(tier)
    cell   = Paragraph(f"<b>{text}</b>", ParagraphStyle(
        "b", fontName="Helvetica-Bold", fontSize=11,
        textColor=C_WHITE, alignment=TA_CENTER,
    ))
    t = Table([[cell]], colWidths=[50*mm], rowHeights=[10*mm])
    t.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,-1), fg),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("ROUNDEDCORNERS", [4]),
    ]))
    return t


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
        if g_min <= v <= g_max:
            return C_GREEN
        elif a_min <= v <= a_max:
            return C_AMBER
        else:
            return C_RED
    except Exception:
        return C_BLACK


# ─────────────────────────────────────────────────────────────────────────────
# Report builder
# ─────────────────────────────────────────────────────────────────────────────

def build_report(studies: list, output_path: str):
    styles = make_styles()
    W, H   = A4
    margin = 15*mm

    doc = BaseDocTemplate(
        output_path, pagesize=A4,
        leftMargin=margin, rightMargin=margin,
        topMargin=22*mm, bottomMargin=18*mm,
    )

    frame = Frame(
        margin, 18*mm,
        W - 2*margin, H - 40*mm,
        id="main",
    )
    pt = PageTemplate(
        id="main",
        frames=[frame],
        onPage=lambda c, d: header_footer(c, d, styles),
    )
    doc.addPageTemplates([pt])

    story = []

    # ── Cover section ─────────────────────────────────────────────────────────
    story.append(Spacer(1, 8*mm))

    # Title box
    title_data = [[
        Paragraph("Spine AI Pipeline", ParagraphStyle(
            "ct", fontName="Helvetica-Bold", fontSize=20,
            textColor=C_WHITE,
        )),
        Paragraph("Validation Report", ParagraphStyle(
            "cs", fontName="Helvetica", fontSize=13,
            textColor=colors.HexColor("#93c5fd"),
        )),
    ]]
    title_table = Table(title_data, colWidths=[W - 2*margin])
    title_table.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,-1), C_NAVY),
        ("PADDING",     (0,0), (-1,-1), 12),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(title_table)
    story.append(Spacer(1, 6*mm))

    # Summary stats
    total   = len(studies)
    ready   = sum(1 for s in studies if s["can_run_inference"])
    blocked = total - ready
    good    = sum(1 for s in studies if s["quality_tier"] == "Good")
    accept  = sum(1 for s in studies if s["quality_tier"] == "Acceptable")
    stop    = sum(1 for s in studies if s["quality_tier"] == "Stop")

    summary_data = [
        [
            Paragraph(f"<b>{total}</b><br/>Total Studies", ParagraphStyle(
                "sc", fontName="Helvetica-Bold", fontSize=14,
                textColor=C_NAVY, alignment=TA_CENTER,
            )),
            Paragraph(f"<b>{ready}</b><br/>Ready", ParagraphStyle(
                "sc2", fontName="Helvetica-Bold", fontSize=14,
                textColor=C_GREEN, alignment=TA_CENTER,
            )),
            Paragraph(f"<b>{blocked}</b><br/>Blocked", ParagraphStyle(
                "sc3", fontName="Helvetica-Bold", fontSize=14,
                textColor=C_RED, alignment=TA_CENTER,
            )),
            Paragraph(f"<b>{good}</b><br/>Good Quality", ParagraphStyle(
                "sc4", fontName="Helvetica-Bold", fontSize=14,
                textColor=C_GREEN, alignment=TA_CENTER,
            )),
            Paragraph(f"<b>{accept}</b><br/>Acceptable", ParagraphStyle(
                "sc5", fontName="Helvetica-Bold", fontSize=14,
                textColor=C_AMBER, alignment=TA_CENTER,
            )),
            Paragraph(f"<b>{stop}</b><br/>Stop/Fail", ParagraphStyle(
                "sc6", fontName="Helvetica-Bold", fontSize=14,
                textColor=C_RED, alignment=TA_CENTER,
            )),
        ]
    ]
    cw = (W - 2*margin) / 6
    summary_table = Table(summary_data, colWidths=[cw]*6)
    summary_table.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,-1), C_GRAY_LT),
        ("BOX",         (0,0), (-1,-1), 0.5, C_BORDER),
        ("INNERGRID",   (0,0), (-1,-1), 0.5, C_BORDER),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",  (0,0), (-1,-1), 8),
        ("BOTTOMPADDING",(0,0),(-1,-1), 8),
        ("ROUNDEDCORNERS",[4]),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 8*mm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER))
    story.append(Spacer(1, 4*mm))

    # ── Per-study sections ────────────────────────────────────────────────────
    for idx, study in enumerate(studies):
        story.append(Paragraph(
            f"Study {idx+1} of {total}",
            styles["h1"],
        ))

        # Patient info row
        p  = study.get("dicom_params", {})
        fg, bg = tier_colour(study["quality_tier"])

        info_data = [
            [
                Paragraph("<b>Patient ID</b>", styles["small"]),
                Paragraph(study.get("patient_id","N/A"), styles["body"]),
                Paragraph("<b>Series</b>", styles["small"]),
                Paragraph(study.get("series_desc","N/A"), styles["body"]),
                Paragraph("<b>Modality</b>", styles["small"]),
                Paragraph(study.get("modality","N/A"), styles["body"]),
            ],
            [
                Paragraph("<b>Manufacturer</b>", styles["small"]),
                Paragraph(f"{p.get('manufacturer','')} {p.get('scanner_model','')}", styles["body"]),
                Paragraph("<b>Body Part</b>", styles["small"]),
                Paragraph(p.get("body_part","N/A"), styles["body"]),
                Paragraph("<b>Sequence</b>", styles["small"]),
                Paragraph(p.get("sequence_name","N/A"), styles["body"]),
            ],
        ]
        cw2 = [(W-2*margin)/6]*6
        info_table = Table(info_data, colWidths=cw2)
        info_table.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,-1), C_GRAY_LT),
            ("BOX",          (0,0), (-1,-1), 0.5, C_BORDER),
            ("INNERGRID",    (0,0), (-1,-1), 0.5, C_BORDER),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",   (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0), (-1,-1), 5),
            ("LEFTPADDING",  (0,0), (-1,-1), 6),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 4*mm))

        # Status badge + stop reason
        badge_row = [[
            status_badge(study["quality_tier"], styles),
            Paragraph(
                study.get("stop_reason") or "All validation checks passed",
                styles["error"] if study["stop_reason"] else styles["success"],
            ),
        ]]
        badge_table = Table(badge_row, colWidths=[55*mm, W-2*margin-60*mm])
        badge_table.setStyle(TableStyle([
            ("VALIGN",  (0,0), (-1,-1), "MIDDLE"),
            ("LEFTPADDING", (1,0),(1,0), 8),
        ]))
        story.append(badge_table)
        story.append(Spacer(1, 5*mm))

        # ── MRI Parameter Table ───────────────────────────────────────────────
        story.append(Paragraph("MRI Acquisition Parameters", styles["h2"]))

        param_rows = [
            [
                Paragraph("Parameter", styles["table_header"]),
                Paragraph("Value", styles["table_header"]),
                Paragraph("Recommended", styles["table_header"]),
                Paragraph("Accepted Range", styles["table_header"]),
                Paragraph("Status", styles["table_header"]),
            ]
        ]

        param_defs = [
            ("TR",              "TR_ms",             "ms",  "3000–4000",  "2500–4500"),
            ("TE",              "TE_ms",             "ms",  "100–120",    "70–140"),
            ("Slice Thickness", "slice_thickness_mm","mm",  "3–5",        "2–6"),
            ("NEX / Averages",  "nex",               "",    "≥ 2.0",      "≥ 1.5"),
            ("Window Center",   "window_center",     "",    "—",          "Present"),
            ("Window Width",    "window_width",      "",    "—",          "Present"),
            ("Pixel Spacing",   "pixel_spacing",     "mm",  "—",          "Present"),
        ]

        row_colors = []
        for label, key, unit, rec, acc in param_defs:
            val = p.get(key)
            val_str = f"{val} {unit}".strip() if val is not None else "NOT FOUND"
            col = param_quality_colour(key, val)

            if col == C_GREEN:
                status_str = "Good"
                row_bg     = C_GREEN_LT
            elif col == C_AMBER:
                status_str = "Acceptable"
                row_bg     = C_AMBER_LT
            elif col == C_RED:
                status_str = "FAIL"
                row_bg     = C_RED_LT
            else:
                status_str = "—"
                row_bg     = C_WHITE

            row_colors.append(row_bg)
            param_rows.append([
                Paragraph(label,      styles["table_cell"]),
                Paragraph(val_str,    ParagraphStyle("pv", fontName="Helvetica-Bold",
                                                     fontSize=9, textColor=col)),
                Paragraph(rec,        styles["table_cell"]),
                Paragraph(acc,        styles["table_cell"]),
                Paragraph(status_str, ParagraphStyle("ps", fontName="Helvetica-Bold",
                                                     fontSize=9, textColor=col)),
            ])

        col_ws = [45*mm, 35*mm, 35*mm, 35*mm, 30*mm]
        ptable = Table(param_rows, colWidths=col_ws)
        ts     = [
            ("BACKGROUND",   (0,0), (-1,0),  C_NAVY),
            ("TEXTCOLOR",    (0,0), (-1,0),  C_WHITE),
            ("BOX",          (0,0), (-1,-1), 0.5, C_BORDER),
            ("INNERGRID",    (0,0), (-1,-1), 0.5, C_BORDER),
            ("ALIGN",        (0,0), (-1,-1), "CENTER"),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",   (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0), (-1,-1), 5),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), row_colors),
        ]
        ptable.setStyle(TableStyle(ts))
        story.append(ptable)
        story.append(Spacer(1, 5*mm))

        # ── Per-level validation results ──────────────────────────────────────
        story.append(Paragraph("Validation Level Results", styles["h2"]))

        level_names = {
            2: "DICOM Validation",
            3: "MRI Acquisition Parameter Validation",
            4: "T2 Sequence Identification",
            5: "Image Quality Validation",
        }

        for lv in study.get("levels", []):
            lv_num  = lv["level"]
            lv_name = lv.get("name", level_names.get(lv_num, f"Level {lv_num}"))
            passed  = lv["passed"]
            errors  = lv.get("errors", [])
            warnings= lv.get("warnings", [])

            icon    = "PASS" if passed else "FAIL"
            lv_fg   = C_GREEN if passed else C_RED
            lv_bg   = C_GREEN_LT if passed else C_RED_LT

            lv_items = []
            lv_items.append(Paragraph(
                f"<b>Level {lv_num}: {lv_name}</b>",
                ParagraphStyle("lh", fontName="Helvetica-Bold",
                               fontSize=10, textColor=lv_fg),
            ))
            for e in errors:
                lv_items.append(Paragraph(f"  x  {e}", styles["error"]))
            for w in warnings:
                lv_items.append(Paragraph(f"  !  {w}", styles["warning"]))
            if not errors and not warnings:
                lv_items.append(Paragraph(
                    "  All checks passed", styles["success"]
                ))

            lv_block = [[Paragraph(icon, ParagraphStyle(
                "li", fontName="Helvetica-Bold", fontSize=10,
                textColor=C_WHITE, alignment=TA_CENTER,
            ))], lv_items]

            lv_table = Table(
                [[
                    Table([[lv_block[0][0]]], colWidths=[14*mm], rowHeights=[14*mm],
                          style=TableStyle([
                              ("BACKGROUND", (0,0),(-1,-1), lv_fg),
                              ("ALIGN",      (0,0),(-1,-1), "CENTER"),
                              ("VALIGN",     (0,0),(-1,-1), "MIDDLE"),
                          ])),
                    lv_items,
                ]],
                colWidths=[16*mm, W-2*margin-20*mm],
            )
            lv_table.setStyle(TableStyle([
                ("BACKGROUND",   (0,0), (-1,-1), lv_bg),
                ("BOX",          (0,0), (-1,-1), 0.5, lv_fg),
                ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
                ("LEFTPADDING",  (1,0), (1,-1),  8),
                ("TOPPADDING",   (0,0), (-1,-1), 5),
                ("BOTTOMPADDING",(0,0), (-1,-1), 5),
                ("ROUNDEDCORNERS",[4]),
            ]))
            story.append(lv_table)
            story.append(Spacer(1, 3*mm))

        # ── DICOM Images ──────────────────────────────────────────────────────
        story.append(Spacer(1, 3*mm))
        story.append(Paragraph("Sample DICOM Images", styles["h2"]))

        images = load_dicom_images(study["study_path"], n=5)
        if images:
            img_cells = [[img] for img in images]
            img_row   = [img for img in images]
            img_table = Table(
                [img_row],
                colWidths=[(W-2*margin)/len(images)] * len(images),
            )
            img_table.setStyle(TableStyle([
                ("ALIGN",   (0,0), (-1,-1), "CENTER"),
                ("VALIGN",  (0,0), (-1,-1), "MIDDLE"),
                ("BOX",     (0,0), (-1,-1), 0.5, C_BORDER),
                ("INNERGRID",(0,0),(-1,-1), 0.5, C_BORDER),
                ("BACKGROUND",(0,0),(-1,-1), C_DARK),
                ("TOPPADDING",(0,0),(-1,-1), 4),
                ("BOTTOMPADDING",(0,0),(-1,-1), 4),
                ("ROUNDEDCORNERS",[4]),
            ]))
            story.append(img_table)

            # Image labels
            label_row = []
            for i in range(len(images)):
                label_row.append(Paragraph(
                    f"Slice {i+1}",
                    ParagraphStyle("il", fontName="Helvetica", fontSize=7,
                                   textColor=C_GRAY, alignment=TA_CENTER),
                ))
            label_table = Table(
                [label_row],
                colWidths=[(W-2*margin)/len(images)] * len(images),
            )
            label_table.setStyle(TableStyle([
                ("ALIGN",  (0,0),(-1,-1), "CENTER"),
                ("TOPPADDING",(0,0),(-1,-1), 3),
            ]))
            story.append(label_table)
        else:
            story.append(Paragraph(
                "DICOM images could not be loaded — "
                "ensure pydicom and Pillow are installed.",
                styles["small"],
            ))

        # ── Recommendations ───────────────────────────────────────────────────
        story.append(Spacer(1, 4*mm))
        story.append(Paragraph("Recommended Actions", styles["h2"]))

        recs = []
        if not study["can_run_inference"]:
            recs += [
                "Reacquire the sequence using the standard lumbar spine T2 protocol.",
                "Ensure TR is within 2500–4500 ms and TE is within 70–140 ms.",
                "Verify correct sequence type: T2-weighted (not T1) is required.",
            ]
        all_warnings = []
        for lv in study.get("levels", []):
            all_warnings += lv.get("warnings", [])
        if any("NEX" in w for w in all_warnings):
            recs.append("Increase NEX/Averages to at least 2.0 to improve SNR.")
        if any("Matrix" in w for w in all_warnings):
            recs.append("Matrix > 320 detected — resampling may be applied before inference.")
        if any("Gap" in w for w in all_warnings):
            recs.append("Reduce inter-slice gap to ≤ 10% for optimal coverage.")
        if not recs:
            recs.append("No actions required — study meets all pipeline requirements.")

        for rec in recs:
            story.append(Paragraph(f"• {rec}", styles["body"]))

        if idx < len(studies) - 1:
            story.append(PageBreak())

    doc.build(story)
    print(f"PDF saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate PDF report from spine pipeline validation JSON"
    )
    parser.add_argument("--json",   required=True,
                        help="Path to pipeline_validation.json")
    parser.add_argument("--output", default="spine_pipeline_report.pdf",
                        help="Output PDF path")
    args = parser.parse_args()

    with open(args.json, encoding="utf-8") as f:
        studies = json.load(f)

    print(f"Loaded {len(studies)} studies from {args.json}")
    build_report(studies, args.output)


if __name__ == "__main__":
    main()