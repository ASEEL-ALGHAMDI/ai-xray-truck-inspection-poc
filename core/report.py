"""
PDF Report Generator
--------------------
Produces a polished, government-grade inspection report PDF that includes:
  • Header with system name, organization, report ID
  • Truck identification block
  • Side-by-side reference/current scan images with bounding boxes
  • Full cargo checklist table
  • Change detection summary
  • Weight comparison
  • Final decision (PASS / WARNING / FAIL)
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import cv2

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak, KeepTogether)

from .config import (REPORTS_DIR, SYSTEM_NAME, SYSTEM_VERSION, ORGANIZATION,
                     CHECKPOINTS, STATUS_LABELS)
from .detection import draw_bounding_boxes, ChangeBox
from .checklist import build_checklist, checklist_summary


# ============================================================
# STYLES
# ============================================================
def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=20, textColor=colors.HexColor("#0f172a"),
                                spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontName="Helvetica",
                                   fontSize=10, textColor=colors.HexColor("#64748b"),
                                   spaceAfter=12),
        "section": ParagraphStyle("section", parent=base["Heading2"], fontName="Helvetica-Bold",
                                  fontSize=12, textColor=colors.HexColor("#1e293b"),
                                  spaceBefore=14, spaceAfter=6,
                                  borderPadding=4,
                                  leftIndent=0),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica",
                               fontSize=9, textColor=colors.HexColor("#1f2937"),
                               leading=12),
        "small": ParagraphStyle("small", parent=base["Normal"], fontName="Helvetica",
                                fontSize=8, textColor=colors.HexColor("#475569")),
        "decision": ParagraphStyle("decision", fontName="Helvetica-Bold",
                                   fontSize=28, alignment=TA_CENTER, spaceAfter=8),
    }


# ============================================================
# HEADER / FOOTER
# ============================================================
def _make_header_footer(canvas, doc):
    canvas.saveState()
    # Header bar
    canvas.setFillColor(colors.HexColor("#0f172a"))
    canvas.rect(0, A4[1] - 18 * mm, A4[0], 18 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#ffffff"))
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawString(15 * mm, A4[1] - 10 * mm, SYSTEM_NAME)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#94a3b8"))
    canvas.drawString(15 * mm, A4[1] - 14 * mm, ORGANIZATION)
    canvas.setFillColor(colors.HexColor("#3b82f6"))
    canvas.drawRightString(A4[0] - 15 * mm, A4[1] - 10 * mm,
                           "OFFICIAL INSPECTION REPORT")
    canvas.setFillColor(colors.HexColor("#94a3b8"))
    canvas.setFont("Helvetica", 7)
    canvas.drawRightString(A4[0] - 15 * mm, A4[1] - 14 * mm,
                           f"v{SYSTEM_VERSION}")
    # Footer
    canvas.setFillColor(colors.HexColor("#cbd5e1"))
    canvas.rect(0, 0, A4[0], 12 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.setFont("Helvetica", 7)
    canvas.drawString(15 * mm, 5 * mm,
                      f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    canvas.drawCentredString(A4[0] / 2, 5 * mm,
                             "CONFIDENTIAL – Border Control Use Only")
    canvas.drawRightString(A4[0] - 15 * mm, 5 * mm, f"Page {doc.page}")
    canvas.restoreState()


# ============================================================
# IMAGE HELPER
# ============================================================
def _save_annotated_image(img_path: str, boxes: List[ChangeBox],
                          out_path: Path, max_w: int = 900) -> Path:
    """Annotate an X-ray image with bounding boxes and save it for the report."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (max_w, int(h * scale)))
        scaled_boxes = [ChangeBox(
            bbox=(int(b.bbox[0]*scale), int(b.bbox[1]*scale),
                  int(b.bbox[2]*scale), int(b.bbox[3]*scale)),
            change_type=b.change_type,
            severity=b.severity,
            description=b.description) for b in boxes]
    else:
        scaled_boxes = boxes
    annotated = draw_bounding_boxes(img, scaled_boxes)
    cv2.imwrite(str(out_path), annotated)
    return out_path


# ============================================================
# MAIN REPORT BUILDER
# ============================================================
def generate_inspection_report(*,
                               inspection_id: str,
                               plate: str,
                               ref_scan: Dict,
                               cur_scan: Dict,
                               ref_manifest,
                               cur_manifest,
                               eval_result: Dict,
                               change_boxes: List[ChangeBox],
                               operator: str,
                               checkpoint_id: str
                               ) -> Path:
    """Produce the PDF and return its path."""
    out_path = REPORTS_DIR / f"INSPECTION_{inspection_id[:8].upper()}_{plate}.pdf"
    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        topMargin=24 * mm, bottomMargin=18 * mm,
        leftMargin=15 * mm, rightMargin=15 * mm,
        title=f"Inspection Report {inspection_id[:8].upper()}",
        author=ORGANIZATION,
    )
    S = _styles()
    story = []
    decision = eval_result["decision"]
    status = STATUS_LABELS[decision]

    # ---------- Title block ----------
    story.append(Paragraph(f"Inspection Report", S["title"]))
    story.append(Paragraph(
        f"Report ID: <b>{inspection_id[:8].upper()}</b> &nbsp;|&nbsp; "
        f"Generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        S["subtitle"]))

    # ---------- Decision Banner ----------
    decision_color = colors.HexColor(status["color"])
    decision_tbl = Table(
        [[Paragraph(f"<font color='white'><b>{status['icon']} "
                    f"FINAL DECISION: {decision}</b></font>",
                    ParagraphStyle("d", fontName="Helvetica-Bold",
                                   fontSize=14, textColor=colors.white,
                                   alignment=TA_CENTER))]],
        colWidths=[180 * mm], rowHeights=[14 * mm]
    )
    decision_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), decision_color),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROUNDEDCORNERS", [6, 6, 6, 6]),
    ]))
    story.append(decision_tbl)
    story.append(Spacer(1, 8 * mm))

    # ---------- Truck Identification ----------
    story.append(Paragraph("TRUCK IDENTIFICATION", S["section"]))
    cp_name = CHECKPOINTS.get(checkpoint_id, {}).get("name", checkpoint_id)
    id_data = [
        ["Truck Plate Number",  plate,                            "Operator",       operator],
        ["Current Checkpoint",  cp_name,                          "Inspection Date", datetime.utcnow().strftime('%Y-%m-%d')],
        ["Reference Scan ID",   ref_scan.get("scan_id", "")[:12], "Reference Date",
            ref_scan.get("timestamp", "")[:19]],
        ["Current Scan ID",     cur_scan.get("scan_id", "")[:12], "Current Date",
            cur_scan.get("timestamp", "")[:19]],
    ]
    id_tbl = Table(id_data, colWidths=[40 * mm, 50 * mm, 35 * mm, 55 * mm])
    id_tbl.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9),
        ("FONT", (2, 0), (2, -1), "Helvetica-Bold", 9),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#475569")),
        ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor("#475569")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(id_tbl)
    story.append(Spacer(1, 4 * mm))

    # ---------- KPI Strip ----------
    totals = eval_result["totals"]
    kpi_data = [[
        Paragraph(f"<b>{totals['products_detected']}/{totals['products_expected']}</b><br/>"
                  f"<font size=7 color='#64748b'>Products Detected</font>", S["body"]),
        Paragraph(f"<b>{int(eval_result['match_ratio']*100)}%</b><br/>"
                  f"<font size=7 color='#64748b'>Checklist Match</font>", S["body"]),
        Paragraph(f"<b>{totals['missing_count']}</b><br/>"
                  f"<font size=7 color='#64748b'>Missing Items</font>", S["body"]),
        Paragraph(f"<b>{totals['quantity_changed_count']}</b><br/>"
                  f"<font size=7 color='#64748b'>Qty Changes</font>", S["body"]),
        Paragraph(f"<b>{totals['rearranged_count']}</b><br/>"
                  f"<font size=7 color='#64748b'>Changed Zones</font>", S["body"]),
        Paragraph(f"<b>{eval_result['weight_diff_pct']:+.1f}%</b><br/>"
                  f"<font size=7 color='#64748b'>Weight Delta</font>", S["body"]),
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[30 * mm] * 6)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#bfdbfe")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bfdbfe")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_tbl)

    # ---------- X-Ray Comparison Images ----------
    story.append(Paragraph("X-RAY SCAN COMPARISON", S["section"]))
    ref_annotated = REPORTS_DIR / f"_tmp_ref_{inspection_id[:8]}.jpg"
    cur_annotated = REPORTS_DIR / f"_tmp_cur_{inspection_id[:8]}.jpg"
    _save_annotated_image(ref_scan["image_path"], [], ref_annotated)
    _save_annotated_image(cur_scan["image_path"], change_boxes, cur_annotated)

    img_cells = [[
        Paragraph("<b>Reference Scan</b> (baseline)", S["small"]),
        Paragraph("<b>Current Scan</b> (under inspection)", S["small"]),
    ]]
    if ref_annotated.exists() and cur_annotated.exists():
        img_cells.append([
            Image(str(ref_annotated), width=85 * mm, height=55 * mm,
                  kind="proportional"),
            Image(str(cur_annotated), width=85 * mm, height=55 * mm,
                  kind="proportional"),
        ])
    img_tbl = Table(img_cells, colWidths=[90 * mm, 90 * mm])
    img_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(img_tbl)

    # Legend
    story.append(Spacer(1, 2 * mm))
    legend_html = (
        "<font size=7>"
        "<font color='red'>■</font> Missing &nbsp;&nbsp;"
        "<font color='green'>■</font> Added &nbsp;&nbsp;"
        "<font color='orange'>■</font> Quantity Changed &nbsp;&nbsp;"
        "<font color='#06b6d4'>■</font> Rearranged"
        "</font>"
    )
    story.append(Paragraph(legend_html, S["small"]))

    # ---------- Cargo Checklist ----------
    story.append(Paragraph("CARGO CHECKLIST VALIDATION", S["section"]))
    checklist = build_checklist(ref_manifest, cur_manifest)
    header = ["#", "Product ID", "Product", "Expected", "Ref Qty",
              "Current Qty", "Result", "Change"]
    rows = [header]
    for r in checklist:
        rows.append([
            r["idx"], r["product_id"], r["product_name"],
            f"{r['expected_qty']} {r['unit']}",
            f"{r['ref_qty']} {r['unit']}",
            f"{r['cur_qty']} {r['unit']}",
            r["result"].replace("_", " "),
            r["change"],
        ])
    checklist_tbl = Table(rows, colWidths=[8*mm, 18*mm, 32*mm, 22*mm, 22*mm,
                                           24*mm, 30*mm, 28*mm], repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f8fafc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    # Color result cells per status
    color_map = {
        "PRESENT": colors.HexColor("#dcfce7"),
        "MISSING": colors.HexColor("#fee2e2"),
        "QUANTITY CHANGED": colors.HexColor("#fef3c7"),
        "NEW": colors.HexColor("#dbeafe"),
    }
    for i, r in enumerate(checklist, start=1):
        col = color_map.get(r["result"].replace("_", " "))
        if col:
            style_cmds.append(("BACKGROUND", (6, i), (6, i), col))
    checklist_tbl.setStyle(TableStyle(style_cmds))
    story.append(checklist_tbl)

    # ---------- Summary Section ----------
    story.append(Paragraph("INSPECTION SUMMARY", S["section"]))
    summary_text = f"""
    <b>Overall Match Rate:</b> {int(eval_result['match_ratio']*100)}% of baseline
    manifest items were correctly identified in the current scan.<br/>
    <b>Weight Verification:</b> Reference {ref_scan['weight_kg']:.0f} kg →
    Current {cur_scan['weight_kg']:.0f} kg
    (<b>{eval_result['weight_diff_pct']:+.2f}%</b> difference,
    {'within' if eval_result['weight_ok'] else 'OUTSIDE'} tolerance).<br/>
    <b>Items Status:</b> {totals['missing_count']} missing,
    {totals['added_count']} added,
    {totals['quantity_changed_count']} quantity changes,
    {totals['rearranged_count']} rearrangement zones detected.<br/>
    """
    story.append(Paragraph(summary_text, S["body"]))

    # Signature block
    story.append(Spacer(1, 12 * mm))
    sig = Table([[
        Paragraph("<font size=8 color='#475569'>Inspecting Officer<br/><br/>"
                  "________________________<br/>" + operator + "</font>", S["body"]),
        Paragraph("<font size=8 color='#475569'>Authorizing Officer<br/><br/>"
                  "________________________<br/>Border Control Supervisor</font>",
                  S["body"]),
    ]], colWidths=[90 * mm, 90 * mm])
    sig.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(sig)

    # Build the PDF
    doc.build(story, onFirstPage=_make_header_footer,
              onLaterPages=_make_header_footer)

    # Clean up temp images
    for f in [ref_annotated, cur_annotated]:
        try: f.unlink()
        except: pass

    return out_path
