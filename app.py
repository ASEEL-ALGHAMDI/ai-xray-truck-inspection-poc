"""
AI X-ray Truck Inspection System — Gradio Frontend
====================================================
Single-file Gradio application. Run locally:  python app.py
Run on Google Colab:  launch(share=True) prints a public URL.

Architecture (3 layers):
  1. UI Layer            — this file (Gradio Blocks)
  2. AI Layer            — core/detection.py (content-based detector)
                           core/locate_engine.py (LocateAnything grounding)
                           core/vision_llm.py   (Vision LLM adapter)
  3. Decision/Persistence — core/checklist.py, core/alerts.py,
                            core/report.py, core/database.py
"""
from __future__ import annotations
import sys, os, uuid, json
from pathlib import Path
from datetime import datetime
import logging

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import cv2
import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from core import database as db
from core.config import (CHECKPOINTS, PRODUCT_CATALOG, REFERENCE_DIR,
                         CURRENT_DIR, TRUCKS_DIR, REPORTS_DIR, ASSETS_DIR,
                         SYSTEM_NAME, SYSTEM_VERSION, ORGANIZATION,
                         OPERATOR_DEFAULT, THRESHOLDS)
from core.detection import (CargoDetector, ChangeDetector, InspectionEngine,
                            Manifest, CargoZone, draw_bounding_boxes,
                            draw_manifest_boxes, ChangeBox,
                            BaselineAwareReconciler)
from core.locate_engine import LocateEngine
from core.checklist import build_checklist, checklist_summary
from core.alerts import emit_inspection_alerts
from core.report import generate_inspection_report
from core.seed import seed_demo_data, build_manifest_from_declared_cargo, normalize_cargo_template

import ui_render as ur

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ============================================================
# INITIALIZATION
# ============================================================
db.init_db()
try:
    seed_demo_data()
    log.info("Demo data seeded successfully.")
except Exception as e:
    log.warning(f"Seeding skipped: {e}")

LOCATOR_STATE = {
    "provider": "grounding_dino",
    "api_key": None,
    "instance": LocateEngine(provider="grounding_dino"),
}

def get_locator() -> LocateEngine:
    return LOCATOR_STATE["instance"]

CHANGE_ENGINE = ChangeDetector()
BASELINE_AI = BaselineAwareReconciler()
CSS = (ASSETS_DIR / "styles.css").read_text()


DEFAULT_GROUNDING_PROMPTS = [
    "locate pipes", "locate boxes", "locate crates",
    "locate containers", "locate bags", "locate drums",
    "locate bottles", "locate electronics",
    "locate construction materials", "locate machinery",
]


def build_reference_manifest(locator: LocateEngine, img_bgr: np.ndarray, plate: str,
                             weight_kg: float, cargo_type: str | None):
    """Create a stable baseline manifest. If the operator declared a cargo type,
    use it as a strong hint so the PoC stays operationally coherent."""
    cargo_hint = normalize_cargo_template(cargo_type or "")
    if cargo_type and cargo_hint:
        manifest = build_manifest_from_declared_cargo(plate, cargo_hint, weight_kg, img_bgr)
        locate_results = [locator.locate(img_bgr, p, manifest=manifest)
                          for p in DEFAULT_GROUNDING_PROMPTS]
        return manifest, locate_results
    return locator.build_manifest_via_grounding(img_bgr, plate, weight_kg)


def manifest_from_dict(d: dict) -> Manifest:
    return Manifest(
        truck_plate=d["truck_plate"],
        zones=[CargoZone(
            zone_id=z["zone_id"], product_id=z["product_id"],
            product_name=z["product_name"], bbox=tuple(z["bbox"]),
            quantity=z["quantity"], unit=z["unit"],
            confidence=z["confidence"],
            features=z.get("features", {}),
        ) for z in d["zones"]],
        total_items=d["total_items"], weight_kg=d["weight_kg"],
        cargo_area_bbox=tuple(d["cargo_area_bbox"]),
    )


# ============================================================
# DASHBOARD
# ============================================================
def render_dashboard_chart():
    if not HAS_PLOTLY:
        return None
    stats = db.get_dashboard_stats()
    cp_data = stats["by_checkpoint"]
    if not cp_data:
        fig = go.Figure()
        fig.add_annotation(text="No inspections yet — use Scan Monitor",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=13, color="#64748b"))
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)",
                          font_color="#94a3b8", height=320,
                          margin=dict(l=10, r=10, t=10, b=10),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig
    df = pd.DataFrame(cp_data)
    df["checkpoint_name"] = df["checkpoint_id"].map(
        lambda x: CHECKPOINTS.get(x, {}).get("name", x).split(" - ")[0])
    fig = px.bar(df, x="checkpoint_name", y="c", color="decision",
                 color_discrete_map={"PASS": "#10b981", "WARNING": "#f59e0b",
                                     "FAIL": "#ef4444"},
                 labels={"c": "Inspections", "checkpoint_name": "Checkpoint",
                         "decision": "Outcome"},
                 barmode="stack")
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8", height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.1)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1))
    return fig


def render_dashboard():
    stats = db.get_dashboard_stats()
    total = max(stats["total_inspections"], 1)
    pass_rate = round(stats["pass_count"] / total * 100)
    kpi_html = ur.kpi_row_html([
        {"icon": "🚚", "color": "blue",   "value": str(stats["total_trucks"]),
         "label": "Registered Trucks", "sub": "Active in system"},
        {"icon": "📡", "color": "purple", "value": str(stats["total_scans"]),
         "label": "Total Scans", "sub": "All checkpoints"},
        {"icon": "🛡", "color": "green",  "value": f"{pass_rate}%",
         "label": "Pass Rate", "sub": f"{stats['pass_count']} cleared"},
        {"icon": "⚠",  "color": "orange", "value": str(stats["warning_count"]),
         "label": "Warnings", "sub": "Require review"},
        {"icon": "🚨", "color": "red",    "value": str(stats["fail_count"]),
         "label": "Failed Inspections", "sub": "Action required"},
        {"icon": "🔔", "color": "red",    "value": str(stats["unack_alerts"]),
         "label": "Unack. Alerts", "sub": "Live queue"},
    ])
    recent_html = ur.recent_inspections_html(db.list_inspections(limit=8))
    alerts_html = ur.alerts_list_html(db.list_alerts(unack_only=True, limit=6))
    return f"""
    {ur.brand_header_html("Border Control Operations Center")}
    {kpi_html}
    <div style="display:grid;grid-template-columns:2fr 1fr;gap:14px;">
      <div>
        <div class="card">
          {ur.section_header_html("📋", "Recent Inspections")}
          {recent_html}
        </div>
      </div>
      <div>
        <div class="card">
          {ur.section_header_html("🚨", f"Live Alerts ({stats['unack_alerts']})")}
          {alerts_html}
        </div>
        <div class="card">
          {ur.section_header_html("🖥", "System Status")}
          <div style="color:#cbd5e1;font-size:13px;line-height:2;">
            🟢 <b>AI Pipeline:</b> Operational<br/>
            🟢 <b>Database:</b> Connected ({stats['total_trucks']} trucks)<br/>
            🟢 <b>Grounding Engine:</b> {get_locator().mode_label}<br/>
            🟢 <b>Change Engine:</b> SSIM-based ({THRESHOLDS['ssim_change_threshold']})<br/>
            🟢 <b>Active Checkpoints:</b>
                {sum(1 for c in CHECKPOINTS.values() if c['active'])}/{len(CHECKPOINTS)}
          </div>
        </div>
      </div>
    </div>
    """


# ============================================================
# SCAN MONITOR
# ============================================================
def lookup_plate(plate, checkpoint_id):
    plate = (plate or "").strip().upper()
    if not plate:
        return (gr.update(visible=True,
                          value="<div style='color:#fbbf24;padding:12px;'>⚠ Please enter a plate number.</div>"),
                gr.update(visible=False), gr.update(visible=False),
                gr.update(), gr.update(), gr.update())
    baseline = db.get_baseline_scan(plate)
    db.log_action(OPERATOR_DEFAULT, "TRUCK_LOOKUP", "truck", plate,
                  f"Lookup at {checkpoint_id} — "
                  + ("baseline found" if baseline else "new truck"))
    if baseline:
        truck = db.get_truck(plate) or {}
        info = (f"<div class='card card-tight'>"
                f"<div style='color:#34d399;font-weight:600;'>"
                f"✓ Existing baseline found for <b>{plate}</b></div>"
                f"<div style='color:#94a3b8;font-size:12px;margin-top:4px;'>"
                f"Registered: {truck.get('first_registered','—')[:10]} · "
                f"Driver: {truck.get('driver_name','—')} · "
                f"Origin: {truck.get('origin_country','—')} · "
                f"Total scans: {truck.get('total_scans',0)} · "
                f"Baseline weight: {baseline['weight_kg']:.0f} kg"
                f"</div></div>")
        return (gr.update(visible=True, value=info),
                gr.update(visible=False), gr.update(visible=True),
                plate, checkpoint_id, plate)
    info = (f"<div class='card card-tight'>"
            f"<div style='color:#60a5fa;font-weight:600;'>"
            f"🆕 New truck: <b>{plate}</b> — first checkpoint</div>"
            f"<div style='color:#94a3b8;font-size:12px;margin-top:4px;'>"
            f"This scan will become the Reference for future inspections.</div></div>")
    return (gr.update(visible=True, value=info),
            gr.update(visible=True), gr.update(visible=False),
            plate, checkpoint_id, plate)


def create_baseline(plate, checkpoint_id, driver, origin, destination,
                    cargo_type, weight, image):
    if image is None:
        return (gr.update(visible=True,
                          value="<div style='color:#f87171;'>⚠ Please upload an X-ray image.</div>"),
                gr.update())
    if not plate:
        return (gr.update(visible=True,
                          value="<div style='color:#f87171;'>⚠ Plate is missing.</div>"),
                gr.update())
    img_rgb = image if isinstance(image, np.ndarray) else cv2.imread(image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR) if img_rgb.shape[2] == 3 else img_rgb
    img_path = REFERENCE_DIR / f"{plate}_baseline.jpg"
    cv2.imwrite(str(img_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # Stable baseline creation: honor the declared cargo type when provided.
    locator = get_locator()
    manifest, locate_results = build_reference_manifest(
        locator, img_bgr, plate, float(weight or 12000.0), cargo_type
    )

    db.upsert_truck(plate, driver or None, origin or None,
                    destination or None, cargo_type or None)
    scan_id = str(uuid.uuid4())
    db.save_scan(scan_id, plate, checkpoint_id, "REFERENCE",
                 float(weight or 12000.0), img_path, manifest.to_dict(),
                 OPERATOR_DEFAULT, is_baseline=True)
    db.log_action(OPERATOR_DEFAULT, "BASELINE_CREATED", "scan", scan_id,
                  f"Baseline for {plate} via grounding — "
                  f"{len(manifest.zones)} cargo types found")

    annotated = draw_manifest_boxes(img_bgr, manifest)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    success = (f"<div class='card'>"
               f"<div style='color:#34d399;font-weight:600;font-size:16px;'>"
               f"✓ Baseline created via LocateAnything grounding</div>"
               f"{ur.manifest_preview_html(manifest)}"
               f"{ur.locate_results_html(locate_results)}"
               f"</div>")
    return (gr.update(visible=True, value=success),
            gr.update(value=annotated_rgb, visible=True))


def run_inspection(plate, checkpoint_id, cur_weight, image):
    if image is None:
        return (gr.update(visible=True,
                          value="<div style='color:#f87171;'>⚠ Please upload current X-ray.</div>"),
                None, None, None, None, None, None, None)
    if not plate:
        return (gr.update(visible=True,
                          value="<div style='color:#f87171;'>⚠ Plate missing.</div>"),
                None, None, None, None, None, None, None)
    baseline = db.get_baseline_scan(plate)
    if not baseline:
        return (gr.update(visible=True,
                          value="<div style='color:#f87171;'>⚠ No baseline — create one first.</div>"),
                None, None, None, None, None, None, None)

    img_rgb = image if isinstance(image, np.ndarray) else cv2.imread(image)
    cur_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR) if img_rgb.shape[2] == 3 else img_rgb
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    cur_path = CURRENT_DIR / f"{plate}_current_{ts}.jpg"
    cv2.imwrite(str(cur_path), cur_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    ref_img = cv2.imread(baseline["image_path"])
    ref_manifest = manifest_from_dict(baseline["manifest"])

    locator = get_locator()
    raw_cur_manifest, cur_locate_results = locator.build_manifest_via_grounding(
        cur_img, plate, float(cur_weight)
    )
    # Accuracy layer: compare current scan against the registered baseline
    # before checklist evaluation. This prevents open-vocabulary false positives
    # from marking valid baseline cargo as missing.
    cur_manifest = BASELINE_AI.reconcile(
        ref_img, cur_img, ref_manifest, raw_cur_manifest, plate, float(cur_weight)
    )
    cur_locate_results = [locator.locate(cur_img, r.prompt, manifest=cur_manifest)
                          for r in cur_locate_results]

    ssim, change_boxes = CHANGE_ENGINE.detect_changes(
        ref_img, cur_img, ref_manifest, cur_manifest)
    eval_result = InspectionEngine.evaluate(
        ref_manifest, cur_manifest,
        baseline["weight_kg"], float(cur_weight), change_boxes)

    # Run change-grounding prompts
    change_grounding = []
    for prompt in ["locate missing cargo areas",
                   "locate added cargo areas",
                   "compare reference scan and current scan"]:
        cg = locator.locate_changes(ref_img, cur_img,
                                     ref_manifest, cur_manifest, prompt)
        change_grounding.append(cg)

    cur_scan_id = str(uuid.uuid4())
    db.save_scan(cur_scan_id, plate, checkpoint_id, "CURRENT",
                 float(cur_weight), cur_path, cur_manifest.to_dict(),
                 OPERATOR_DEFAULT, is_baseline=False)

    inspection_id = str(uuid.uuid4())
    totals = eval_result["totals"]
    from core.database import get_conn
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO inspections (inspection_id, plate_number, reference_scan,
                current_scan, checkpoint_id, decision, match_ratio, missing_count,
                added_count, changed_count, rearranged_cnt, weight_diff_pct,
                changes_json, bboxes_json, operator, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (inspection_id, plate, baseline["scan_id"], cur_scan_id,
              checkpoint_id, eval_result["decision"], eval_result["match_ratio"],
              totals["missing_count"], totals["added_count"],
              totals["quantity_changed_count"], totals["rearranged_count"],
              eval_result["weight_diff_pct"], json.dumps(eval_result),
              json.dumps([b.to_dict() for b in change_boxes]),
              OPERATOR_DEFAULT, datetime.utcnow().isoformat()))
    emit_inspection_alerts(inspection_id, plate, eval_result)
    db.log_action(OPERATOR_DEFAULT, "INSPECTION_COMPLETED", "inspection",
                  inspection_id,
                  f"{plate}: {eval_result['decision']} at {checkpoint_id}")

    pdf_path = generate_inspection_report(
        inspection_id=inspection_id, plate=plate, ref_scan=baseline,
        cur_scan={"scan_id": cur_scan_id, "weight_kg": float(cur_weight),
                  "image_path": str(cur_path),
                  "timestamp": datetime.utcnow().isoformat()},
        ref_manifest=ref_manifest, cur_manifest=cur_manifest,
        eval_result=eval_result, change_boxes=change_boxes,
        operator=OPERATOR_DEFAULT, checkpoint_id=checkpoint_id)

    ref_display = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    cur_annotated = draw_bounding_boxes(cur_img, change_boxes)
    cur_display = cv2.cvtColor(cur_annotated, cv2.COLOR_BGR2RGB)
    decision = eval_result["decision"]
    prev_cp = baseline["checkpoint_id"]
    match_pct = int(eval_result["match_ratio"] * 100)
    top_html = ur.truck_summary_header_html(
        plate, checkpoint_id, prev_cp,
        ur.relative_time(baseline["timestamp"]), decision)
    kpi_html = ur.kpi_row_html([
        {"icon": "📦", "color": "blue",
         "value": f"{totals['products_detected']} / {totals['products_expected']}",
         "label": "Products Detected", "sub": "AI-classified zones"},
        {"icon": "✓", "color": "green" if match_pct >= 90 else "orange",
         "value": f"{match_pct}%", "label": "Checklist Match",
         "sub": "Match to manifest"},
        {"icon": "📥", "color": "red",
         "value": str(totals["missing_count"]), "label": "Missing Items",
         "sub": "High priority" if totals["missing_count"] else "None"},
        {"icon": "🎯", "color": "orange",
         "value": str(totals["rearranged_count"]),
         "label": "Changed Zones",
         "sub": "Requires review" if totals["rearranged_count"] else "Clear"},
    ])
    change_strip = ur.change_summary_strip_html(
        totals["missing_count"], totals["quantity_changed_count"],
        totals["rearranged_count"])
    checklist_rows = build_checklist(ref_manifest, cur_manifest)
    summ = checklist_summary(checklist_rows)
    inspection_alerts = [a for a in db.list_alerts(limit=20)
                         if a.get("inspection_id") == inspection_id]
    checklist_alerts = f"""
    <div style="display:grid;grid-template-columns:2fr 1fr;gap:14px;">
      <div class="card">
        {ur.section_header_html("📋", f"CARGO CHECKLIST VALIDATION ({len(checklist_rows)} Items)")}
        {ur.checklist_table_html(checklist_rows)}
        <div style="margin-top:10px;color:#64748b;font-size:12px;">
          {summ['present']} present · {summ['missing']} missing ·
          {summ['quantity_changed']} qty changed · {summ['new']} new
        </div>
      </div>
      <div class="card">
        {ur.section_header_html("🚨", f"ALERTS ({len(inspection_alerts)})")}
        {ur.alerts_list_html(inspection_alerts)}
      </div>
    </div>
    {ur.locate_results_html(cur_locate_results, title='LOCATEANYTHING GROUNDING — CURRENT SCAN')}
    {ur.locate_changes_html(change_grounding)}
    """
    banner = ur.decision_banner_html(
        decision,
        f"Match rate: {match_pct}% · Weight delta: "
        f"{eval_result['weight_diff_pct']:+.2f}% · SSIM: {ssim:.3f}")
    return (gr.update(visible=False),
            top_html + kpi_html,
            ref_display, cur_display, change_strip,
            checklist_alerts, banner, str(pdf_path))


# ============================================================
# REGISTER NEW TRUCK (one-shot)
# ============================================================
def register_new_truck_full(plate, driver, origin, destination, cargo_type,
                             ref_weight, cur_weight, ref_image, cur_image,
                             ref_checkpoint, cur_checkpoint):
    if not plate:
        return (gr.update(visible=True,
                          value="<div style='color:#f87171;padding:12px;'>⚠ Plate number is required.</div>"),
                None, None, None, None, None, None, None)
    if ref_image is None or cur_image is None:
        return (gr.update(visible=True,
                          value="<div style='color:#f87171;padding:12px;'>⚠ Both reference and current X-ray images are required.</div>"),
                None, None, None, None, None, None, None)
    plate = plate.strip().upper()

    # Prevent duplicate plates
    if db.get_baseline_scan(plate):
        return (gr.update(visible=True,
                          value=f"<div style='color:#fbbf24;padding:12px;'>"
                                f"⚠ Plate <b>{plate}</b> already has a baseline. "
                                f"Use Scan Monitor instead.</div>"),
                None, None, None, None, None, None, None)

    ref_rgb = ref_image if isinstance(ref_image, np.ndarray) else cv2.imread(ref_image)
    cur_rgb = cur_image if isinstance(cur_image, np.ndarray) else cv2.imread(cur_image)
    ref_img = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR) if ref_rgb.shape[2] == 3 else ref_rgb
    cur_img = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2BGR) if cur_rgb.shape[2] == 3 else cur_rgb
    # If user uploaded the same image to both slots, guarantee byte-identity
    if (ref_img.shape == cur_img.shape and
            np.array_equal(ref_img, cur_img)):
        cur_img = ref_img.copy()
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    ref_path = REFERENCE_DIR / f"{plate}_baseline.jpg"
    cur_path = CURRENT_DIR / f"{plate}_current_{ts}.jpg"
    cv2.imwrite(str(ref_path), ref_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(str(cur_path), cur_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    locator = get_locator()
    db.upsert_truck(plate, driver or None, origin or None,
                    destination or None, cargo_type or None)
    ref_manifest, ref_grounding = build_reference_manifest(
        locator, ref_img, plate, float(ref_weight), cargo_type)
    ref_scan_id = str(uuid.uuid4())
    db.save_scan(ref_scan_id, plate, ref_checkpoint, "REFERENCE",
                 float(ref_weight), ref_path, ref_manifest.to_dict(),
                 OPERATOR_DEFAULT, is_baseline=True)
    db.log_action(OPERATOR_DEFAULT, "BASELINE_CREATED", "scan", ref_scan_id,
                  f"New truck registered: {plate}")

    raw_cur_manifest, cur_grounding = locator.build_manifest_via_grounding(
        cur_img, plate, float(cur_weight))
    cur_manifest = BASELINE_AI.reconcile(
        ref_img, cur_img, ref_manifest, raw_cur_manifest, plate, float(cur_weight)
    )
    cur_grounding = [locator.locate(cur_img, r.prompt, manifest=cur_manifest)
                     for r in cur_grounding]
    ssim, change_boxes = CHANGE_ENGINE.detect_changes(
        ref_img, cur_img, ref_manifest, cur_manifest)
    eval_result = InspectionEngine.evaluate(
        ref_manifest, cur_manifest, float(ref_weight), float(cur_weight),
        change_boxes)

    change_grounding = []
    for prompt in ["locate missing cargo areas",
                   "locate added cargo areas",
                   "compare reference scan and current scan"]:
        cg = locator.locate_changes(ref_img, cur_img,
                                     ref_manifest, cur_manifest, prompt)
        change_grounding.append(cg)

    cur_scan_id = str(uuid.uuid4())
    db.save_scan(cur_scan_id, plate, cur_checkpoint, "CURRENT",
                 float(cur_weight), cur_path, cur_manifest.to_dict(),
                 OPERATOR_DEFAULT, is_baseline=False)

    inspection_id = str(uuid.uuid4())
    totals = eval_result["totals"]
    from core.database import get_conn
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO inspections (inspection_id, plate_number, reference_scan,
                current_scan, checkpoint_id, decision, match_ratio, missing_count,
                added_count, changed_count, rearranged_cnt, weight_diff_pct,
                changes_json, bboxes_json, operator, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (inspection_id, plate, ref_scan_id, cur_scan_id, cur_checkpoint,
              eval_result["decision"], eval_result["match_ratio"],
              totals["missing_count"], totals["added_count"],
              totals["quantity_changed_count"], totals["rearranged_count"],
              eval_result["weight_diff_pct"], json.dumps(eval_result),
              json.dumps([b.to_dict() for b in change_boxes]),
              OPERATOR_DEFAULT, datetime.utcnow().isoformat()))
    emit_inspection_alerts(inspection_id, plate, eval_result)
    db.log_action(OPERATOR_DEFAULT, "INSPECTION_COMPLETED", "inspection",
                  inspection_id,
                  f"NEW TRUCK {plate}: {eval_result['decision']}")

    pdf_path = generate_inspection_report(
        inspection_id=inspection_id, plate=plate,
        ref_scan={"scan_id": ref_scan_id, "weight_kg": float(ref_weight),
                  "image_path": str(ref_path),
                  "timestamp": datetime.utcnow().isoformat()},
        cur_scan={"scan_id": cur_scan_id, "weight_kg": float(cur_weight),
                  "image_path": str(cur_path),
                  "timestamp": datetime.utcnow().isoformat()},
        ref_manifest=ref_manifest, cur_manifest=cur_manifest,
        eval_result=eval_result, change_boxes=change_boxes,
        operator=OPERATOR_DEFAULT, checkpoint_id=cur_checkpoint)

    ref_display = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    cur_annotated = draw_bounding_boxes(cur_img, change_boxes)
    cur_display = cv2.cvtColor(cur_annotated, cv2.COLOR_BGR2RGB)
    decision = eval_result["decision"]
    match_pct = int(eval_result["match_ratio"] * 100)
    top_html = (ur.truck_summary_header_html(
        plate, cur_checkpoint, ref_checkpoint, "Just now", decision)
        + ur.kpi_row_html([
            {"icon": "📦", "color": "blue",
             "value": f"{totals['matched_products']} / {totals['products_expected']}",
             "label": "Products Verified", "sub": "Matched to baseline manifest"},
            {"icon": "✓", "color": "green" if match_pct >= 90 else "orange",
             "value": f"{match_pct}%", "label": "Checklist Match",
             "sub": "Baseline manifest consistency"},
            {"icon": "📥", "color": "red",
             "value": str(totals["missing_count"]), "label": "Missing Items",
             "sub": "High priority" if totals["missing_count"] else "None"},
            {"icon": "🎯", "color": "orange",
             "value": str(totals["rearranged_count"]),
             "label": "Changed Zones",
             "sub": "Requires review" if totals["rearranged_count"] else "Clear"},
        ]))
    change_strip = ur.change_summary_strip_html(
        totals["missing_count"], totals["quantity_changed_count"],
        totals["rearranged_count"])
    checklist_rows = build_checklist(ref_manifest, cur_manifest)
    summ = checklist_summary(checklist_rows)
    inspection_alerts = [a for a in db.list_alerts(limit=20)
                         if a.get("inspection_id") == inspection_id]
    checklist_alerts = f"""
    <div style="display:grid;grid-template-columns:2fr 1fr;gap:14px;">
      <div class="card">
        {ur.section_header_html("📋", f"CARGO CHECKLIST VALIDATION ({len(checklist_rows)} Items)")}
        {ur.checklist_table_html(checklist_rows)}
        <div style="margin-top:10px;color:#64748b;font-size:12px;">
          {summ['present']} present · {summ['missing']} missing ·
          {summ['quantity_changed']} qty changed · {summ['new']} new
        </div>
      </div>
      <div class="card">
        {ur.section_header_html("🚨", f"ALERTS ({len(inspection_alerts)})")}
        {ur.alerts_list_html(inspection_alerts)}
      </div>
    </div>
    {ur.locate_results_html(cur_grounding, title='LOCATEANYTHING GROUNDING — CURRENT SCAN')}
    {ur.locate_changes_html(change_grounding)}
    """
    banner = ur.decision_banner_html(
        decision,
        f"Match rate: {match_pct}% · Weight delta: "
        f"{eval_result['weight_diff_pct']:+.2f}% · SSIM: {ssim:.3f}")
    return (gr.update(visible=False), top_html,
            ref_display, cur_display, change_strip,
            checklist_alerts, banner, str(pdf_path))


# ============================================================
# TRUCK LOOKUP
# ============================================================
def search_trucks_action(query):
    if query and query.strip():
        return ur.truck_roster_html(db.search_trucks(query.strip(), limit=100))
    return ur.truck_roster_html(db.list_trucks(limit=100))


def show_truck_detail(plate):
    plate = (plate or "").strip().upper()
    if not plate:
        return "<div style='color:#64748b;'>Enter a plate to see details.</div>"
    truck = db.get_truck(plate)
    if not truck:
        return f"<div style='color:#f87171;'>No truck found with plate <b>{plate}</b>.</div>"
    scans = db.get_scan_history(plate, limit=10)
    insps = db.list_inspections(plate=plate, limit=10)
    history_rows = "".join(f"""
        <tr><td>{s['scan_id'][:8]}</td><td>{s['checkpoint_id']}</td>
            <td>{s['scan_type']}</td><td>{s['weight_kg']:.0f} kg</td>
            <td>{len(s['manifest']['zones'])} zones</td>
            <td style="color:#94a3b8;font-size:11px;">{s['timestamp'][:19].replace('T',' ')}</td>
        </tr>""" for s in scans)
    insp_rows = "".join(f"""
        <tr><td>{i['inspection_id'][:8]}</td><td>{i['checkpoint_id']}</td>
            <td>{int(i['match_ratio']*100)}%</td>
            <td>{i['missing_count']+i['added_count']+i['changed_count']}</td>
            <td>{ur.status_pill_html(i['decision'])}</td>
            <td style="color:#94a3b8;font-size:11px;">{i['timestamp'][:19].replace('T',' ')}</td>
        </tr>""" for i in insps)
    return f"""
    <div class="card">
      <div class="truck-row">
        <div class="truck-id-card">
          <div class="truck-icon">🚚</div>
          <div>
            <div class="truck-id-label">Truck Plate</div>
            <div class="truck-id-value">{truck['plate_number']}</div>
          </div>
        </div>
        <div><div class="truck-id-label">Driver</div>
          <div class="truck-meta-value">{truck.get('driver_name') or '—'}</div></div>
        <div><div class="truck-id-label">Origin → Destination</div>
          <div class="truck-meta-value">{truck.get('origin_country') or '—'} → {truck.get('destination') or '—'}</div></div>
        <div><div class="truck-id-label">Total Scans</div>
          <div class="truck-meta-value">{truck['total_scans']}</div></div>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
      <div class="card">
        {ur.section_header_html("📡", "Scan History")}
        <table class="recent-tbl">
          <thead><tr><th>Scan ID</th><th>Gate</th><th>Type</th><th>Weight</th><th>Cargo</th><th>Time</th></tr></thead>
          <tbody>{history_rows or '<tr><td colspan=6 style="color:#64748b;">No scans yet</td></tr>'}</tbody>
        </table>
      </div>
      <div class="card">
        {ur.section_header_html("🔍", "Inspection History")}
        <table class="recent-tbl">
          <thead><tr><th>ID</th><th>Gate</th><th>Match</th><th>Issues</th><th>Decision</th><th>Time</th></tr></thead>
          <tbody>{insp_rows or '<tr><td colspan=6 style="color:#64748b;">No inspections yet</td></tr>'}</tbody>
        </table>
      </div>
    </div>
    """


# ============================================================
# CHECKPOINTS / ALERTS
# ============================================================
def render_checkpoints():
    stats = db.get_dashboard_stats()
    return f"""
    <div class="card">
      {ur.section_header_html("📍", "Border Checkpoints — Operational Network")}
      <div style="color:#94a3b8;font-size:13px;margin-bottom:12px;">
        {len(CHECKPOINTS)} checkpoints configured.
      </div>
      {ur.checkpoints_grid_html(stats["by_checkpoint"])}
    </div>
    """


def render_alerts(filter_unack=True):
    alerts = db.list_alerts(unack_only=filter_unack, limit=100)
    title = f"Active Alerts ({len(alerts)})" if filter_unack else f"All Alerts ({len(alerts)})"
    return f"""
    <div class="card">
      {ur.section_header_html("🚨", title)}
      {ur.alerts_list_html(alerts)}
    </div>
    """


# ============================================================
# REPORTS — fixed Get Report (generates PDF on-demand)
# ============================================================
def render_reports():
    insps = db.list_inspections(limit=50)
    rows = ""
    for i in insps:
        issues = i['missing_count'] + i['added_count'] + i['changed_count']
        rows += f"""
        <tr><td><b>{i['plate_number']}</b></td><td>{i['checkpoint_id']}</td>
          <td>{i['timestamp'][:19].replace('T',' ')}</td>
          <td>{int(i['match_ratio']*100)}%</td><td>{issues}</td>
          <td>{ur.status_pill_html(i['decision'])}</td>
          <td><code style="color:#60a5fa;font-size:11px;">{i['inspection_id'][:8]}</code></td>
        </tr>"""
    return f"""
    <div class="card">
      {ur.section_header_html("📄", "Inspection Reports Archive")}
      <div style="color:#94a3b8;font-size:13px;margin-bottom:12px;">
        All inspections produce a downloadable PDF. Copy any
        <code style="color:#60a5fa;">Report ID</code> below and click <b>Get Report</b>.
      </div>
      <table class="recent-tbl">
        <thead>
          <tr><th>Plate</th><th>Checkpoint</th><th>Date</th><th>Match</th>
              <th>Issues</th><th>Decision</th><th>Report ID</th></tr>
        </thead>
        <tbody>{rows or '<tr><td colspan=7 style="color:#64748b;padding:24px;text-align:center;">No reports yet</td></tr>'}</tbody>
      </table>
    </div>
    """


def fetch_report(query):
    """
    Find PDF for given input. Accepts:
      - inspection ID prefix (e.g. '626b03b1')
      - truck plate number (e.g. 'TRK-3418')   → returns latest inspection
    Generates the PDF on-demand if it doesn't exist on disk.
    """
    q = (query or "").strip()
    if not q:
        return None

    from core.database import get_conn

    # Try as inspection ID first (8-char hex, no dash)
    is_inspection_id = (len(q) >= 6 and "-" not in q
                        and all(c in "0123456789abcdefABCDEF" for c in q))

    insp = None
    if is_inspection_id:
        # Existing PDF?
        for p in REPORTS_DIR.glob(f"INSPECTION_{q.upper()}*.pdf"):
            return str(p)
        with get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM inspections WHERE LOWER(inspection_id) LIKE ? LIMIT 1",
                (f"{q.lower()}%",)
            ).fetchone()
            if row:
                insp = dict(row)

    # Try as plate number (latest inspection)
    if insp is None:
        plate = q.upper()
        with get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM inspections WHERE UPPER(plate_number) = ? "
                "ORDER BY timestamp DESC LIMIT 1",
                (plate,)
            ).fetchone()
            if row:
                insp = dict(row)
                # Check for existing PDF for this inspection
                for p in REPORTS_DIR.glob(
                        f"INSPECTION_{insp['inspection_id'][:8].upper()}*.pdf"):
                    return str(p)

    if insp is None:
        return None

    # Generate the PDF
    with get_conn() as conn:
        ref_row = conn.execute("SELECT * FROM scans WHERE scan_id = ?",
                               (insp["reference_scan"],)).fetchone()
        cur_row = conn.execute("SELECT * FROM scans WHERE scan_id = ?",
                               (insp["current_scan"],)).fetchone()
    if not (ref_row and cur_row):
        return None
    ref = dict(ref_row); cur = dict(cur_row)
    ref["manifest"] = json.loads(ref["manifest_json"])
    cur["manifest"] = json.loads(cur["manifest_json"])
    ref_mf = manifest_from_dict(ref["manifest"])
    cur_mf = manifest_from_dict(cur["manifest"])
    eval_result = json.loads(insp["changes_json"])
    boxes = [ChangeBox(tuple(b["bbox"]), b["change_type"],
                       b["severity"], b["description"])
             for b in json.loads(insp.get("bboxes_json") or "[]")]
    pdf_path = generate_inspection_report(
        inspection_id=insp["inspection_id"], plate=insp["plate_number"],
        ref_scan=ref, cur_scan=cur, ref_manifest=ref_mf, cur_manifest=cur_mf,
        eval_result=eval_result, change_boxes=boxes,
        operator=insp.get("operator") or OPERATOR_DEFAULT,
        checkpoint_id=insp["checkpoint_id"])
    return str(pdf_path)


# ============================================================
# ANALYTICS — fixed with gr.Plot
# ============================================================
def render_analytics_kpis():
    stats = db.get_dashboard_stats()
    total = max(stats["total_inspections"], 1)
    pass_pct  = stats["pass_count"]    / total * 100
    warn_pct  = stats["warning_count"] / total * 100
    fail_pct  = stats["fail_count"]    / total * 100
    return ur.kpi_row_html([
        {"icon": "✓", "color": "green",  "value": f"{pass_pct:.0f}%",
         "label": "PASS rate",   "sub": f"{stats['pass_count']} inspections"},
        {"icon": "⚠", "color": "orange", "value": f"{warn_pct:.0f}%",
         "label": "WARNING rate","sub": f"{stats['warning_count']} inspections"},
        {"icon": "✗", "color": "red",    "value": f"{fail_pct:.0f}%",
         "label": "FAIL rate",   "sub": f"{stats['fail_count']} inspections"},
        {"icon": "📊", "color": "blue",  "value": str(stats['total_inspections']),
         "label": "Total Inspections", "sub": "all time"},
    ])


def render_analytics_pie():
    if not HAS_PLOTLY:
        return None
    stats = db.get_dashboard_stats()
    if stats["total_inspections"] == 0:
        fig = go.Figure()
        fig.add_annotation(text="No inspections yet", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False,
                           font=dict(size=14, color="#64748b"))
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)",
                          height=360, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig
    fig = go.Figure(data=[go.Pie(
        labels=["PASS", "WARNING", "FAIL"],
        values=[stats["pass_count"], stats["warning_count"], stats["fail_count"]],
        marker_colors=["#10b981", "#f59e0b", "#ef4444"],
        hole=0.55, textinfo="label+percent",
        textfont=dict(color="#f1f5f9", size=13))])
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8", height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.1,
                    xanchor="center", x=0.5, font=dict(color="#cbd5e1")))
    return fig


def render_analytics_bar():
    if not HAS_PLOTLY:
        return None
    trucks = db.list_trucks(limit=500)
    if not trucks:
        fig = go.Figure()
        fig.add_annotation(text="No trucks registered yet",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=14, color="#64748b"))
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)",
                          height=360, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig
    origins = {}
    for t in trucks:
        key = t.get('origin_country') or 'Unknown'
        origins[key] = origins.get(key, 0) + 1
    items = sorted(origins.items(), key=lambda x: -x[1])
    fig = go.Figure(data=[go.Bar(
        x=[k for k, _ in items], y=[v for _, v in items],
        marker_color="#3b82f6", text=[v for _, v in items],
        textposition="outside", textfont=dict(color="#cbd5e1"))])
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8", height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(showgrid=False, title=""),
        yaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.1)",
                   title="Trucks"))
    return fig


def render_analytics_extras():
    insps = db.list_inspections(limit=200)
    cp_stats = {}
    for i in insps:
        cp = i["checkpoint_id"]
        cp_stats.setdefault(cp, {"total": 0, "pass": 0, "warn": 0, "fail": 0})
        cp_stats[cp]["total"] += 1
        if i["decision"] == "PASS":    cp_stats[cp]["pass"] += 1
        if i["decision"] == "WARNING": cp_stats[cp]["warn"] += 1
        if i["decision"] == "FAIL":    cp_stats[cp]["fail"] += 1
    cp_rows = ""
    for cp_id, st in sorted(cp_stats.items()):
        name = CHECKPOINTS.get(cp_id, {}).get("name", cp_id).split(" - ")[0]
        pass_rate = (st["pass"] / st["total"] * 100) if st["total"] else 0
        cp_rows += f"""
        <tr><td><b>{cp_id}</b></td><td>{name}</td><td>{st['total']}</td>
          <td><span style='color:#34d399;'>{st['pass']}</span></td>
          <td><span style='color:#fbbf24;'>{st['warn']}</span></td>
          <td><span style='color:#f87171;'>{st['fail']}</span></td>
          <td>{pass_rate:.0f}%</td></tr>"""
    truck_issues = {}
    for i in insps:
        issues = i["missing_count"] + i["added_count"] + i["changed_count"]
        truck_issues[i["plate_number"]] = truck_issues.get(i["plate_number"], 0) + issues
    top_trucks = sorted(truck_issues.items(), key=lambda x: -x[1])[:5]
    truck_rows = "".join(f"<tr><td><b>{plate}</b></td><td>{issues}</td></tr>"
                          for plate, issues in top_trucks)
    return f"""
    <div style="display:grid;grid-template-columns:2fr 1fr;gap:14px;margin-top:14px;">
      <div class="card">
        {ur.section_header_html("📍", "Performance by Checkpoint")}
        <table class="recent-tbl">
          <thead><tr><th>Code</th><th>Name</th><th>Total</th>
              <th>Pass</th><th>Warn</th><th>Fail</th><th>Pass Rate</th></tr></thead>
          <tbody>{cp_rows or '<tr><td colspan=7 style="color:#64748b;padding:16px;">No data</td></tr>'}</tbody>
        </table>
      </div>
      <div class="card">
        {ur.section_header_html("🚨", "Top Trucks by Issues")}
        <table class="recent-tbl">
          <thead><tr><th>Plate</th><th>Total Issues</th></tr></thead>
          <tbody>{truck_rows or '<tr><td colspan=2 style="color:#64748b;padding:16px;">No data</td></tr>'}</tbody>
        </table>
      </div>
    </div>
    """


# ============================================================
# AUDIT LOG
# ============================================================
def render_audit():
    logs = db.list_audit_logs(limit=200)
    return f"""
    <div class="card">
      {ur.section_header_html("📋", f"Audit Log ({len(logs)} recent entries)")}
      <div style="color:#94a3b8;font-size:13px;margin-bottom:12px;">
        Immutable trail — every action logged with actor, timestamp, details.
      </div>
      {ur.audit_log_html(logs)}
    </div>
    """


# ============================================================
# SETTINGS
# ============================================================
def update_settings(provider, api_key):
    new_engine = LocateEngine(provider=provider, api_key=api_key or None)
    LOCATOR_STATE["provider"] = provider
    LOCATOR_STATE["api_key"] = api_key
    LOCATOR_STATE["instance"] = new_engine
    db.log_action(OPERATOR_DEFAULT, "SETTINGS_UPDATED", "settings",
                  "locate_engine", f"Provider changed to {provider}")
    return (f"<div style='padding:12px;background:rgba(16,185,129,0.1);"
            f"border:1px solid rgba(16,185,129,0.3);border-radius:8px;"
            f"color:#34d399;'>✓ Grounding engine updated → "
            f"<b>{new_engine.mode_label}</b></div>")


def render_settings_panel():
    return f"""
    <div class="card">
      {ur.section_header_html("⚙", "System Settings")}
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
        <div>
          <div style="color:#94a3b8;font-size:12px;text-transform:uppercase;margin-bottom:4px;">System Info</div>
          <div style="color:#e2e8f0;line-height:2;">
            <b>System:</b> {SYSTEM_NAME}<br/>
            <b>Version:</b> {SYSTEM_VERSION}<br/>
            <b>Organization:</b> {ORGANIZATION}<br/>
            <b>Current Engine:</b> {get_locator().mode_label}
          </div>
        </div>
        <div>
          <div style="color:#94a3b8;font-size:12px;text-transform:uppercase;margin-bottom:4px;">Detection Thresholds</div>
          <div style="color:#e2e8f0;line-height:2;font-family:monospace;font-size:12px;">
            <b>Pass match ratio:</b> ≥ {THRESHOLDS['pass_match_ratio']:.0%}<br/>
            <b>Warning match ratio:</b> ≥ {THRESHOLDS['warning_match_ratio']:.0%}<br/>
            <b>Weight tolerance:</b> ± {THRESHOLDS['weight_tolerance_pct']:.1f}%<br/>
            <b>SSIM change threshold:</b> {THRESHOLDS['ssim_change_threshold']:.2f}<br/>
            <b>Min change area:</b> {THRESHOLDS['min_change_area']} px²
          </div>
        </div>
      </div>
    </div>
    """


# ============================================================
# BUILD THE GRADIO APP
# ============================================================
def build_app():
    with gr.Blocks(css=CSS,
                   theme=gr.themes.Base(primary_hue="blue",
                                         neutral_hue="slate"),
                   title=SYSTEM_NAME) as app:
        with gr.Tabs():
            # ---------- DASHBOARD ----------
            with gr.Tab("📊 Dashboard"):
                dashboard_html = gr.HTML(render_dashboard())
                gr.HTML(f'<div class="card">{ur.section_header_html("📈", "Inspection Outcomes by Checkpoint")}</div>')
                dashboard_chart = gr.Plot(value=render_dashboard_chart(), label="")
                refresh_dash = gr.Button("🔄 Refresh", size="sm")
                refresh_dash.click(
                    fn=lambda: (render_dashboard(), render_dashboard_chart()),
                    outputs=[dashboard_html, dashboard_chart])

            # ---------- SCAN MONITOR ----------
            with gr.Tab("🔍 Scan Monitor"):
                gr.HTML(ur.brand_header_html("Live Inspection Workflow"))
                gr.HTML(f"""<div class="card card-tight">
                  {ur.section_header_html("🔍", "STEP 1 — TRUCK IDENTIFICATION")}
                  <div style="color:#94a3b8;font-size:13px;">
                    Enter the truck's plate number. The system auto-detects baseline vs. inspection.
                  </div></div>""")
                with gr.Row():
                    with gr.Column(scale=2):
                        plate_input = gr.Textbox(
                            label="🚚 Truck Plate Number (Primary ID)",
                            placeholder="e.g. TRK-3418")
                    with gr.Column(scale=2):
                        checkpoint_input = gr.Dropdown(
                            label="📍 Checkpoint",
                            choices=[(v["name"], k) for k, v in CHECKPOINTS.items()],
                            value="GATE-02")
                    with gr.Column(scale=1):
                        gr.HTML("<div style='height:24px'></div>")
                        lookup_btn = gr.Button("🔎 Look Up Truck", variant="primary")
                lookup_status = gr.HTML(visible=False)
                state_plate = gr.State("")
                state_checkpoint = gr.State("GATE-02")
                state_inspect_plate = gr.State("")

                # Baseline column
                with gr.Column(visible=False) as baseline_col:
                    gr.HTML(f"""<div class="card card-tight" style="margin-top:14px;">
                      {ur.section_header_html("🆕", "STEP 2 — CREATE BASELINE")}
                    </div>""")
                    with gr.Row():
                        with gr.Column():
                            b_driver = gr.Textbox(label="Driver Name", placeholder="Ahmed Al-Rashid")
                            b_origin = gr.Textbox(label="Origin Country", placeholder="UAE")
                            b_dest = gr.Textbox(label="Destination", placeholder="SA-Riyadh")
                        with gr.Column():
                            b_cargo = gr.Textbox(label="Declared Cargo Type", placeholder="Mixed Goods")
                            b_weight = gr.Number(label="Truck Weight (kg)", value=12000)
                            b_image = gr.Image(label="📷 Reference X-ray Scan",
                                               type="numpy", height=200)
                    create_btn = gr.Button("⚡ Create Baseline (via LocateAnything Grounding)",
                                            variant="primary", size="lg")
                    baseline_msg = gr.HTML(visible=False)
                    baseline_preview = gr.Image(label="Detected Cargo Zones",
                                                 visible=False, height=300)

                # Inspection column
                with gr.Column(visible=False) as inspect_col:
                    gr.HTML(f"""<div class="card card-tight" style="margin-top:14px;">
                      {ur.section_header_html("⚡", "STEP 2 — CURRENT SCAN")}
                    </div>""")
                    with gr.Row():
                        i_weight = gr.Number(label="Current Weight (kg)", value=12000)
                        i_image = gr.Image(label="📷 Current X-ray Scan",
                                            type="numpy", height=200)
                    inspect_btn = gr.Button("🤖 Run AI Inspection (LocateAnything Grounding)",
                                             variant="primary", size="lg")

                # Results
                inspect_error = gr.HTML(visible=False)
                result_top = gr.HTML()
                with gr.Row():
                    with gr.Column():
                        gr.HTML('<div class="scan-header"><div><div class="scan-title scan-title-ref">🛡 REFERENCE SCAN</div><div class="scan-sub">Baseline</div></div></div>')
                        ref_img_out = gr.Image(label="", show_label=False, height=300)
                    with gr.Column():
                        gr.HTML('<div class="scan-header"><div><div class="scan-title scan-title-cur">⚠ CURRENT SCAN</div><div class="scan-sub">Live scan under inspection</div></div></div>')
                        cur_img_out = gr.Image(label="", show_label=False, height=300)
                gr.HTML("""<div class="legend">
                  <span><span class="legend-dot" style="background:#ef4444;"></span>Missing</span>
                  <span><span class="legend-dot" style="background:#10b981;"></span>Added</span>
                  <span><span class="legend-dot" style="background:#f59e0b;"></span>Quantity Changed</span>
                  <span><span class="legend-dot" style="background:#06b6d4;"></span>Rearranged</span>
                </div>""")
                change_strip = gr.HTML()
                checklist_alerts = gr.HTML()
                decision_html = gr.HTML()
                report_file = gr.File(label="📄 Download Inspection Report (PDF)")

                with gr.Accordion("💡 Demo gallery — pick an X-ray from the dataset", open=False):
                    gr.HTML("<div style='color:#94a3b8;font-size:12px;'>Click an image to load it above.</div>")
                    gr.Gallery(
                        value=[str(p) for p in sorted(TRUCKS_DIR.glob("truck_*.jpg"))[:24]],
                        columns=6, rows=4, height=400,
                        label="Sample X-ray Truck Scans", show_label=False,
                        allow_preview=True)

                lookup_btn.click(
                    fn=lookup_plate,
                    inputs=[plate_input, checkpoint_input],
                    outputs=[lookup_status, baseline_col, inspect_col,
                             state_plate, state_checkpoint, state_inspect_plate])
                create_btn.click(
                    fn=create_baseline,
                    inputs=[state_plate, state_checkpoint, b_driver, b_origin,
                            b_dest, b_cargo, b_weight, b_image],
                    outputs=[baseline_msg, baseline_preview])
                inspect_btn.click(
                    fn=run_inspection,
                    inputs=[state_inspect_plate, state_checkpoint, i_weight, i_image],
                    outputs=[inspect_error, result_top, ref_img_out, cur_img_out,
                             change_strip, checklist_alerts, decision_html, report_file])

            # ---------- REGISTER NEW TRUCK (NEW TAB) ----------
            with gr.Tab("➕ Register New Truck"):
                gr.HTML(ur.brand_header_html("Register New Truck + Full Inspection"))
                gr.HTML(f"""<div class="card card-tight">
                  {ur.section_header_html("➕", "ONE-SHOT REGISTRATION + INSPECTION")}
                  <div style="color:#94a3b8;font-size:13px;">
                    Register a brand-new truck with its information and <b>two X-ray images</b>
                    (reference + current). The system will: <b>(1)</b> register the truck,
                    <b>(2)</b> create the baseline manifest from the reference image using
                    LocateAnything grounding, <b>(3)</b> run the full inspection against the
                    current image, <b>(4)</b> generate the decision + downloadable PDF report.
                  </div>
                </div>""")
                with gr.Row():
                    with gr.Column():
                        gr.HTML(f"<div class='section-head' style='margin-top:8px;'>"
                                f"<span class='section-head-icon'>🚚</span>TRUCK INFORMATION</div>")
                        nt_plate = gr.Textbox(label="Truck Plate Number",
                                               placeholder="e.g. TRK-7001")
                        nt_driver = gr.Textbox(label="Driver Name",
                                                placeholder="e.g. Ahmed Al-Rashid")
                        nt_origin = gr.Textbox(label="Origin Country",
                                                placeholder="e.g. UAE")
                        nt_dest = gr.Textbox(label="Destination",
                                              placeholder="e.g. SA-Riyadh")
                        nt_cargo = gr.Textbox(label="Declared Cargo Type",
                                               placeholder="e.g. Mixed Goods")
                    with gr.Column():
                        gr.HTML(f"<div class='section-head' style='margin-top:8px;'>"
                                f"<span class='section-head-icon'>📷</span>X-RAY SCANS</div>")
                        with gr.Row():
                            nt_ref_cp = gr.Dropdown(
                                label="Reference Checkpoint",
                                choices=[(v["name"], k) for k, v in CHECKPOINTS.items()],
                                value="GATE-01")
                            nt_cur_cp = gr.Dropdown(
                                label="Current Checkpoint",
                                choices=[(v["name"], k) for k, v in CHECKPOINTS.items()],
                                value="GATE-02")
                        with gr.Row():
                            nt_ref_w = gr.Number(label="Reference Weight (kg)", value=12000)
                            nt_cur_w = gr.Number(label="Current Weight (kg)", value=12000)
                        nt_ref_img = gr.Image(label="📷 Reference X-ray (Baseline)",
                                               type="numpy", height=200)
                        nt_cur_img = gr.Image(label="📷 Current X-ray (Under Inspection)",
                                               type="numpy", height=200)
                nt_run = gr.Button("⚡ Register & Run Full AI Inspection",
                                    variant="primary", size="lg")
                with gr.Accordion("💡 Demo gallery — pick X-rays for quick testing", open=False):
                    gr.HTML("<div style='color:#94a3b8;font-size:12px;'>"
                            "Pick any two images from the dataset.</div>")
                    gr.Gallery(
                        value=[str(p) for p in sorted(TRUCKS_DIR.glob("truck_*.jpg"))[:30]],
                        columns=6, rows=5, height=400,
                        label="Dataset X-ray Samples", show_label=False,
                        allow_preview=True)
                nt_error = gr.HTML(visible=False)
                nt_top = gr.HTML()
                with gr.Row():
                    with gr.Column():
                        gr.HTML('<div class="scan-header"><div><div class="scan-title scan-title-ref">🛡 REFERENCE SCAN</div><div class="scan-sub">Baseline</div></div></div>')
                        nt_ref_out = gr.Image(label="", show_label=False, height=300)
                    with gr.Column():
                        gr.HTML('<div class="scan-header"><div><div class="scan-title scan-title-cur">⚠ CURRENT SCAN</div><div class="scan-sub">Under inspection</div></div></div>')
                        nt_cur_out = gr.Image(label="", show_label=False, height=300)
                gr.HTML("""<div class="legend">
                  <span><span class="legend-dot" style="background:#ef4444;"></span>Missing</span>
                  <span><span class="legend-dot" style="background:#10b981;"></span>Added</span>
                  <span><span class="legend-dot" style="background:#f59e0b;"></span>Quantity Changed</span>
                  <span><span class="legend-dot" style="background:#06b6d4;"></span>Rearranged</span>
                </div>""")
                nt_change_strip = gr.HTML()
                nt_checklist = gr.HTML()
                nt_decision = gr.HTML()
                nt_report = gr.File(label="📄 Download Inspection Report (PDF)")
                nt_run.click(
                    fn=register_new_truck_full,
                    inputs=[nt_plate, nt_driver, nt_origin, nt_dest, nt_cargo,
                            nt_ref_w, nt_cur_w, nt_ref_img, nt_cur_img,
                            nt_ref_cp, nt_cur_cp],
                    outputs=[nt_error, nt_top, nt_ref_out, nt_cur_out,
                             nt_change_strip, nt_checklist, nt_decision,
                             nt_report])

            # ---------- TRUCK LOOKUP ----------
            with gr.Tab("🚚 Truck Lookup"):
                gr.HTML(ur.brand_header_html("Truck Registry & History"))
                with gr.Row():
                    with gr.Column(scale=4):
                        search_box = gr.Textbox(
                            label="Search by plate, driver, or origin",
                            placeholder="TRK-3418 or Ahmed or UAE...")
                    with gr.Column(scale=1):
                        gr.HTML("<div style='height:24px'></div>")
                        search_btn = gr.Button("🔎 Search", variant="primary")
                truck_list_html = gr.HTML(search_trucks_action(""))
                search_btn.click(fn=search_trucks_action,
                                 inputs=search_box, outputs=truck_list_html)
                search_box.submit(fn=search_trucks_action,
                                  inputs=search_box, outputs=truck_list_html)
                gr.HTML("<hr/>")
                with gr.Row():
                    with gr.Column(scale=4):
                        detail_plate = gr.Textbox(
                            label="Get Detailed History for Plate",
                            placeholder="TRK-3418")
                    with gr.Column(scale=1):
                        gr.HTML("<div style='height:24px'></div>")
                        detail_btn = gr.Button("📋 Show Detail", variant="primary")
                truck_detail = gr.HTML()
                detail_btn.click(fn=show_truck_detail,
                                 inputs=detail_plate, outputs=truck_detail)
                detail_plate.submit(fn=show_truck_detail,
                                    inputs=detail_plate, outputs=truck_detail)

            # ---------- CHECKPOINTS ----------
            with gr.Tab("📍 Checkpoints"):
                gr.HTML(ur.brand_header_html("Border Checkpoint Network"))
                cp_html = gr.HTML(render_checkpoints())
                gr.Button("🔄 Refresh", size="sm").click(
                    fn=render_checkpoints, outputs=cp_html)

            # ---------- ALERTS ----------
            with gr.Tab("🚨 Alerts"):
                gr.HTML(ur.brand_header_html("Alerts & Notifications"))
                with gr.Row():
                    ack_filter = gr.Checkbox(label="Show only unacknowledged", value=True)
                    alerts_refresh = gr.Button("🔄 Refresh", size="sm")
                alerts_html = gr.HTML(render_alerts(True))
                alerts_refresh.click(fn=render_alerts,
                                     inputs=ack_filter, outputs=alerts_html)
                ack_filter.change(fn=render_alerts,
                                  inputs=ack_filter, outputs=alerts_html)

            # ---------- REPORTS ----------
            with gr.Tab("📄 Reports"):
                gr.HTML(ur.brand_header_html("Inspection Reports Archive"))
                reports_html = gr.HTML(render_reports())
                gr.Button("🔄 Refresh", size="sm").click(
                    fn=render_reports, outputs=reports_html)
                gr.HTML("<hr/>")
                with gr.Row():
                    with gr.Column(scale=4):
                        report_id_in = gr.Textbox(
                            label="Fetch Report by Plate Number or Inspection ID",
                            placeholder="e.g. TRK-3418  or  626b03b1")
                    with gr.Column(scale=1):
                        gr.HTML("<div style='height:24px'></div>")
                        fetch_btn = gr.Button("📥 Get Report", variant="primary")
                report_file_out = gr.File(label="Downloaded Report")
                report_status = gr.HTML()

                def fetch_with_feedback(rid):
                    path = fetch_report(rid)
                    if path:
                        return path, (f"<div style='color:#34d399;padding:8px;'>"
                                       f"✓ Found report: {Path(path).name}</div>")
                    return None, (f"<div style='color:#f87171;padding:8px;'>"
                                   f"✗ No inspection found for '{rid}'. "
                                   f"Use a plate number (e.g. TRK-3418) or an "
                                   f"8-character Report ID from the table above.</div>")
                fetch_btn.click(fn=fetch_with_feedback, inputs=report_id_in,
                                outputs=[report_file_out, report_status])

            # ---------- ANALYTICS ----------
            with gr.Tab("📈 Analytics"):
                gr.HTML(ur.brand_header_html("Operational Analytics & Insights"))
                analytics_kpis = gr.HTML(render_analytics_kpis())
                with gr.Row():
                    analytics_pie = gr.Plot(value=render_analytics_pie(),
                                             label="Decision Distribution")
                    analytics_bar = gr.Plot(value=render_analytics_bar(),
                                             label="Trucks by Origin Country")
                analytics_extras = gr.HTML(render_analytics_extras())
                gr.Button("🔄 Refresh", size="sm").click(
                    fn=lambda: (render_analytics_kpis(), render_analytics_pie(),
                                render_analytics_bar(), render_analytics_extras()),
                    outputs=[analytics_kpis, analytics_pie,
                             analytics_bar, analytics_extras])

            # ---------- AUDIT LOG ----------
            with gr.Tab("📋 Audit Log"):
                gr.HTML(ur.brand_header_html("System Audit Trail"))
                audit_html = gr.HTML(render_audit())
                gr.Button("🔄 Refresh", size="sm").click(
                    fn=render_audit, outputs=audit_html)

            # ---------- SETTINGS ----------
            with gr.Tab("⚙ Settings"):
                gr.HTML(ur.brand_header_html("System Configuration"))
                settings_panel = gr.HTML(render_settings_panel())
                gr.HTML("<hr/>")
                gr.HTML(f"""<div class="card">
                  {ur.section_header_html("🤖", "LocateAnything Engine Configuration")}
                  <div style="color:#94a3b8;font-size:13px;margin-bottom:12px;">
                    The system is <b>model-agnostic and fully offline</b>:
                    <b>GroundingDINO</b> (default) is an open-vocabulary object detection
                    model from Hugging Face — it accepts natural-language prompts and
                    returns bounding boxes. <b>No API key, no cost, no network calls</b>
                    after the initial model download. The local CV pipeline is the
                    fallback if the model cannot load.
                  </div>
                </div>""")
                with gr.Row():
                    provider_in = gr.Dropdown(
                        label="Detection Backend",
                        choices=["grounding_dino", "local_cv"],
                        value=LOCATOR_STATE["provider"])
                    api_key_in = gr.Textbox(
                        label="API Key (not required for the chosen backends)",
                        placeholder="—",
                        type="password",
                        value="",
                        interactive=False)
                save_settings_btn = gr.Button("💾 Update Engine", variant="primary")
                settings_result = gr.HTML()
                save_settings_btn.click(
                    fn=update_settings,
                    inputs=[provider_in, api_key_in],
                    outputs=settings_result).then(
                    fn=render_settings_panel, outputs=settings_panel)

        gr.HTML(f"""<div style="text-align:center;padding:16px;color:#475569;font-size:11px;">
          {SYSTEM_NAME} · v{SYSTEM_VERSION} · {ORGANIZATION} · PoC for Director & Board Review
        </div>""")
    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=os.environ.get("GRADIO_SHARE", "false").lower() == "true",
        show_error=True)
