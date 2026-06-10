"""
Gradio UI Rendering Helpers
---------------------------
Functions that build the HTML fragments used throughout the Gradio app.
Keeping HTML generation here keeps the main app.py readable.
"""
from datetime import datetime
from core.config import STATUS_LABELS, CHECKPOINTS, PRODUCT_CATALOG


# ============================================================
# BRAND HEADER (top of every tab)
# ============================================================
def brand_header_html(subtitle="Intelligent Cargo Inspection & Threat Detection"):
    return f"""
    <div class="brand-bar">
      <div>
        <h1 class="brand-title">AI X-ray Truck Inspection System</h1>
        <p class="brand-sub">{subtitle}</p>
      </div>
      <div class="brand-right">
        <div style="text-align:right">
          <div style="font-size:11px;color:#64748b">Operator</div>
          <div class="brand-operator-name">Border Control</div>
        </div>
        <div class="avatar">👤</div>
      </div>
    </div>
    """


# ============================================================
# KPI TILES
# ============================================================
def kpi_tile_html(icon, color, value, label, sub=""):
    return f"""
    <div class="kpi">
      <div class="kpi-icon {color}">{icon}</div>
      <div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
        {f'<div class="kpi-sub">{sub}</div>' if sub else ''}
      </div>
    </div>
    """


def kpi_row_html(kpis):
    cells = "".join(f"<div>{kpi_tile_html(**k)}</div>" for k in kpis)
    return f"""<div class="kpi-row">{cells}</div>"""


# ============================================================
# STATUS PILLS / TAGS
# ============================================================
def status_pill_html(decision):
    d = decision.upper()
    if d == "PASS":    return '<span class="pill pass">🟢 PASS</span>'
    if d == "WARNING": return '<span class="pill warning">🟡 WARNING</span>'
    if d == "FAIL":    return '<span class="pill fail">🔴 FAIL</span>'
    return f'<span class="pill info">{decision}</span>'


def result_tag_html(result):
    r = result.upper().replace(" ", "_")
    if r == "PRESENT":          return '<span class="tag-present">PRESENT</span>'
    if r == "MISSING":          return '<span class="tag-missing">MISSING</span>'
    if r == "QUANTITY_CHANGED": return '<span class="tag-qty">QUANTITY CHANGED</span>'
    if r == "NEW":              return '<span class="tag-new">NEW</span>'
    return result


# ============================================================
# SECTION HEADER
# ============================================================
def section_header_html(icon, title, extra=""):
    return f"""
    <div class="section-head">
      <span class="section-head-icon">{icon}</span>{title}
      <span style="flex:1"></span>{extra}
    </div>
    """


# ============================================================
# CHECKLIST TABLE (mirrors the mockup)
# ============================================================
def checklist_table_html(rows):
    body = ""
    for i, r in enumerate(rows):
        bg = "rgba(15,23,42,0.3)" if i % 2 else "transparent"
        body += f"""
        <tr style="background:{bg};border-bottom:1px solid rgba(148,163,184,0.06);">
          <td>{r['idx']}</td>
          <td><span style="color:#3b82f6;">▸</span> {r['product_name']}</td>
          <td>{r['expected_qty']} {r['unit']}</td>
          <td>{r['ref_qty']} {r['unit']}</td>
          <td>{r['cur_qty']} {r['unit']}</td>
          <td>{result_tag_html(r['result'])}</td>
          <td style="color:#94a3b8;">{r['change']}</td>
        </tr>
        """
    return f"""
    <div class="checklist-wrap">
      <table class="checklist">
        <thead>
          <tr>
            <th>#</th><th>Product</th><th>Expected Qty</th><th>Detected Qty (Ref)</th>
            <th>Detected Qty (Current)</th><th>Result</th><th>Change</th>
          </tr>
        </thead>
        <tbody>{body}</tbody>
      </table>
    </div>
    """


# ============================================================
# DECISION BANNER
# ============================================================
def decision_banner_html(decision, subtitle=""):
    cls = decision.lower()
    icon = STATUS_LABELS[decision]["icon"]
    return f"""
    <div class="decision-banner {cls}">
      <div class="decision-text {cls}">{icon} {decision}</div>
      {f'<div class="decision-sub">{subtitle}</div>' if subtitle else ''}
    </div>
    """


# ============================================================
# ALERTS LIST
# ============================================================
def alert_item_html(alert):
    sev = alert["severity"].lower()
    sev_cls = "info" if sev == "info" else sev
    ts = alert["timestamp"][:19].replace("T", " ")
    icon = {"HIGH": "🚨", "MEDIUM": "⚠", "LOW": "ℹ", "INFO": "✓"}.get(
        alert["severity"].upper(), "•")
    title = alert["alert_type"].replace("_", " ").title()
    return f"""
    <div class="alert-item {sev_cls}">
      <div class="alert-icon">{icon}</div>
      <div class="alert-body">
        <div class="alert-title">{title} – {alert['plate_number']}</div>
        <div class="alert-msg">{alert['message']}</div>
        <div class="alert-time">{ts}</div>
      </div>
    </div>
    """


def alerts_list_html(alerts):
    if not alerts:
        return ('<div style="padding:24px;text-align:center;color:#64748b;">'
                '✓ No active alerts</div>')
    return "".join(alert_item_html(a) for a in alerts)


# ============================================================
# TRUCK ID / SUMMARY HEADER (top of comparison screen)
# ============================================================
def truck_summary_header_html(plate, checkpoint_id, prev_checkpoint_id,
                              prev_time_rel, decision):
    cp_name = CHECKPOINTS.get(checkpoint_id, {}).get("name", checkpoint_id)
    prev_name = CHECKPOINTS.get(prev_checkpoint_id, {}).get("name",
                                                              prev_checkpoint_id)
    return f"""
    <div class="card card-tight">
      <div class="truck-row">
        <div class="truck-id-card">
          <div class="truck-icon">🚚</div>
          <div>
            <div class="truck-id-label">Truck Plate ID (Primary ID)</div>
            <div class="truck-id-value">{plate}</div>
          </div>
        </div>
        <div>
          <div class="truck-id-label">Checkpoint</div>
          <div class="truck-meta-value">{cp_name}</div>
        </div>
        <div>
          <div class="truck-id-label">Previous Checkpoint</div>
          <div class="truck-meta-value">{prev_name}</div>
          <div style="color:#94a3b8;font-size:11px;">{prev_time_rel}</div>
        </div>
        <div>
          <div class="truck-id-label">Status</div>
          <div style="margin-top:4px;">{status_pill_html(decision)}</div>
        </div>
      </div>
    </div>
    """


# ============================================================
# CHANGE DETECTION SUMMARY STRIP
# ============================================================
def change_summary_strip_html(missing, qty_changed, rearranged):
    return f"""
    <div class="card card-tight">
      <div class="change-row">
        <div class="section-head" style="margin:0;">
          <span class="section-head-icon">🧠</span>CHANGE DETECTION SUMMARY
        </div>
        <div class="change-cell">
          <div class="kpi-icon red">{missing}</div>
          <div>
            <div class="change-title">Missing items</div>
            <div class="change-sub">Items not detected in current scan</div>
          </div>
        </div>
        <div class="change-cell">
          <div class="kpi-icon orange">{qty_changed}</div>
          <div>
            <div class="change-title">Quantity changed</div>
            <div class="change-sub">Detected quantity differs from reference</div>
          </div>
        </div>
        <div class="change-cell">
          <div class="kpi-icon purple">{rearranged}</div>
          <div>
            <div class="change-title">Arrangement changed</div>
            <div class="change-sub">Cargo moved or rearranged</div>
          </div>
        </div>
      </div>
    </div>
    """


# ============================================================
# MANIFEST PREVIEW (after baseline creation)
# ============================================================
def manifest_preview_html(manifest):
    rows = ""
    for z in manifest.zones:
        p = PRODUCT_CATALOG.get(z.product_id, {})
        rows += f"""
        <tr>
          <td>{p.get('icon','📦')}  {z.product_name}</td>
          <td><b>{z.quantity}</b> {z.unit}</td>
          <td>{int(z.confidence*100)}%</td>
          <td>({z.bbox[0]}, {z.bbox[1]}, {z.bbox[2]}×{z.bbox[3]})</td>
        </tr>
        """
    return f"""
    <div class="manifest-preview">
      <table class="manifest-tbl">
        <thead>
          <tr><th>Product</th><th>Quantity</th><th>Confidence</th><th>Location (x,y,w×h)</th></tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
      <div class="manifest-summary">
        ✓ Baseline created for <b>{manifest.truck_plate}</b> ·
        {len(manifest.zones)} cargo zones · {manifest.total_items} total items ·
        Weight: {manifest.weight_kg:,.0f} kg
      </div>
    </div>
    """


# ============================================================
# RECENT INSPECTIONS TABLE
# ============================================================
def recent_inspections_html(rows):
    if not rows:
        return ('<div style="padding:24px;text-align:center;color:#64748b;">'
                'No inspections yet — start one via Scan Monitor.</div>')
    body = ""
    for r in rows:
        issues = r["missing_count"] + r["added_count"] + r["changed_count"]
        if issues:
            issues_html = f"<span style='color:#f87171;'>{issues} issues</span>"
        else:
            issues_html = "<span style='color:#34d399;'>None</span>"
        cp_name = CHECKPOINTS.get(r["checkpoint_id"], {}).get(
            "name", r["checkpoint_id"]).split(" - ")[0]
        ts = r["timestamp"][:16].replace("T", " ")
        body += f"""
        <tr>
          <td><b>{r['plate_number']}</b></td>
          <td>{cp_name}</td>
          <td>{ts}</td>
          <td>{int(r['match_ratio']*100)}%</td>
          <td>{issues_html}</td>
          <td>{status_pill_html(r['decision'])}</td>
        </tr>
        """
    return f"""
    <table class="recent-tbl">
      <thead>
        <tr><th>Plate</th><th>Checkpoint</th><th>Time</th><th>Match</th>
            <th>Issues</th><th>Decision</th></tr>
      </thead>
      <tbody>{body}</tbody>
    </table>
    """


# ============================================================
# TRUCK ROSTER (Truck Lookup tab)
# ============================================================
def truck_roster_html(trucks):
    if not trucks:
        return ('<div style="padding:24px;text-align:center;color:#64748b;">'
                'No trucks registered yet.</div>')
    body = ""
    for t in trucks:
        body += f"""
        <tr>
          <td><b>{t['plate_number']}</b></td>
          <td>{t.get('driver_name') or '—'}</td>
          <td>{t.get('origin_country') or '—'}</td>
          <td>{t.get('destination') or '—'}</td>
          <td>{t.get('cargo_type') or '—'}</td>
          <td>{t['total_scans']}</td>
          <td>{t['first_registered'][:10]}</td>
        </tr>
        """
    return f"""
    <table class="recent-tbl">
      <thead>
        <tr><th>Plate</th><th>Driver</th><th>Origin</th><th>Destination</th>
            <th>Cargo Type</th><th>Scans</th><th>Registered</th></tr>
      </thead>
      <tbody>{body}</tbody>
    </table>
    """


# ============================================================
# AUDIT LOG TABLE
# ============================================================
def audit_log_html(rows):
    if not rows:
        return '<div style="padding:24px;color:#64748b;">No audit entries.</div>'
    body = ""
    for r in rows:
        ts = r["timestamp"][:19].replace("T", " ")
        body += f"""
        <tr>
          <td style="color:#64748b;font-family:monospace;font-size:11px;">{ts}</td>
          <td><b>{r['actor']}</b></td>
          <td><span class="audit-action">{r['action']}</span></td>
          <td>{r.get('entity') or '—'}</td>
          <td style="color:#94a3b8;font-size:12px;">{r.get('details') or '—'}</td>
        </tr>
        """
    return f"""
    <table class="recent-tbl">
      <thead>
        <tr><th>Timestamp (UTC)</th><th>Actor</th><th>Action</th>
            <th>Entity</th><th>Details</th></tr>
      </thead>
      <tbody>{body}</tbody>
    </table>
    """


# ============================================================
# CHECKPOINTS GRID
# ============================================================
def checkpoints_grid_html(stats_by_cp):
    """Render the 5 checkpoints as cards."""
    counts = {row["checkpoint_id"]: 0 for row in stats_by_cp}
    for row in stats_by_cp:
        counts[row["checkpoint_id"]] = counts.get(row["checkpoint_id"], 0) + row["c"]

    cards = ""
    for cp_id, cp in CHECKPOINTS.items():
        c = counts.get(cp_id, 0)
        status_dot = ("🟢" if cp["active"] else "🔴")
        cards += f"""
        <div class="cp-card">
          <div class="cp-header">
            <span class="cp-dot">{status_dot}</span>
            <div>
              <div class="cp-id">{cp_id}</div>
              <div class="cp-name">{cp['name']}</div>
            </div>
          </div>
          <div class="cp-location">📍 {cp['location']}</div>
          <div class="cp-stats">
            <div class="cp-stat"><div class="cp-stat-v">{c}</div>
              <div class="cp-stat-l">Inspections</div></div>
            <div class="cp-stat"><div class="cp-stat-v">{cp['country']}</div>
              <div class="cp-stat-l">Country Pair</div></div>
            <div class="cp-stat"><div class="cp-stat-v">{('Online' if cp['active'] else 'Offline')}</div>
              <div class="cp-stat-l">Status</div></div>
          </div>
        </div>
        """
    return f"""<div class="cp-grid">{cards}</div>"""


# ============================================================
# TIME FORMATTING
# ============================================================
def fmt_time(iso_str, with_date=True):
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", ""))
        return dt.strftime("%Y-%m-%d %H:%M") if with_date else dt.strftime("%H:%M:%S")
    except Exception:
        return iso_str[:19]


def relative_time(iso_str):
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", ""))
        delta = datetime.utcnow() - dt
        if delta.days > 0:
            return f"{delta.days}d ago"
        h = delta.seconds // 3600
        if h:
            return f"{h}h ago"
        m = (delta.seconds % 3600) // 60
        return f"{m}m ago" if m else "Just now"
    except Exception:
        return "—"


# ============================================================
# LOCATEANYTHING GROUNDING DISPLAY
# ============================================================
def locate_results_html(locate_results, title="LOCATEANYTHING GROUNDING — DETECTED CARGO"):
    """Render LocateEngine results as a card with one row per prompt."""
    if not locate_results:
        return ""
    rows = ""
    for r in locate_results:
        n = len(r.bboxes) if hasattr(r, "bboxes") else 0
        prompt = r.prompt if hasattr(r, "prompt") else r.get("prompt", "")
        target = r.target if hasattr(r, "target") else r.get("target", "")
        conf = r.confidence if hasattr(r, "confidence") else r.get("confidence", 0)
        source = r.source if hasattr(r, "source") else r.get("source", "local_cv")
        status_color = "#34d399" if n > 0 else "#64748b"
        status_label = f"{n} hit{'s' if n != 1 else ''}" if n > 0 else "no match"
        rows += f"""
        <tr>
          <td><code style='color:#60a5fa;font-size:12px;'>{prompt}</code></td>
          <td style='color:#cbd5e1;'>{target}</td>
          <td><span style='color:{status_color};font-weight:600;'>{status_label}</span></td>
          <td style='color:#94a3b8;font-size:11px;'>{conf:.2f}</td>
          <td style='color:#64748b;font-size:11px;'>{source}</td>
        </tr>"""
    return f"""
    <div class="card" style="margin-top:14px;">
      {section_header_html("🎯", title)}
      <div style="color:#94a3b8;font-size:12px;margin-bottom:10px;">
        Natural-language grounding prompts issued against the X-ray scan.
        Each prompt asks the engine to locate a specific cargo category.
      </div>
      <table class="recent-tbl">
        <thead>
          <tr><th>Prompt</th><th>Target</th><th>Result</th><th>Confidence</th><th>Backend</th></tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """


def locate_changes_html(change_grounding):
    """Render change-detection grounding (missing/added/compare prompts)."""
    if not change_grounding:
        return ""
    rows = ""
    for r in change_grounding:
        n = len(r.bboxes) if hasattr(r, "bboxes") else 0
        prompt = r.prompt if hasattr(r, "prompt") else r.get("prompt", "")
        target = r.target if hasattr(r, "target") else r.get("target", "")
        pids = r.product_ids if hasattr(r, "product_ids") else r.get("product_ids", [])
        product_str = ", ".join(pids[:5]) if pids else "—"
        status_color = "#34d399" if n > 0 else "#64748b"
        rows += f"""
        <tr>
          <td><code style='color:#a78bfa;font-size:12px;'>{prompt}</code></td>
          <td style='color:#cbd5e1;'>{target}</td>
          <td><span style='color:{status_color};font-weight:600;'>{n} bbox{'es' if n != 1 else ''}</span></td>
          <td style='color:#94a3b8;font-size:11px;'>{product_str}</td>
        </tr>"""
    return f"""
    <div class="card" style="margin-top:14px;">
      {section_header_html("🔄", "CHANGE-DETECTION GROUNDING (REF vs CURRENT)")}
      <div style="color:#94a3b8;font-size:12px;margin-bottom:10px;">
        Grounding prompts that operate on both scans to highlight differences.
      </div>
      <table class="recent-tbl">
        <thead>
          <tr><th>Prompt</th><th>Target</th><th>Bboxes</th><th>Affected Products</th></tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """
