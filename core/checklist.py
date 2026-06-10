"""
Checklist Engine
----------------
Takes a baseline manifest + current manifest and produces a row-by-row
validation table identical to what the operator sees on screen and what
gets printed on the inspection report.

Each row has:
  - product name + ID
  - expected quantity   (from baseline)
  - detected (reference) quantity
  - detected (current)  quantity
  - result label  (PRESENT, MISSING, QUANTITY CHANGED, NEW)
  - change description (e.g. "-30 crates (25%)")
"""
from typing import List, Dict
from .detection import Manifest


RESULT_LABELS = {
    "PRESENT":         {"color": "#10b981", "icon": "✅"},
    "MISSING":         {"color": "#ef4444", "icon": "❌"},
    "QUANTITY_CHANGED":{"color": "#f59e0b", "icon": "⚠"},
    "NEW":             {"color": "#3b82f6", "icon": "➕"},
    "REARRANGED":      {"color": "#a78bfa", "icon": "↔"},
}


def build_checklist(ref_manifest: Manifest, cur_manifest: Manifest) -> List[Dict]:
    """
    Build a full checklist row per product across both manifests.
    """
    ref_zones = {z.product_id: z for z in ref_manifest.zones}
    cur_zones = {z.product_id: z for z in cur_manifest.zones}
    all_pids = list(ref_zones.keys()) + [pid for pid in cur_zones if pid not in ref_zones]

    rows = []
    for idx, pid in enumerate(all_pids, start=1):
        zr = ref_zones.get(pid)
        zc = cur_zones.get(pid)

        if zr and zc:
            # In both scans
            if zr.quantity == zc.quantity:
                result = "PRESENT"
                change_desc = "—"
            else:
                result = "QUANTITY_CHANGED"
                delta = zc.quantity - zr.quantity
                pct = (abs(delta) / max(zr.quantity, 1)) * 100
                change_desc = f"{'+' if delta > 0 else ''}{delta} {zr.unit} ({pct:.0f}%)"
        elif zr and not zc:
            # In ref but not current → missing
            result = "MISSING"
            change_desc = f"-{zr.quantity} {zr.unit} (100%)"
        else:
            # In current but not ref → new
            result = "NEW"
            change_desc = f"+{zc.quantity} {zc.unit} (NEW)"

        rows.append({
            "idx": idx,
            "product_id": pid,
            "product_name": (zr.product_name if zr else zc.product_name),
            "unit": (zr.unit if zr else zc.unit),
            "expected_qty": (zr.quantity if zr else 0),
            "ref_qty": (zr.quantity if zr else 0),
            "cur_qty": (zc.quantity if zc else 0),
            "result": result,
            "change": change_desc,
        })
    return rows


def checklist_summary(rows: List[Dict]) -> Dict:
    """Aggregate counts for KPI cards."""
    summary = {
        "total":           len(rows),
        "present":         sum(1 for r in rows if r["result"] == "PRESENT"),
        "missing":         sum(1 for r in rows if r["result"] == "MISSING"),
        "quantity_changed":sum(1 for r in rows if r["result"] == "QUANTITY_CHANGED"),
        "new":             sum(1 for r in rows if r["result"] == "NEW"),
    }
    # Partial credit for quantity-changed rows so the dashboard does not
    # collapse to 0% when baseline products are still detected.
    partial = summary["present"] + (0.7 * summary["quantity_changed"])
    summary["match_pct"] = round(
        (partial / summary["total"] * 100) if summary["total"] else 100, 1
    )
    return summary
