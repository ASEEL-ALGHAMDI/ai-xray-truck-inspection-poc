"""
Alert Engine
-------------
Converts inspection results into operational alerts that get pushed into
the Alerts table for the operations team.
"""
import uuid
from typing import List, Dict
from .database import create_alert


# ============================================================
# ALERT TYPES & SEVERITY MAPPING
# ============================================================
ALERT_TYPES = {
    "MISSING_CARGO":      {"severity": "HIGH",   "icon": "❌"},
    "ADDED_CARGO":        {"severity": "HIGH",   "icon": "➕"},
    "QUANTITY_CHANGED":   {"severity": "MEDIUM", "icon": "⚠"},
    "REARRANGED":         {"severity": "LOW",    "icon": "↔"},
    "WEIGHT_MISMATCH":    {"severity": "HIGH",   "icon": "⚖"},
    "BASELINE_CREATED":   {"severity": "INFO",   "icon": "ℹ"},
    "INSPECTION_PASSED":  {"severity": "INFO",   "icon": "✓"},
    "PLATE_VERIFIED":     {"severity": "INFO",   "icon": "🚚"},
}


def emit_inspection_alerts(inspection_id: str, plate: str,
                           result: Dict) -> List[str]:
    """
    Generate and persist all alerts arising from an inspection result.
    Returns the list of created alert_ids.
    """
    created = []

    # Missing cargo
    for m in result["missing"]:
        aid = str(uuid.uuid4())
        msg = (f"Missing item detected: {m['product_name']} "
               f"({m['quantity']} {m['unit']}) not found in current scan")
        create_alert(aid, inspection_id, plate,
                     ALERT_TYPES["MISSING_CARGO"]["severity"],
                     "MISSING_CARGO", msg)
        created.append(aid)

    # Added cargo
    for a in result["added"]:
        aid = str(uuid.uuid4())
        msg = (f"New unauthorized cargo detected: {a['product_name']} "
               f"({a['quantity']} {a['unit']}) not in baseline manifest")
        create_alert(aid, inspection_id, plate,
                     ALERT_TYPES["ADDED_CARGO"]["severity"],
                     "ADDED_CARGO", msg)
        created.append(aid)

    # Quantity changes
    for c in result["changed_qty"]:
        aid = str(uuid.uuid4())
        sign = "+" if c["delta"] > 0 else ""
        msg = (f"{c['product_name']} quantity changed: "
               f"{c['ref_qty']} → {c['cur_qty']} {c['unit']} "
               f"({sign}{c['delta']}, {c['pct_change']}%)")
        sev = ("HIGH" if abs(c["pct_change"]) > 25
               else "MEDIUM" if abs(c["pct_change"]) > 10 else "LOW")
        create_alert(aid, inspection_id, plate, sev,
                     "QUANTITY_CHANGED", msg)
        created.append(aid)

    # Rearrangement
    if result["rearranged_count"] > 0:
        aid = str(uuid.uuid4())
        msg = (f"Cargo arrangement changed: {result['rearranged_count']} zones "
               f"with significant movement detected")
        create_alert(aid, inspection_id, plate,
                     ALERT_TYPES["REARRANGED"]["severity"],
                     "REARRANGED", msg)
        created.append(aid)

    # Weight mismatch
    if not result["weight_ok"]:
        aid = str(uuid.uuid4())
        msg = (f"Weight differs from baseline by {result['weight_diff_pct']:+.1f}% "
               f"(exceeds tolerance)")
        create_alert(aid, inspection_id, plate,
                     ALERT_TYPES["WEIGHT_MISMATCH"]["severity"],
                     "WEIGHT_MISMATCH", msg)
        created.append(aid)

    # Plate verification info alert (always)
    aid = str(uuid.uuid4())
    create_alert(aid, inspection_id, plate,
                 ALERT_TYPES["PLATE_VERIFIED"]["severity"],
                 "PLATE_VERIFIED",
                 f"Truck matched by plate ID across checkpoints – {plate}")
    created.append(aid)

    # Clean inspection
    if result["decision"] == "PASS":
        aid = str(uuid.uuid4())
        create_alert(aid, inspection_id, plate,
                     ALERT_TYPES["INSPECTION_PASSED"]["severity"],
                     "INSPECTION_PASSED",
                     f"Inspection passed: all checklist items verified")
        created.append(aid)

    return created
