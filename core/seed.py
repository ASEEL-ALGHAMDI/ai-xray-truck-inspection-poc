"""
Seed Data Generator
-------------------
Populates the database with a realistic set of demo trucks, baseline scans,
and a handful of completed inspections — so the system is "alive" the moment
you open it for the first time.

CRITICAL FIX: manifests are now built from CURATED templates that match each
truck's declared cargo type. We do NOT run an automatic detector on the demo
images, because the result would not match the declared cargo (an Electronics
truck X-ray would otherwise be labeled with random food/textile products,
which damages the demo narrative).

Live scans entered through the UI use the real GroundingDINO engine.
"""
import random
import uuid
import json
import shutil
from pathlib import Path
from datetime import datetime, timedelta
import cv2

from .config import (TRUCKS_DIR, REFERENCE_DIR, CURRENT_DIR, CHECKPOINTS,
                     PRODUCT_CATALOG)
from .database import (init_db, upsert_truck, save_scan,
                       get_dashboard_stats, log_action, get_conn)
from .detection import (CargoDetector, ChangeDetector, InspectionEngine,
                        Manifest, CargoZone)
from .alerts import emit_inspection_alerts


# ============================================================
# DEMO TRUCK ROSTER
# ============================================================
DEMO_TRUCKS = [
    # (plate, driver, origin, destination, cargo_hint)
    ("TRK-3418", "Ahmed Al-Rashid",   "UAE",     "SA-Riyadh",      "Electronics"),
    ("TRK-9001", "Mohammed Hassan",   "Bahrain", "SA-Dammam",      "Electronics"),
    ("TRK-8501", "Yusuf Karim",       "Qatar",   "SA-Riyadh",      "Textiles"),
    ("TRK-4178", "Khalid Saeed",      "Oman",    "SA-Jeddah",      "Beverages"),
    ("TRK-2734", "Faisal Al-Omari",   "Jordan",  "SA-Tabuk",       "Food"),
    ("TRK-6620", "Tariq Mansour",     "Kuwait",  "SA-Dammam",      "Industrial"),
    ("TRK-7755", "Hassan Mahmoud",    "UAE",     "SA-Mecca",       "Construction"),
    ("TRK-1192", "Omar Al-Khalifa",   "Bahrain", "SA-Medina",      "Pharmaceuticals"),
    ("TRK-5503", "Salim Al-Harbi",    "Yemen",   "SA-Jeddah",      "Auto Parts"),
    ("TRK-8847", "Walid Faris",       "Qatar",   "SA-Riyadh",      "General Cargo"),
]


# ============================================================
# REALISTIC CARGO TEMPLATES BY DECLARED TYPE
# Each entry → list of (product_id, quantity, unit)
# ============================================================
CARGO_TEMPLATES = {
    "Electronics":     [("P005", 28, "units"),  ("P008", 45, "boxes"),
                        ("P017", 12, "boxes")],
    "Textiles":        [("P009", 80, "rolls"),  ("P010", 120, "boxes"),
                        ("P008", 35, "boxes")],
    "Beverages":       [("P003", 240, "packs"), ("P004", 180, "packs"),
                        ("P013", 90, "boxes")],
    "Food":            [("P011", 65, "crates"), ("P012", 80, "crates"),
                        ("P013", 110, "boxes"), ("P001", 40, "bags")],
    "Industrial":      [("P022", 8, "units"),   ("P007", 14, "units"),
                        ("P021", 35, "units"),  ("P014", 18, "drums")],
    "Construction":    [("P018", 24, "pallets"),("P021", 60, "units"),
                        ("P022", 6, "units")],
    "Pharmaceuticals": [("P019", 95, "boxes"),  ("P008", 70, "boxes"),
                        ("P020", 30, "rolls")],
    "Auto Parts":      [("P017", 85, "boxes"),  ("P007", 18, "units"),
                        ("P022", 4, "units")],
    "Mixed Goods":     [("P008", 60, "boxes"),  ("P011", 28, "crates"),
                        ("P001", 45, "bags"),   ("P003", 80, "packs"),
                        ("P010", 35, "boxes")],
    "General Cargo":   [("P008", 95, "boxes"),  ("P011", 30, "crates"),
                        ("P022", 4, "units"),   ("P017", 20, "boxes")],
}


# Category-matched reference images. The previous seed used a shuffled image
# pool, which could assign an electronics X-ray to a food/mixed-goods manifest.
# That made the UI look polished but the AI checklist looked wrong.
DEMO_IMAGE_BY_CARGO = {
    "Electronics": "truck_045.jpg",
    "Textiles": "truck_074.jpg",
    "Beverages": "truck_057.jpg",
    "Food": "truck_100.jpg",
    "Industrial": "truck_200.jpg",
    "Construction": "truck_194.jpg",
    "Pharmaceuticals": "truck_130.jpg",
    "Auto Parts": "truck_153.jpg",
    "Mixed Goods": "truck_107.jpg",
    "General Cargo": "truck_110.jpg",
}




def normalize_cargo_template(cargo_type: str) -> str:
    """Map free-text declared cargo into one of the curated demo templates."""
    text = (cargo_type or '').strip().lower()
    if not text:
        return 'Mixed Goods'
    if any(k in text for k in ['vegetable', 'fruit', 'produce', 'food']):
        return 'Food'
    if any(k in text for k in ['electronic', 'appliance', 'tv']):
        return 'Electronics'
    if any(k in text for k in ['textile', 'fabric', 'cloth', 'garment']):
        return 'Textiles'
    if any(k in text for k in ['beverage', 'water', 'drink']):
        return 'Beverages'
    if any(k in text for k in ['industrial', 'machine', 'equipment']):
        return 'Industrial'
    if any(k in text for k in ['construction', 'brick', 'cement']):
        return 'Construction'
    if any(k in text for k in ['pharma', 'medical', 'drug', 'medicine']):
        return 'Pharmaceuticals'
    if any(k in text for k in ['auto', 'spare', 'part']):
        return 'Auto Parts'
    if any(k in text for k in ['general cargo', 'general']):
        return 'General Cargo'
    if any(k in text for k in ['mixed', 'misc']):
        return 'Mixed Goods'
    return cargo_type if cargo_type in CARGO_TEMPLATES else 'Mixed Goods'


def build_manifest_from_declared_cargo(plate: str, cargo_type: str,
                                       weight_kg: float, img_bgr) -> Manifest:
    """Public helper used by the UI for cargo-hinted baseline creation."""
    normalized = normalize_cargo_template(cargo_type)
    return _build_manifest_from_template(plate, normalized, weight_kg, img_bgr)

def _build_manifest_from_template(plate: str, cargo_type: str, weight_kg: float,
                                   img_bgr) -> Manifest:
    """
    Build a curated Manifest matching the declared cargo type.
    Bounding boxes are spread across the cargo area of the truck image.
    """
    template = CARGO_TEMPLATES.get(cargo_type, CARGO_TEMPLATES["Mixed Goods"])

    # Detect cargo area once (so bboxes land inside the cargo container)
    det = CargoDetector()
    cargo_box = det.detect_cargo_area(img_bgr)
    cx, cy, cw, ch = cargo_box

    # Distribute zones in a grid inside the cargo area
    n = len(template)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    bw = max(40, cw // cols)
    bh = max(40, ch // rows)

    zones = []
    for i, (pid, qty, unit) in enumerate(template):
        r, c = divmod(i, cols)
        x = cx + c * bw + 5
        y = cy + r * bh + 5
        w = bw - 10
        h = bh - 10
        zones.append(CargoZone(
            zone_id=f"Z{i+1:02d}", product_id=pid,
            product_name=PRODUCT_CATALOG.get(pid, {}).get("name", pid),
            bbox=(x, y, w, h), quantity=qty, unit=unit,
            confidence=0.88, features={"source": "curated_template"},
        ))

    return Manifest(
        truck_plate=plate, zones=zones,
        total_items=sum(z.quantity for z in zones),
        weight_kg=weight_kg, cargo_area_bbox=cargo_box,
    )


# ============================================================
# SEED FUNCTION
# ============================================================
def seed_demo_data(force: bool = False):
    """Initialize DB and populate with demo trucks (idempotent)."""
    init_db()

    if get_dashboard_stats()["total_trucks"] > 0 and not force:
        return

    change_engine = ChangeDetector()

    truck_imgs = sorted(TRUCKS_DIR.glob("truck_*.jpg"))
    if len(truck_imgs) < 10:
        raise RuntimeError(
            f"Not enough truck images in {TRUCKS_DIR} "
            f"(need 10, found {len(truck_imgs)})"
        )

    random.seed(42)
    img_pool = truck_imgs.copy()
    random.shuffle(img_pool)
    base_time = datetime.utcnow() - timedelta(days=7)

    for i, (plate, driver, origin, dest, cargo) in enumerate(DEMO_TRUCKS):
        upsert_truck(plate, driver, origin, dest, cargo)
        log_action("SYSTEM", "TRUCK_REGISTERED", "truck", plate,
                   f"Registered truck {plate} from {origin}")

        # Baseline scan — choose an image that visually matches the manifest.
        preferred = DEMO_IMAGE_BY_CARGO.get(cargo)
        ref_img_src = (TRUCKS_DIR / preferred) if preferred else img_pool[i % len(img_pool)]
        if not ref_img_src.exists():
            ref_img_src = img_pool[i % len(img_pool)]
        ref_img_dst = REFERENCE_DIR / f"{plate}_baseline.jpg"
        shutil.copy(ref_img_src, ref_img_dst)

        weight_kg = random.uniform(5000, 18000)
        ref_img = cv2.imread(str(ref_img_dst))
        ref_manifest = _build_manifest_from_template(
            plate, cargo, weight_kg, ref_img)
        ref_scan_id = str(uuid.uuid4())
        ref_ts = base_time + timedelta(hours=i * 6)

        with get_conn() as conn:
            conn.execute("""
                INSERT INTO scans (scan_id, plate_number, checkpoint_id, scan_type,
                    weight_kg, image_path, manifest_json, operator, timestamp, is_baseline)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """, (ref_scan_id, plate, "GATE-01", "REFERENCE",
                  weight_kg, str(ref_img_dst),
                  json.dumps(ref_manifest.to_dict()),
                  "Officer Al-Mutairi", ref_ts.isoformat()))
            conn.execute("UPDATE trucks SET total_scans = total_scans + 1 "
                          "WHERE plate_number = ?", (plate,))

        if i >= 8:
            continue

        # Scenario for realistic PASS/WARN/FAIL mix:
        #   i % 3 == 0 → identical image + same manifest → PASS
        #   i % 3 == 1 → identical image + small qty drift → PASS / WARN
        #   i % 3 == 2 → different image → realistic FAIL with missing/added items
        if i % 3 == 0:
            cur_img_src = ref_img_src
            cur_weight = weight_kg * random.uniform(0.99, 1.01)
            cur_manifest = _clone_manifest(ref_manifest, plate, cur_weight)
        elif i % 3 == 1:
            cur_img_src = ref_img_src
            cur_weight = weight_kg * random.uniform(0.96, 1.04)
            cur_manifest = _drift_manifest(ref_manifest, plate, cur_weight,
                                            drift_pct=0.10)
        else:
            cur_img_src = img_pool[(i + 5) % len(img_pool)]
            cur_weight = weight_kg * random.uniform(0.85, 1.15)
            cur_manifest = _mutate_manifest(ref_manifest, plate, cur_weight)

        cur_img_dst = CURRENT_DIR / f"{plate}_current.jpg"
        shutil.copy(cur_img_src, cur_img_dst)
        cur_img = cv2.imread(str(cur_img_dst))
        cur_scan_id = str(uuid.uuid4())
        cur_ts = ref_ts + timedelta(hours=random.randint(3, 24))

        with get_conn() as conn:
            conn.execute("""
                INSERT INTO scans (scan_id, plate_number, checkpoint_id, scan_type,
                    weight_kg, image_path, manifest_json, operator, timestamp, is_baseline)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """, (cur_scan_id, plate,
                  random.choice(["GATE-02", "GATE-03", "GATE-05"]),
                  "CURRENT", cur_weight, str(cur_img_dst),
                  json.dumps(cur_manifest.to_dict()),
                  "Officer Al-Dosari", cur_ts.isoformat()))
            conn.execute("UPDATE trucks SET total_scans = total_scans + 1 "
                          "WHERE plate_number = ?", (plate,))

        ssim_score, change_boxes = change_engine.detect_changes(
            ref_img, cur_img, ref_manifest, cur_manifest)
        result = InspectionEngine.evaluate(
            ref_manifest, cur_manifest, weight_kg, cur_weight, change_boxes)
        inspection_id = str(uuid.uuid4())
        checkpoint = random.choice(["GATE-02", "GATE-03", "GATE-05"])
        totals = result["totals"]

        with get_conn() as conn:
            conn.execute("""
                INSERT INTO inspections (inspection_id, plate_number, reference_scan,
                    current_scan, checkpoint_id, decision, match_ratio, missing_count,
                    added_count, changed_count, rearranged_cnt, weight_diff_pct,
                    changes_json, bboxes_json, operator, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (inspection_id, plate, ref_scan_id, cur_scan_id, checkpoint,
                  result["decision"], result["match_ratio"],
                  totals["missing_count"], totals["added_count"],
                  totals["quantity_changed_count"], totals["rearranged_count"],
                  result["weight_diff_pct"], json.dumps(result),
                  json.dumps([b.to_dict() for b in change_boxes]),
                  "Officer Al-Dosari", cur_ts.isoformat()))

        emit_inspection_alerts(inspection_id, plate, result)

        try:
            from .report import generate_inspection_report
            with get_conn() as conn:
                ref_row = dict(conn.execute(
                    "SELECT * FROM scans WHERE scan_id = ?",
                    (ref_scan_id,)).fetchone())
                cur_row = dict(conn.execute(
                    "SELECT * FROM scans WHERE scan_id = ?",
                    (cur_scan_id,)).fetchone())
            generate_inspection_report(
                inspection_id=inspection_id, plate=plate,
                ref_scan=ref_row, cur_scan=cur_row,
                ref_manifest=ref_manifest, cur_manifest=cur_manifest,
                eval_result=result, change_boxes=change_boxes,
                operator="Officer Al-Dosari", checkpoint_id=checkpoint)
        except Exception as e:
            print(f"  ⚠ PDF generation skipped for {plate}: {e}")

        log_action("Officer Al-Dosari", "INSPECTION_COMPLETED",
                   "inspection", inspection_id,
                   f"Inspection complete: {result['decision']}")

    log_action("SYSTEM", "DEMO_SEED_COMPLETED", "system", None,
               f"Seeded {len(DEMO_TRUCKS)} demo trucks")


def _clone_manifest(ref: Manifest, plate: str, weight: float) -> Manifest:
    """Exact copy of ref with new weight — produces a PASS inspection."""
    return Manifest(
        truck_plate=plate,
        zones=[CargoZone(z.zone_id, z.product_id, z.product_name,
                          z.bbox, z.quantity, z.unit, z.confidence,
                          dict(z.features)) for z in ref.zones],
        total_items=ref.total_items, weight_kg=weight,
        cargo_area_bbox=ref.cargo_area_bbox,
    )


def _drift_manifest(ref: Manifest, plate: str, weight: float,
                    drift_pct: float = 0.10) -> Manifest:
    """Small quantity changes on a few zones — produces PASS/WARN."""
    rng = random.Random(hash(plate) & 0xFFFF)
    zones = []
    for z in ref.zones:
        if rng.random() < 0.4:
            delta = max(1, int(z.quantity * drift_pct))
            new_qty = max(1, z.quantity + rng.choice([-delta, delta]))
        else:
            new_qty = z.quantity
        zones.append(CargoZone(z.zone_id, z.product_id, z.product_name,
                                z.bbox, new_qty, z.unit, z.confidence,
                                dict(z.features)))
    return Manifest(truck_plate=plate, zones=zones,
                     total_items=sum(z.quantity for z in zones),
                     weight_kg=weight, cargo_area_bbox=ref.cargo_area_bbox)


def _mutate_manifest(ref: Manifest, plate: str, weight: float) -> Manifest:
    """Drop one zone, modify another, add a new unauthorized one — FAIL."""
    rng = random.Random(hash(plate) & 0xFFFF)
    zones = []
    for idx, z in enumerate(ref.zones):
        if idx == 0:
            continue  # drop one (missing)
        if idx == 1:
            new_qty = max(1, int(z.quantity * rng.uniform(0.5, 0.8)))
            zones.append(CargoZone(z.zone_id, z.product_id, z.product_name,
                                    z.bbox, new_qty, z.unit, z.confidence,
                                    dict(z.features)))
        else:
            zones.append(CargoZone(z.zone_id, z.product_id, z.product_name,
                                    z.bbox, z.quantity, z.unit, z.confidence,
                                    dict(z.features)))
    # Add one new unauthorized product
    candidates = [pid for pid in ["P016", "P006", "P020", "P014", "P013"]
                  if pid not in {z.product_id for z in zones}]
    if candidates:
        pid = rng.choice(candidates)
        cx, cy, cw, ch = ref.cargo_area_bbox
        zones.append(CargoZone(
            zone_id=f"Z{len(zones)+1:02d}", product_id=pid,
            product_name=PRODUCT_CATALOG.get(pid, {}).get("name", pid),
            bbox=(cx + cw // 3, cy + ch // 3, cw // 4, ch // 4),
            quantity=rng.randint(25, 80),
            unit=PRODUCT_CATALOG.get(pid, {}).get("unit", "boxes"),
            confidence=0.84,
            features={"source": "mutation"},
        ))
    return Manifest(truck_plate=plate, zones=zones,
                     total_items=sum(z.quantity for z in zones),
                     weight_kg=weight, cargo_area_bbox=ref.cargo_area_bbox)
