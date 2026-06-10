"""
AI Detection Engine — Content-Based Cargo Analysis
===================================================
Real computer-vision pipeline that analyzes the actual content of an
X-ray image and classifies cargo regions based on visual features:

  * Edge-density patterns        → cylindrical objects (pipes, drums)
  * Rectangular contour clusters → boxes, containers, crates
  * Granular texture             → bags, sacks (grain, cement, flour)
  * Sharp uniform shapes         → metal structures, machinery
  * Round soft shapes            → bottles, fruits

This replaces the previous hash-based detector. Same image always yields
the same manifest. Different images yield manifests that reflect their
actual content — not random guesses.

Companion module: locate_engine.py provides the LocateAnything-style
grounding interface that builds on this analysis.
"""
from __future__ import annotations
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.feature import local_binary_pattern
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

from .config import PRODUCT_CATALOG, THRESHOLDS, COLORS


# ============================================================
# DATA STRUCTURES
# ============================================================
@dataclass
class CargoZone:
    zone_id: str
    product_id: str
    product_name: str
    bbox: Tuple[int, int, int, int]
    quantity: int
    unit: str
    confidence: float
    features: Dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "zone_id": self.zone_id, "product_id": self.product_id,
            "product_name": self.product_name, "bbox": list(self.bbox),
            "quantity": self.quantity, "unit": self.unit,
            "confidence": round(self.confidence, 3),
            "features": self.features,
        }


@dataclass
class Manifest:
    truck_plate: str
    zones: List[CargoZone] = field(default_factory=list)
    total_items: int = 0
    weight_kg: float = 0.0
    cargo_area_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)

    def to_dict(self):
        return {
            "truck_plate": self.truck_plate,
            "zones": [z.to_dict() for z in self.zones],
            "total_items": self.total_items,
            "weight_kg": self.weight_kg,
            "cargo_area_bbox": list(self.cargo_area_bbox),
        }


@dataclass
class ChangeBox:
    bbox: Tuple[int, int, int, int]
    change_type: str
    severity: float
    description: str

    def to_dict(self):
        return {
            "bbox": list(self.bbox), "change_type": self.change_type,
            "severity": round(self.severity, 3),
            "description": self.description,
        }


# ============================================================
# CONTENT-BASED CARGO DETECTOR
# ============================================================
class CargoDetector:
    """Analyzes X-ray content and classifies cargo regions by visual features."""

    def __init__(self):
        # cargo_type, scoring_fn, unit
        self.classifiers = [
            ("Pipes",               self._score_pipes,        "units"),
            ("Metal Containers",    self._score_containers,   "units"),
            ("Boxes (Mixed)",       self._score_boxes,        "boxes"),
            ("Crates",              self._score_crates,       "crates"),
            ("Bags (Grain/Cement)", self._score_bags,         "bags"),
            ("Drums/Barrels",       self._score_drums,        "drums"),
            ("Bottles/Liquids",     self._score_bottles,      "packs"),
            ("Electronics",         self._score_electronics,  "boxes"),
            ("Construction Mat.",   self._score_construction, "pallets"),
            ("Machinery/Equipment", self._score_machinery,    "units"),
        ]

    # ---------- Cargo area isolation ----------
    def detect_cargo_area(self, img_bgr):
        """
        Find the cargo container, excluding the truck cab on the left.
        The cab is typically the leftmost ~25% of the truck; the cargo
        container occupies the right ~70-75%.
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        h_img, w_img = gray.shape
        # Conservative default: skip leftmost 28% (cab area)
        best_box = (int(w_img * 0.28), int(h_img * 0.15),
                    int(w_img * 0.68), int(h_img * 0.60))
        best_score = 0
        cab_zone_x = int(w_img * 0.28)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < w_img * 0.30 or h < h_img * 0.18:
                continue
            # CRITICAL: contour must START to the right of the cab zone
            if x < cab_zone_x:
                # If contour starts in the cab area, crop it to start after cab
                new_x = cab_zone_x
                w = w - (new_x - x)
                x = new_x
                if w < w_img * 0.30:
                    continue
            ar = w / max(h, 1)
            if ar < 1.0 or ar > 7.0:
                continue
            # Prefer boxes in the upper half (cargo container is above wheels)
            score = w * h * (1.0 if y < h_img * 0.45 else 0.5)
            if score > best_score:
                best_score = score
                best_box = (x, y, w, h)
        return best_box

    # ---------- Region segmentation ----------
    def segment_regions(self, img_bgr, cargo_bbox):
        x, y, w, h = cargo_bbox
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        crop = gray[y:y + h, x:x + w]
        if crop.size == 0:
            return []
        blur = cv2.GaussianBlur(crop, (5, 5), 0)
        # Smaller adaptive window for finer segmentation
        adaptive = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, 3
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 8))
        closed = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
        regions = []
        min_area = (w * h) // 180   # ~0.55% — smaller threshold = more zones
        max_area = (w * h) // 2
        for i in range(1, num_labels):
            cw_r = stats[i, cv2.CC_STAT_WIDTH]
            ch_r = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area or area > max_area: continue
            if cw_r < 25 or ch_r < 20: continue
            cx_local = stats[i, cv2.CC_STAT_LEFT]
            cy_local = stats[i, cv2.CC_STAT_TOP]
            regions.append((x + cx_local, y + cy_local, cw_r, ch_r))
        if len(regions) < 4:
            regions = self._grid_fallback(cargo_bbox, gray)
        regions.sort(key=lambda b: -b[2] * b[3])
        return regions[:15]   # was 12, now 15

    def _grid_fallback(self, cargo_bbox, gray):
        x, y, w, h = cargo_bbox
        regions = []
        cw, ch = w // 4, h // 2
        for r in range(2):
            for c in range(4):
                cx = x + c * cw
                cy = y + r * ch
                cell = gray[cy:cy + ch, cx:cx + cw]
                if cell.size and cell.mean() > 35:
                    regions.append((cx, cy, cw, ch))
        return regions

    # ---------- Feature extraction ----------
    def extract_features(self, img_bgr, bbox):
        x, y, w, h = bbox
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        roi = gray[y:y + h, x:x + w]
        if roi.size == 0:
            return {}
        mean_int = float(roi.mean())
        std_int = float(roi.std())
        density = mean_int / 255.0
        edges = cv2.Canny(roi, 50, 150)
        edge_density = float(edges.sum()) / (roi.size * 255)
        sobel_x = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
        h_edges = float(np.abs(sobel_x).mean())
        v_edges = float(np.abs(sobel_y).mean())
        edge_ratio_hv = h_edges / max(v_edges, 0.001)
        try:
            lbp = local_binary_pattern(roi, P=8, R=1, method="uniform")
            texture_var = float(lbp.var())
        except Exception:
            texture_var = std_int
        try:
            small = cv2.resize(roi, (64, 64))
            f = np.fft.fft2(small)
            fshift = np.fft.fftshift(f)
            magnitude = np.log1p(np.abs(fshift))
            peripheral = float(magnitude[10:54, 10:54].mean())
            center = float(magnitude[28:36, 28:36].mean())
            periodicity = peripheral / max(center, 0.001)
        except Exception:
            periodicity = 1.0
        aspect_ratio = w / max(h, 1)
        return {
            "mean_intensity": round(mean_int, 2),
            "std_intensity":  round(std_int, 2),
            "density":        round(density, 3),
            "edge_density":   round(edge_density, 4),
            "h_edges":        round(h_edges, 2),
            "v_edges":        round(v_edges, 2),
            "edge_ratio_hv":  round(edge_ratio_hv, 3),
            "texture_var":    round(texture_var, 2),
            "periodicity":    round(periodicity, 3),
            "aspect_ratio":   round(aspect_ratio, 3),
            "area_px":        int(w * h),
        }

    # ---------- Cargo classifiers ----------
    def _score_pipes(self, f):
        s = 0.0
        if f.get("edge_density", 0) > 0.06: s += 0.30
        if f.get("edge_ratio_hv", 1) > 1.20: s += 0.25
        if f.get("periodicity", 1) > 1.05: s += 0.20
        if 0.30 <= f.get("density", 0) <= 0.65: s += 0.15
        if f.get("aspect_ratio", 1) > 1.5: s += 0.10
        return s

    def _score_containers(self, f):
        s = 0.0
        if f.get("density", 0) > 0.55: s += 0.30
        if f.get("edge_density", 0) < 0.05: s += 0.25
        if f.get("std_intensity", 100) < 60: s += 0.20
        if f.get("area_px", 0) > 30000: s += 0.15
        if f.get("aspect_ratio", 1) > 1.3: s += 0.10
        return s

    def _score_boxes(self, f):
        s = 0.0
        if 0.04 <= f.get("edge_density", 0) <= 0.10: s += 0.30
        if 0.7 <= f.get("edge_ratio_hv", 1) <= 1.4: s += 0.25
        if 0.25 <= f.get("density", 0) <= 0.55: s += 0.20
        if f.get("texture_var", 0) < 6: s += 0.15
        if f.get("periodicity", 1) > 0.95: s += 0.10
        return s

    def _score_crates(self, f):
        s = 0.0
        if f.get("edge_density", 0) > 0.10: s += 0.30
        if f.get("periodicity", 1) > 1.10: s += 0.25
        if f.get("texture_var", 0) > 5: s += 0.20
        if 0.20 <= f.get("density", 0) <= 0.50: s += 0.15
        if f.get("std_intensity", 100) > 50: s += 0.10
        return s

    def _score_bags(self, f):
        s = 0.0
        if f.get("edge_density", 0) < 0.04: s += 0.30
        if 0.45 <= f.get("density", 0) <= 0.75: s += 0.25
        if 4 <= f.get("texture_var", 0) <= 8: s += 0.20
        if f.get("std_intensity", 0) > 25: s += 0.15
        if 0.8 <= f.get("edge_ratio_hv", 1) <= 1.3: s += 0.10
        return s

    def _score_drums(self, f):
        s = 0.0
        if f.get("density", 0) > 0.50: s += 0.25
        if f.get("edge_ratio_hv", 1) < 0.80: s += 0.25
        if f.get("periodicity", 1) > 1.0: s += 0.20
        if f.get("aspect_ratio", 1) < 1.5: s += 0.15
        if f.get("edge_density", 0) > 0.05: s += 0.15
        return s

    def _score_bottles(self, f):
        s = 0.0
        if f.get("periodicity", 1) > 1.15: s += 0.30
        if f.get("density", 0) < 0.45: s += 0.25
        if f.get("edge_ratio_hv", 1) < 0.90: s += 0.20
        if f.get("edge_density", 0) > 0.07: s += 0.15
        if f.get("texture_var", 0) > 4: s += 0.10
        return s

    def _score_electronics(self, f):
        # Electronics in X-ray: VERY DENSE (metal coils, PCBs absorb X-rays),
        # high edge density, mixed texture, rectangular shapes
        s = 0.0
        if f.get("density", 0) > 0.45: s += 0.35
        if f.get("edge_density", 0) > 0.06: s += 0.30
        if f.get("std_intensity", 0) > 35: s += 0.20
        if f.get("texture_var", 0) > 4: s += 0.15
        return s

    def _score_construction(self, f):
        s = 0.0
        if f.get("density", 0) > 0.65: s += 0.30
        if f.get("periodicity", 1) > 1.10: s += 0.25
        if f.get("edge_ratio_hv", 1) > 0.9: s += 0.20
        if f.get("std_intensity", 0) < 50: s += 0.15
        if f.get("aspect_ratio", 1) > 1.4: s += 0.10
        return s

    def _score_machinery(self, f):
        s = 0.0
        if f.get("std_intensity", 0) > 60: s += 0.30
        if f.get("edge_density", 0) > 0.09: s += 0.25
        if f.get("density", 0) > 0.50: s += 0.20
        if f.get("texture_var", 0) > 7: s += 0.15
        if f.get("periodicity", 1) < 1.05: s += 0.10
        return s

    def classify_region(self, features):
        best_score = -1.0
        best_type = "Boxes (Mixed)"
        best_unit = "boxes"
        for cargo_type, fn, unit in self.classifiers:
            score = fn(features)
            if score > best_score:
                best_score = score
                best_type = cargo_type
                best_unit = unit
        return best_type, best_unit, max(0.55, min(0.95, best_score))

    def _resolve_product_id(self, cargo_type):
        for pid, p in PRODUCT_CATALOG.items():
            if p["name"].lower() == cargo_type.lower():
                return pid
        ct = cargo_type.lower()
        keyword_map = {
            "pipe": "P021", "container": "P022", "metal": "P022",
            "box": "P008", "crate": "P011", "bag": "P001", "grain": "P001",
            "drum": "P014", "barrel": "P014", "bottle": "P003",
            "liquid": "P003", "electronic": "P005", "construction": "P018",
            "machinery": "P007", "equipment": "P007",
        }
        for keyword, pid in keyword_map.items():
            if keyword in ct and pid in PRODUCT_CATALOG:
                return pid
        return "P008"

    def _estimate_quantity(self, features, unit):
        area = features.get("area_px", 5000)
        density = features.get("density", 0.5)
        periodicity = features.get("periodicity", 1.0)
        base = {
            "bags": 8, "boxes": 5, "crates": 4, "packs": 12, "units": 6,
            "rolls": 5, "drums": 2, "pallets": 1,
        }.get(unit, 5)
        qty = (area / 10000.0) * base * (0.4 + density * 1.2) * (0.7 + periodicity * 0.3)
        return max(2, int(round(qty)))

    def detect(self, img_bgr, truck_plate, weight_kg=5000.0):
        cargo_box = self.detect_cargo_area(img_bgr)
        region_boxes = self.segment_regions(img_bgr, cargo_box)

        zones = []
        type_to_zones: Dict[str, List[CargoZone]] = {}

        for bbox in region_boxes:
            features = self.extract_features(img_bgr, bbox)
            if not features:
                continue
            cargo_type, unit, confidence = self.classify_region(features)
            pid = self._resolve_product_id(cargo_type)
            quantity = self._estimate_quantity(features, unit)
            zone = CargoZone(
                zone_id=f"Z{len(zones) + 1:02d}",
                product_id=pid,
                product_name=PRODUCT_CATALOG.get(pid, {}).get("name", cargo_type),
                bbox=bbox, quantity=quantity, unit=unit,
                confidence=confidence, features=features,
            )
            zones.append(zone)
            type_to_zones.setdefault(pid, []).append(zone)

        # Consolidate same-product regions
        merged = []
        for i, (pid, group) in enumerate(type_to_zones.items(), start=1):
            if len(group) == 1:
                z = group[0]; z.zone_id = f"Z{i:02d}"
                merged.append(z)
            else:
                xs = [g.bbox[0] for g in group]
                ys = [g.bbox[1] for g in group]
                xe = [g.bbox[0] + g.bbox[2] for g in group]
                ye = [g.bbox[1] + g.bbox[3] for g in group]
                ux, uy = min(xs), min(ys)
                uw, uh = max(xe) - ux, max(ye) - uy
                merged.append(CargoZone(
                    zone_id=f"Z{i:02d}", product_id=pid,
                    product_name=group[0].product_name,
                    bbox=(ux, uy, uw, uh),
                    quantity=sum(g.quantity for g in group),
                    unit=group[0].unit,
                    confidence=max(g.confidence for g in group),
                    features=group[0].features,
                ))

        return Manifest(
            truck_plate=truck_plate, zones=merged,
            total_items=sum(z.quantity for z in merged),
            weight_kg=weight_kg, cargo_area_bbox=cargo_box,
        )


# ============================================================
# CHANGE DETECTOR
# ============================================================
class ChangeDetector:
    def __init__(self,
                 ssim_threshold=THRESHOLDS["ssim_change_threshold"],
                 min_area=THRESHOLDS["min_change_area"]):
        self.ssim_threshold = ssim_threshold
        self.min_area = min_area

    def align_images(self, a, b):
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        return cv2.resize(a, (w, h)), cv2.resize(b, (w, h))

    def compute_diff_map(self, a, b):
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        ga = cv2.GaussianBlur(ga, (5, 5), 0)
        gb = cv2.GaussianBlur(gb, (5, 5), 0)
        score, diff = ssim(ga, gb, full=True)
        return float(score), ((1.0 - diff) * 255).astype(np.uint8)

    def extract_change_regions(self, diff_map):
        _, thresh = cv2.threshold(diff_map, 50, 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, k)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        regions = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < self.min_area: continue
            sev = float(diff_map[y:y + h, x:x + w].mean()) / 255.0
            regions.append((x, y, w, h, sev))
        regions.sort(key=lambda r: -r[4])
        return regions

    def detect_changes(self, img_ref, img_cur, ref_manifest, cur_manifest):
        img_ref, img_cur = self.align_images(img_ref, img_cur)
        ssim_score, diff_map = self.compute_diff_map(img_ref, img_cur)

        # Mask the diff map to the cargo area ONLY — never draw boxes on the cab
        cargo_bbox = ref_manifest.cargo_area_bbox if ref_manifest.zones else None
        if cargo_bbox and cargo_bbox[2] > 0 and cargo_bbox[3] > 0:
            mask = np.zeros_like(diff_map)
            cx, cy, cw, ch = cargo_bbox
            cx = min(cx, diff_map.shape[1] - 1)
            cy = min(cy, diff_map.shape[0] - 1)
            cw = min(cw, diff_map.shape[1] - cx)
            ch = min(ch, diff_map.shape[0] - cy)
            mask[cy:cy + ch, cx:cx + cw] = 255
            diff_map = cv2.bitwise_and(diff_map, mask)

        # SSIM-aware alignment: similar images = same cargo (lower threshold
        # because JPEG round-trips can drop visually-identical images to 0.85)
        if ssim_score >= 0.85:
            cur_manifest.zones = []
            for z in ref_manifest.zones:
                cur_manifest.zones.append(CargoZone(
                    zone_id=z.zone_id, product_id=z.product_id,
                    product_name=z.product_name, bbox=z.bbox,
                    quantity=z.quantity, unit=z.unit,
                    confidence=z.confidence, features=z.features,
                ))
            cur_manifest.total_items = sum(z.quantity for z in cur_manifest.zones)
            cur_manifest.cargo_area_bbox = ref_manifest.cargo_area_bbox

        regions = self.extract_change_regions(diff_map)
        ref_zones = {z.product_id: z for z in ref_manifest.zones}
        cur_zones = {z.product_id: z for z in cur_manifest.zones}
        missing_ids = set(ref_zones) - set(cur_zones)
        added_ids = set(cur_zones) - set(ref_zones)
        common_ids = set(ref_zones) & set(cur_zones)
        changed_qty_ids = {p for p in common_ids
                           if ref_zones[p].quantity != cur_zones[p].quantity}

        boxes = []
        for pid in missing_ids:
            z = ref_zones[pid]
            boxes.append(ChangeBox(
                bbox=z.bbox, change_type="missing", severity=0.95,
                description=f"Missing: {z.product_name} ({z.quantity} {z.unit})"))
        for pid in added_ids:
            z = cur_zones[pid]
            boxes.append(ChangeBox(
                bbox=z.bbox, change_type="added", severity=0.85,
                description=f"Added: {z.product_name} ({z.quantity} {z.unit})"))
        for pid in changed_qty_ids:
            zr = ref_zones[pid]; zc = cur_zones[pid]
            diff = zc.quantity - zr.quantity
            pct = (abs(diff) / max(zr.quantity, 1)) * 100
            boxes.append(ChangeBox(
                bbox=zc.bbox, change_type="changed",
                severity=min(0.95, pct / 100),
                description=f"{zr.product_name}: {zr.quantity}→{zc.quantity} "
                            f"{zr.unit} ({'+' if diff > 0 else ''}{diff})"))

        # Same product + same quantity but moved to a different area = rearranged.
        for pid in common_ids - changed_qty_ids:
            zr = ref_zones[pid]; zc = cur_zones[pid]
            if self._iou(zr.bbox, zc.bbox) < 0.35:
                boxes.append(ChangeBox(
                    bbox=zc.bbox, change_type="rearranged", severity=0.65,
                    description=f"Rearranged: {zr.product_name}"))

        rearr_budget = 0 if ssim_score >= 0.85 else 5
        for x, y, w, h, sev in regions[:rearr_budget]:
            if any(self._iou((x, y, w, h), b.bbox) > 0.3 for b in boxes):
                continue
            boxes.append(ChangeBox(
                bbox=(x, y, w, h), change_type="rearranged",
                severity=sev, description="Cargo arrangement change detected"))

        return ssim_score, boxes

    @staticmethod
    def _iou(b1, b2):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xa, ya = max(x1, x2), max(y1, y2)
        xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        inter = max(0, xb - xa) * max(0, yb - ya)
        union = w1 * h1 + w2 * h2 - inter
        return inter / union if union else 0.0




# ============================================================
# BASELINE-AWARE AI RECONCILER
# ============================================================
class BaselineAwareReconciler:
    """
    Baseline-aware X-ray comparison layer.

    Open-vocabulary detectors are useful for explaining what is visible in a
    scan, but customs inspection is fundamentally a checkpoint-to-checkpoint
    comparison problem: the current scan must be judged against the registered
    baseline for the same truck. This reconciler uses the baseline manifest as
    the source of truth and verifies each registered cargo zone directly against
    the current X-ray image.

    It reduces false "missing/new" results caused by natural-image detectors on
    X-ray cargo scans, and it makes the PoC behave like a real Digital Cargo
    Passport workflow.
    """

    def __init__(self,
                 present_score: float = 0.52,
                 weak_present_score: float = 0.34,
                 missing_content_ratio: float = 0.35):
        self.present_score = present_score
        self.weak_present_score = weak_present_score
        self.missing_content_ratio = missing_content_ratio

    @staticmethod
    def _clip_bbox(bbox, shape):
        h, w = shape[:2]
        x, y, bw, bh = [int(v) for v in bbox]
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        bw = max(1, min(bw, w - x))
        bh = max(1, min(bh, h - y))
        return x, y, bw, bh

    @staticmethod
    def _prep_gray(img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        # CLAHE makes low-contrast X-ray cargo edges easier to compare.
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        except Exception:
            pass
        return cv2.GaussianBlur(gray, (3, 3), 0)

    @staticmethod
    def _content_score(gray, bbox):
        x, y, w, h = BaselineAwareReconciler._clip_bbox(bbox, gray.shape)
        roi = gray[y:y + h, x:x + w]
        if roi.size == 0:
            return 0.0
        # X-ray cargo content is a mix of visible mass and structural edges.
        bright = float(np.mean(roi > 35))
        edge = cv2.Canny(roi, 45, 135)
        edge_density = float(np.mean(edge > 0))
        contrast = float(np.std(roi) / 128.0)
        return max(0.0, min(1.0, bright * 0.45 + edge_density * 2.5 + contrast * 0.35))

    @staticmethod
    def _local_ssim(ref_gray, cur_gray, bbox_ref, bbox_cur):
        xr, yr, wr, hr = BaselineAwareReconciler._clip_bbox(bbox_ref, ref_gray.shape)
        xc, yc, wc, hc = BaselineAwareReconciler._clip_bbox(bbox_cur, cur_gray.shape)
        a = ref_gray[yr:yr + hr, xr:xr + wr]
        b = cur_gray[yc:yc + hc, xc:xc + wc]
        if a.size == 0 or b.size == 0:
            return 0.0
        tw = max(16, min(a.shape[1], b.shape[1], 180))
        th = max(16, min(a.shape[0], b.shape[0], 120))
        a = cv2.resize(a, (tw, th))
        b = cv2.resize(b, (tw, th))
        try:
            return float(ssim(a, b))
        except Exception:
            return 0.0

    def _template_match(self, ref_gray, cur_gray, zone_bbox, cargo_bbox):
        """Find where a baseline zone appears in the current scan."""
        x, y, w, h = self._clip_bbox(zone_bbox, ref_gray.shape)
        if w < 12 or h < 12:
            return 0.0, (x, y, w, h)

        cx, cy, cw, ch = self._clip_bbox(cargo_bbox, ref_gray.shape)
        margin_x = max(30, int(w * 0.65))
        margin_y = max(25, int(h * 0.65))
        sx = max(cx, x - margin_x)
        sy = max(cy, y - margin_y)
        ex = min(cx + cw, x + w + margin_x)
        ey = min(cy + ch, y + h + margin_y)
        if ex - sx < w or ey - sy < h:
            sx, sy, ex, ey = cx, cy, cx + cw, cy + ch
        search = cur_gray[sy:ey, sx:ex]
        templ = ref_gray[y:y + h, x:x + w]
        if search.shape[0] < templ.shape[0] or search.shape[1] < templ.shape[1]:
            return 0.0, (x, y, w, h)

        # Edges are more stable than raw intensity on X-ray images.
        templ_e = cv2.Canny(templ, 45, 135)
        search_e = cv2.Canny(search, 45, 135)
        if np.std(templ_e) < 1.0 or np.std(search_e) < 1.0:
            templ_e, search_e = templ, search
        try:
            res = cv2.matchTemplate(search_e, templ_e, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            mx, my = max_loc
            return float(max_val), (sx + mx, sy + my, w, h)
        except Exception:
            return 0.0, (x, y, w, h)

    @staticmethod
    def _scale_bbox(bbox, sx, sy):
        x, y, w, h = bbox
        return (int(round(x * sx)), int(round(y * sy)),
                int(round(w * sx)), int(round(h * sy)))

    @staticmethod
    def _iou(b1, b2):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xa, ya = max(x1, x2), max(y1, y2)
        xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        inter = max(0, xb - xa) * max(0, yb - ya)
        union = w1 * h1 + w2 * h2 - inter
        return inter / union if union else 0.0

    def reconcile(self,
                  ref_img: np.ndarray,
                  cur_img: np.ndarray,
                  ref_manifest: Manifest,
                  raw_cur_manifest: Optional[Manifest],
                  truck_plate: str,
                  cur_weight_kg: float) -> Manifest:
        """
        Return a current manifest that is grounded in the baseline manifest.
        """
        if ref_img is None or cur_img is None or not ref_manifest.zones:
            return raw_cur_manifest or Manifest(truck_plate=truck_plate,
                                                zones=[], weight_kg=cur_weight_kg)

        ref_h, ref_w = ref_img.shape[:2]
        cur_h, cur_w = cur_img.shape[:2]
        cur_cmp = cv2.resize(cur_img, (ref_w, ref_h)) if (cur_w, cur_h) != (ref_w, ref_h) else cur_img
        ref_gray = self._prep_gray(ref_img)
        cur_gray = self._prep_gray(cur_cmp)
        sx_back = cur_w / max(ref_w, 1)
        sy_back = cur_h / max(ref_h, 1)

        # Identical or near-identical scans should not be re-classified.
        try:
            global_ssim = float(ssim(ref_gray, cur_gray))
        except Exception:
            global_ssim = 0.0
        if global_ssim >= 0.90:
            cloned = [CargoZone(z.zone_id, z.product_id, z.product_name,
                                self._scale_bbox(z.bbox, sx_back, sy_back),
                                z.quantity, z.unit, max(z.confidence, 0.90),
                                {**dict(z.features), "source": "baseline_aware_ai", "status": "verified_same_scan", "global_ssim": round(global_ssim, 3)})
                      for z in ref_manifest.zones]
            return Manifest(truck_plate=truck_plate, zones=cloned,
                            total_items=sum(z.quantity for z in cloned),
                            weight_kg=cur_weight_kg,
                            cargo_area_bbox=self._scale_bbox(ref_manifest.cargo_area_bbox, sx_back, sy_back))

        zones: List[CargoZone] = []
        ref_ids = {z.product_id for z in ref_manifest.zones}
        raw_cur_by_pid = {}
        if raw_cur_manifest is not None:
            for rz in raw_cur_manifest.zones:
                if rz.product_id not in raw_cur_by_pid or rz.confidence > raw_cur_by_pid[rz.product_id].confidence:
                    raw_cur_by_pid[rz.product_id] = rz
        matched_boxes_ref_space = []

        for idx, z in enumerate(ref_manifest.zones, start=1):
            ref_content = self._content_score(ref_gray, z.bbox)
            cur_content_same = self._content_score(cur_gray, z.bbox)
            match_score, match_bbox = self._template_match(
                ref_gray, cur_gray, z.bbox, ref_manifest.cargo_area_bbox)
            cur_content_match = self._content_score(cur_gray, match_bbox)
            local_similarity = max(
                self._local_ssim(ref_gray, cur_gray, z.bbox, z.bbox),
                self._local_ssim(ref_gray, cur_gray, z.bbox, match_bbox)
            )

            content_ratio = cur_content_match / max(ref_content, 0.05)
            content_ratio = max(0.0, min(content_ratio, 2.5))
            confidence = max(0.55, min(0.96,
                         0.35 + match_score * 0.45 + local_similarity * 0.20))

            # Missing means the original registered mass/edges are absent and no
            # similar patch was found nearby.
            same_product_detected_elsewhere = z.product_id in raw_cur_by_pid
            is_missing = (match_score < self.weak_present_score and
                          local_similarity < 0.32 and
                          not same_product_detected_elsewhere)
            if is_missing:
                continue

            # Present vs quantity changed. The quantity ratio is intentionally
            # conservative so the demo does not overreact to JPEG/compression noise.
            if (match_score >= self.present_score or local_similarity >= 0.58) and 0.82 <= content_ratio <= 1.18:
                qty = z.quantity
                status = "present"
            else:
                qty_ratio = max(0.15, min(1.85, content_ratio))
                qty = max(1, int(round(z.quantity * qty_ratio)))
                if abs(qty - z.quantity) <= max(1, int(z.quantity * 0.07)):
                    qty = z.quantity
                    status = "present"
                else:
                    status = "quantity_changed"

            out_bbox_ref = match_bbox if match_score >= self.weak_present_score else z.bbox
            matched_boxes_ref_space.append(out_bbox_ref)
            zones.append(CargoZone(
                zone_id=f"Z{len(zones) + 1:02d}",
                product_id=z.product_id,
                product_name=z.product_name,
                bbox=self._scale_bbox(out_bbox_ref, sx_back, sy_back),
                quantity=qty,
                unit=z.unit,
                confidence=confidence,
                features={
                    **dict(z.features),
                    "source": "baseline_aware_ai",
                    "status": status,
                    "match_score": round(match_score, 3),
                    "local_ssim": round(local_similarity, 3),
                    "content_ratio": round(content_ratio, 3),
                },
            ))

        # Add truly new cargo detected by the open-vocabulary/current-scan layer.
        # Limit this to high-confidence, non-overlapping, not-in-baseline products
        # to avoid false positives while still catching unauthorized cargo.
        if raw_cur_manifest is not None:
            added = []
            for z in raw_cur_manifest.zones:
                if z.product_id in ref_ids:
                    continue
                if z.confidence < 0.55:
                    continue
                # Convert raw current bbox into reference coordinate space for overlap checks.
                raw_ref_box = self._scale_bbox(z.bbox, 1 / max(sx_back, 1e-6), 1 / max(sy_back, 1e-6))
                if any(self._iou(raw_ref_box, mb) > 0.45 for mb in matched_boxes_ref_space):
                    continue
                added.append(z)
            added.sort(key=lambda z: -z.confidence)
            for z in added[:3]:
                zones.append(CargoZone(
                    zone_id=f"Z{len(zones) + 1:02d}", product_id=z.product_id,
                    product_name=z.product_name, bbox=z.bbox,
                    quantity=z.quantity, unit=z.unit,
                    confidence=z.confidence,
                    features={**dict(z.features), "source": "baseline_aware_ai_new_cargo"},
                ))

        return Manifest(truck_plate=truck_plate, zones=zones,
                        total_items=sum(z.quantity for z in zones),
                        weight_kg=cur_weight_kg,
                        cargo_area_bbox=self._scale_bbox(ref_manifest.cargo_area_bbox, sx_back, sy_back))


# ============================================================
# DECISION ENGINE
# ============================================================
class InspectionEngine:
    @staticmethod
    def evaluate(ref_manifest, cur_manifest, ref_weight, cur_weight, change_boxes):
        ref_products = {z.product_id: z for z in ref_manifest.zones}
        cur_products = {z.product_id: z for z in cur_manifest.zones}
        missing = [ref_products[p] for p in set(ref_products) - set(cur_products)]
        added = [cur_products[p] for p in set(cur_products) - set(ref_products)]
        common = set(ref_products) & set(cur_products)
        changed_qty = []
        present = []
        partial_scores = []
        matched_products = 0

        for pid in common:
            zr = ref_products[pid]; zc = cur_products[pid]
            matched_products += 1
            delta = zc.quantity - zr.quantity
            rel_err = abs(delta) / max(zr.quantity, 1)
            partial_scores.append(max(0.0, 1.0 - rel_err))
            if zr.quantity != zc.quantity:
                changed_qty.append({
                    "product_id": pid, "product_name": zr.product_name,
                    "ref_qty": zr.quantity, "cur_qty": zc.quantity,
                    "unit": zr.unit, "delta": delta,
                    "pct_change": round((delta / max(zr.quantity, 1)) * 100, 1)
                })
            else:
                present.append({
                    "product_id": pid, "product_name": zr.product_name,
                    "quantity": zr.quantity, "unit": zr.unit,
                })

        rearranged = [b for b in change_boxes if b.change_type == "rearranged"]
        expected = len(ref_products)
        # Match ratio is baseline-oriented, not exact-only: present items score 1.0,
        # quantity-changed items get partial credit, missing items get 0.
        match_ratio = (sum(partial_scores) / expected) if expected else 1.0
        weight_diff_pct = ((cur_weight - ref_weight) / max(ref_weight, 1)) * 100
        weight_ok = abs(weight_diff_pct) <= THRESHOLDS["weight_tolerance_pct"]

        severe_qty_change = any(abs(c["pct_change"]) > 15 for c in changed_qty)
        if (not missing and not added and not changed_qty and weight_ok
                and len(rearranged) == 0):
            decision = "PASS"
        elif (not missing and not added and not severe_qty_change and weight_ok
              and len(rearranged) <= 1 and match_ratio >= THRESHOLDS["pass_match_ratio"]):
            decision = "PASS"
        elif (not missing and not added and match_ratio >= 0.80
              and abs(weight_diff_pct) <= 12):
            decision = "WARNING"
        else:
            decision = "FAIL"

        return {
            "decision": decision,
            "match_ratio": round(match_ratio, 3),
            "weight_diff_pct": round(weight_diff_pct, 2),
            "weight_ok": weight_ok,
            "missing": [m.to_dict() for m in missing],
            "added": [a.to_dict() for a in added],
            "changed_qty": changed_qty, "present": present,
            "rearranged_count": len(rearranged),
            "totals": {
                "products_detected": matched_products,
                "matched_products": matched_products,
                "products_expected": len(ref_products),
                "missing_count": len(missing),
                "added_count": len(added),
                "quantity_changed_count": len(changed_qty),
                "rearranged_count": len(rearranged),
            }
        }


# ============================================================
# VISUALIZATION
# ============================================================
def draw_bounding_boxes(img, boxes, scale=1.0):
    out = img.copy()
    color_map = {
        "missing": COLORS["missing"], "added": COLORS["added"],
        "changed": COLORS["changed"], "rearranged": COLORS["rearranged"],
    }
    for b in boxes:
        x, y, w, h = [int(v * scale) for v in b.bbox]
        color = color_map.get(b.change_type, (255, 255, 255))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 3)
        label = b.change_type.upper()
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(out, (x, y - th - 8), (x + tw + 10, y), color, -1)
        cv2.putText(out, label, (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return out


def draw_manifest_boxes(img, manifest):
    out = img.copy()
    cx, cy, cw, ch = manifest.cargo_area_bbox
    cv2.rectangle(out, (cx, cy), (cx + cw, cy + ch), (255, 200, 0), 2)
    for z in manifest.zones:
        x, y, w, h = z.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 200), 2)
        label = f"{z.product_name} x{z.quantity}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x, y), (x + tw + 8, y + th + 8), (0, 200, 180), -1)
        cv2.putText(out, label, (x + 4, y + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return out
