"""
System Configuration - AI X-ray Truck Inspection System
Central configuration for the entire enterprise system.
"""
from pathlib import Path

# ============================================================
# PATHS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "inspection.db"
REFERENCE_DIR = DATA_DIR / "reference"
CURRENT_DIR = DATA_DIR / "current"
REPORTS_DIR = DATA_DIR / "reports"
TRUCKS_DIR = DATA_DIR / "trucks"
ASSETS_DIR = BASE_DIR / "assets"

for p in [DATA_DIR, REFERENCE_DIR, CURRENT_DIR, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ============================================================
# PRODUCT CATALOG - 20 cargo types (matches government customs catalog)
# ============================================================
PRODUCT_CATALOG = {
    "P001": {"name": "Rice",            "category": "Food",        "unit": "bags",   "density": 0.85, "icon": "🍚"},
    "P002": {"name": "Flour",           "category": "Food",        "unit": "bags",   "density": 0.80, "icon": "🌾"},
    "P003": {"name": "Bottled Water",   "category": "Beverages",   "unit": "packs",  "density": 1.00, "icon": "💧"},
    "P004": {"name": "Soft Drinks",     "category": "Beverages",   "unit": "packs",  "density": 1.05, "icon": "🥤"},
    "P005": {"name": "Electronics",     "category": "Electronics", "unit": "boxes",  "density": 1.20, "icon": "📺"},
    "P006": {"name": "Chairs",          "category": "Furniture",   "unit": "units",  "density": 0.40, "icon": "🪑"},
    "P007": {"name": "Equipment",       "category": "Industrial",  "unit": "units",  "density": 2.10, "icon": "⚙️"},
    "P008": {"name": "Boxes (Mixed)",   "category": "General",     "unit": "boxes",  "density": 0.60, "icon": "📦"},
    "P009": {"name": "Fabrics",         "category": "Textile",     "unit": "rolls",  "density": 0.50, "icon": "🧵"},
    "P010": {"name": "Clothing",        "category": "Textile",     "unit": "boxes",  "density": 0.35, "icon": "👕"},
    "P011": {"name": "Vegetables",      "category": "Food",        "unit": "crates", "density": 0.45, "icon": "🥬"},
    "P012": {"name": "Fruits",          "category": "Food",        "unit": "crates", "density": 0.55, "icon": "🍎"},
    "P013": {"name": "Canned Goods",    "category": "Food",        "unit": "boxes",  "density": 1.10, "icon": "🥫"},
    "P014": {"name": "Cooking Oil",     "category": "Food",        "unit": "drums",  "density": 0.92, "icon": "🛢️"},
    "P015": {"name": "Sugar",           "category": "Food",        "unit": "bags",   "density": 0.95, "icon": "🍬"},
    "P016": {"name": "Detergents",      "category": "Household",   "unit": "boxes",  "density": 0.70, "icon": "🧴"},
    "P017": {"name": "Auto Parts",      "category": "Industrial",  "unit": "boxes",  "density": 1.80, "icon": "🔧"},
    "P018": {"name": "Construction Mat","category": "Industrial",  "unit": "pallets","density": 2.50, "icon": "🧱"},
    "P019": {"name": "Pharmaceuticals", "category": "Medical",     "unit": "boxes",  "density": 0.65, "icon": "💊"},
    "P020": {"name": "Paper Products",  "category": "General",     "unit": "rolls",  "density": 0.70, "icon": "📜"},
    "P021": {"name": "Pipes",           "category": "Industrial",  "unit": "units",  "density": 1.50, "icon": "🛢"},
    "P022": {"name": "Metal Containers","category": "Industrial",  "unit": "units",  "density": 2.20, "icon": "📦"},
}

# ============================================================
# CHECKPOINTS - Operational border control gates
# ============================================================
CHECKPOINTS = {
    "GATE-01": {"name": "Border Gate 01 - North", "location": "King Fahd Causeway",    "country": "SA-BH", "active": True},
    "GATE-02": {"name": "Border Gate 02 - East",  "location": "Salwa Border Crossing", "country": "SA-QA", "active": True},
    "GATE-03": {"name": "Border Gate 03 - West",  "location": "Al Haditha Crossing",   "country": "SA-JO", "active": True},
    "GATE-04": {"name": "Border Gate 04 - South", "location": "Al Wadiah Port",        "country": "SA-YE", "active": True},
    "GATE-05": {"name": "Internal Inspection 05", "location": "Riyadh Dry Port",       "country": "SA",    "active": True},
}

# ============================================================
# DECISION THRESHOLDS - Configurable inspection severity
# ============================================================
THRESHOLDS = {
    "pass_match_ratio":      0.95,   # >= 95% checklist match → PASS
    "warning_match_ratio":   0.85,   # 85-95% → WARNING
    "weight_tolerance_pct":  3.0,    # +/- 3% weight tolerance
    "quantity_tolerance":    0.05,   # 5% quantity tolerance for warning
    "ssim_change_threshold": 0.92,   # SSIM below this = change detected
    "min_change_area":       1500,   # Minimum pixel area for change bbox
}

# ============================================================
# SYSTEM METADATA
# ============================================================
SYSTEM_NAME = "AI X-ray Truck Inspection System"
SYSTEM_VERSION = "1.0.0-PoC"
ORGANIZATION = "General Authority of Customs"
OPERATOR_DEFAULT = "Border Control Operator"

# ============================================================
# COLORS (for visualization)
# ============================================================
COLORS = {
    "missing":      (0, 0, 255),      # Red BGR
    "added":        (0, 255, 0),      # Green BGR
    "changed":      (0, 165, 255),    # Orange BGR
    "rearranged":   (255, 200, 0),    # Cyan BGR
    "ok":           (100, 100, 100),  # Gray BGR
}

STATUS_LABELS = {
    "PASS":    {"color": "#10b981", "icon": "🟢", "bg": "rgba(16,185,129,0.15)"},
    "WARNING": {"color": "#f59e0b", "icon": "🟡", "bg": "rgba(245,158,11,0.15)"},
    "FAIL":    {"color": "#ef4444", "icon": "🔴", "bg": "rgba(239,68,68,0.15)"},
}
