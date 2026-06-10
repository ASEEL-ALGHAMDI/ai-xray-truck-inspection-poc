"""
Database Layer - SQLite operations for the Inspection System.
Provides the persistent store for: trucks, scans, inspections, alerts, audit logs.
"""
import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from .config import DB_PATH


# ============================================================
# CONNECTION MANAGEMENT
# ============================================================
@contextmanager
def get_conn():
    """Context-managed SQLite connection with Row factory."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ============================================================
# SCHEMA INITIALIZATION
# ============================================================
def init_db():
    """Create all tables if they don't exist. Idempotent."""
    with get_conn() as conn:
        c = conn.cursor()

        # Trucks table - master record per plate
        c.execute("""
            CREATE TABLE IF NOT EXISTS trucks (
                plate_number      TEXT PRIMARY KEY,
                driver_name       TEXT,
                origin_country    TEXT,
                destination       TEXT,
                cargo_type        TEXT,
                first_registered  TEXT NOT NULL,
                total_scans       INTEGER DEFAULT 0,
                status            TEXT DEFAULT 'active'
            )
        """)

        # Scans table - every X-ray scan event
        c.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                scan_id        TEXT PRIMARY KEY,
                plate_number   TEXT NOT NULL,
                checkpoint_id  TEXT NOT NULL,
                scan_type      TEXT NOT NULL,
                weight_kg      REAL NOT NULL,
                image_path     TEXT NOT NULL,
                manifest_json  TEXT NOT NULL,
                operator       TEXT,
                timestamp      TEXT NOT NULL,
                is_baseline    INTEGER DEFAULT 0,
                FOREIGN KEY (plate_number) REFERENCES trucks(plate_number)
            )
        """)

        # Inspections table - comparison results
        c.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                inspection_id   TEXT PRIMARY KEY,
                plate_number    TEXT NOT NULL,
                reference_scan  TEXT NOT NULL,
                current_scan    TEXT NOT NULL,
                checkpoint_id   TEXT NOT NULL,
                decision        TEXT NOT NULL,
                match_ratio     REAL,
                missing_count   INTEGER DEFAULT 0,
                added_count     INTEGER DEFAULT 0,
                changed_count   INTEGER DEFAULT 0,
                rearranged_cnt  INTEGER DEFAULT 0,
                weight_diff_pct REAL,
                changes_json    TEXT NOT NULL,
                bboxes_json     TEXT,
                operator        TEXT,
                timestamp       TEXT NOT NULL,
                FOREIGN KEY (plate_number) REFERENCES trucks(plate_number)
            )
        """)

        # Alerts table - real-time alerts
        c.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id       TEXT PRIMARY KEY,
                inspection_id  TEXT,
                plate_number   TEXT NOT NULL,
                severity       TEXT NOT NULL,
                alert_type     TEXT NOT NULL,
                message        TEXT NOT NULL,
                timestamp      TEXT NOT NULL,
                acknowledged   INTEGER DEFAULT 0,
                FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id)
            )
        """)

        # Audit log - every system action
        c.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                log_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                actor      TEXT NOT NULL,
                action     TEXT NOT NULL,
                entity     TEXT,
                entity_id  TEXT,
                details    TEXT,
                timestamp  TEXT NOT NULL
            )
        """)

        # Create indexes for performance
        c.execute("CREATE INDEX IF NOT EXISTS idx_scans_plate ON scans(plate_number)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_scans_baseline ON scans(plate_number, is_baseline)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_inspections_plate ON inspections(plate_number)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_alerts_plate ON alerts(plate_number)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_alerts_ack ON alerts(acknowledged)")


# ============================================================
# TRUCK OPERATIONS
# ============================================================
def upsert_truck(plate, driver=None, origin=None, destination=None, cargo_type=None):
    """Create or update a truck record."""
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT plate_number FROM trucks WHERE plate_number = ?", (plate,)
        ).fetchone()
        now = datetime.utcnow().isoformat()
        if existing:
            conn.execute("""
                UPDATE trucks SET driver_name = COALESCE(?, driver_name),
                    origin_country = COALESCE(?, origin_country),
                    destination = COALESCE(?, destination),
                    cargo_type = COALESCE(?, cargo_type)
                WHERE plate_number = ?
            """, (driver, origin, destination, cargo_type, plate))
        else:
            conn.execute("""
                INSERT INTO trucks (plate_number, driver_name, origin_country,
                    destination, cargo_type, first_registered, total_scans)
                VALUES (?, ?, ?, ?, ?, ?, 0)
            """, (plate, driver, origin, destination, cargo_type, now))


def get_truck(plate):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM trucks WHERE plate_number = ?", (plate,)
        ).fetchone()
        return dict(row) if row else None


def list_trucks(limit=200):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM trucks ORDER BY first_registered DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def search_trucks(query, limit=50):
    """Free-text search by plate, driver, origin."""
    with get_conn() as conn:
        q = f"%{query}%"
        rows = conn.execute("""
            SELECT * FROM trucks
            WHERE plate_number LIKE ? OR driver_name LIKE ? OR origin_country LIKE ?
            ORDER BY first_registered DESC LIMIT ?
        """, (q, q, q, limit)).fetchall()
        return [dict(r) for r in rows]


# ============================================================
# SCAN OPERATIONS
# ============================================================
def save_scan(scan_id, plate, checkpoint, scan_type, weight_kg, image_path,
              manifest, operator, is_baseline=False):
    """Persist a scan event."""
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO scans (scan_id, plate_number, checkpoint_id, scan_type,
                weight_kg, image_path, manifest_json, operator, timestamp, is_baseline)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (scan_id, plate, checkpoint, scan_type, weight_kg, str(image_path),
              json.dumps(manifest), operator, now, 1 if is_baseline else 0))
        conn.execute(
            "UPDATE trucks SET total_scans = total_scans + 1 WHERE plate_number = ?",
            (plate,)
        )


def get_baseline_scan(plate):
    """Get the baseline (first/reference) scan for a truck."""
    with get_conn() as conn:
        row = conn.execute("""
            SELECT * FROM scans
            WHERE plate_number = ? AND is_baseline = 1
            ORDER BY timestamp ASC LIMIT 1
        """, (plate,)).fetchone()
        if row:
            d = dict(row)
            d["manifest"] = json.loads(d["manifest_json"])
            return d
        return None


def get_scan_history(plate, limit=20):
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT * FROM scans WHERE plate_number = ?
            ORDER BY timestamp DESC LIMIT ?
        """, (plate, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["manifest"] = json.loads(d["manifest_json"])
            out.append(d)
        return out


def get_latest_scan(plate):
    with get_conn() as conn:
        row = conn.execute("""
            SELECT * FROM scans WHERE plate_number = ?
            ORDER BY timestamp DESC LIMIT 1
        """, (plate,)).fetchone()
        if row:
            d = dict(row)
            d["manifest"] = json.loads(d["manifest_json"])
            return d
        return None


# ============================================================
# INSPECTION OPERATIONS
# ============================================================
def save_inspection(inspection_id, plate, reference_scan, current_scan,
                    checkpoint, decision, match_ratio, missing_count,
                    added_count, changed_count, rearranged_cnt,
                    weight_diff_pct, changes, bboxes, operator):
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO inspections (inspection_id, plate_number, reference_scan,
                current_scan, checkpoint_id, decision, match_ratio, missing_count,
                added_count, changed_count, rearranged_cnt, weight_diff_pct,
                changes_json, bboxes_json, operator, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (inspection_id, plate, reference_scan, current_scan, checkpoint,
              decision, match_ratio, missing_count, added_count, changed_count,
              rearranged_cnt, weight_diff_pct, json.dumps(changes),
              json.dumps(bboxes), operator, now))


def list_inspections(limit=100, plate=None, decision=None):
    with get_conn() as conn:
        query = "SELECT * FROM inspections"
        params = []
        filters = []
        if plate:
            filters.append("plate_number = ?")
            params.append(plate)
        if decision:
            filters.append("decision = ?")
            params.append(decision)
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["changes"] = json.loads(d["changes_json"])
            d["bboxes"] = json.loads(d.get("bboxes_json") or "[]")
            out.append(d)
        return out


def get_inspection(inspection_id):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,)
        ).fetchone()
        if row:
            d = dict(row)
            d["changes"] = json.loads(d["changes_json"])
            d["bboxes"] = json.loads(d.get("bboxes_json") or "[]")
            return d
        return None


# ============================================================
# ALERT OPERATIONS
# ============================================================
def create_alert(alert_id, inspection_id, plate, severity, alert_type, message):
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO alerts (alert_id, inspection_id, plate_number, severity,
                alert_type, message, timestamp, acknowledged)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0)
        """, (alert_id, inspection_id, plate, severity, alert_type, message, now))


def list_alerts(unack_only=False, limit=200):
    with get_conn() as conn:
        q = "SELECT * FROM alerts"
        if unack_only:
            q += " WHERE acknowledged = 0"
        q += " ORDER BY timestamp DESC LIMIT ?"
        rows = conn.execute(q, (limit,)).fetchall()
        return [dict(r) for r in rows]


def acknowledge_alert(alert_id):
    with get_conn() as conn:
        conn.execute("UPDATE alerts SET acknowledged = 1 WHERE alert_id = ?", (alert_id,))


def unack_alert_count():
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM alerts WHERE acknowledged = 0").fetchone()
        return row["c"] if row else 0


# ============================================================
# AUDIT LOG
# ============================================================
def log_action(actor, action, entity=None, entity_id=None, details=None):
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO audit_log (actor, action, entity, entity_id, details, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (actor, action, entity, entity_id, details, now))


def list_audit_logs(limit=200):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


# ============================================================
# DASHBOARD STATS
# ============================================================
def get_dashboard_stats():
    """Aggregate stats for the dashboard."""
    with get_conn() as conn:
        stats = {}
        stats["total_trucks"] = conn.execute("SELECT COUNT(*) AS c FROM trucks").fetchone()["c"]
        stats["total_scans"] = conn.execute("SELECT COUNT(*) AS c FROM scans").fetchone()["c"]
        stats["total_inspections"] = conn.execute("SELECT COUNT(*) AS c FROM inspections").fetchone()["c"]
        stats["pass_count"] = conn.execute("SELECT COUNT(*) AS c FROM inspections WHERE decision='PASS'").fetchone()["c"]
        stats["warning_count"] = conn.execute("SELECT COUNT(*) AS c FROM inspections WHERE decision='WARNING'").fetchone()["c"]
        stats["fail_count"] = conn.execute("SELECT COUNT(*) AS c FROM inspections WHERE decision='FAIL'").fetchone()["c"]
        stats["unack_alerts"] = unack_alert_count()
        # Decision breakdown by checkpoint
        cp_rows = conn.execute("""
            SELECT checkpoint_id, decision, COUNT(*) AS c
            FROM inspections GROUP BY checkpoint_id, decision
        """).fetchall()
        stats["by_checkpoint"] = [dict(r) for r in cp_rows]
        return stats
