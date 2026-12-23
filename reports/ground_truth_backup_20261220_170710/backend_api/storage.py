import sqlite3
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "moderation.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                text TEXT NOT NULL,
                label INTEGER NOT NULL,
                probability REAL NOT NULL,
                threshold REAL NOT NULL,
                decision TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                status TEXT NOT NULL,
                review_action TEXT,
                review_note TEXT,
                reviewed_at TEXT
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_analyses_status
            ON analyses(status)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_analyses_created_at
            ON analyses(created_at)
        """)


def create_analysis(
    image_filename,
    text,
    label,
    probability,
    threshold,
    decision,
    model_name,
    model_version
):
    status = "pending" if decision == "review_required" else "not_required"

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO analyses (
                created_at, image_filename, text, label,
                probability, threshold, decision,
                model_name, model_version, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(),
            image_filename,
            text,
            label,
            probability,
            threshold,
            decision,
            model_name,
            model_version,
            status
        ))
        return cursor.lastrowid


def list_reviews(status="pending"):
    status_mapping = {
        "pending": "pending",
        "validated": "approved",
        "rejected": "rejected",
        "check": "verification_requested"
    }

    with get_connection() as connection:
        if status == "all":
            rows = connection.execute("""
                SELECT * FROM analyses
                ORDER BY created_at DESC
            """).fetchall()
        elif status in status_mapping:
            rows = connection.execute("""
                SELECT * FROM analyses
                WHERE status = ?
                ORDER BY created_at DESC
            """, (status_mapping[status],)).fetchall()
        else:
            raise ValueError("Filtre de revision invalide.")

        return [dict(row) for row in rows]

def get_review(analysis_id):
    with get_connection() as connection:
        row = connection.execute("""
            SELECT * FROM analyses WHERE id = ?
        """, (analysis_id,)).fetchone()
        return dict(row) if row else None


def update_review(analysis_id, action, note=None):
    allowed_actions = {
        "approved",
        "rejected",
        "verification_requested"
    }

    if action not in allowed_actions:
        raise ValueError("Action de revision invalide.")

    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE analyses
            SET status = ?,
                review_action = ?,
                review_note = ?,
                reviewed_at = ?
            WHERE id = ? AND decision = 'review_required'
        """, (
            action,
            action,
            note,
            datetime.now(timezone.utc).isoformat(),
            analysis_id
        ))
        return cursor.rowcount > 0


def list_history(limit=100):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM analyses
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()
        return [dict(row) for row in rows]


def get_dashboard_stats(recent_limit=5):
    with get_connection() as connection:
        stats = connection.execute("""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN decision = 'review_required' THEN 1 ELSE 0 END), 0) AS flagged,
                COALESCE(SUM(CASE WHEN decision = 'no_flag' THEN 1 ELSE 0 END), 0) AS not_flagged,
                COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending_review,
                COALESCE(SUM(CASE WHEN status = 'approved' THEN 1 ELSE 0 END), 0) AS approved,
                COALESCE(SUM(CASE WHEN status = 'rejected' THEN 1 ELSE 0 END), 0) AS rejected,
                COALESCE(SUM(CASE WHEN status = 'verification_requested' THEN 1 ELSE 0 END), 0) AS verification_requested
            FROM analyses
        """).fetchone()

        recent = connection.execute("""
            SELECT *
            FROM analyses
            ORDER BY created_at DESC
            LIMIT ?
        """, (recent_limit,)).fetchall()

        return {
            "stats": dict(stats),
            "recent": [dict(row) for row in recent]
        }
