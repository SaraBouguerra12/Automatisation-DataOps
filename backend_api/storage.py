from contextlib import contextmanager
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "moderation.db"


@contextmanager
def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:
        with connection:
            yield connection
    finally:
        connection.close()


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
        # Migration compatible : les anciennes analyses restent non annot?es.
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(analyses)"
            ).fetchall()
        }

        if "ground_truth" not in columns:
            connection.execute("""
                ALTER TABLE analyses
                ADD COLUMN ground_truth INTEGER
                CHECK (ground_truth IN (0, 1))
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


def set_ground_truth(analysis_id, ground_truth):
    """Enregistre la classe de r?f?rence valid?e par un humain."""
    if type(ground_truth) is not int or ground_truth not in (0, 1):
        raise ValueError("ground_truth doit ?tre ?gal ? 0 ou 1.")

    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE analyses
            SET ground_truth = ?
            WHERE id = ?
        """, (ground_truth, analysis_id))

        return cursor.rowcount > 0


def get_performance_metrics():
    """?value les pr?dictions uniquement sur les analyses annot?es."""
    with get_connection() as connection:
        total_count = connection.execute("""
            SELECT COUNT(*) FROM analyses
        """).fetchone()[0]

        rows = connection.execute("""
            SELECT label, ground_truth
            FROM analyses
            WHERE ground_truth IS NOT NULL
            ORDER BY id
        """).fetchall()

    annotated_count = len(rows)
    coverage = (
        annotated_count / total_count
        if total_count else 0.0
    )

    if annotated_count == 0:
        return {
            "status": "insufficient_data",
            "total_count": total_count,
            "annotated_count": 0,
            "coverage": coverage,
            "metrics": None,
            "confusion_matrix": None,
            "classes": {
                "0": "non_hateful",
                "1": "hateful"
            }
        }

    tn = fp = fn = tp = 0

    for row in rows:
        predicted = int(row["label"])
        actual = int(row["ground_truth"])

        if predicted == 0 and actual == 0:
            tn += 1
        elif predicted == 1 and actual == 0:
            fp += 1
        elif predicted == 0 and actual == 1:
            fn += 1
        else:
            tp += 1

    accuracy = (tp + tn) / annotated_count
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    return {
        "status": "available",
        "total_count": total_count,
        "annotated_count": annotated_count,
        "coverage": coverage,
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        },
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp
        },
        "classes": {
            "0": "non_hateful",
            "1": "hateful"
        }
    }
