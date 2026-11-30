import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "surveillance.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()

    finally:
        conn.close()

    return DB_PATH


def insert_event(camera_id, event_type, occurred_at):
    conn = get_connection()

    try:
        cursor = conn.execute(
            """
            INSERT INTO events (camera_id, event_type, occurred_at)
            VALUES (?, ?, ?)
            """,
            (camera_id, event_type, occurred_at)
        )

        conn.commit()

        row = conn.execute(
            "SELECT * FROM events WHERE id = ?",
            (cursor.lastrowid,)
        ).fetchone()

        return dict(row)

    finally:
        conn.close()


def get_events(limit=50):
    conn = get_connection()

    try:
        rows = conn.execute(
            """
            SELECT * FROM events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()