import sqlite3
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "storage" / "aura.db"


def get_connection():
    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                status TEXT NOT NULL,
                uploaded_at TEXT NOT NULL
            )
        """)


def save_video(
    video_id,
    filename,
    storage_path,
    size_bytes
):
    uploaded_at = datetime.now(
        timezone.utc
    ).isoformat()

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO videos (
                video_id,
                filename,
                storage_path,
                size_bytes,
                status,
                uploaded_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            video_id,
            filename,
            str(storage_path),
            size_bytes,
            "uploaded",
            uploaded_at
        ))


def list_videos():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                video_id,
                filename,
                size_bytes,
                status,
                uploaded_at
            FROM videos
            ORDER BY uploaded_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_video(video_id):
    with get_connection() as connection:
        row = connection.execute("""
            SELECT *
            FROM videos
            WHERE video_id = ?
        """, (video_id,)).fetchone()

    return dict(row) if row else None


def update_video_status(video_id, status):
    with get_connection() as connection:
        connection.execute("""
            UPDATE videos
            SET status = ?
            WHERE video_id = ?
        """, (status, video_id))


initialize_database()
