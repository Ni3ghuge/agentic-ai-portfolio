"""Tools the agent can call. Plain, typed, testable Python functions."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PRIORITIES = {"low", "medium", "high"}


def create_ticket(db_path: Path, title: str, priority: str, description: str) -> int:
    """Write action: only ever called AFTER a human approved it."""
    priority = priority.lower() if priority.lower() in PRIORITIES else "medium"
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.execute(
            "INSERT INTO tickets (title, priority, description, status, created_at) VALUES (?, ?, ?, 'open', ?)",
            (title[:200], priority, description[:2000], datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        conn.commit()
        return int(cursor.lastrowid)
    finally:
        conn.close()
