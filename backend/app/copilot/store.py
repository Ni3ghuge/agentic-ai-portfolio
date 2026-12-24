"""SQLite store for the job pipeline and call log.

One table, `jobs`: every row is a job (or a recruiter call about a job) moving
through the pipeline: saved -> applied -> called -> interview -> offer / rejected.

Interview point: the agents never write SQL themselves here. They call these small,
typed functions (a "tool layer"), so the database stays safe and easy to test.
"""

import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

STATUSES = ("saved", "applied", "called", "interview", "offer", "rejected", "skipped")
FIELDS = (
    "company", "role", "source", "link", "jd", "match_score", "missing_skills",
    "status", "recruiter", "phone", "notes", "questions", "message", "follow_up",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',          -- naukri, indeed, recruiter call ...
    link TEXT NOT NULL DEFAULT '',
    jd TEXT NOT NULL DEFAULT '',
    match_score INTEGER,                      -- 0-100, from the JD analyst agent
    missing_skills TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'saved',
    recruiter TEXT NOT NULL DEFAULT '',
    phone TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    questions TEXT NOT NULL DEFAULT '',       -- questions asked in the interview, one per line
    message TEXT NOT NULL DEFAULT '',         -- approved recruiter message
    follow_up TEXT NOT NULL DEFAULT '',       -- YYYY-MM-DD
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS emails (           -- emails already handled by the inbox reader
    message_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    sender TEXT NOT NULL DEFAULT '',
    subject TEXT NOT NULL DEFAULT '',
    received TEXT NOT NULL DEFAULT '',
    job_id INTEGER,                           -- the pipeline row it created, if any
    processed_at TEXT NOT NULL
);
"""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _clean(data: dict) -> dict:
    out = {k: v for k, v in data.items() if k in FIELDS and v is not None}
    if "status" in out and out["status"] not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    if out.get("link") and not str(out["link"]).lower().startswith(("https://", "http://")):
        out["link"] = ""  # only web links, never javascript: or file: URLs
    if "match_score" in out and out["match_score"] != "":
        out["match_score"] = max(0, min(100, int(out["match_score"])))
    return out


def add_job(path: Path, data: dict) -> dict:
    row = _clean(data)
    now = datetime.now().isoformat(timespec="seconds")
    row.update(created_at=now, updated_at=now)
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    with closing(_connect(path)) as conn:
        with conn:  # commits the transaction before we read the row back
            cur = conn.execute(f"INSERT INTO jobs ({cols}) VALUES ({marks})", list(row.values()))
        return _row(conn, cur.lastrowid)


def update_job(path: Path, job_id: int, data: dict) -> dict:
    row = _clean(data)
    if not row:
        return get_job(path, job_id)
    row["updated_at"] = datetime.now().isoformat(timespec="seconds")
    sets = ", ".join(f"{k} = ?" for k in row)
    with closing(_connect(path)) as conn:
        with conn:
            conn.execute(f"UPDATE jobs SET {sets} WHERE id = ?", [*row.values(), job_id])
        return _row(conn, job_id)


def delete_job(path: Path, job_id: int) -> None:
    with closing(_connect(path)) as conn, conn:
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))


def _row(conn: sqlite3.Connection, job_id: int) -> dict:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise KeyError(job_id)
    return dict(row)


def get_job(path: Path, job_id: int) -> dict:
    with closing(_connect(path)) as conn:
        return _row(conn, job_id)


def list_jobs(path: Path) -> list[dict]:
    with closing(_connect(path)) as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY updated_at DESC").fetchall()
    return [dict(r) for r in rows]


def stats(path: Path, today: date | None = None) -> dict:
    """Numbers the mentor agent and the dashboard use."""
    today = today or date.today()
    week_ago = (today - timedelta(days=7)).isoformat()
    with closing(_connect(path)) as conn:
        by_status = dict(conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
        this_week = dict(
            conn.execute("SELECT status, COUNT(*) FROM jobs WHERE updated_at >= ? GROUP BY status", (week_ago,)).fetchall()
        )
        due = conn.execute(
            "SELECT id, company, role, status, follow_up FROM jobs "
            "WHERE follow_up != '' AND follow_up <= ? AND status NOT IN ('offer', 'rejected', 'skipped') "
            "ORDER BY follow_up",
            (today.isoformat(),),
        ).fetchall()
        questions = [
            q.strip()
            for (text,) in conn.execute("SELECT questions FROM jobs WHERE questions != ''").fetchall()
            for q in text.splitlines()
            if q.strip()
        ]
    return {
        "by_status": {s: by_status.get(s, 0) for s in STATUSES},
        "this_week": {s: this_week.get(s, 0) for s in STATUSES},
        "follow_ups_due": [dict(r) for r in due],
        "interview_questions": questions[-30:],
    }


def unseen_emails(path: Path, messages: list[dict]) -> list[dict]:
    """Drop emails processed in an earlier run, so a morning run never adds duplicates."""
    if not messages:
        return []
    with closing(_connect(path)) as conn:
        ids = [m["message_id"] for m in messages]
        marks = ", ".join("?" for _ in ids)
        seen = {r[0] for r in conn.execute(f"SELECT message_id FROM emails WHERE message_id IN ({marks})", ids)}
    return [m for m in messages if m["message_id"] not in seen]


def mark_email(path: Path, message: dict, job_id: int | None = None) -> None:
    with closing(_connect(path)) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO emails (message_id, kind, sender, subject, received, job_id, processed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (message["message_id"], message["kind"], message["sender"], message["subject"],
             message["received"], job_id, datetime.now().isoformat(timespec="seconds")),
        )
