"""Text-to-SQL safety layer: validate LLM-generated SQL before it touches the database.

Interview point: never trust the LLM with permissions. Security is enforced in
code (this validator) AND in the database (read-only connection + table authorizer),
not in the prompt. The validator is a fast first check with clear errors for the LLM.
Regex can miss cases such as `FROM customers, sqlite_master`, so SQLite has the final say.
"""

import re
import sqlite3
from pathlib import Path

SCHEMA = """\
customers(id INTEGER, name TEXT, city TEXT, segment TEXT, signup_date TEXT 'YYYY-MM-DD')
products(id INTEGER, name TEXT, category TEXT, price REAL)
orders(id INTEGER, customer_id INTEGER -> customers.id, product_id INTEGER -> products.id,
       quantity INTEGER, order_date TEXT 'YYYY-MM-DD', status TEXT 'delivered|shipped|delayed|returned')
tickets(id INTEGER, title TEXT, priority TEXT 'low|medium|high', description TEXT, status TEXT, created_at TEXT)
Business rule: revenue = orders.quantity * products.price (prices are in Indian rupees)"""

ALLOWED_TABLES = {"customers", "products", "orders", "tickets"}
MAX_ROWS = 100

FORBIDDEN_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|truncate|vacuum|reindex)\b",
    re.IGNORECASE,
)
TABLE_RE = re.compile(r"\b(?:from|join)\s+([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
CTE_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+as\s*\(", re.IGNORECASE)
LIMIT_RE = re.compile(r"\blimit\s+\d+", re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


class SQLValidationError(ValueError):
    pass


def clean_sql(raw: str) -> str:
    """Strip markdown fences and trailing semicolons that LLMs often add."""
    match = FENCE_RE.search(raw)
    sql = match.group(1) if match else raw
    return sql.strip().rstrip(";").strip()


def validate_sql(raw: str) -> str:
    sql = clean_sql(raw)
    if not sql:
        raise SQLValidationError("Empty query")
    if ";" in sql:
        raise SQLValidationError("Only one statement is allowed")
    if not re.match(r"^(select|with)\b", sql, re.IGNORECASE):
        raise SQLValidationError("Only SELECT queries are allowed")
    if FORBIDDEN_RE.search(sql):
        raise SQLValidationError("Query contains a forbidden keyword (write/DDL operation)")
    tables = {t.lower() for t in TABLE_RE.findall(sql)}
    ctes = {c.lower() for c in CTE_RE.findall(sql)}
    unknown = tables - ALLOWED_TABLES - ctes
    if unknown:
        raise SQLValidationError(f"Unknown or disallowed table(s): {', '.join(sorted(unknown))}")
    if not LIMIT_RE.search(sql):
        sql = f"{sql} LIMIT {MAX_ROWS}"
    return sql


def _authorize(action: int, table: str | None, *_: str | None) -> int:
    """SQLite calls this for everything a query touches. Allow only reads of our tables."""
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and (table or "").lower() in ALLOWED_TABLES:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def run_readonly(db_path: Path, sql: str) -> tuple[list[str], list[list]]:
    # mode=ro: even if a write slipped past the validator, SQLite would refuse it.
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        conn.set_authorizer(_authorize)
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description or []]
        rows = [list(r) for r in cursor.fetchmany(MAX_ROWS)]
        return columns, rows
    finally:
        conn.close()
