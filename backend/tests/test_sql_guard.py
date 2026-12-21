import sqlite3

import pytest

from app.agent.seed import create_sales_db
from app.agent.sql import SQLValidationError, run_readonly, validate_sql


def test_select_gets_limit_added():
    assert validate_sql("SELECT * FROM orders").endswith("LIMIT 100")


def test_markdown_fences_and_semicolon_removed():
    assert validate_sql("```sql\nSELECT id FROM products LIMIT 5;\n```") == "SELECT id FROM products LIMIT 5"


def test_cte_names_allowed():
    sql = "WITH monthly AS (SELECT order_date FROM orders) SELECT * FROM monthly"
    assert validate_sql(sql).startswith("WITH")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "DROP TABLE customers",
        "SELECT * FROM orders; DROP TABLE orders",
        "UPDATE products SET price = 0",
        "SELECT * FROM sqlite_master",
        "PRAGMA table_info(orders)",
    ],
)
def test_dangerous_sql_blocked(sql):
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


def test_database_blocks_tables_the_regex_misses(tmp_path):
    db = tmp_path / "sales.db"
    create_sales_db(db)
    sql = validate_sql("SELECT m.sql FROM customers c, sqlite_master m")  # the comma hides the 2nd table
    with pytest.raises(sqlite3.DatabaseError, match="prohibited"):
        run_readonly(db, sql)


def test_database_allows_joins_and_ctes(tmp_path):
    db = tmp_path / "sales.db"
    create_sales_db(db)
    sql = """WITH m AS (SELECT strftime('%Y-%m', order_date) AS month, SUM(o.quantity * p.price) AS revenue
             FROM orders o JOIN products p ON p.id = o.product_id GROUP BY month)
             SELECT * FROM m ORDER BY revenue DESC"""
    assert len(run_readonly(db, validate_sql(sql))[1]) == 24  # Jan 2025 to Dec 2026
    assert run_readonly(db, "SELECT COUNT(*) FROM orders")[1] == [[2000]]
