"""Create a small, fictional retail sales database for the Text-to-SQL agent."""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

CITIES = ["Pune", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Chennai", "Kolkata"]
SEGMENTS = ["Consumer", "Corporate", "Small Business"]
PRODUCTS = [
    ("Laptop Pro 14", "Electronics", 72000), ("Wireless Mouse", "Electronics", 1200),
    ("Noise-Cancelling Headphones", "Electronics", 9500), ("4K Monitor 27", "Electronics", 28000),
    ("Mechanical Keyboard", "Electronics", 5400), ("USB-C Dock", "Electronics", 7800),
    ("Ergonomic Chair", "Furniture", 18500), ("Standing Desk", "Furniture", 32000),
    ("Bookshelf", "Furniture", 6500), ("Desk Lamp", "Furniture", 2100),
    ("A4 Paper (500)", "Office Supplies", 420), ("Gel Pens (10)", "Office Supplies", 180),
    ("Whiteboard", "Office Supplies", 3200), ("Notebook Pack", "Office Supplies", 350),
    ("Printer Ink", "Office Supplies", 1900), ("Filing Cabinet", "Furniture", 9800),
]
FIRST = ["Aarav", "Diya", "Rohan", "Isha", "Kabir", "Meera", "Arjun", "Sara", "Vivaan", "Anaya", "Neel", "Riya"]
LAST = ["Sharma", "Patel", "Iyer", "Reddy", "Khan", "Das", "Joshi", "Nair", "Gupta", "Kulkarni"]


def create_sales_db(path: Path, seed: int = 42) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, segment TEXT, signup_date TEXT);
            CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER,
                                 quantity INTEGER, order_date TEXT, status TEXT);
            CREATE TABLE tickets (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, priority TEXT,
                                  description TEXT, status TEXT, created_at TEXT);
            """
        )
        start = date(2025, 1, 1)
        customers = [
            (i, f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.choice(CITIES), rng.choice(SEGMENTS),
             (start + timedelta(days=rng.randint(0, 500))).isoformat())
            for i in range(1, 201)
        ]
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", customers)
        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?)",
            [(i, n, c, p) for i, (n, c, p) in enumerate(PRODUCTS, start=1)],
        )
        statuses = ["delivered"] * 80 + ["shipped"] * 10 + ["delayed"] * 6 + ["returned"] * 4
        orders = [
            (i, rng.randint(1, 200), rng.randint(1, len(PRODUCTS)), rng.randint(1, 5),
             (start + timedelta(days=rng.randint(0, 699))).isoformat(), rng.choice(statuses))
            for i in range(1, 2001)
        ]
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
        conn.commit()
    finally:
        conn.close()
