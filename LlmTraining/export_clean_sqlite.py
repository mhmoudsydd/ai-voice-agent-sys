"""Copy each imported spider_<db> database from SQL Server back into a fresh SQLite file with clean types
(numbers as numbers, "null" words as NULL, dates as ISO text), so the original SQLite gold query and our
T-SQL can be compared on exactly the same data.

Usage: python export_clean_sqlite.py <out dir> [--workers 6]
"""
import datetime as dt
import decimal
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyodbc

SERVER = r"(localdb)\MSSQLLocalDB"
CS = "DRIVER={{ODBC Driver 18 for SQL Server}};SERVER={s};DATABASE={d};Trusted_Connection=yes;TrustServerCertificate=yes;"

AFFINITY = {"int": "INTEGER", "bigint": "INTEGER", "bit": "INTEGER", "float": "REAL", "decimal": "REAL",
            "date": "TEXT", "datetime2": "TEXT", "varbinary": "BLOB"}


def conv(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, dt.datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, dt.date):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, str):
        return v.rstrip()  # SQL Server '=' ignores trailing spaces, SQLite does not
    return v


def export(db, out_dir):
    ms = pyodbc.connect(CS.format(s=SERVER, d=db), autocommit=True)
    path = Path(out_dir) / f"{db[len('spider_'):]}.sqlite"
    path.unlink(missing_ok=True)
    lite = sqlite3.connect(path)
    cur = ms.cursor()
    tables = [r[0] for r in cur.execute("SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_TYPE='BASE TABLE' ORDER BY TABLE_NAME").fetchall()]
    for t in tables:
        cols = cur.execute("SELECT COLUMN_NAME, DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME=? ORDER BY ORDINAL_POSITION", t).fetchall()
        # NOCASE: SQL Server's default collation (CI) treats 'Electric' and 'electric' as the same value in
        # =, GROUP BY and DISTINCT — the clean copy must behave the same for a fair comparison
        defs = ", ".join(f'"{c}" {AFFINITY.get(ty, "TEXT COLLATE NOCASE")}' for c, ty in cols)
        lite.execute(f'CREATE TABLE "{t}" ({defs})')
        rows = cur.execute(f"SELECT * FROM [dbo].[{t.replace(']', ']]')}]").fetchall()
        if rows:
            lite.executemany(f'INSERT INTO "{t}" VALUES ({",".join("?" * len(cols))})', [tuple(conv(v) for v in r) for r in rows])
    lite.commit()
    lite.close()
    ms.close()
    return db


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    ms = pyodbc.connect(CS.format(s=SERVER, d="master"), autocommit=True)
    dbs = [r[0] for r in ms.cursor().execute("SELECT name FROM sys.databases WHERE name LIKE 'spider[_]%' ORDER BY name").fetchall()]
    ms.close()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, db in enumerate(pool.map(export, dbs, [out_dir] * len(dbs)), 1):
            if n % 40 == 0 or n == len(dbs):
                print(f"[{n}/{len(dbs)}] {db}", flush=True)


if __name__ == "__main__":
    main()
