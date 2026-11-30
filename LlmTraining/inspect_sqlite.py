"""Survey declared SQLite column types / keys / row counts across all Spider databases (to design the SQL Server import)."""
import sqlite3, sys, re
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])  # .../spider_data/test_database
types, problems = Counter(), Counter()
rows_per_db, fk_pragma, tables = {}, 0, 0
for dbdir in sorted(p for p in root.iterdir() if p.is_dir()):
    f = dbdir / f"{dbdir.name}.sqlite"
    con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
    con.text_factory = bytes
    total = 0
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        t = t.decode()
        tables += 1
        for cid, name, typ, nn, dflt, pk in con.execute(f'PRAGMA table_info("{t}")'):
            types[re.sub(r"\(.*", "", typ.decode().upper()).strip() or "<none>"] += 1
        fk_pragma += len(con.execute(f'PRAGMA foreign_key_list("{t}")').fetchall())
        n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        total += n
        # non-UTF8 text
        try:
            for row in con.execute(f'SELECT * FROM "{t}" LIMIT 2000'):
                for v in row:
                    if isinstance(v, bytes):
                        try: v.decode("utf-8")
                        except UnicodeDecodeError: problems[f"{dbdir.name}.{t}: non-utf8"] += 1; break
        except Exception as e:
            problems[f"{dbdir.name}.{t}: {e}"] += 1
    rows_per_db[dbdir.name] = total
    con.close()

print("tables:", tables, "fk (pragma):", fk_pragma)
print("declared types:", types.most_common(40))
big = sorted(rows_per_db.items(), key=lambda x: -x[1])[:10]
print("largest dbs (rows):", big, "total rows:", sum(rows_per_db.values()))
print("problems:", len(problems), list(problems)[:15])
