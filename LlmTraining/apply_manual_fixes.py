"""Apply manual_fixes.json to the converted queries that automatic conversion could not verify.

Each fix is run on SQL Server first; a fix that fails to execute is reported and NOT applied.
Usage: python apply_manual_fixes.py <spider_tsql.jsonl> <manual_fixes.json>   (file is updated in place)
"""
import json
import sys
from collections import Counter

import pyodbc

sys.stdout.reconfigure(encoding="utf-8")
SERVER = r"(localdb)\MSSQLLocalDB"
BAD = ("mismatch", "tsql_error", "gold_error", "parse_error", "worker_error")


def key(db_id, sql):
    return db_id, " ".join(sql.split()).lower().rstrip(";").strip()


def main():
    path, fixes_path = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    fixes = {key(f["db_id"], f["sqlite"]): f for f in json.load(open(fixes_path, encoding="utf-8"))}

    ok_fixes, used = {}, Counter()
    for k, f in fixes.items():
        con = pyodbc.connect(f"DRIVER={{ODBC Driver 18 for SQL Server}};SERVER={SERVER};DATABASE=spider_{f['db_id']};"
                             "Trusted_Connection=yes;TrustServerCertificate=yes;", autocommit=True)
        try:
            cur = con.cursor()
            cur.execute(f["tsql"])
            res = cur.fetchmany(3)
            ok_fixes[k] = f
            print(f"OK   [{f['db_id']}] {len(res)}+ rows, e.g. {[tuple(r) for r in res][:2]}")
        except Exception as e:
            print(f"FAIL [{f['db_id']}] {f['tsql'][:90]}\n     {str(e)[:200]}")
        finally:
            con.close()

    for r in rows:
        k = key(r["db_id"], r["sqlite"])
        if k in ok_fixes and (r["status"] in BAD or r["status"] == "manual"):
            r["tsql"] = ok_fixes[k]["tsql"]
            r["status"] = "manual"
            r["manual_why"] = ok_fixes[k]["why"]
            r["error"] = None
            used[k] += 1

    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    unused = [f for k, f in ok_fixes.items() if not used[k]]
    print(f"\napplied {sum(used.values())} rows from {len(used)} fixes; unused fixes: {len(unused)}")
    for f in unused:
        print("  unused:", f["db_id"], f["sqlite"][:80])
    st = Counter(r["status"] for r in rows)
    print("status:", dict(st.most_common()))
    for r in rows:
        if r["status"] in BAD:
            print("  STILL BAD:", r["status"], r["db_id"], r["sqlite"][:100])


if __name__ == "__main__":
    main()
