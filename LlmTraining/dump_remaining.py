"""List the unique queries that are still not verified (mismatch / tsql_error / gold_error)."""
import json, sys

sys.stdout.reconfigure(encoding="utf-8")
rs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
seen = {}
for r in rs:
    if r["status"] in ("mismatch", "tsql_error", "gold_error"):
        k = (r["db_id"], " ".join(r["sqlite"].split()).lower())
        seen.setdefault(k, []).append(r)
print("unique", len(seen), "examples", sum(len(v) for v in seen.values()))
for i, v in enumerate(seen.values()):
    r = v[0]
    print(f"#{i} {r['status']} x{len(v)} [{r['db_id']}] {r['question']}")
    print("   S:", " ".join(r["sqlite"].split()))
    print("   T:", r["tsql"])
    if r["status"] != "mismatch":
        print("   E:", (r["error"] or "")[-150:])
