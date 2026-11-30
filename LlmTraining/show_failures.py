"""Group the conversion failures by error message and print a few examples of each."""
import json, re, sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")
path, status = sys.argv[1], sys.argv[2]  # status: tsql_error | mismatch | gold_error
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 3
groups = defaultdict(list)
for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    if r["status"] != status:
        continue
    err = r["error"] or ""
    m = re.search(r"\[SQL Server\](.*?)\s*\(\d+\)", err)
    msg = m.group(1) if m else err
    msg = re.sub(r"'[^']*'", "'X'", msg)[:120]
    groups[msg].append(r)
for msg, rs in sorted(groups.items(), key=lambda x: -len(x[1])):
    print(f"\n=== {len(rs)}  {msg}")
    for r in rs[:limit]:
        print(f"  [{r['db_id']}] {r['question']}")
        print(f"    sqlite: {r['sqlite']}")
        print(f"    tsql  : {r['tsql']}")
        if status != "mismatch":
            print(f"    error : {(r['error'] or '')[-160:]}")
