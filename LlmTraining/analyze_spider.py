"""Step 1 check: how many Spider questions fit the agent's scope (one simple SELECT, few JOINs, no nesting/set ops)."""
import json, re, sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])  # .../spider_data
files = ["train_spider.json", "train_others.json", "dev.json", "test.json"]

def complexity(sql: str) -> str:
    s = " " + re.sub(r"\s+", " ", sql.upper()) + " "
    if s.count(" SELECT ") > 1 or re.search(r" (UNION|INTERSECT|EXCEPT) ", s):
        return "nested/set"
    joins = s.count(" JOIN ")
    if joins > 2:
        return "3+ joins"
    if " HAVING " in s:
        return "having"
    return f"{joins} join"

total = Counter()
dbs = Counter()
for f in files:
    data = json.loads((root / f).read_text(encoding="utf-8"))
    c = Counter(complexity(x["query"]) for x in data)
    for x in data:
        dbs[x["db_id"]] += 1
    total.update(c)
    print(f"{f}: {len(data)} -> {dict(c)}")

print("ALL:", dict(total), "sum", sum(total.values()))
keep = sum(v for k, v in total.items() if k.endswith("join"))
print(f"in scope (0-2 joins, no nesting/having): {keep}")
print(f"distinct db_ids: {len(dbs)}")

# sample a few in-scope examples
data = json.loads((root / "train_spider.json").read_text(encoding="utf-8"))
for x in [d for d in data if complexity(d["query"]).endswith("join")][::900][:8]:
    print(f"  [{x['db_id']}] {x['question']}  ->  {x['query']}")
