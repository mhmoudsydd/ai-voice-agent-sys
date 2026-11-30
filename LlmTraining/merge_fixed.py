"""Join egy_fixed.jsonl (from fix_egyptian.ipynb on Kaggle) with the Spider T-SQL data.

Every question is kept. A question whose Egyptian variants were all rejected keeps its English question
(en_only = true) so it still trains the SQL part.

Usage: python merge_fixed.py [--fixed data/egy_fixed.jsonl] [--tsql data/converted/spider_tsql.jsonl] [--out data/final.jsonl]
Writes {id, split, db, q, sql, egy:[...], en_only} per line and prints stats.
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from egy_checks import HARD, normalize, problems  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def main():
    data = os.path.join(HERE, "data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", default=os.path.join(data, "egy_fixed.jsonl"))
    ap.add_argument("--tsql", default=os.path.join(data, "converted", "spider_tsql.jsonl"))
    ap.add_argument("--out", default=os.path.join(data, "final.jsonl"))
    a = ap.parse_args()

    fixed = {}
    for line in open(a.fixed, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            fixed[r["id"]] = r.get("egy") or []

    count = collections.Counter()
    hard_left = []
    out = []
    for line in open(a.tsql, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] not in fixed:
            count["missing_in_fixed"] += 1
        egy = []
        for v in fixed.get(r["id"], []):
            nv = normalize(v, r["question"], r["tsql"])
            count["normalized"] += nv != v
            p = set(problems(nv, r["question"], r["tsql"])) & HARD
            if p:
                hard_left.append((r["question"], nv, sorted(p)))
                for x in p:
                    count[f"dropped_{x}"] += 1
            else:
                egy.append(nv)
        count[f"egy_{len(egy)}"] += 1
        count[f"split_{r['split']}"] += 1
        out.append(dict(id=r["id"], split=r["split"], db=r["db_id"], q=r["question"], sql=r["tsql"],
                        egy=egy, en_only=not egy))

    extra = set(fixed) - {r["id"] for r in out}
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_var = sum(len(r["egy"]) for r in out)
    print(f"questions: {len(out)}   egyptian variants: {n_var}   english-only: {count['egy_0']}")
    print(f"databases: {len({r['db'] for r in out})}   ids in fixed but not in tsql: {len(extra)}")
    for k, c in sorted(count.items()):
        print(f"  {k:20s} {c}")
    print(f"variants dropped by a final HARD check: {len(hard_left)}")
    for q, v, p in hard_left[:15]:
        print(f"  {p}  EN: {q}\n      EGY: {v}")
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
