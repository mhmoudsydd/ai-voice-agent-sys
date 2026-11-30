"""Quality check for the Egyptian translations produced by translate_egyptian.ipynb.

Recovers clean variants hidden in messy model output, then sorts every variant into
  clean : no problem at all
  soft  : only a value/number written differently (a judge model decides later)
  hard  : thrown away (foreign script, garbage, fusha, SQL words, ...)
Questions are never dropped.

Usage: python check_translations.py <egy_all.jsonl> [--out-dir LlmTraining/data/egy_check] [--show 40]
Writes report.txt and checked.jsonl ({id, db, q, sql, clean:[], soft:[{v, p}], hard:[{v, p}]}).
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from egy_checks import HARD, candidates, problems  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "egy_check"))
    ap.add_argument("--show", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    count = collections.Counter()
    examples = collections.defaultdict(list)
    out = []
    for r in rows:
        cands = candidates((r.get("egy") or []) + [r.get("raw")])
        rec = dict(id=r["id"], db=r["db"], q=r["q"], sql=r["sql"], clean=[], soft=[], hard=[])
        for v in cands:
            p = problems(v, r["q"], r["sql"])
            for x in p:
                count[x] += 1
                if len(examples[x]) < a.show:
                    examples[x].append((r["q"], v))
            if not p:
                rec["clean"].append(v)
            elif HARD & set(p):
                rec["hard"].append(dict(v=v, p=p))
            else:
                rec["soft"].append(dict(v=v, p=p))
        nc, ns = len(rec["clean"]), len(rec["soft"])
        count[f"q_clean_{min(nc, 3)}"] += 1
        count[f"q_clean+soft_{min(nc + ns, 3)}"] += 1
        out.append(rec)

    with open(os.path.join(a.out_dir, "checked.jsonl"), "w", encoding="utf-8") as fh:
        for g in out:
            fh.write(json.dumps(g, ensure_ascii=False) + "\n")

    n_clean = sum(len(r["clean"]) for r in out)
    n_soft = sum(len(r["soft"]) for r in out)
    n_hard = sum(len(r["hard"]) for r in out)
    lines = [f"questions: {len(rows)}   variants: clean {n_clean} | soft {n_soft} | hard {n_hard}", ""]
    lines += [f"{k:28s} {c}" for k, c in sorted(count.items())]
    for k, ex in examples.items():
        lines.append(f"\n=== {k} ===")
        for q, v in ex:
            lines.append(f"EN : {q}\nEGY: {v[:300]}")
    open(os.path.join(a.out_dir, "report.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:2 + len(count)]))
    print(f"\nfull report: {os.path.join(a.out_dir, 'report.txt')}")


if __name__ == "__main__":
    main()
