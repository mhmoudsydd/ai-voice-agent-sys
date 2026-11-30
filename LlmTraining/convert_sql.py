"""Step 3: convert every Spider gold query (SQLite) to T-SQL in the agent's style and verify it.

For each question:
  1. fix SQLite quirks ("text" used as a string literal), transpile with sqlglot,
     write tables as [dbo].[Table] and columns as [Column] with the real spelling from the schema;
  2. run the original on SQLite and the T-SQL on SQL Server (spider_<db_id>) and compare the results;
  3. on an error / different result, try repairs for known SQLite vs SQL Server differences
     (GROUP BY strictness, bare columns next to MAX/MIN, integer AVG, SUM overflow, ORDER BY in subqueries ...).

Usage: python convert_sql.py <spider_data dir> <out.jsonl> [--only db1,db2] [--workers 6]
"""
import datetime as dt
import decimal
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyodbc
import sqlglot
from sqlglot import exp

SERVER = r"(localdb)\MSSQLLocalDB"
SPLITS = ["train_spider.json", "train_others.json", "dev.json", "test.json"]
MAX_ROWS = 200_000
TIMEOUT_S = 60


# ---------------------------------------------------------------- schema names (real spelling)

def load_names(tables_json: Path):
    names = {}
    for db in json.loads(tables_json.read_text(encoding="utf-8")):
        tables = {t.lower(): t for t in db["table_names_original"]}
        cols = defaultdict(set)
        for ti, c in db["column_names_original"]:
            if ti >= 0:
                cols[c.lower()].add(c)
        names[db["db_id"]] = (tables, {k: next(iter(v)) for k, v in cols.items() if len(v) == 1}, set(cols) | set(tables))
    return names


# ---------------------------------------------------------------- SQLite quirks before parsing

def fix_double_quoted_strings(sql: str, identifiers: set) -> str:
    """SQLite treats "abc" as a string when it is not a column/table name. Spider uses that a lot."""
    out, i, n = [], 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":  # copy a single-quoted literal untouched
            j = i + 1
            while j < n:
                if sql[j] == "'" and j + 1 < n and sql[j + 1] == "'":
                    j += 2
                    continue
                if sql[j] == "'":
                    break
                j += 1
            out.append(sql[i:j + 1]); i = j + 1
            continue
        if ch == '"':
            j = sql.find('"', i + 1)
            if j < 0:
                out.append(sql[i:]); break
            inner = sql[i + 1:j]
            if inner.lower() in identifiers:
                out.append(sql[i:j + 1])
            else:
                out.append("'" + inner.replace("'", "''") + "'")
            i = j + 1
            continue
        out.append(ch); i += 1
    return "".join(out)


# ---------------------------------------------------------------- AST helpers

AGG = (exp.AggFunc,)


def has_agg(e: exp.Expression) -> bool:
    return any(True for _ in e.find_all(*AGG))


def own_selects(tree):
    return list(tree.find_all(exp.Select))


def style(tree: exp.Expression, names):
    """[dbo].[Table], [Column] with the schema's spelling; aliases stay bare (T1.[Name])."""
    tables, cols, _ = names
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if t.name.lower() in ctes:
            continue
        real = tables.get(t.name.lower(), t.name)
        t.set("this", exp.to_identifier(real, quoted=True))
        t.set("db", exp.to_identifier("dbo", quoted=True))
        if t.args.get("alias") is not None:
            t.args["alias"].this.set("quoted", False)
    select_aliases = {a.alias.lower() for a in tree.find_all(exp.Alias)}
    for c in tree.find_all(exp.Column):
        ident = c.this
        if not isinstance(ident, exp.Identifier):
            continue
        low = ident.name.lower()
        if not c.table and low in select_aliases and low not in cols:
            continue  # ORDER BY an output alias
        ident.set("this", cols.get(low, ident.name))
        ident.set("quoted", True)
        if c.args.get("table") is not None:
            c.args["table"].set("quoted", False)
    for a in tree.find_all(exp.TableAlias):
        if a.this is not None:
            a.this.set("quoted", False)
    # T-SQL needs an alias on every derived table: FROM (SELECT ...) AS sub
    n = 0
    for sq in tree.find_all(exp.Subquery):
        if isinstance(sq.parent, (exp.From, exp.Join)) and not sq.alias:
            n += 1
            sq.set("alias", exp.TableAlias(this=exp.to_identifier("sub" if n == 1 else f"sub{n}")))
    return tree


def repair_group_minmax(tree):
    """SQLite: SELECT Language, CountryCode, MAX(Percentage) ... GROUP BY CountryCode returns the row holding the max
    of each group. T-SQL: ROW_NUMBER() OVER (PARTITION BY CountryCode ORDER BY Percentage DESC) = 1."""
    sel = tree
    if not isinstance(sel, exp.Select) or not sel.args.get("group") or sel.args.get("having"):
        return None
    aggs = [a for e in sel.expressions for a in e.find_all(*AGG)]
    if len(aggs) != 1 or not isinstance(aggs[0], (exp.Max, exp.Min)):
        return None
    group = sel.args["group"].expressions
    gkeys = {g.sql(dialect="tsql").lower() for g in group}
    bare = [e for e in sel.expressions if not has_agg(e)]
    if not bare or all(e.unalias().sql(dialect="tsql").lower() in gkeys for e in bare):
        return None
    agg = aggs[0]
    target = agg.this.sql(dialect="tsql")
    direction = "DESC" if isinstance(agg, exp.Max) else "ASC"
    cols, outs = [], []
    for i, e in enumerate(sel.expressions):
        inner = e.unalias()
        name = e.alias or (inner.name if isinstance(inner, exp.Column) else f"c{i}")
        alias = f"[{name}]"
        if inner is agg or agg in inner.walk():
            inner_sql = inner.sql(dialect="tsql").replace(agg.sql(dialect="tsql"), target)
        else:
            inner_sql = inner.sql(dialect="tsql")
        cols.append(f"{inner_sql} AS {alias}")
        outs.append(alias)
    rest = sel.copy()
    rest.set("group", None)
    order = rest.args.get("order")
    limit = rest.args.get("limit")
    rest.set("order", None)
    rest.set("limit", None)
    rest.set("expressions", [exp.column("x_marker")])
    from_where = rest.sql(dialect="tsql").split("x_marker", 1)[1]
    partition = ", ".join(g.sql(dialect="tsql") for g in group)
    sql = (f"SELECT {', '.join(outs)} FROM (SELECT {', '.join(cols)}, "
           f"ROW_NUMBER() OVER (PARTITION BY {partition} ORDER BY {target} {direction}) AS rn{from_where}) AS ranked WHERE rn = 1")
    if order is not None or limit is not None:
        return None
    return sqlglot.parse_one(sql, read="tsql")


def sqlite_case_insensitive(src: str):
    """The original query with every text-literal comparison made case-insensitive (COLLATE NOCASE)."""
    tree = sqlglot.parse_one(src, read="sqlite")
    for lit in list(tree.find_all(exp.Literal)):
        if lit.is_string and isinstance(lit.parent, (exp.EQ, exp.NEQ, exp.In, exp.Like, exp.GT, exp.LT, exp.GTE, exp.LTE)):
            lit.replace(exp.Collate(this=lit.copy(), expression=exp.var("NOCASE")))
    return tree.sql(dialect="sqlite")


def repair_group_by(tree):
    """T-SQL: every non-aggregated SELECT / ORDER BY column must be in GROUP BY."""
    changed = False
    for sel in own_selects(tree):
        group = sel.args.get("group")
        if not group:
            continue
        have = {g.sql(dialect="tsql").lower() for g in group.expressions}
        candidates = [e.unalias() for e in sel.expressions if not has_agg(e) and not isinstance(e.unalias(), exp.Star)]
        order = sel.args.get("order")
        if order:
            aliases = {e.alias.lower() for e in sel.expressions if isinstance(e, exp.Alias)}
            for o in order.expressions:
                oe = o.this
                if not has_agg(oe) and not (isinstance(oe, exp.Column) and not oe.table and oe.name.lower() in aliases) \
                        and not isinstance(oe, exp.Literal):
                    candidates.append(oe)
        for c in candidates:
            if isinstance(c, exp.Literal):
                continue
            key = c.sql(dialect="tsql").lower()
            if key not in have:
                group.append("expressions", c.copy())
                have.add(key)
                changed = True
    return changed


def repair_bare_minmax(tree):
    """SQLite: SELECT name, MAX(x) FROM t  -> the row holding the max.  T-SQL: SELECT TOP 1 name, x ... ORDER BY x DESC."""
    changed = False
    for sel in own_selects(tree):
        if sel.args.get("group") or sel.args.get("limit") or sel.args.get("order"):
            continue
        aggs = [a for e in sel.expressions for a in e.find_all(*AGG)]
        bare = [e for e in sel.expressions if not has_agg(e)]
        if not bare or len(aggs) != 1 or not isinstance(aggs[0], (exp.Max, exp.Min)):
            continue
        agg = aggs[0]
        target = agg.this.copy()
        desc = isinstance(agg, exp.Max)
        agg.replace(target.copy())
        sel.order_by(exp.Ordered(this=target, desc=desc), copy=False)
        sel.limit(1, copy=False)
        changed = True
    return changed


def repair_avg_float(tree):
    changed = False
    for a in list(tree.find_all(exp.Avg)):
        if not isinstance(a.this, exp.Cast):
            a.set("this", exp.Cast(this=a.this.copy(), to=exp.DataType.build("FLOAT")))
            changed = True
    return changed


def repair_sum_bigint(tree):
    changed = False
    for s in list(tree.find_all(exp.Sum)):
        if not isinstance(s.this, exp.Cast):
            s.set("this", exp.Cast(this=s.this.copy(), to=exp.DataType.build("BIGINT")))
            changed = True
    return changed


def repair_subquery_order(tree):
    """T-SQL forbids ORDER BY inside subqueries / IN (...) unless TOP is used."""
    changed = False
    for sel in own_selects(tree):
        if sel is tree or sel.parent is None:
            continue
        if sel.args.get("order") and not sel.args.get("limit"):
            sel.set("order", None)
            changed = True
    return changed


def repair_set_op_order(tree):
    """SQLite allows ORDER BY/LIMIT on each branch of UNION/INTERSECT/EXCEPT; T-SQL needs them wrapped."""
    changed = False
    for so in list(tree.find_all(exp.Union, exp.Intersect, exp.Except)):
        for side in ("this", "expression"):
            branch = so.args.get(side)
            if isinstance(branch, exp.Select) and (branch.args.get("order") or branch.args.get("limit")):
                wrapped = exp.select("*").from_(exp.Subquery(this=branch.copy(), alias=exp.TableAlias(this=exp.to_identifier(f"s{side[0]}"))))
                so.set(side, wrapped)
                changed = True
    return changed


def repair_distinct_order(tree):
    """SELECT DISTINCT a, b ... ORDER BY c  (c not selected) -> GROUP BY a, b ORDER BY MIN(c) / MAX(c) DESC."""
    sel = tree
    if not isinstance(sel, exp.Select) or not sel.args.get("distinct") or not sel.args.get("order") or sel.args.get("group"):
        return False
    selected = {e.unalias().sql(dialect="tsql").lower() for e in sel.expressions}
    changed = False
    for o in sel.args["order"].expressions:
        if o.this.sql(dialect="tsql").lower() in selected or has_agg(o.this):
            continue
        fn = exp.Max if o.args.get("desc") else exp.Min
        o.set("this", fn(this=o.this.copy()))
        changed = True
    if changed:
        sel.set("distinct", None)
        sel.set("group", exp.Group(expressions=[e.unalias().copy() for e in sel.expressions]))
    return changed


def repair_null_literal(tree):
    """Spider stores missing values as the text 'null'; those are real NULLs in SQL Server: = 'null' -> IS NULL."""
    changed = False
    for cmp in list(tree.find_all(exp.EQ, exp.NEQ)):
        lit = cmp.expression if isinstance(cmp.expression, exp.Literal) else cmp.this if isinstance(cmp.this, exp.Literal) else None
        other = cmp.this if lit is cmp.expression else cmp.expression
        if lit is not None and lit.is_string and lit.this.strip().lower() in ("null", "none", "") and isinstance(other, exp.Column):
            is_null = exp.Is(this=other.copy(), expression=exp.Null())
            cmp.replace(is_null if isinstance(cmp, exp.EQ) else exp.Not(this=is_null))
            changed = True
    return changed


def repair_text_number_literal(tree):
    """A text column compared with a number ('2000–2001' = 1996 fails in T-SQL): compare as text."""
    changed = False
    for cmp in list(tree.find_all(exp.EQ, exp.NEQ)):
        for side in ("this", "expression"):
            lit = cmp.args.get(side)
            if isinstance(lit, exp.Literal) and not lit.is_string:
                cmp.set(side, exp.Literal.string(lit.this))
                changed = True
    return changed


def repair_try_cast_agg(tree):
    """Numbers stored in a text column: AVG / SUM over TRY_CAST(... AS FLOAT)."""
    changed = False
    for a in list(tree.find_all(exp.Avg, exp.Sum)):
        if not isinstance(a.this, (exp.TryCast,)) and not isinstance(a.this, exp.Star):
            inner = a.this.this if isinstance(a.this, exp.Cast) else a.this
            a.set("this", exp.TryCast(this=inner.copy(), to=exp.DataType.build("FLOAT")))
            changed = True
    return changed


def repair_add_group_by(tree):
    """SQLite: SELECT state, COUNT(*) FROM t WHERE state = 'CA' (no GROUP BY). T-SQL: ... GROUP BY state."""
    changed = False
    for sel in own_selects(tree):
        if sel.args.get("group"):
            continue
        bare = [e.unalias() for e in sel.expressions if not has_agg(e) and not isinstance(e.unalias(), (exp.Star, exp.Literal))]
        if bare and any(has_agg(e) for e in sel.expressions):
            sel.set("group", exp.Group(expressions=[b.copy() for b in bare]))
            changed = True
    return changed


def repair_having_group(tree):
    """Non-aggregated columns used in HAVING must be grouped in T-SQL."""
    changed = False
    for sel in own_selects(tree):
        having, group = sel.args.get("having"), sel.args.get("group")
        if not having or not group:
            continue
        have = {g.sql(dialect="tsql").lower() for g in group.expressions}
        for c in having.find_all(exp.Column):
            if c.find_ancestor(exp.AggFunc) is None and c.sql(dialect="tsql").lower() not in have:
                group.append("expressions", c.copy())
                have.add(c.sql(dialect="tsql").lower())
                changed = True
    return changed


def repair_date_diff(tree):
    """date_to - date_from -> DATEDIFF(DAY, date_from, date_to)."""
    changed = False
    for s in list(tree.find_all(exp.Sub)):
        if isinstance(s.this, exp.Column) and isinstance(s.expression, exp.Column):
            s.replace(sqlglot.parse_one(f"DATEDIFF(DAY, TRY_CAST({s.expression.sql(dialect='tsql')} AS DATE), "
                                        f"TRY_CAST({s.this.sql(dialect='tsql')} AS DATE))", read="tsql"))
            changed = True
    return changed


def repair_distinct_with_group(tree):
    """SELECT DISTINCT ... GROUP BY ... ORDER BY COUNT(...): DISTINCT is redundant and T-SQL rejects the ORDER BY."""
    changed = False
    for sel in own_selects(tree):
        if sel.args.get("distinct") and sel.args.get("group"):
            sel.set("distinct", None)
            changed = True
    return changed


def repair_star_group_in_derived(tree):
    """FROM (SELECT * ... GROUP BY x) -> FROM (SELECT x ... GROUP BY x): T-SQL can't select * with GROUP BY."""
    changed = False
    for sq in tree.find_all(exp.Subquery):
        sel = sq.this
        if isinstance(sel, exp.Select) and sel.args.get("group") and any(isinstance(e, exp.Star) for e in sel.expressions):
            sel.set("expressions", [g.copy() for g in sel.args["group"].expressions])
            changed = True
    return changed


def repair_star_in_derived(tree):
    """SELECT * over a JOIN inside FROM (...) repeats column names; T-SQL needs unique names: SELECT T1.*."""
    changed = False
    for sq in tree.find_all(exp.Subquery):
        for sel in sq.find_all(exp.Select):
            if any(isinstance(e, exp.Star) for e in sel.expressions) and sel.args.get("joins"):
                first = sel.args["from"].this
                alias = first.alias or first.name
                sel.set("expressions", [exp.Column(this=exp.Star(), table=exp.to_identifier(alias))])
                changed = True
    return changed


REPAIRS = [
    ("group_minmax", repair_group_minmax),
    ("group_by", repair_group_by),
    ("having_group", repair_having_group),
    ("add_group_by", repair_add_group_by),
    ("distinct_with_group", repair_distinct_with_group),
    ("star_group_in_derived", repair_star_group_in_derived),
    ("distinct_order", repair_distinct_order),
    ("avg_float", repair_avg_float),       # before try_cast_agg: CAST is the clean form when the column is numeric
    ("sum_bigint", repair_sum_bigint),
    ("null_literal", repair_null_literal),
    ("text_number_literal", repair_text_number_literal),
    ("bare_minmax", repair_bare_minmax),
    ("subquery_order", repair_subquery_order),
    ("set_op_order", repair_set_op_order),
    ("date_diff", repair_date_diff),
    ("star_in_derived", repair_star_in_derived),
    ("try_cast_agg", repair_try_cast_agg),  # last resort: numbers stored as text
]


# ---------------------------------------------------------------- result comparison

DATE_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?)?$")
NUM_RE = re.compile(r"^[-+]?\d+(\.\d+)?([eE][-+]?\d+)?$")


def norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int,)):
        return v
    if isinstance(v, (float, decimal.Decimal)):
        f = round(float(v), 3)
        return int(f) if f.is_integer() and abs(f) < 1e15 else f
    if isinstance(v, (dt.datetime, dt.date)):
        if isinstance(v, dt.datetime) and (v.hour, v.minute, v.second) != (0, 0, 0):
            return v.strftime("%Y-%m-%d %H:%M:%S")
        return v.strftime("%Y-%m-%d")
    if isinstance(v, bytes):
        return v.hex()
    s = str(v).strip()
    m = DATE_RE.match(s)
    if m:
        y, mo, d, h, mi, se = m.groups()
        if h and (int(h), int(mi), int(se or 0)) != (0, 0, 0):
            return f"{int(y):04d}-{int(mo):02d}-{int(d):02d} {int(h):02d}:{int(mi):02d}:{int(se or 0):02d}"
        return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    if NUM_RE.match(s):
        return norm(float(s))
    return s


def key(row, ci=False):
    return tuple((x.lower() if ci and isinstance(x, str) else x) for x in row)


def compare(gold, pred, ordered):
    g = [tuple(norm(v) for v in r) for r in gold]
    p = [tuple(norm(v) for v in r) for r in pred]
    if ordered and g == p:
        return "match"
    srt = lambda rows, ci: sorted((key(r, ci) for r in rows), key=repr)
    if srt(g, False) == srt(p, False):
        return "match" if not ordered else "match_ties"  # same rows, ORDER BY ties in another order
    if srt(g, True) == srt(p, True):
        return "match_ci"  # SQLite '=' is case-sensitive, SQL Server's default collation is not
    return "mismatch"


# ---------------------------------------------------------------- execution

def run_sqlite(con, sql):
    deadline = time.time() + TIMEOUT_S
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    cur = con.execute(sql)
    rows = cur.fetchmany(MAX_ROWS)
    return rows


def run_mssql(con, sql):
    cur = con.cursor()
    cur.execute(sql)
    if cur.description is None:
        return []
    rows = cur.fetchmany(MAX_ROWS)
    cur.close()
    return [tuple(r) for r in rows]


def top_level_ordered(tree):
    root = tree
    return bool(root.args.get("order"))


def to_tsql(tree):
    # sqlglot writes COUNT_BIG(*) for T-SQL; the agent's style (and every customer query) is COUNT(*)
    sql = re.sub(r"\bCOUNT_BIG\(", "COUNT(", tree.sql(dialect="tsql"))
    # sqlglot writes "NOT [x] IN (...)" / "NOT [x] LIKE '..'"; people (and the agent) write "[x] NOT IN" / "[x] NOT LIKE"
    return re.sub(r"\bNOT ((?:\w+\.)?\[[^\]]+\]) (IN|LIKE) ", r"\1 NOT \2 ", sql)


def with_ties(sql):
    """Every TOP n (outer and inside subqueries) WITH TIES; '= (SELECT TOP ...' becomes IN since it may return several."""
    sql = re.sub(r"\bTOP (\d+) ", r"TOP \1 WITH TIES ", sql)
    return re.sub(r"=\s*\(SELECT (DISTINCT )?TOP", r"IN (SELECT \1TOP", sql)


def nrows(rows):
    return [tuple(norm(v) for v in r) for r in rows]


def open_sqlite(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


MAX_ATTEMPTS = 80
GOOD = ("match", "match_ties", "match_ci")


def best_status(golds, pred, ordered):
    """Compare against each gold result (clean data, original data); keep the best."""
    statuses = [compare(g, pred, ordered) for g in golds if g is not None]
    return min(statuses, key=rank) if statuses else "unverified"


def process_db(db_id, items, spider_dir, names, clean_dir):
    results = []
    # gold queries run twice: on the cleaned copy of the SQL Server data (same values, proper types) and on the
    # original file (where 'null' is still text, so "= 'null'" questions still mean what Spider meant)
    lites = [open_sqlite(Path(clean_dir) / f"{db_id}.sqlite"),
             open_sqlite(spider_dir / "test_database" / db_id / f"{db_id}.sqlite")]
    ms = pyodbc.connect(f"DRIVER={{ODBC Driver 18 for SQL Server}};SERVER={SERVER};DATABASE=spider_{db_id};"
                        "Trusted_Connection=yes;TrustServerCertificate=yes;", timeout=30, autocommit=True)
    ms.timeout = TIMEOUT_S
    nm = names[db_id]
    for it in items:
        rec = dict(it)
        rec.update(tsql=None, status=None, repairs=[], error=None)
        src = fix_double_quoted_strings(it["sqlite"].strip().rstrip(";"), nm[2])
        golds, gold_errs = [], []
        for lite in lites:
            try:
                golds.append(run_sqlite(lite, src))
            except Exception as e:
                golds.append(None)
                gold_errs.append(str(e))
        if all(g is None for g in golds):
            rec["status"], rec["error"] = "gold_error", f"sqlite: {gold_errs[0]}"
        try:
            tree = sqlglot.parse_one(src, read="sqlite")
            style(tree, nm)
        except Exception as e:
            rec["status"] = rec["status"] or "parse_error"
            rec["error"] = rec["error"] or f"parse: {e}"
            results.append(rec)
            continue

        ordered = top_level_ordered(tree)
        attempts = [([], tree)]
        last_err, best = None, None
        tried = set()
        while attempts and len(tried) < MAX_ATTEMPTS:
            applied, t = attempts.pop(0)
            try:
                sql = to_tsql(t)
            except Exception:
                continue
            if sql in tried:
                continue
            tried.add(sql)
            try:
                pred = run_mssql(ms, sql)
                status = best_status(golds, pred, ordered)
            except Exception as e:
                status, pred = "tsql_error", None
                last_err = str(e).split("\n")[0][:300]
            if best is None or rank(status) < rank(best[0]):
                best = (status, sql, applied)
            if status in ("match", "match_ties", "unverified"):
                break
            # queue each repair that changes the tree (breadth first, cumulative)
            if len(applied) < 3:
                for name, fn in REPAIRS:
                    if name in applied:
                        continue
                    t2 = t.copy()
                    try:
                        r = fn(t2)
                        if isinstance(r, exp.Expression):
                            attempts.append((applied + [name], r))
                        elif r:
                            attempts.append((applied + [name], t2))
                    except Exception:
                        pass
        if best is None:
            rec["status"] = rec["status"] or "parse_error"
            results.append(rec)
            continue
        status, sql, applied = best

        if status == "mismatch":
            try:
                pred = nrows(run_mssql(ms, sql))
                # (a) SQLite compared text case-sensitively ('english' vs 'English'); SQL Server's collation does not
                for lite in lites:
                    try:
                        gold_ci = run_sqlite(lite, sqlite_case_insensitive(src))
                    except Exception:
                        continue
                    if compare(gold_ci, pred, ordered) in GOOD:
                        status = "match_ci"
                        break
                # (b) TOP n with ties: both engines returned rows from the same tied set
                if status == "mismatch" and " TOP " in sql:
                    ties = set(nrows(run_mssql(ms, with_ties(sql))))
                    for g in golds:
                        if g is None:
                            continue
                        g = nrows(g)
                        # same tied set; when the TOP is only inside a subquery the row count may differ too
                        outer_top = sql.startswith(("SELECT TOP", "SELECT DISTINCT TOP"))
                        if (len(g) == len(pred) or not outer_top) and set(g) <= ties and set(pred) <= ties:
                            status = "match_ties"
                            break
            except Exception:
                pass
        if rec["status"] != "gold_error":
            rec["status"] = status
        rec["tsql"], rec["repairs"] = sql, applied
        if status == "tsql_error":
            rec["error"] = last_err
        results.append(rec)
    for lite in lites:
        lite.close()
    ms.close()
    return results


def rank(status):
    return {"match": 0, "match_ties": 1, "unverified": 2, "match_ci": 3, "mismatch": 4, "tsql_error": 5}.get(status, 9)


def main():
    spider_dir = Path(sys.argv[1])
    out = Path(sys.argv[2])
    only = None
    workers = 6
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])

    clean_dir = sys.argv[sys.argv.index("--clean") + 1] if "--clean" in sys.argv else str(spider_dir.parent.parent.parent / "clean_sqlite")
    names = load_names(spider_dir / "test_tables.json")
    by_db = defaultdict(list)
    for f in SPLITS:
        split = f.replace(".json", "")
        for i, x in enumerate(json.loads((spider_dir / f).read_text(encoding="utf-8"))):
            if only and x["db_id"] not in only:
                continue
            by_db[x["db_id"]].append(dict(id=f"{split}_{i}", split=split, db_id=x["db_id"], question=x["question"], sqlite=x["query"]))

    t0 = time.time()
    all_results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(process_db, db, items, spider_dir, names, clean_dir): db for db, items in by_db.items()}
        for n, fut in enumerate(as_completed(futs), 1):
            db = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = [dict(it, tsql=None, status="worker_error", repairs=[], error=str(e)) for it in by_db[db]]
            all_results.extend(res)
            if n % 20 == 0 or n == len(futs):
                print(f"[{n}/{len(futs)} dbs] {len(all_results)} queries, {time.time() - t0:.0f}s", flush=True)

    all_results.sort(key=lambda r: (r["split"], int(r["id"].rsplit("_", 1)[1])))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in all_results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    st = Counter(r["status"] for r in all_results)
    print("status:", dict(st.most_common()))
    print("repairs used:", dict(Counter(tuple(r["repairs"]) for r in all_results if r["repairs"]).most_common(10)))
    errs = Counter(re.sub(r"'[^']*'", "'…'", (r["error"] or ""))[:110] for r in all_results if r["status"] in ("tsql_error", "parse_error", "gold_error"))
    for e, c in errs.most_common(12):
        print(f"  {c:5d}  {e}")


if __name__ == "__main__":
    main()
