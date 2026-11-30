"""Checks for one Egyptian variant of a Spider question. Shared by check_translations.py and the Kaggle fix notebook
(make_fix_notebook.py pastes this file into the notebook), so keep it dependency-free.

HARD problems: the variant is thrown away and regenerated.
SOFT problems: a value/number from the English question is not written the same way. That is often fine in speech
("France" -> "فرنسا", "26 or older" -> "فوق 25"), so a judge model decides.
"""
import json
import re

ARABIC = re.compile(r"[؀-ۿ]")
# Chinese/Japanese/Korean, Cyrillic, Thai, Vietnamese letters: Qwen sometimes drifts into these
FOREIGN = re.compile(r"[Ѐ-ӿ฀-๿぀-ヿ㐀-鿿豈-﫿가-힯Ạ-ỹ＀-￯�]")
LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z_'.-]*")
FUSHA = [re.compile(p) for p in [
    r"\bما هو\b", r"\bما هي\b", r"\bماذا\b", r"\bكم عدد\b", r"\bاذكر\b", r"\bأذكر\b", r"\bأعطني\b", r"\bاعطني\b",
    r"\bيرجى\b", r"\bالرجاء\b", r"\bقم ب", r"\bهل يمكنك\b", r"\bالذي\b", r"\bالتي\b", r"\bالذين\b", r"\bلماذا\b",
    r"\bأين\b", r"\bمتى\b", r"\bهذا\b", r"\bهذه\b", r"\bهؤلاء\b", r"\bليس\b", r"\bلديه\b", r"\bلديهم\b", r"\bجميع\b",
    r"\bأوجد\b", r"\bاعرض\b", r"\bأعرض\b", r"\bابحث\b", r"\bأظهر"]]
LEAK = re.compile(r"\b(SELECT|FROM|WHERE|GROUP BY|ORDER BY|JOIN|COUNT\(|SQL|dbo|translation|translate|Egyptian|Arabic|Note)\b"
                  r"|جدول|الجدول|عمود|العمود|استعلام|قاعدة البيانات|ترجمة|الترجمة|فصحى|العامية", re.I)
GARBAGE = re.compile(r'\["|"\]|\\n|\n|(\S{2,})\1{3,}')
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
ARRAY = re.compile(r'\[\s*"(?:[^"\\]|\\.)*"(?:\s*,\s*"(?:[^"\\]|\\.)*")*\s*\]', re.S)
# an Arabic letter touching a Latin letter ("كolumbia", "دENSITYها") - punctuation like "؟" does not count
AR_LETTER = "ء-غف-يـ"
GLUED = re.compile(f"[{AR_LETTER}][A-Za-z]|[A-Za-z][{AR_LETTER}]")
PREFIX_GLUE = re.compile(r"(?<![^\s(\"'])(و|ف|ب|ل|ك|ال|لل|بال|وال|وب|ول|فال)([A-Za-z][A-Za-z_'.-]*)")
COUNT_Q = re.compile(r"\b(how many|number of|count)\b", re.I)
KAMAN = re.compile(r"(?:^|\s)كمان\s")  # model wrote "كمان" (also) for "كام" (how many)
HARD = {"no_arabic", "foreign_script", "garbage", "sql_leak", "fusha", "too_much_english", "bad_length", "duplicate",
        "glued", "kaman"}
SOFT = {"value_changed", "number_missing"}


def literals(sql):
    vals = re.findall(r"N?'((?:[^']|'')*)'", sql)
    return [v.replace("''", "'").strip("%") for v in vals if v and not re.fullmatch(r"[%_]+", v)]


def required_values(q, sql):
    """Quoted SQL values that the English question itself mentions."""
    ql = q.lower()
    return [l for l in literals(sql) if l and l.lower() in ql]


def required_numbers(q, sql):
    """Numbers >= 11 that appear in both the SQL and the English question (small ones may be written as words)."""
    no_str = re.sub(r"N?'(?:[^']|'')*'", "''", sql)
    in_sql = set(re.findall(r"\b\d+(?:\.\d+)?\b", no_str))
    in_q = set(re.findall(r"\b\d+(?:\.\d+)?\b", q.replace(",", "")))
    return {n for n in in_sql & in_q if float(n) > 10}


def allowed_latin(q, sql):
    return {w.lower() for l in literals(sql) for w in LATIN_WORD.findall(l)} | {w.lower() for w in LATIN_WORD.findall(q)}


def normalize(v, q, sql):
    """'وComfort Pads' -> 'و Comfort Pads' when the English word is really from the question/SQL."""
    allowed = allowed_latin(q, sql)
    return PREFIX_GLUE.sub(lambda m: f"{m.group(1)} {m.group(2)}" if m.group(2).lower().strip("'.-") in allowed
                           else m.group(0), v)


def problems(v, q, sql):
    p = []
    if GLUED.search(v):
        p.append("glued")
    if COUNT_Q.search(q) and KAMAN.search(v):
        p.append("kaman")
    if not ARABIC.search(v):
        p.append("no_arabic")
    if FOREIGN.search(v):
        p.append("foreign_script")
    if GARBAGE.search(v):
        p.append("garbage")
    if LEAK.search(v):
        p.append("sql_leak")
    if any(r.search(v) for r in FUSHA):
        p.append("fusha")
    lits = required_values(q, sql)
    allowed = allowed_latin(q, sql)
    extra = [w for w in LATIN_WORD.findall(v) if w.lower() not in allowed and len(w) > 2]
    if len(extra) >= 2:
        p.append("too_much_english")
    if len(v) < 6 or len(v) > 3 * max(len(q), 50):
        p.append("bad_length")
    low = v.lower()
    if any(l.lower() not in low for l in lits):
        p.append("value_changed")
    vd = v.translate(AR_DIGITS)
    if any(n not in vd for n in required_numbers(q, sql)):
        p.append("number_missing")
    return p


def candidates(texts):
    """All variant strings that can be recovered from model output(s): every well-formed JSON string array found
    anywhere (the model sometimes writes garbage, apologises, then writes a clean array), plus plain lines."""
    out = []
    for t in texts:
        if not t:
            continue
        found = False
        for m in ARRAY.finditer(t):
            try:
                arr = json.loads(m.group(0))
            except Exception:
                continue
            found = True
            out += [s.strip() for s in arr if isinstance(s, str)]
        if not found:
            out.append(t.strip())
    seen, res = set(), []
    for s in out:
        s = s.strip(" -*:\"'")
        k = re.sub(r"\W+", "", s)
        if s and k not in seen:
            seen.add(k)
            res.append(s)
    return res
