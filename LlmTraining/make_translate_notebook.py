"""Build the Kaggle notebook that translates the Spider questions into Egyptian Arabic.

The questions (+ their T-SQL, as context for the translator) are embedded in the notebook (gzip+base64),
so the only thing to upload to Kaggle is the .ipynb itself.

Usage: python make_translate_notebook.py <spider_tsql.jsonl> <out.ipynb>
"""
import base64
import gzip
import json
import sys

src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
data = [{"id": r["id"], "db": r["db_id"], "q": r["question"].strip(), "sql": r["tsql"]} for r in rows]
blob = base64.b64encode(gzip.compress(json.dumps(data, ensure_ascii=False).encode("utf-8"), 9)).decode("ascii")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# ترجمة أسئلة Spider للعامية المصرية

**الخطوات:**
1. على يمين الصفحة: **Settings → Accelerator → GPU T4 x2**، و **Internet → On**.
2. **التجربة الأول:** سيب `SAMPLE_SIZE = 50` واضغط **Run All** (حوالي 15-20 دقيقة). في الآخر هيطبع الترجمات، ونزّل ملف `egy_sample.jsonl` من **Output**.
3. **لو الترجمة عجبتك:** خلي `SAMPLE_SIZE = 0` واعمل **Save Version → Save & Run All (Commit)** عشان يكمل في الخلفية حتى لو قفلت المتصفح (حوالي 4-6 ساعات). الناتج `egy_all.jsonl`.

الموديل: Qwen2.5-32B-Instruct (AWQ 4-bit) مقسوم على الكارتين.
"""),
    code("""
SAMPLE_SIZE = 50          # 0 = ترجم كل الأسئلة (11,840)
VARIANTS = 3              # عدد الصيغ المصرية لكل سؤال
MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"
SEED = 7
"""),
    code("""
# Kaggle image (2026): Python 3.13 + torch cu130. vLLM 0.33 runs on T4 (Turing, sm_75) in float16.
# Stop right here if the install fails, instead of failing later with "No module named vllm".
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.33.0"], capture_output=True, text=True)
print(r.stdout[-1500:]); print(r.stderr[-4000:])
assert r.returncode == 0, "pip install vllm failed - send the error above"
import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"   # two GPUs = worker processes; spawn is the safe way in a notebook
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__, "| GPUs:", torch.cuda.device_count())  # device_count does not initialise CUDA
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    code(f"""
import base64, gzip, json, random
DATA = json.loads(gzip.decompress(base64.b64decode("{blob}")).decode("utf-8"))
print(len(DATA), "questions")
"""),
    code("""
import random, re
random.seed(SEED)
if SAMPLE_SIZE:
    # spread the sample over many databases and query shapes
    by_db = {}
    for x in DATA:
        by_db.setdefault(x["db"], []).append(x)
    dbs = sorted(by_db)
    random.shuffle(dbs)
    items = [random.choice(by_db[d]) for d in dbs[:SAMPLE_SIZE]]
else:
    items = DATA
print(len(items), "to translate")
"""),
    code('''
SYSTEM = """You translate English database questions into natural EGYPTIAN COLLOQUIAL Arabic (عامية مصرية), the way an Egyptian employee would ASK A VOICE ASSISTANT out loud at work.

Rules:
- Egyptian dialect only (مش فصحى): use words like إيه، كام، فين، مين، عايز، هاتلي، قولي، بتاع، اللي، دول، كده.
- Write VARIANTS different phrasings: one direct question, one request ("هاتلي/قولي/وريني ..."), one casual/short way. They must all mean EXACTLY the same as the English question (same filters, same numbers, same sorting, same "top N").
- Keep every proper name, code, and quoted value EXACTLY as written in English letters (e.g. Ebba, 'Computer Science', USA, ANA). Keep numbers as digits.
- Translate generic domain words to Arabic (employees = الموظفين، students = الطلبة، orders = الطلبات/الأوردرات). Common tech words Egyptians use are fine (الـ id، الإيميل، الأوردر).
- The SQL is only to help you understand the meaning. NEVER mention SQL, tables, columns or database terms in the question.
- Output ONLY a JSON array of VARIANTS strings. No explanation."""

FEW_SHOT = [
    ("How many heads of the departments are older than 56?",
     "SELECT COUNT(*) FROM [dbo].[head] WHERE [age] > 56",
     ["كام رئيس قسم سنه أكبر من 56؟", "قولي عدد رؤساء الأقسام اللي عمرهم فوق 56", "رؤساء الأقسام اللي فوق 56 سنة كام واحد؟"]),
    ("Show the id of the employee named Ebba.",
     "SELECT [employee_ID] FROM [dbo].[Employees] WHERE [employee_name] = 'Ebba'",
     ["إيه الـ id بتاع الموظف اللي اسمه Ebba؟", "هاتلي رقم الموظف Ebba", "Ebba رقمه كام؟"]),
    ("What are the names and ranks of the three youngest winners across all matches?",
     "SELECT TOP 3 [winner_name], [winner_rank] FROM [dbo].[matches] GROUP BY [winner_name], [winner_rank] ORDER BY MIN([winner_age])",
     ["مين أصغر 3 فايزين في كل الماتشات وترتيبهم كام؟", "هاتلي أسامي وترتيب أصغر تلات لاعيبة كسبوا ماتشات", "أصغر 3 كسبوا، أساميهم وترتيبهم إيه؟"]),
    ("Find the number of phones for each accreditation type.",
     "SELECT [Accreditation_type], COUNT(*) FROM [dbo].[phone] GROUP BY [Accreditation_type]",
     ["كام تليفون في كل نوع اعتماد؟", "قولي عدد التليفونات حسب نوع الاعتماد", "التليفونات متقسمة إزاي على أنواع الاعتماد؟"]),
]

def messages(q, sql):
    sys_msg = SYSTEM.replace("VARIANTS", str(VARIANTS))
    m = [{"role": "system", "content": sys_msg}]
    for eq, esql, ans in FEW_SHOT:
        m.append({"role": "user", "content": f"Question: {eq}\\nSQL: {esql}"})
        m.append({"role": "assistant", "content": json.dumps(ans[:VARIANTS], ensure_ascii=False)})
    m.append({"role": "user", "content": f"Question: {q}\\nSQL: {sql}"})
    return m
'''),
    code("""
from vllm import LLM, SamplingParams
# quantization is read from the model's config (AWQ); vLLM picks the kernel that works on T4. T4 has no bfloat16 -> float16.
llm = LLM(model=MODEL, dtype="float16", tensor_parallel_size=torch.cuda.device_count(),
          max_model_len=2048, gpu_memory_utilization=0.90, max_num_seqs=128, seed=SEED)
tok = llm.get_tokenizer()
params = SamplingParams(temperature=0.6, top_p=0.9, max_tokens=220, seed=SEED)
"""),
    code('''
import time, json, re
ARABIC = re.compile(r"[\\u0600-\\u06FF]")

def parse(text):
    text = text.strip()
    m = re.search(r"\\[.*\\]", text, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            return [s.strip() for s in arr if isinstance(s, str) and s.strip()]
        except Exception:
            pass
    return [l.strip(" -*\\"'0123456789.)") for l in text.splitlines() if ARABIC.search(l)]

def literals(sql):
    vals = re.findall(r"N?'((?:[^']|'')*)'", sql)
    return [v.replace("''", "'") for v in vals if v and not re.fullmatch(r"[%_]+", v)]

out_path = "/kaggle/working/" + ("egy_sample.jsonl" if SAMPLE_SIZE else "egy_all.jsonl")
BATCH = 512
t0 = time.time()
done = 0
with open(out_path, "w", encoding="utf-8") as fh:
    for start in range(0, len(items), BATCH):
        chunk = items[start:start + BATCH]
        prompts = [tok.apply_chat_template(messages(x["q"], x["sql"]), tokenize=False, add_generation_prompt=True) for x in chunk]
        outs = llm.generate(prompts, params, use_tqdm=False)
        for x, o in zip(chunk, outs):
            variants = [v for v in parse(o.outputs[0].text) if ARABIC.search(v)][:VARIANTS]
            # every quoted value from the SQL must survive the translation (case-insensitive)
            lits = [l.strip("%") for l in literals(x["sql"])]
            missing = [l for l in lits if l and not all(l.lower() in v.lower() for v in variants)]
            rec = dict(id=x["id"], db=x["db"], q=x["q"], sql=x["sql"], egy=variants, raw=o.outputs[0].text if len(variants) < VARIANTS else None,
                       missing_values=missing)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\\n")
        fh.flush()
        done += len(chunk)
        el = time.time() - t0
        print(f"{done}/{len(items)}  {el/60:.1f} min  (~{el/done*(len(items)-done)/60:.0f} min left)", flush=True)
print("saved", out_path)
'''),
    code("""
rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
bad = [r for r in rows if len(r["egy"]) < VARIANTS]
miss = [r for r in rows if r["missing_values"]]
print(f"{len(rows)} translated | fewer than {VARIANTS} variants: {len(bad)} | a quoted value changed: {len(miss)}\\n")
for r in rows[:60]:
    print("EN :", r["q"])
    for v in r["egy"]:
        print("EGY:", v)
    if r["missing_values"]:
        print("   !! value changed:", r["missing_values"])
    print()
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(nb, fh, ensure_ascii=False, indent=1)
print(f"{out}: {len(data)} questions embedded, {len(blob)/1024:.0f} KB")
