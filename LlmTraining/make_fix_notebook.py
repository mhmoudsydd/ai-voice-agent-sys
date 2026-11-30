"""Build the Kaggle notebook that judges the Egyptian variants and regenerates the bad ones.

Input: checked.jsonl from check_translations.py (hard-failed variants are already removed).
The notebook:
  1. asks Qwen2.5-32B to judge every remaining variant (same meaning as the English? real Egyptian dialect?) -> YES/NO
  2. for every question with fewer than 3 accepted variants, generates new ones with a stricter prompt,
     runs the same regex checks + judge on them, and repeats up to ROUNDS times.
Output on Kaggle: egy_fixed.jsonl ({id, db, q, sql, egy:[<=3 accepted]}) and judge_log.jsonl.

Usage: python make_fix_notebook.py <checked.jsonl> <out.ipynb>
"""
import base64
import json
import lzma
import os
import sys

src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
# Kaggle refuses notebooks over 1 MB: no db (re-joined on the PC by id), lzma + base85 instead of gzip + base64
data = [{"id": r["id"], "q": r["q"], "sql": r["sql"], "c": r["clean"] + [s["v"] for s in r["soft"]]} for r in rows]
blob = base64.b85encode(lzma.compress(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                                      preset=9 | lzma.PRESET_EXTREME)).decode("ascii")
checks_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "egy_checks.py"), encoding="utf-8").read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# مراجعة وتصليح الترجمة المصرية

**الخطوات:**
1. **Settings → Accelerator → GPU T4 x2**، و **Internet → On**.
2. **الكامل (الافتراضي):** `TEST = False` → **Save Version → Save & Run All (Commit)**. الناتج `egy_fixed.jsonl` و `judge_log.jsonl`.
3. (اختياري) `TEST = True` + **Run All** = تجربة على 80 سؤال بس.
"""),
    code("""
TEST = False              # True = 80 questions only (check the judge first); False = all 11,840
ROUNDS = 5               # regenerate rounds for questions with < 3 accepted variants
TARGET = 3                # accepted variants wanted per question
MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"
SEED = 7
"""),
    code("""
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.33.0"], capture_output=True, text=True)
print(r.stdout[-1500:]); print(r.stderr[-4000:])
assert r.returncode == 0, "pip install vllm failed - send the error above"
import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__, "| GPUs:", torch.cuda.device_count())
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    code("# ---- egy_checks.py (same checks as on the PC) ----\n" + checks_src),
    code("""
import base64, lzma, json, random
DATA = json.loads(lzma.decompress(base64.b85decode("@@BLOB@@")).decode("utf-8"))
print(len(DATA), "questions,", sum(len(x["c"]) for x in DATA), "candidate variants")
"""),
    code("""
random.seed(SEED)
if TEST:
    full = [x for x in DATA if len(x["c"]) >= 3]
    weak = [x for x in DATA if len(x["c"]) < 3]
    items = random.sample(full, 40) + random.sample(weak, 40)
else:
    items = DATA
print(len(items), "questions to process")
"""),
    code(r'''
GEN_SYSTEM = """You translate English database questions into natural EGYPTIAN COLLOQUIAL Arabic (عامية مصرية), the way an Egyptian employee would ASK A VOICE ASSISTANT out loud at work.

Rules:
- Egyptian dialect only. Use: إيه، كام، فين، مين، عايز، هاتلي، قولي، وريني، بتاع، اللي، دول، كده، كل.
- NEVER use Modern Standard Arabic words: كم عدد، ما هو، ما هي، ماذا، الذي، التي، الذين، جميع، أظهر، اعرض، أعطني، يرجى، هذا، هذه، أين، متى.
  Say "عدد ... كام" or "كام ..." instead of "كم عدد".
- Write 3 different phrasings: one direct question, one request ("هاتلي/قولي/وريني ..."), one short casual way.
  All 3 must mean EXACTLY the English question: same conditions, same numbers, same sorting direction, same "top N", same "how many" vs "list".
- Translate nouns correctly: students = الطلبة (NOT الطلبات, that means orders), employees = الموظفين, customers = العملا، orders = الطلبات/الأوردرات (only for real orders), papers = الأبحاث/الورق.
- Every word must be a real, correctly spelled Egyptian/Arabic word. Never glue English letters onto Arabic words. "How many" is كام (not كمان).
- Keep proper names, codes and quoted values EXACTLY as written in English letters (Ebba, 'Computer Science', USA). Keep numbers as digits.
- Use ONLY Arabic letters plus those English names/values. NEVER write Chinese, Russian or any other language. No notes, no explanations.
- The SQL is only to help you understand. Never mention SQL, tables, columns or the database.
- Output ONLY a JSON array of 3 strings."""

FEW_SHOT = [
    ("How many heads of the departments are older than 56?",
     "SELECT COUNT(*) FROM [dbo].[head] WHERE [age] > 56",
     ["كام رئيس قسم سنه أكبر من 56؟", "قولي عدد رؤساء الأقسام اللي عمرهم فوق 56", "رؤساء الأقسام اللي فوق 56 سنة كام واحد؟"]),
    ("Show the id of the employee named Ebba.",
     "SELECT [employee_ID] FROM [dbo].[Employees] WHERE [employee_name] = 'Ebba'",
     ["إيه الـ id بتاع الموظف اللي اسمه Ebba؟", "هاتلي رقم الموظف Ebba", "Ebba رقمه كام؟"]),
    ("What are the names and ranks of the three youngest winners across all matches?",
     "SELECT TOP 3 [winner_name], [winner_rank] FROM [dbo].[matches] GROUP BY [winner_name], [winner_rank] ORDER BY MIN([winner_age])",
     ["مين أصغر 3 فايزين في كل الماتشات وترتيبهم كام؟", "هاتلي أسامي وترتيب أصغر 3 لاعيبة كسبوا ماتشات", "أصغر 3 كسبوا، أساميهم وترتيبهم إيه؟"]),
    ("Find the number of students who have a dog, for each major.",
     "SELECT s.[Major], COUNT(*) FROM [dbo].[Student] AS s JOIN [dbo].[Has_Pet] AS h ON s.[StuID] = h.[StuID] JOIN [dbo].[Pets] AS p ON h.[PetID] = p.[PetID] WHERE p.[PetType] = 'dog' GROUP BY s.[Major]",
     ["عدد الطلبة اللي عندهم dog في كل تخصص كام؟", "هاتلي عدد الطلبة اللي مربيين dog لكل تخصص", "كل تخصص فيه كام طالب عنده dog؟"]),
    ("List all shop names ordered by number of products descending.",
     "SELECT [Name] FROM [dbo].[shop] ORDER BY [Number_products] DESC",
     ["إيه أسامي كل المحلات مترتبة من الأكتر منتجات للأقل؟", "وريني أسامي المحلات مترتبين بعدد المنتجات من الكبير للصغير", "المحلات بالترتيب من اللي عنده منتجات أكتر، أساميهم إيه؟"]),
]

def gen_messages(q, sql):
    m = [{"role": "system", "content": GEN_SYSTEM}]
    for eq, esql, ans in FEW_SHOT:
        m.append({"role": "user", "content": f"Question: {eq}\nSQL: {esql}"})
        m.append({"role": "assistant", "content": json.dumps(ans, ensure_ascii=False)})
    m.append({"role": "user", "content": f"Question: {q}\nSQL: {sql}"})
    return m

JUDGE_SYSTEM = """You check translations of database questions from English into EGYPTIAN COLLOQUIAL Arabic (عامية مصرية).
Answer YES only if ALL of these are true:
1. The Arabic asks for exactly the same thing as the English: same things asked for, same conditions, same numbers, same sorting direction, same "top N", same "how many" vs "list". Nothing missing, nothing added.
2. It is natural Egyptian dialect that a person would say to a voice assistant, not Modern Standard Arabic, and it makes sense.
3. Words are translated correctly (students = الطلبة; الطلبات means orders, which is wrong for students; papers are أبحاث/ورق, never أوردرات).
4. Every word is a real, correctly spelled Arabic/Egyptian word. Say NO for made-up or broken words (e.g. تعبأبياً، البرفززورات، رقامتهم),
   English letters glued to Arabic (وcriptions، الدOCUMENT), "كمان" used instead of "كام", or a sentence that does not read naturally.
Names and values may stay in English letters, or be written in Arabic letters / translated when they clearly mean the same thing (France = فرنسا).
The SQL is given only to show the exact meaning.
Otherwise answer NO. Answer with exactly one word: YES or NO."""

def judge_messages(q, sql, v):
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"English: {q}\nSQL: {sql}\nEgyptian: {v}"}]
'''),
    code("""
from vllm import LLM, SamplingParams
llm = LLM(model=MODEL, dtype="float16", tensor_parallel_size=torch.cuda.device_count(),
          max_model_len=2048, gpu_memory_utilization=0.90, max_num_seqs=128, seed=SEED)
tok = llm.get_tokenizer()
judge_params = SamplingParams(temperature=0.0, max_tokens=2)
gen_params = SamplingParams(n=3, temperature=0.8, top_p=0.95, max_tokens=240)   # 3 samples x 3 phrasings per question
"""),
    code(r'''
import time
def chat(m):
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

def run(prompts, params, label, chunk=2048):
    res, t0 = [], time.time()
    for s in range(0, len(prompts), chunk):
        res += llm.generate(prompts[s:s + chunk], params, use_tqdm=False)
        el = time.time() - t0
        print(f"  {label}: {len(res)}/{len(prompts)}  {el/60:.1f} min  (~{el/len(res)*(len(prompts)-len(res))/60:.0f} min left)", flush=True)
    return res

def key(v):
    return re.sub(r"\W+", "", v)

W = "/kaggle/working/"
ok = {x["id"]: [] for x in items}
tried = {x["id"]: set() for x in items}
log = open(W + "judge_log.jsonl", "w", encoding="utf-8")

def judge(pairs, stage):
    if not pairs:
        return
    outs = run([chat(judge_messages(x["q"], x["sql"], v)) for x, v in pairs], judge_params, f"judge {stage}")
    for (x, v), o in zip(pairs, outs):
        yes = o.outputs[0].text.strip().upper().startswith("YES")
        log.write(json.dumps(dict(id=x["id"], stage=stage, v=v, yes=yes), ensure_ascii=False) + "\n")
        if yes and len(ok[x["id"]]) < TARGET:
            ok[x["id"]].append(v)
    log.flush()

def save():
    with open(W + "egy_fixed.jsonl", "w", encoding="utf-8") as fh:
        for x in items:
            fh.write(json.dumps(dict(id=x["id"], egy=ok[x["id"]]), ensure_ascii=False) + "\n")

def report(stage):
    c = [len(ok[x["id"]]) for x in items]
    print(f"[{stage}] questions with 3 ok: {sum(n >= TARGET for n in c)} | 1-2 ok: {sum(0 < n < TARGET for n in c)} | 0 ok: {sum(n == 0 for n in c)}", flush=True)

# stage 1: judge what we already have
pairs = []
for x in items:
    for v in x["c"]:
        tried[x["id"]].add(key(v))
        pairs.append((x, v))
print(len(pairs), "existing variants to judge")
judge(pairs, "existing")
save(); report("after judging existing")

# stage 2..: regenerate for questions that still need variants
for rnd in range(1, ROUNDS + 1):
    need = [x for x in items if len(ok[x["id"]]) < TARGET]
    if not need:
        break
    print(f"\nround {rnd}: generating for {len(need)} questions")
    outs = run([chat(gen_messages(x["q"], x["sql"])) for x in need], gen_params, f"generate r{rnd}", chunk=1024)
    pairs = []
    for x, o in zip(need, outs):
        for v in candidates([c.text for c in o.outputs]):
            k = key(v)
            if k in tried[x["id"]] or HARD & set(problems(v, x["q"], x["sql"])):
                continue
            tried[x["id"]].add(k)
            pairs.append((x, v))
    judge(pairs, f"r{rnd}")
    save(); report(f"after round {rnd}")
log.close()
print("saved", W + "egy_fixed.jsonl")
'''),
    code(r'''
if TEST:
    judged = [json.loads(l) for l in open(W + "judge_log.jsonl", encoding="utf-8")]
    by_id = {}
    for j in judged:
        by_id.setdefault(j["id"], []).append(j)
    for x in items:
        print("EN :", x["q"])
        for j in by_id.get(x["id"], []):
            print(f"  {'YES' if j['yes'] else 'no '} [{j['stage']}] {j['v']}")
        print()
'''),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
text = json.dumps(nb, ensure_ascii=False, separators=(",", ":")).replace("@@BLOB@@", blob)
with open(out, "w", encoding="utf-8") as fh:
    fh.write(text)
size = len(text.encode("utf-8"))
print(f"{out}: {len(data)} questions, {sum(len(x['c']) for x in data)} candidates, notebook {size / 1e6:.3f} MB")
assert size < 950_000, "too big for Kaggle (limit 1 MB)"
