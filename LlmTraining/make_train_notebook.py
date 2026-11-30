"""Builds train_sql.ipynb: LoRA fine-tune of Qwen2.5 Instruct on Egyptian question -> T-SQL, on Kaggle 2x T4.

Input : data/train/prompts.jsonl (+ prompts.system.txt) from `SchemaDump --prompts` - the app's exact prompts.
Output: train_sql.ipynb (< 1 MB, data embedded as lzma + base85).

The notebook trains with transformers + peft on both GPUs (torchrun / DDP, fp16), merges the LoRA,
does a quick generation check and converts the merged model to an f16 GGUF for Ollama.

Usage: python make_train_notebook.py [--prompts data/train/prompts.jsonl] [--out train_sql.ipynb]
"""
import argparse
import base64
import json
import lzma
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


INTRO = """
# تدريب Qwen2.5 على أسئلة مصري -> T-SQL (LoRA)

**قبل التشغيل:** Settings -> Accelerator = **GPU T4 x2**، و **Internet = On**.

1. أول مرة: سيب `TEST = True` واعمل **Run All** (حوالي 15-20 دقيقة). هيدرّب خطوات قليلة، ويجرب الدمج وتحويل GGUF،
   ويطبع **الوقت المتوقع للتدريب الكامل**. ابعت السطور اللي فيها `ESTIMATE` و آخر الـ log.
2. بعدها: `TEST = False` و **Save Version -> Save & Run All (Commit)**.
3. الناتج في Output: ملف `egysql-*.gguf` + `Modelfile` + فولدر `lora` (الـ adapter لوحده، صغير).
"""

CONFIG = """
TEST = True                      # True: quick end-to-end check + time estimate.  False: full training.
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # or "Qwen/Qwen2.5-3B-Instruct"
EPOCHS = 1
MAX_VARIANTS = 3                 # Egyptian phrasings used per question (1-3); fewer = faster
LR = 2e-4
LORA_R = 16
MAX_LEN = 2048                   # tokens; the longest prompt is ~1.9k
TIME_LIMIT_H = 10.0              # stop training (and still save + export) after this many hours (Kaggle max is 12)
SEED = 7
"""

INSTALL = """
import subprocess, sys, os, torch
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "accelerate", "sentencepiece", "protobuf"], check=True)
# Kaggle ships torchao 0.10; new peft refuses to build LoRA layers when it finds an old torchao (we don't use it)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
import transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
NGPU = torch.cuda.device_count()
print("GPUs:", NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)])
assert NGPU >= 1, "No GPU - set Accelerator to GPU T4 x2"
"""

DATA = """
import json, lzma, base64, random
BLOB = "@@BLOB@@"
D = json.loads(lzma.decompress(base64.b85decode(BLOB)).decode("utf-8"))
rows = []
for sch, tail, sql, qid, vi in D["rows"]:
    if vi < MAX_VARIANTS:
        rows.append({"qid": qid, "prompt": D["pre"] + D["sch"][sch] + tail, "sql": sql})
random.Random(SEED).shuffle(rows)
if TEST:
    rows = rows[:640]
with open("/kaggle/working/train.jsonl", "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\\n")
TAG = MODEL.split("/")[-1].replace("Qwen2.5-", "").replace("-Instruct", "").lower()   # "1.5b"
big = "3B" in MODEL or "7B" in MODEL
cfg = dict(model=MODEL, data="/kaggle/working/train.jsonl", system=D["system"], epochs=EPOCHS, lr=LR, lora_r=LORA_R,
           max_len=MAX_LEN, time_limit_h=TIME_LIMIT_H, seed=SEED, test=TEST,
           batch=1 if big else 2, accum=16 if big else 8, load_fp32=not big)
json.dump(cfg, open("/kaggle/working/train_cfg.json", "w"))
print(f"training examples: {len(rows)}  (questions: {len({r['qid'] for r in rows})})  model: {MODEL}")
print("--- one example ---")
print(rows[0]["prompt"][-700:])
print("->", rows[0]["sql"])
"""

TRAIN_PY = r'''
%%writefile /kaggle/working/train.py
import json, math, os, time
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from peft import LoraConfig, get_peft_model

try:
    transformers.utils.logging.disable_progress_bar()   # the "Loading weights" bars flood the log x2 GPUs
except Exception:
    pass

cfg = json.load(open("/kaggle/working/train_cfg.json"))
rank =int(os.environ.get("RANK", 0))
world = int(os.environ.get("WORLD_SIZE", 1))
main = rank == 0
log = (lambda *a: print(*a, flush=True)) if main else (lambda *a: None)

tok = AutoTokenizer.from_pretrained(cfg["model"])
END = tok("<|im_end|>", add_special_tokens=False)["input_ids"]

rows = [json.loads(l) for l in open(cfg["data"], encoding="utf-8")]
t0 = time.time()
feats, cut = [], 0
for r in rows:
    # Same chat layout Ollama builds for /api/generate with "system" + "prompt" (Qwen template)
    msgs = [{"role": "system", "content": cfg["system"]}, {"role": "user", "content": r["prompt"]}]
    p = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    a = tok(r["sql"], add_special_tokens=False)["input_ids"] + END
    ids, lab = p + a, [-100] * len(p) + a
    if len(ids) > cfg["max_len"]:
        cut += 1
        ids, lab = ids[-cfg["max_len"]:], lab[-cfg["max_len"]:]   # keep the end (schema + question + answer)
    feats.append({"input_ids": ids, "labels": lab})
lens = sorted(len(f["input_ids"]) for f in feats)
log(f"tokenized {len(feats)} in {time.time()-t0:.0f}s | tokens avg {sum(lens)//len(lens)} p50 {lens[len(lens)//2]} max {lens[-1]} | cut {cut}")


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
    }


dtype = torch.float32 if cfg["load_fp32"] else torch.float16
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
dkw = {"dtype": dtype} if v >= (4, 56) else {"torch_dtype": dtype}
model = AutoModelForCausalLM.from_pretrained(cfg["model"], attn_implementation="sdpa", **dkw)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for prm in model.parameters():
    if prm.requires_grad:
        prm.data = prm.data.float()          # fp16 AMP needs fp32 trainable weights
if main:
    model.print_trainable_parameters()

per_step = cfg["batch"] * cfg["accum"] * world
total = math.ceil(len(feats) / per_step) * cfg["epochs"]
max_steps = 12 if cfg["test"] else -1
steps = 12 if cfg["test"] else total
log(f"GPUs {world} | batch {cfg['batch']} x accum {cfg['accum']} x {world} = {per_step} per step | steps {steps}")


class Progress(TrainerCallback):
    def __init__(self):
        self.start = time.time()
        self.t3 = None

    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 3:
            self.t3 = time.time()
        el = time.time() - self.start
        over = torch.tensor([float(el > cfg["time_limit_h"] * 3600)], device=f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
        if world > 1:   # every GPU must stop at the same step, or DDP hangs
            torch.distributed.all_reduce(over, op=torch.distributed.ReduceOp.MAX)
        if over.item() > 0:
            log(f"TIME LIMIT reached at step {state.global_step}/{steps}: stopping and saving")
            control.should_training_stop = True
        if main and (state.global_step % 10 == 0 or cfg["test"]):
            rate = (time.time() - self.t3) / (state.global_step - 3) if self.t3 and state.global_step > 3 else None
            eta = f"~{rate * (steps - state.global_step) / 60:.0f} min left" if rate else ""
            loss = next((h["loss"] for h in reversed(state.log_history) if "loss" in h), None)
            log(f"step {state.global_step}/{steps}  loss {loss}  {el/60:.1f} min  {eta}")

    def on_train_end(self, args, state, control, **kw):
        if main and self.t3 and state.global_step > 3:
            sec = (time.time() - self.t3) / (state.global_step - 3)
            json.dump({"sec_per_step": sec, "examples_per_step": per_step}, open("/kaggle/working/timing.json", "w"))


args = TrainingArguments(
    output_dir="/kaggle/working/ckpt", per_device_train_batch_size=cfg["batch"], gradient_accumulation_steps=cfg["accum"],
    num_train_epochs=cfg["epochs"], max_steps=max_steps, learning_rate=cfg["lr"], lr_scheduler_type="cosine",
    warmup_steps=max(1, int(0.03 * steps)), weight_decay=0.0, max_grad_norm=1.0, fp16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=1 if cfg["test"] else 10, save_strategy="no" if cfg["test"] else "steps", save_steps=200,
    save_total_limit=2, report_to="none", disable_tqdm=True, remove_unused_columns=False,
    ddp_find_unused_parameters=False, dataloader_num_workers=2, seed=cfg["seed"])
trainer = Trainer(model=model, args=args, train_dataset=feats, data_collator=collate, callbacks=[Progress()])
trainer.train()
if main:
    trainer.model.save_pretrained("/kaggle/working/lora")
    tok.save_pretrained("/kaggle/working/lora")
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    log(f"done: {trainer.state.global_step} steps | first loss {losses[:1]} last loss {losses[-1:]}")
'''

RUN = """
import subprocess, json, math, os
r = subprocess.run(f"torchrun --nproc_per_node={NGPU} /kaggle/working/train.py", shell=True)
assert r.returncode == 0, "training failed - see the log above"
if TEST and os.path.exists("/kaggle/working/timing.json"):
    t = json.load(open("/kaggle/working/timing.json"))
    full = sum(1 for _ in D["rows"] if _[4] < MAX_VARIANTS)
    for mv in (MAX_VARIANTS, 2, 1):
        n = sum(1 for _ in D["rows"] if _[4] < mv)
        h = math.ceil(n / t["examples_per_step"]) * EPOCHS * t["sec_per_step"] / 3600
        print(f"ESTIMATE {MODEL} | MAX_VARIANTS={mv}: {n} examples -> ~{h:.1f} h training (+~25 min setup/export)")
"""

MERGE = """
import torch, gc
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import transformers
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
dkw = {"dtype": torch.float16} if v >= (4, 56) else {"torch_dtype": torch.float16}
base = AutoModelForCausalLM.from_pretrained(MODEL, **dkw)
merged = PeftModel.from_pretrained(base, "/kaggle/working/lora").merge_and_unload()
merged.save_pretrained("/tmp/merged", safe_serialization=True)
tok = AutoTokenizer.from_pretrained(MODEL)
tok.save_pretrained("/tmp/merged")
del base, merged; gc.collect()
print("merged -> /tmp/merged")
"""

CHECK = """
# Quick look: greedy answers of the merged model on a few training prompts (a real test comes later on VendingMachineDB)
import re, random
model = AutoModelForCausalLM.from_pretrained("/tmp/merged", **dkw).cuda().eval()
sample = random.Random(1).sample(rows, 12)
ok = 0
for r in sample:
    msgs = [{"role": "system", "content": D["system"]}, {"role": "user", "content": r["prompt"]}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = {k: x.cuda() for k, x in ids.items()}
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=160, do_sample=False)
    pred = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    same = re.sub(r"\\s+", " ", pred).lower() == re.sub(r"\\s+", " ", r["sql"]).lower()
    ok += same
    q = r["prompt"].rsplit("Question:", 1)[1].split("\\n")[0].strip()
    print(("OK  " if same else "--  ") + q + "\\n    gold: " + r["sql"] + "\\n    pred: " + pred)
print(f"exact match {ok}/{len(sample)}")
del model; gc.collect(); torch.cuda.empty_cache()
"""

EXPORT = """
import subprocess, sys, os, glob
if not os.path.exists("/tmp/llama.cpp"):
    subprocess.run("git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "/tmp/llama.cpp/gguf-py"], check=True)
out = f"/kaggle/working/egysql-{TAG}-f16.gguf"
r = subprocess.run([sys.executable, "/tmp/llama.cpp/convert_hf_to_gguf.py", "/tmp/merged", "--outtype", "f16", "--outfile", out])
assert r.returncode == 0, "GGUF conversion failed"
print(f"GGUF: {out}  {os.path.getsize(out)/1e9:.2f} GB")

SYSTEM_TEMPLATE = '''FROM ./egysql-%s-f16.gguf
TEMPLATE \"\"\"{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
\"\"\"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER temperature 0
PARAMETER num_ctx 3072
''' % TAG
open("/kaggle/working/Modelfile", "w").write(SYSTEM_TEMPLATE)
if TEST:
    os.remove(out)   # the test model is not worth downloading
    print("TEST: export works (test GGUF deleted). Now set TEST = False and Commit.")
else:
    print("download egysql-%s-f16.gguf + Modelfile from the Output tab" % TAG)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=os.path.join(HERE, "data", "train", "prompts.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "train_sql.ipynb"))
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    system = open(os.path.splitext(a.prompts)[0] + ".system.txt", encoding="utf-8").read()
    p0 = recs[0]["prompt"]
    pre = p0[:p0.index("Database Schema:") + len("Database Schema:")]
    assert all(r["prompt"].startswith(pre) for r in recs), "prompts do not share the static prefix"
    assert all(r["db"].lower() != "vendingmachinedb" for r in recs), "VendingMachineDB must stay out of training"

    schemas, rows = {}, []
    for r in recs:
        tail = r["prompt"][len(pre):]
        cut = tail.rindex("\nQuestion: ")
        s = schemas.setdefault(tail[:cut], len(schemas))
        rows.append([s, tail[cut:], r["sql"], r["qid"], int(r["id"].rsplit("#", 1)[1])])
    data = {"system": system, "pre": pre, "sch": list(schemas), "rows": rows}
    # self-check: the notebook rebuilds every prompt byte-for-byte
    assert all(data["pre"] + data["sch"][s] + t == r["prompt"] for (s, t, *_), r in zip(rows, recs))

    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    blob = base64.b85encode(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)).decode("ascii")

    cells = [md(INTRO), code(CONFIG), code(INSTALL), code(DATA.replace("@@BLOB@@", blob)), code(TRAIN_PY.strip("\n")),
             code(RUN), code(MERGE), code(CHECK), code(EXPORT)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    text = json.dumps(nb, ensure_ascii=False, separators=(",", ":"))
    size = len(text.encode("utf-8"))
    assert size < 950_000, f"notebook is {size} bytes - Kaggle limit is 1 MB"
    open(a.out, "w", encoding="utf-8").write(text)
    print(f"examples {len(rows)} | unique schemas {len(schemas)} | notebook {size/1e6:.3f} MB -> {a.out}")


if __name__ == "__main__":
    main()
