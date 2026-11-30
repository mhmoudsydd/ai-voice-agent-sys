# Handoff: fine-tuning a small Qwen2.5 for Egyptian question → T-SQL

## The user and the rules
- **Reply to the user in Egyptian Arabic.** Use English only for code, paths and commands.
- Work **step by step**: one step at a time, then wait for the user's results. The user runs the Kaggle notebooks and pastes the logs back to you.
- **Do not drop any training question.** Fix it or fall back to the English question instead.
- **VendingMachineDB is for testing only.** It must never get into the training data.
- The project is for personal, non-commercial use. It has to be local and free, and fast on CPU (no GPU at runtime).
- Git: the work is on `main` with nothing committed. Don't commit unless the user asks. Create a branch first.

## The project
This is a WPF .NET 10 app (the repo root). The pipeline: Egyptian speech → Whisper → SQL against any SQL Server DB → spoken Egyptian answer.

The SQL step runs through Ollama, using `qwen2.5:3b` by default.
- The model name is set in `agentsettings.json` (`"OllamaModel"`) or with `--model`.
- The prompt is built by `OllamaService.BuildSqlPrompt` ([Services/OllamaService.cs](../Services/OllamaService.cs)). It contains:
  - the static rules prefix
  - the schema from `DatabaseService.GetRelevantSchemaAsync(question, maxTables: 8)`
  - `Question: ...\nT-SQL Query:`
- The system prompt is `OllamaService.SqlSystemPrompt`.
- The call goes to `/api/generate`, so Ollama applies the Qwen chat template.

**Goal:** LoRA fine-tune Qwen2.5-1.5B (or 3B) on prompts identical to the app's. Then export GGUF, run it in Ollama on CPU, and benchmark it against `qwen2.5:3b` on VendingMachineDB.

## Steps already done
All of these live in `LlmTraining/`. Data is in `LlmTraining/data/`, which is gitignored.

1. **Spider**
   - Downloaded 11,840 questions across 206 DBs.
   - `SpiderImporter` (C#) imported each DB into LocalDB as `spider_<db_id>` on `(localdb)\MSSQLLocalDB`.
2. **SQL conversion**
   - `convert_sql.py` plus `manual_fixes.json` produce `data/converted/spider_tsql.jsonl`.
   - All 11,840 questions have runnable, verified T-SQL.
3. **Egyptian translation (Kaggle, Qwen2.5-32B-AWQ, vllm)**
   - Pipeline: `egy_checks.py` / `check_translations.py` → `fix_egyptian.ipynb` (LLM judge plus regeneration) → `data/egy_fixed.jsonl`.
   - `merge_fixed.py` → **`data/final.jsonl`**, one record per question: `{id, split, db, q, sql, egy[], en_only}`.
   - Contents: 11,840 questions, 33,671 Egyptian variants. 10,739 questions have 3 variants, and 252 are English-only (they fall back to the English question).
4. **Training prompts**
   - `LlmTraining/SchemaDump` (C#) links the app's real `DatabaseService.cs` and `OllamaService.cs`.
   - Running `dotnet run --project LlmTraining/SchemaDump -c Release -- --prompts LlmTraining/data/final.jsonl LlmTraining/data/train/prompts.jsonl` produced **33,923 prompts**, byte-identical to what the app sends, plus `prompts.system.txt`.
   - In about 10% of prompts the app's table picker missed a table the gold SQL uses, so that table's line was added.
   - The prompts contain no READY JOINS and no conversation history.
   - Tokens per example: about 1,114 on average, 1,712 at most.
5. **Training notebook**
   - `make_train_notebook.py` builds **`LlmTraining/train_sql.ipynb`** (0.81 MB, with the data embedded as lzma + base85).
   - Kaggle requires the notebook source to be under 1 MB, and the builder asserts that.
   - Rebuild it with `python LlmTraining/make_train_notebook.py` after any change.
   - Method:
     - transformers + peft LoRA (r=16, alpha=32, all attention and MLP projections), lr 2e-4 cosine, 1 epoch.
     - `torchrun` DDP on 2× T4 with fp16 AMP. For the 1.5B model the base is loaded in fp32 and the LoRA weights are cast to fp32.
     - Batch 2 × accumulation 8 × 2 GPUs = 32 examples per step, about 1,060 steps.
     - Time limit of 10 h, synchronized across both GPUs. Checkpoints every 200 steps.
   - After training the notebook merges the LoRA, runs a quick greedy check on 12 prompts, converts with llama.cpp `convert_hf_to_gguf.py` to `egysql-1.5b-f16.gguf`, and writes a `Modelfile` (Qwen template, temperature 0, num_ctx 3072).
   - Unsloth was not chosen: the free version uses one GPU only, and its install on Kaggle's Python 3.13 image is risky.

## Where things stand now
- The Kaggle environment is Python 3.13, torch 2.11.0+cu130, transformers 5.20.2 and peft 0.21.2, on 2× Tesla T4.
- On the first full run, tokenization worked, but `get_peft_model` crashed with: `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported`.
- **The fix is already in the notebook.** The install cell now runs `pip uninstall -y torchao`. This fixed version **has not been run on Kaggle yet**.
- The rebuilt notebook has `TEST = True` (12 steps, then it prints `ESTIMATE` lines). The user may set `TEST = False` and commit the full run straight away.

## Next steps

### Step 6: run training on Kaggle (the user does this)
1. Settings: **GPU T4 x2** and **Internet On**. For the full run use **Save Version → Save & Run All (Commit)**, which runs in the background for up to 12 h.
2. In the log, check for:
   - `tokenized ...`
   - `trainable params`
   - `step N/1060  loss ...  ~X min left`
3. Expected time is roughly 3–6 h for 1.5B, but this has not been measured yet.
4. If it fails, read the traceback, fix it in `make_train_notebook.py`, rebuild the notebook and have the user re-run. Fragile spots, given the very new library versions:
   - fp16 AMP with fp32 LoRA weights (watch for "Attempting to unscale FP16 gradients" or a NaN loss)
   - gradient checkpointing with DDP (`use_reentrant=False`, `ddp_find_unused_parameters=False`)
   - `dtype=` vs `torch_dtype=` (the code switches on the transformers version)
   - `apply_chat_template(..., return_dict=True)` in the check cell
   - the llama.cpp converter
5. If GGUF conversion fails, `/kaggle/working/lora` has already been saved, so there's no need to retrain. Fix only the merge/export cells. They can run in a separate notebook that loads the `lora` output as a dataset.
6. Outputs: `egysql-1.5b-f16.gguf` (about 3 GB), `Modelfile`, and `lora/`.

### Step 7: run it in Ollama locally
Put the GGUF and the Modelfile in one folder, then run:
```
ollama create egysql-1.5b -q q4_K_M -f Modelfile
```
- `-q` quantizes the f16 model down to about 1 GB.
- Quick test: `ollama run egysql-1.5b`, with the system prompt plus a prompt copied from `data/train/prompts.jsonl`.

### Step 8: benchmark on VendingMachineDB (test only)
- Build a test set of about 30–50 real Egyptian questions with gold SQL for VendingMachineDB.
  - Ask the user for it or build it with them. `database-notes.txt` in the repo root may help.
  - Never add it to training.
- Write a small harness that, for each question:
  1. runs the app's own `GetRelevantSchemaAsync` and `BuildSqlPrompt`
  2. calls Ollama with each model (`qwen2.5:3b` vs `egysql-1.5b`)
  3. executes the generated SQL and compares the result set with the gold SQL's result
  4. records the CPU latency
- Report execution accuracy and latency per model.

### Integration issues to check during the benchmark
- **One model for everything:** the app uses the same model for chat and humanizing too (`ChatAsync`, `HumanizeResponseAsync`). A SQL-only LoRA may weaken those. A possible fix is a separate setting for the SQL model.
- **The join skeleton:** `AgentWorkflow` may add a READY JOINS skeleton (`BuildJoinSkeleton` / `ApplyJoinSkeleton`). That code then overwrites the model's FROM/JOIN, and the model was not trained with it. Consider disabling it when the fine-tuned model is used.
- **Prompt rule 7 vs Spider:** the rule says to filter by the matched Id (`DB VALUE MATCH`), but Spider gold filters by name. Both execute the same; it's just a style difference.

## Later / open items
- `DatabaseService` bug: a column that is both PK and FK shows only `(PK)` and drops `FK->`. This affects junction tables.
- Piper Egyptian voice issues are still open.
- The user should delete `C:\hfdry`.
- Git commit is still pending. Ask the user first, and create a branch off `main`.
