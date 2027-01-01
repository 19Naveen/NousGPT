# NousGPT Changelog

> **Lower is better (↓).** Only compare scores that share the same **Eval** label. `PPL*` is per-token and only comparable within the exact same tokenizer.
> Starting with `v2.1+`, every version is scored on the same unseen fixed suite (`eval/fixed_suite_v1.jsonl`, `sha256: 3fce0a501cd8`) via `python scripts/eval.py <ckpt>`.

---

## `v2` Series

| Version | Params | Steps      | Eval            | Val Loss ↓ | PPL* ↓ | BPC ↓ | Fixed LM BPB ↓ | Fixed Chat BPB ↓ | Commit  |
| :------ | -----: | :--------- | :-------------- | ---------: | -----: | ----: | -------------: | ---------------: | :------ |
| v2      | 29.4M  | 20k + 5k   | SFT (50k)       | 2.160      | 8.67   | 0.758 | —              | —                | c553a81 |
| v2.1    | 29.4M  | 20k + 2.5k | SFT (150k aln.) | 1.900      | 6.68   | 0.670 | 1.3344         | 1.3142           | a241ed9 |
| v2.2    | 41.9M  | 25.6k + 5k | SFT (80k aln.)  | 1.833      | 6.25   | —     | 1.4003         | 1.3004           | b202710 |
| v2.3    | 47.46M | 76.8k + 1.25k | SFT (hybrid) | 1.832      | 6.25   | —     | 1.1646         | 1.0986           | —       |
| v2.3.1  | 47.46M | v2.3 base + 7.65k (250.7M tokens) | 4K pretraining val | 2.342 | 10.40 | — | — | — | — |
| v2.3.2  | 47.46M | v2.3.1 + 1.2k (Run 6) | SFT (10K tools + hybrid) | 2.002 | 7.41 | — | — | — | — |
| v2.3.3  | 47.46M | v2.3.1 + 2k (Run 7) | SFT (10K tools + hybrid) | 1.956 | 7.07 | — | — | — | — |

*Each of `v2.3`, `v2.3.1`, and the two tool models is validated on different data, so compare val loss only between `v2.3.2` and `v2.3.3`. Use the `conv` and `factual` suites below.*

---

## `v2.3.1` to `v2.3.3` — `4K` Context, `@` Tool Calling, and In-Browser Python Tools

| Version | What it is | Checkpoint |
| :--- | :--- | :--- |
| `v2.3.1` | `v2.3` base extended to a `4K` context. Not a chat model | `nousgpt_v2.3_4k_abf.pt` (local only) |
| `v2.3.2` | Tool calling, Runs 1–6. Run 6 is the result | `nousgpt_v2.3.2.pt` (local only), replaced by `v2.3.3` |
| `v2.3.3` | Final tool model, Run 7 | `nousgpt_v2.3.3.pt`, the default in the browser app |

Same 47.46M architecture and tokenizer as `v2.3`. Continues `nousgpt_v2.3_base.pt` to a `4K` context, then trains tool use on top.

### 1. `v2.3.1`, context extension: `4K` vs `8K` pilots, then `4K` ABF (`rope_base=50,000`)
Added `--block-size`, `--rope-base` (backwards-compatible `10000.0` default, saved in checkpoint & preserved by `scripts/sft.py`), and `--init-from` (`scripts/train.py`, `configs/default.py`, `src/modeling/{layers,architectures}.py`, `src/training/checkpoint.py`) — **zero parameter or tokenizer changes** (`47,458,176` params, `V=8,192`).

| Model | Context | `rope_base` | CPT Tokens | Val Loss (init → final) | PPL ↓ | Speed | Peak VRAM | Time |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `v2.3_4k_cpt` (Job `59`) | `4,096` | `10,000` | `100.7M` | `3.088 → 2.356` | `10.55` | `75,220 tok/s` | `8.72 GB` | `22.3m` |
| `v2.3_8k_cpt` (Job `59`) | `8,192` | `10,000` | `100.7M` | `3.861 → 2.370` | `10.70` | `63,586 tok/s` | `8.73 GB` | `26.4m` |
| **`v2.3_4k_abf` (Job `62`)** | **`4,096`** | **`50,000`** | **`250.7M`** *(+150M)* | `2.431 →` **`2.342`** | **`10.40`** | `75,606 tok/s` | **`8.65 GB`** | `33.1m` |

- **Position-binned PPL (16 shared held-out chunks, Job `59`):**
  - `v2.3_4k_cpt`: `0–1K: 2.263 (9.61)` | `1K–2K: 2.241 (9.40)` | `2K–4K: 2.144 (8.53)`
  - `v2.3_8k_cpt`: `0–1K: 2.267 (9.65)` | `1K–2K: 2.242 (9.41)` | `2K–4K: 2.141 (8.51)` | `4K–8K: 2.256 (9.55)`
- **Final `v2.3_4k_abf` per-source `4K` val:** `fineweb_edu=2.697` (PPL `14.84`), `wikipedia=2.355` (PPL `10.54`), `cosmopedia=1.933` (PPL `6.91`), `python_code=1.268` (PPL **`3.55`**), `finemath=2.108` (PPL **`8.23`**).
- **Factual probes & needle-in-a-haystack recall (Jobs `61` & `62`, 50% depth):**

| Model | Probe Top1 ↑ | Mean Rank ↓ | `cap_rank` ↓ | `bind_2ent` ↑ | Needle `T=512` | Needle `T=2,000` | Needle `T=3,900` | Needle `T=6K / 7.9K` |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `v2.3_base_1k` | 25.0% | **5.4** | **6.4** | **100.0%** | `amber=r3, Chennai=r1` | — | — | — |
| `v2.3_4k_cpt` (`b=10k`) | 25.0% | 6.4 | 9.2 | **100.0%** | `amber=r1, Chennai=r2` | `amber=r1, Chennai=r2` | `amber=r213, Chennai=r5` | — |
| `v2.3_8k_cpt` (`b=10k`) | 18.8% | 6.4 | 8.6 | 66.7% | `amber=r1, Chennai=r2` | `amber=r1, Chennai=r2` | `amber=r179, Chennai=r4` | `amber=r541/r531` |
| **`v2.3_4k_abf` (`b=50k`)** | **25.0%** | 6.6 | 8.8 | 66.7% | **`amber=r1, Chennai=r2`** | **`amber=r1, Chennai=r2`** | **`amber=r1, Chennai=r3`** | — |

- **Decision:** **`4K` with `rope_base=50,000` (`models/v2/nousgpt_v2.3_4k_abf.pt`, `99 MB` `fp16`)** is the winning CPT base — fixed `T=3,900` needle recall (`amber` rank **`213 → 1`**), beat `8K` on probe top-1 and KV cache (`60 MB` vs `120 MB`), and achieved the lowest `4K` loss across every source.

### 2. Four Python tools and the compact `@` wire format
- **Frozen contract (`docs/TOOL_CONTRACTS.md`):** replaced verbose JSON `<tool_call>` (`47–56` tok/call due to `V=8,192` single-char splitting) with a line-anchored compact **`@` format (`8–13` tok/call, 4–6× shorter, zero JSON braces/quotes)** and slim `[ok]` / `[err]` tool results injected inside `<|user|>` (automatically masked out of SFT loss by existing assistant-only masking).
- **10 canonical commands:** `@mem.save <key>: <value>`, `@mem.find [query]`, `@mem.update <key>: <value>`, `@mem.del <key>`, `@task.add <title> [due <date>]`, `@task.list [pending|done]`, `@task.done <id|title>`, `@calc <expr>`, `@time [tz]`, `@search <query>`.
- **4 stdlib-only Python tools (`tools/`):**
  - `tools/personal_data.py` — single JSON file (`data/personal_data.json`, gitignored) with atomic temp + `os.fsync()` + `os.replace()` writes, forgiving memory lookup (exact → substring → token overlap + saved-key hint on `NOT_FOUND`), and unique substring `task.complete` matching (no SQLite/ORM).
  - `tools/calculator.py` — safe `ast`-based deterministic evaluator (no `eval()`).
  - `tools/datetime_tool.py` — `zoneinfo` current date/time/timezone (`Asia/Kolkata` default).
  - `tools/web_search.py` — Tavily REST via `urllib.request` (`TAVILY_API_KEY` env var, injectable transport for offline tests).
  - `tools/__init__.py` — dispatcher, line-anchored parser (emails/`@mentions` never trigger), compact result formatter.
- **Validation, chat loop & tests:**
  - `scripts/data/validate_tool_dataset.py` — validates JSONL datasets against `docs/TOOL_CONTRACTS.md` (`v1.1`).
  - `scripts/chat.py` — added `--tools`, `--data-path`, and `--max-tool-hops` matching `format_messages()` byte-for-byte.
  - `tests/test_tools.py` covers every command, error path, and the header.

### 3. `v2.3.2` and `v2.3.3`, tool-use SFT: seven runs on Kaggle T4

All runs start from `nousgpt_v2.3_4k_abf.pt` and use batch `8 × 2`, `lr=2e-5` with cosine decay, and assistant-only loss. Runs 1–6 are `v2.3.2` (Run 6 is the checkpoint used) and Run 7 is `v2.3.3`.

**What each run used**

| Run | Data (train / val rows) | Steps | Weights: chat / memory / tools | Precision, time | Change from the previous run |
| :-- | :--- | ---: | :--- | :--- | :--- |
| 1 | Hand-written tool chats only (7,816 / 410) | 1,200 | — | — | First tool training |
| 2 | + curated hybrid chat (12,321 total) | 1,250 | 0.49 / — / — | `bf16`, 35.3 min | Mixed in normal chat, weighted by row |
| 3 | Same | 1,000 | 0.28 / 0.26 / 0.24 | `fp16`, 11.1 min | Weighted by token share |
| 4 | Same, with index header (11,714 / 607) | 1,000 | 0.36 / 0.19 / 0.21 | `fp16`, 12.7 min | Added `[saved: ... \| tasks: N]`, middle weights |
| 5 | Full 10K hand-written + hybrid (13,398 / 697) | 1,200 | 0.36 / 0.19 / 0.21 | `fp16`, 14.4 min | More data; eval now sends the header |
| 6 | Same | 1,200 | 0.36 / 0.19 / 0.21 | `fp16`, 14.6 min | Fixed the batch replay bug |
| 7 | Same | 2,000 | 0.42 / 0.17 / 0.19 | `fp16` | Longer, more chat weight |

**What each run scored**

| Metric | `v2.3` chat | Run 1 | Run 2 | Run 3 | Run 4† | Run 5 | Run 6 | Run 7 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT val loss ↓‡ | 1.832 | — | 1.919 | 1.917 | 1.907 | 2.054 | 2.002 | **1.956** |
| Unique rows seen ↑ | 6,227 | — | 4,927 | 4,664 | 4,826 | 5,038 | **9,920** | not recorded |
| Conv pass ↑ | 49.0% | 35.6% | 47.1% | 42.3% | 42.3% | 41.3% | 42.3% | **51.9%** |
| Conv stop / repeat | 93.3 / 4.8% | 98.1 / 1.0% | 91.3 / 2.9% | 94.2 / 0.0% | 79.8 / 4.8% | 98.1 / 2.9% | 96.2 / 5.8% | 91.3 / 5.8% |
| Multi-turn pass ↑ | 69.2% | 53.8% | 53.8% | 53.8% | **84.6%** | 61.5% | 53.8% | 61.5% |
| Factual chat / strict ↑ | 34.4 / 34.4% | 34.4 / 28.1% | **43.8 / 40.6%** | 25.0 / 21.9% | 31.2 / 28.1% | 25.0 / 21.9% | 28.1 / 28.1% | 21.9 / 21.9% |
| Factual stop ↑ | 78.1% | **93.8%** | 81.2% | **93.8%** | 71.9% | 87.5% | 62.5% | 71.9% |
| Raw probe top-1 (16 / 32 items) ↑ | 31.2 / 25.0% | 37.5 / 28.1% | 31.2 / 25.0% | 31.2 / 25.0% | 25.0 / 21.9% | **43.8 / 31.2%** | 37.5 / 31.2% | 31.2 / 25.0% |
| Right first action on 7 live tool prompts ↑ | 0 | 6 | 4 | 6 | 6 | 6 | 5 | 6 |

*† Run 4 was scored without the header it was trained on, so its conv and factual numbers are too low.*
*‡ Validation sets differ, so compare val loss only within Runs 2–3 (same rows) and Runs 5–7 (same rows).*
*The suites are small (104 chats, 32 facts, 7 live prompts). One factual item is 3.1 points, so small differences are noise.*

**What each run taught us**

1. **Tool data alone breaks chat.** Tools worked, but *"Hi!"* got a reply about a birthday party.
2. **Mixing chat back in fixes it, but row weights mislead.** Chat rows average 323 tokens, so a `0.49` row weight gave chat about 74% of the training signal. Tool calls fell to 4 of 7, and *"Remember..."* called `@mem.update` on a key that did not exist.
3. **Balancing by tokens brings tools back, but too much memory weight overfires.** At `0.26`, the model used `@mem.find` for world facts such as the capital of France. Native `fp16` was 3.2× faster than `bf16` on a T4, which has no hardware `bf16`.
4. **The index header fixed save versus update.** Seeing which keys exist gave the first clean save and recall. It also showed that eval prompts must match the training format.
5. **More data did not help by itself, and one log line explained why.** `unique=5,038/19,200` exposed the replay bug.
6. **Fixing the bug nearly doubled the rows seen.** On the same data, val loss went from `2.054` (flat from step 800) to `2.002` (still falling at step 1,200). Live behaviour did not improve across the board: personal recall regressed.
7. **Longer training with more chat weight helped chat and tool choice, not facts.** Against Run 6, conv pass rose from `42.3%` to `51.9%`, and *"What language do I prefer?"* called `@mem.find language` again. Factual chat fell from 9 to 7 of 32.

**The batch replay bug**

`scripts/sft.py` reset the global random seed at every validation pass, so training repeated the same block of batches after each one. It affected Runs 2–5 and also the earlier `v2.2_sft_hybrid` and `v2.3` chat SFT; Run 1 used the same code. For `v2.3`, the replay predicts exactly the `6,227` unique rows in its log, against about `11,240` without it. Validation now has its own generator. Pretraining was not affected, because `scripts/train.py` restores the random state. **Retraining the `v2.3` chat SFT with the fix is an open, cheap improvement.**

**Data problems still in the training set**

- `442` replies turn a tool's `2027-01-05` into `05/01/2027`. The model copies this habit and sometimes changes the date.
- `49` `@calc` replies say "about" before a number, which teaches it to blur exact results.
- `68` rows call `@mem.find` with no key. They are valid "what do you remember?" requests, but the model also falls back to this form when unsure.

**Known weaknesses of `v2.3.3` (Run 7)**

- Second-message tool use did not improve: still 2 of 4 test prompts.
- It still garbles exact results: `4439191728` became *"4839191728 is about 44391917"*, and 02:16 became *"01:16"*.
- It refused *"When was Python 3.13 released?"* instead of calling `@search`.
- It said the capital of France is Louvain. Run 6 said Paris.
- It repeats itself in `30.8%` of technical answers, the same as Run 6.

**Known weaknesses of `v2.3.2` (Run 6, same on Kaggle and in the browser)**

- The tool result is right, but the reply can garble it: `4439191728` became *"4839191728 is about 44391917"*, and a saved due date became *"you have no due date"*.
- It answered *"What language do I prefer?"* without looking up the saved key.
- It used `@mem.find` for *"When was Python 3.13 released?"*, which needs `@search`.
- It named Paris correctly, then invented details about it.
- **Tools are unreliable after the first message.** Four test prompts (maths, time, add task, list tasks) all called the right tool in a new chat, but only 2 of 4 did as a second message. PyTorch and the browser agree. About 91% of the tool calls in the training data (4,898 of 5,402) answer the first message of a chat, so later-turn tool use needs more examples.

**Reading the scores:** `conv_suite_v1` predates the tools. Its `tool_calling` items pass on phrases like "I need a calculator", so a correct `@calc` call counts as a failure. That lowers the chat score of every tool model. Run 7 passes `v2.3` on overall chat (`51.9%` vs `49.0%`), but trails it on factual chat (`21.9%` vs `34.4%`) and repeats more in technical answers (`30.8%` vs `7.7%`), so `v2.3` stays available in the browser.

### 4. Browser app (GitHub Pages)
- `web/index.html` runs the int8 model in JavaScript and the unmodified `tools/*.py` in [Pyodide](https://pyodide.org). There is no server.
- The Tavily key, memories, and tasks stay in browser storage. Search queries and the key go only to Tavily. `/memory` shows what is stored and `/forget` deletes it.
- Fixed `scripts/export_web.py` writing `rope_base=10000` for every model, which skewed the `4K` checkpoint's browser predictions. With the fix, JavaScript logits match PyTorch (cosine `0.9999`, same top 5 at 600 tokens).

### 5. Repository
- Dataset builders moved to `scripts/data/`; the unused synthetic generator was removed.
- `python -m unittest discover -s tests` now runs every test. Before, it silently skipped four of the five files.

---

## `v2.3` — 15L / 47.46M GQA + QK-Norm, `2.52B` Clean Tokens, Hybrid Chat SFT (`1K` context)

### 1. Stage-1 Pretraining (`v2.3_base`, `1K`, `gpu-workstation` RTX 5070 Ti)
- **Architecture:** `L=15, C=512, H=8, H_kv=4` (**GQA** group size `2`, 50% smaller KV cache), **`qk_norm=True`** (per-head `nn.RMSNorm` before RoPE), `T=1024`, weight-tied, fresh `V=8,192` HF BPE tokenizer = **`47,458,176` params** (`15.0 MB` fp16 KV cache at `1K`, `60.0 MB` at `4K`, `120.0 MB` at `8K`).
- **Clean 5-source deduplicated corpus (`data/v2.3_shards/manifest.json`):** `3,384,766,624` train + `34,066,747` val = **`3.42B` unique tokens** (`0` bad lines):
  - `fineweb_edu` (`50%`): `1.62B` train (`3.69 ch/tok`)
  - `wikipedia` (`20%`): `741.2M` train (`3.23 ch/tok`)
  - `cosmopedia` (`15%`): `438.4M` train (`4.09 ch/tok`)
  - `python_code` (`10%`): `384.1M` train (`3.01 ch/tok`)
  - `finemath` (`5%`): `201.5M` train (`2.97 ch/tok`)
- **Training (`76,800` steps, `2,516,582,400` tokens, `BF16` + `WSD`, `bs=16×2=32,768` tok/step, `470.5m`, `89,151 tok/s` avg, `8.53 GB` peak VRAM):**
  - Slurm Job `54` (`0 → 37,417`) + Job `57` (`37,417 → 76,800`, WSD decay started at `61,440`, LR `6e-4 → 6e-5`).
  - Val loss trajectory: `2.684 (37.4k) → 2.671 (44k) → 2.661 (50k) → 2.650 (60k) → 2.504 (72k) → 2.474 (74k) → 2.456 (76k) →` **`2.452` (PPL `11.61`)** (`-0.198` nats / `-2.55` PPL during WSD decay).
  - Final per-source val: `fineweb_edu=2.783` (PPL `16.16`), `wikipedia=2.449` (PPL `11.58`), `cosmopedia=2.034` (PPL `7.64`), `python_code=1.487` (PPL `4.42`), `finemath=2.344` (PPL `10.42`).
  - Intermediate `10k`-step frozen `fp16` probe snapshots (`44k`, `50k`, `60k`, `72k`): peak-LR wobble at `60k` (`mean_rank=14.2`, `top1=12.5%`) cleared sharply during WSD decay (`72k`: `mean_rank=8.9`, `top1=25.0%`, `France → Paris`, `Alice → Python` `p=0.551`).
  - Causal test passed; saved `models/v2/nousgpt_v2.3_base.pt` (`182 MB` fp32).

### 2. Baseline Stage-2 SFT (`nousgpt_v2.3.pt`)
- **Recipe (Slurm Job `58`, `166.9s`, `BF16`, `--save-fp16`):** `data/sft_v2_hybrid/{train,val}.jsonl`, `1,250` steps (`bs=8×2=16` convs/step = `20,000` draws, `6,227` unique, `4,548,928` assistant tokens + `1,299,450` user tokens), `lr=2e-5` cosine, epoch-safe category weights (`everyday=0.12, multi_turn=0.16, explanation=0.18, instruction=0.16, technical=0.16, direct_qa=0.05, entity_binding=0.05, simple_reasoning=0.04, abstention=0.05, tool_calling=0.03`).
- Assistant-only val loss: `2.174 (PPL 8.79) →` **`1.832 (PPL 6.25)`**.
- **Found later:** this run was hit by the batch replay bug described under `v2.3.2`, so it saw `6,227` unique rows instead of about `11,240`.
- Output size: **`103,586,875` bytes (`98.79 MiB` `fp16`)** — under GitHub's `100 MiB` limit.

| Checkpoint | Conv Pass ↑ | Stop ↑ | Rep ↓ | Ref BPB ↓ | Multi-turn ↑ | Tech ↑ | Probe Top1 ↑ | Probe Rank ↓ | Cap Top1 (rank) | Bind-2 ↑ (rank) |
| :--------- | ----------: | -----: | ----: | --------: | -----------: | -----: | -----------: | -----------: | --------------: | --------------: |
| `v2.2_base` | 2.9% | 1.0% | 80.8% | 1.151 | 0.0% | 7.7% | 12.5% | 24.8 | 0.0% (68.0) | 0.0% (2.0) |
| `v2.2` (old SFT) | 30.8% | 48.1% | 17.3% | 0.948 | 30.8% | 23.1% | 12.5% | 90.2 | 0.0% (278.2) | 0.0% (2.0) |
| `v2.2_sft_hybrid` | 42.3% | **93.3%** | 5.8% | 0.860 | 38.5% | 38.5% | 25.0% | 4.7 | 0.0% (5.4) | 33.3% (1.7) |
| `v2.3_base` (`1K`) | 2.9% | 0.0% | 84.6% | 1.006 | 0.0% | 7.7% | 25.0% | 5.4 | 0.0% (6.4) | **100.0% (1.0)** |
| **`v2.3` (`1K` SFT)** | **49.0%** | **93.3%** | **4.8%** | **0.740** | **69.2%** | **53.8%** | **31.2%** | **4.1** | **40.0% (3.0)** | **100.0% (1.0)** |

*`eval/conv_suite_v1.jsonl` (`104` conversations + `16` raw probes). All 5 capitals are in top-5 (`Paris #1`, `London #1`, `Berlin #3`, `Tokyo #5`, `Rome #5`).*

| Checkpoint | ChatAcc ↑ | Strict ↑ | Stop ↑ | Rep ↓ | Concise ↑ | BPB ↓ | RawTop1 ↑ | RawRank ↓ |
| :--------- | --------: | -------: | -----: | ----: | --------: | ----: | --------: | --------: |
| `v2.2_base` | 15.6% | 3.1% | 0.0% | 65.6% | 43.8% | 0.878 | 18.8% | 45.4 |
| `v2.2` (old SFT) | **34.4%** | 25.0% | 53.1% | 9.4% | 46.9% | 0.539 | 18.8% | 140.8 |
| `v2.2_sft_hybrid` | 25.0% | 21.9% | **84.4%** | 6.2% | **68.8%** | 0.398 | **25.0%** | 14.2 |
| `v2.3_base` (`1K`) | 28.1% | 6.2% | 0.0% | 71.9% | 40.6% | 0.700 | 18.8% | 7.1 |
| **`v2.3` (`1K` SFT)** | **34.4%** | **34.4%** | 78.1% | **0.0%** | **68.8%** | **0.315** | **25.0%** | **6.0** |

*`eval/factual_chat_suite_v1.jsonl` (`n=32`). `eval/fixed_suite_v1.jsonl`: zero catastrophic forgetting (`lm` BPB `1.1641 → 1.1646`, `assistant_only` BPB `1.1357 → 1.0986`).*

**Qualitative audit (honest failure modes motivating the tool-use upgrade)**
- Wins: natural greetings, `"Your name is Naveen."`, `"You live in Chennai..."`, `"The capital of France is Paris."`, `"The capital of the United Kingdom is London."`, `"Alice is learning Python."`, carbon dioxide science QA, clear abstentions.
- Known weaknesses: **over-abstention** (false refusals on normal prompts like *"list 3 colors"* / Japan capital), **`instruction=0.0%` (`0/13`)**, **arithmetic `0/8` chat & `0/4` raw**, weaker capital/science hallucinations (`Germany is a state in the Netherlands`), and `fc_23` keyword false-positive.

---

## `v2.2` Post-Mortem & `v2.3` Direction

**Why `v2.2` fell short**
1. **Undertrained & noisy Stage-1 corpus:** `v2.2_base` saw only `0.84B` tokens (`20` tok/param) with **`60%` raw `fineweb`**, no dedicated math/code slice, and low `cosmopedia` (`5%`). The model learned grammar and single-entity recall (`66.7%`), but failed basic capitals (`mean_rank=68.0`), arithmetic (`0.0%`), and 2-entity binding (`0.0%`).
2. **Damaging Stage-2 SFT recipe:** Old `nousgpt_v2.2.pt` trained on `80K` UltraChat (`97%`) + `16` hardcoded greetings repeated `~1,500×` (`3%`). It memorized greetings (`84.6%` everyday pass) while severely degrading raw factual rankings (`fact_capital` rank `68.0 → 278.2`, `overall` probe rank `24.8 → 90.2`) and stopping only `48.1%` of the time.

**Controlled SFT repair experiment (`nousgpt_v2.2_sft_hybrid`, Kaggle T4, `1,250` steps, `lr=2e-5` cosine, `fp16`, `540s`)**
- Replaced UltraChat + repeated greetings with **`data/sft_v2_hybrid/`** (`17,240` curated rows: `train=16,378`, `val=862`, `0` overlap, `14` eval leaks blocked, `32.2%` multi-turn, `76.6%` assistant tokens): `smol-smoltalk` (`5,714`), quality-gated `oasst2` (`3,117`), `everyday-conversations` (`2,222`, greeting openers diversified across 10 variants), `WildChat-1M` EN slice (`1,603`), sandbox-verified `mbpp` (`956`), and verified diverse packs (`binding=1,200`, `arithmetic=1,000`, `abstention=824`, `tool_need=604`).
- Consolidated training & eval scripts into `scripts/{prepare_data,train,prepare_sft,sft,eval,chat}.py` + `scripts/remote.sh`.
- SFT assistant-only val loss: `2.535 (PPL 12.61) →` **`2.113 (PPL 8.27)`** (`train=1.996`, `asst_toks=4.57M`).

| Checkpoint | Conv Pass ↑ | Stop ↑ | Rep ↓ | Ref BPB ↓ | Probe Top1 ↑ | Probe Rank ↓ | Capital Rank ↓ | Recall-1 ↑ | Bind-2 ↑ |
| :--------- | ----------: | -----: | ----: | --------: | -----------: | -----------: | -------------: | ---------: | -------: |
| `v2.2_base` | 2.9% | 1.0% | 80.8% | 1.151 | 12.5% | 24.8 | 68.0 | 66.7% | 0.0% |
| `v2.2` (old UltraChat SFT) | 30.8% | 48.1% | 17.3% | 0.948 | 12.5% | 90.2 | 278.2 | 66.7% | 0.0% |
| `v2.2_sft_hybrid` (curated SFT) | **42.3%** | **93.3%** | **5.8%** | **0.860** | **25.0%** | **4.7** | **5.4** | **100.0%** | **33.3%** |

*`eval/conv_suite_v1.jsonl` (`104` conversations + `16` raw probes). Per-category pass on `v2.2_sft_hybrid`: `tool_calling=92.3%`, `abstention=53.8%`, `explanation=53.8%`, `everyday=46.2%`, `multi_turn=38.5%`, `technical=38.5%`, `direct_qa=7.7%`, `instruction=7.7%`.*

| Checkpoint | ChatAcc ↑ | Strict ↑ | Stop ↑ | Rep ↓ | Concise ↑ | Ref BPB ↓ | RawTop1 ↑ | RawRank ↓ |
| :--------- | --------: | -------: | -----: | ----: | --------: | --------: | --------: | --------: |
| `v2.2_base` | 15.6% | 3.1% | 0.0% | 65.6% | 43.8% | 0.878 | 18.8% | 45.4 |
| `v2.2` (old UltraChat SFT) | **34.4%** | **25.0%** | 53.1% | 9.4% | 46.9% | 0.539 | 18.8% | 140.8 |
| `v2.2_sft_hybrid` (curated SFT) | 25.0% | 21.9% | **84.4%** | **6.2%** | **68.8%** | **0.398** | **25.0%** | **14.2** |

*`eval/factual_chat_suite_v1.jsonl` (`n=32`, pairs chat-wrapped QA with unchanged raw probes). Full JSON reports archived under `eval/reports/`.*

**Takeaway (why `v2.3` needs a new base model)**
- Curated hybrid SFT clearly fixed formatting, stopping (`48.1% → 93.3%`), repetition (`17.3% → 5.8%`), tool calling (`7.7% → 92.3%`), and stopped SFT-induced factual rank collapse (`90.2 → 4.7`).
- Remaining failures are **base-model knowledge/capacity gaps** (not SFT bugs): e.g. *"The capital of Japan is the capital of Japan"*, `3 + 2 = 3`, `6 * 2 = 3`, and *"Alice learning is a type of programming language"*.
- **Plan for `v2.3`:** train a **`~49.2M`** model (`C=512, L=14, H=8`, `<100 MB` in `fp16`) on **`2B–3B` unique tokens** with a cleaner corpus (`FineWeb-Edu 50%` + `Wikipedia 20%` + `Cosmopedia v2 15%` + clean code `10%` + basic math `5%`), apply the proven `data/sft_v2_hybrid/` SFT recipe, verify on both eval suites + qualitative reply reads, and **squash `development` into `master` as `v2.3`** with only the final checkpoint committed.

*`v2`, `v2.1`, and `v2.2` SFT metrics used different UltraChat slices (`50k` unaligned vs `150k` vs `80k` `<|user|>`-aligned + greetings) and `v2.2` uses a fresh 5-source tokenizer. Fixed-suite BPB and held-out manifest BPB are the apples-to-apples comparisons.*

---

## `v2.2` — 12L / 41.95M Base Model + 5-Source Dedup Corpus + BF16 + WSD + Reproducible Pipeline

**What we changed**
- **Scaled depth from 8 → 12 layers** (`configs/default.py`): **`41,949,696`** params (weight-tied, `C=512, H=8, T=1024, dropout=0.0`).
- **Offline 5-source deduplicated corpus & fresh tokenizer** (`scripts/prepare_data.py`, `src/preprocessing/sharded_dataset.py`, `src/preprocessing/sources.py`): fixed `fineweb` to point at `HuggingFaceFW/fineweb` (`sample-10BT`), added `fineweb_edu`, `wikipedia` (`20231101.en`), `cosmopedia`, and `gutenberg` (`sedthh/gutenberg_english`), with cross-source exact dedup, deterministic per-source val splits, train-only fresh `V=8,192` HF BPE tokenizer, `uint16` memmap binary shards, and SHA-256 `manifest.json`.
- **BF16 + WSD training engine** (`src/training/schedulers.py`, `src/training/evaluator.py`, `scripts/train.py`): BF16 mixed precision (automatic FP16 + `GradScaler` fallback), warmup-stable-decay LR schedule (`warmup=0.05`, `decay=0.20`, `min_lr_ratio=0.10`), hard wall-clock budget, live `tok/s` / GNorm / peak VRAM logging, per-source validation loss & perplexity, and fixed prompt sampling.
- **Full reproducible resume & manifest eval** (`src/training/checkpoint.py`, `src/training/eval_suite.py`, `scripts/eval.py`): atomic resume checkpoints saving optimizer, scheduler, Python/NumPy/Torch/CUDA RNG states, tokens seen, seeds, and provenance; `--manifest` mode in `scripts/eval.py` compares different tokenizers fairly using BPB/BPC on identical held-out shard windows.
- **Stage-2 SFT (`5,000` steps, UltraChat 80K)** (`scripts/sft.py`): because `v2.2_base` had `0%` UltraChat in Stage 1, we ran a full ~1-pass (`81.9M` tokens seen) assistant-only SFT with `<|user|>`-aligned starts and `3%` casual greetings, saving `models/v2/nousgpt_v2.2.pt` (`92.55 MB` `fp16`) while keeping `nousgpt_v2.2_base.pt` (`161 MB` `fp32`) untouched.

**Numbers (`25,600` Stage-1 + `5,000` Stage-2 SFT on RTX 5070 Ti 16 GB, `eff_batch=32,768` / `16,384`)**
- Data (`data/v2.2_shards/manifest.json`, `sha256: 27c5fb793bd9`, fresh tokenizer `sha256: 0c4a2e4faf58`):
  - `1,076,365` docs seen → `1,076,072` kept (`215` dups, `78` short skipped)
  - **`1,078,207,025`** train + **`10,775,582`** val = **`1,088,982,607`** tokens (`fineweb 60%`, `fineweb_edu 20%`, `wikipedia 10%`, `cosmopedia 5%`, `gutenberg 5%`)
- Stage 1 (`113.3 min`, `838.86M` tokens, **`123,411 tok/s`** avg, **`3.83 GB`** peak VRAM):
  - Val loss: `3.848 (2k) → 3.352 (9k) → 3.217 (21k, start decay) → 3.098 (24k) →` **`3.056`** | PPL **`21.25`**
  - `fineweb`: `3.175` (PPL `23.94`) | `fineweb_edu`: `3.042` (PPL `20.94`) | `wikipedia`: `2.757` (PPL `15.75`) | `cosmopedia`: `2.459` (PPL `11.69`) | `gutenberg`: `2.881` (PPL `17.84`)
- **Stage 2 SFT (`11.1 min`, assistant-only, `78.7%` graded, `81.9M` toks):** `2.289 →` **`1.833`** | PPL **`6.25`**
- **Fixed suite (`eval/fixed_suite_v1.jsonl`, unseen, `sha256: 3fce0a501cd8`):**
  - `assistant_only` (`775` toks): `v2.1` `1.3142` → `v2.2_base` `1.3333` → **`v2.2` `1.3004 BPB`** (PPL* `35.83`) — `chat_general` **`1.2060`**, `chat_technical` **`1.4094`**
  - `lm` (`1,679` toks): `v2.1` **`1.3344`** vs `v2.2_base` `1.4185` vs `v2.2` `1.4003 BPB` (PPL* `31.98`) — `literary` **`1.4902` base / `1.5288` SFT** (beat `v2.1` `1.5716`), `expository` `1.2402` base / `1.2996` SFT, `code_reasoning` `1.5661` base / `1.4269` SFT (`v2.1` `1.2970`)
- **Held-out 5-source shards (`--manifest`, `sha256: 27c5fb793bd9`):**
  - Overall BPB: `v2.1` `1.2857` → **`v2.2_base` `1.1306` (−12.1%)** → **`v2.2` `1.2111` (−5.8%)**
  - `v2.2_base`: `fineweb 1.2635`, `fineweb_edu 1.1628`, `wikipedia 1.1801`, `cosmopedia 0.8493`, `gutenberg 1.2522`
  - `v2.2` (SFT): `fineweb 1.3409`, `fineweb_edu 1.2394`, `wikipedia 1.2675`, `cosmopedia 0.9165`, `gutenberg 1.3504`
  - `v2.1` (SFT): `fineweb 1.4066`, `fineweb_edu 1.2401`, `wikipedia 1.4164`, `cosmopedia 0.8231`, `gutenberg 1.6546`
- Causal test: passed on RTX 5070 Ti (`models/v2/nousgpt_v2.2.pt`, **`92.55 MB`** `fp16`)

**What we learned**
- **WSD decay delivered a big final drop:** validation loss sat around `3.217` on the `LR=6e-4` plateau and dropped **`−0.161`** (`3.217 → 3.056`) during the 5,120-step decay.
- **5-source base pretraining crushed `v2.1` on general English:** `v2.2_base` beat `v2.1` by **`−0.1551` BPB** overall on held-out shards, and `v2.2` SFT beat `v2.1` across **every chat category** on the fixed suite (`1.3142 → 1.3004`).
- **Clear SFT trade-off & mix lesson:** 5k pure-chat SFT steps slightly drifted raw LM BPB (`1.1306 → 1.2111`), and `v2.1`'s higher `cosmopedia` share (`20%` vs `5%`) kept it ahead on `code_reasoning` (`1.2970` vs `1.4269`) and `cosmopedia` (`0.8231` vs `0.9165`). Next version should rebalance more code/educational data into pretraining.

**Sample output** (greedy smoke test, `nousgpt_v2.2.pt`)
```text
> hi
Hi! How can I help you today?  [stopped at <|end|>]

> who are you?
I'm NousGPT, a small language model trained from scratch to chat and answer questions.  [stopped at <|end|>]
```

---

## `v2.1` — Packed QKV + `T=1024` + `635M` Unique Tokens + Init/Optimizer/SFT Fixes

**What we changed**
- **Packed `MultiHeadAttention`** (`src/modeling/layers.py`): replaced the 8-head Python loop with a single fused `self.qkv` projection (`bias=False`) + 4D `SDPA` + `bias=False` output projection (`−4,096` params).
- **2× longer context & modern pretrain setup** (`configs/default.py`): `block_size: 512 → 1024`, `dropout: 0.1 → 0.0`, `<|end|>` document boundaries on plain articles (`src/preprocessing/sources.py`).
- **Proper init & optimizer** (`src/modeling/architectures.py`, `src/training/optimizer.py`): GPT-2 `std=0.02` init with depth-scaled residual outputs (`0.02 / √(2·n_layer)` = `0.005`), plus `AdamW(fused=True, betas=(0.9, 0.95))` applying `weight_decay=0.1` only to 2D+ tensors (`0.0` on 1D RMSNorms).
- **Config reconciliation note:** `models/v2/nousgpt_v2.1.pt` was trained on Kaggle T4×2 DDP with `lr=6e-4`, `weight_decay=0.1`, `betas=(0.9, 0.95)`, and `fineweb 0.40 / cosmopedia 0.20 / ultrachat 0.40` (the earlier Colab notebook used `lr=5e-4` and `0.35 / 0.25 / 0.40`). `configs/default.py` is now aligned to match.
- **Clean data & 5.6× more unique tokens** (Kaggle T4×2 DDP, `docs/notebooks/04_nousgpt_v2.1_kaggle.ipynb`): safe text normalization (stripped literal special tokens, invisible chars, empty/non-chat roles), `250k` `fineweb-edu-dedup` + `120k` `cosmopedia-v2` + `150k` `ultrachat_200k` = **`634.9M` unique tokens** (~`1.03×` pass at `655.4M` tokens seen, `22.3` tok/param).
- **Cleaner Stage-2 SFT & chat** (`scripts/sft.py`, `src/inference/generator.py`, `scripts/chat.py`): aligned SFT starts to `<|user|>` boundaries (no mid-reply slicing), mixed 16 short casual turns at `3%`, and added `--rep-penalty 1.15` (ignoring special role/stop tokens).

**Numbers (`20,000` Stage-1 + `2,500` Stage-2 SFT on Kaggle **T4×2 DDP**, `eff_batch=32,768` toks/step)**
- Params: `29,368,832 → 29,364,736` (`−4,096` from dropping `proj` bias, weight-tied)
- Data: `2.52 GB` cleaned text (`634,871,998` unique tokens: `319.2M` `fineweb-edu` @ `3.77 ch/tok`, `103.7M` `cosmopedia` @ `4.34 ch/tok`, `211.9M` `ultrachat` @ `4.09 ch/tok`)
- Throughput: **`71.2k tok/s`** steady across T4×2 DDP (**`2.65×` faster** than `v2`'s Colab T4)
- Stage 1 (`153.4 min`, `655.4M` toks): val loss `9.110 →` **`2.578`** | PPL **`13.17`** | weighted **`0.926 bpc`**
  - `fineweb-edu`: `val_loss=3.146` | `PPL=23.24` | `1.203 bpc`
  - `cosmopedia`: `val_loss=2.413` | `PPL=11.16` | `0.802 bpc`
  - `ultrachat`: `val_loss=2.190` | `PPL=8.93` | `0.772 bpc`
- **Stage 2 SFT (`19.1 min`, assistant-only, `78.5%` graded):** `1.953 →` **`1.900`** | PPL **`6.68`** *(for context, `v2` hit `2.160` / `8.67` on a smaller 50k unaligned slice)*
- **`bits/char`: `0.670`** *(assistant-only UltraChat SFT @ `4.09 ch/tok`; `v2` hit `0.758` on its 50k slice)*
- **Fixed suite (`eval/fixed_suite_v1.jsonl`, unseen, `sha256: 3fce0a501cd8`):**
  - `lm` (`1,619` toks): **`1.3344 BPB`** | `1.3344 BPC` | PPL* `30.68` — expository `1.2281` (PPL `39.77`), code_reasoning `1.2970` (PPL `18.29`), literary `1.5716` (PPL `52.44`)
  - `assistant_only` (`774` toks): **`1.3142 BPB`** | `1.3142 BPC` | PPL* `37.39` — chat_general `1.2200` (PPL `32.38`), chat_technical `1.4229` (PPL `43.64`)
- Local MX550 generation speed: **`308–349 t/s`** *(vs `v2`: `~75 t/s`, **~4.5× faster!**)*
- Causal test: passed on Kaggle and locally on CUDA (`models/v2/nousgpt_v2.1.pt`, `67.37 MB` `fp16`)

**What we learned**
- **Data diversity beat repeating tokens:** feeding `634.9M` fresh tokens (~1× pass) instead of repeating `113.2M` tokens 3× cut SFT perplexity by `23%` at the exact same `29.4M` parameter budget.
- **SFT alignment + greetings fixed chat openings instantly:** `"hi"` and `"what can you do?"` now respond cleanly and stop on `<|end|>` instead of answering in leftover marketing prose.
- **Packed QKV gave a huge local speedup:** jumping from `~75 t/s → 308–349 t/s` on the exact same MX550 GPU.
- **Facts still wobble at `29M`** (expected at this scale), so the next jump in reasoning/knowledge needs either deeper layers (`12L`, `42M`) or more unique tokens (`1B+`).

**Sample output** (`chat.py` / `Session` with `temp=0.8, top_k=40, rep_penalty=1.15`, MX550 `349 t/s`)
```text
> Give me 3 quick tips to focus while studying.
Of course! Here are some tips to help you stay organized and focused:

1. Set clear goals: Break down your study tasks into smaller, more manageable chunks to ensure that you are always getting the most out of each task. This will help you avoid making overwhelming a task and also help you get back on track as important iterations. 2. Use a calendar: Create a calendar to keep track of the hours of your workday or week in advance for when you're spending time on everything from your phone and social media channels. 3. Keep your computer clean and up-to-date: Clear and easy-to-follow instructions to keep your computers up-to-date while you're still studying. 4. Take breaks:
```

---

## `v2` — Custom `V=8,192` BPE + Weight Tying + `T=512` + `AMP fp16` + 2-Stage Chat SFT

**What we changed**
- Switched tokenizer to **custom `V = 8,192` byte-level BPE** via HuggingFace `tokenizers` (`src/preprocessing/hf_bpe.py`, `4.37` ch/tok on `cosmopedia`, `4.11` ch/tok on `ultrachat`) with special tokens `<|user|>=0`, `<|assistant|>=1`, `<|end|>=2`.
- Scaled model to **`29,368,832` params**: `C=512, H=8 (head_size=64), L=8, T=512`, **weight-tied** (`std=0.02` GPT-2 init so tied `lm_head` logits start at `~9.1` instead of exploding to `234`).
- Easy T4 speedups: **`AMP fp16` + `GradScaler`**, **`AdamW(fused=True)`**, **`nn.RMSNorm`**, dropped unused `self.tril` buffers (`−67 MB` at `T=512`), `batch_size=16 × grad_accum=2 = 16,384` toks/step (`~7 GB` VRAM on T4).
- **Dropped Shakespeare completely** and moved to **2-Stage training**:
  - **Stage 1 (`train.py`):** `20,000` steps (`327.7M` toks seen) on `50k` `cosmopedia-v2` (`45%`) + `50k` `ultrachat_200k` (`55%`), `LR: 5e-4 → 5e-5`.
  - **Stage 2 (`sft.py`):** `5,000` steps (`81.9M` toks seen, `~1.3` epochs) on `100%` `ultrachat_200k` with **assistant-only loss masking** (`ignore_index=-100` on `<|user|>` turns, `78.2%` graded), `LR: 1e-4 → 1e-5`.
- Updated `scripts/chat.py` to use `<|user|> / <|assistant|> / <|end|>` turn markers for `v2` (keeps `"\n\n"` for `v1.6`).

**Numbers (`20,000` Stage-1 + `5,000` Stage-2 SFT on Colab T4, resumed across 2 accounts via Drive)**
- Params: `6,818,048 → 29,368,832` (`4.3×` larger, weight-tied)
- Data: `476.1M` chars (`113.2M` tokens: `42.8M` `cosmopedia` @ `4.37 ch/tok`, `70.4M` `ultrachat` @ `4.11 ch/tok`)
- Stage 1 loss curve (sampled): `9.137 (1) → 4.592 (1k) → 3.481 (2k) → 3.002 (5k) → 2.654 (10k) → 2.536 (14k, resumed) → 2.466 avg (15k–16.4k)`
- **Stage 2 SFT val loss (assistant-only):** `2.216 →` **`2.160`** | Perplexity: **`8.67`** *(out of `8,192` tokens!)*
- **`bits/char`: `0.758`** *(assistant-only UltraChat SFT @ `4.11 ch/tok` — different task/data than `v1.6`'s mixed LM run)*
- Causal test: passed locally on CUDA (`models/v2/nousgpt_v2.pt`, `65 MB` `fp16`, fits GitHub's `100 MB` limit)
- Special tokens verified: `<|user|>=[0]`, `<|assistant|>=[1]`, `<|end|>=[2]`

**What we learned**
- **Massive jump in fluency & grammar:** real English spelling, punctuation, paragraphs, and numbered lists (`1. ... 2. ... 3. ...`) with **zero gibberish** and **zero Shakespeare leaks**.
- **Facts still wobble at `29M`** (classic small-LLM hallucinations and list repetition), which is right in line with expectations — **`v2.1`** tackles packed QKV speed, `T=1024`, `dropout=0.0`, `<|end|>` doc boundaries, and fresh `fineweb-edu` data next.

**Sample output** (`chat.py --version v2`, `temp=0.8, top_k=40`, MX550 `75.7 t/s`)
```text
> hi

It's great to hear that you found it helpful in creating and promoting the brand's products and services. I'm glad I could help. Do you have any other suggestions for promoting the brand's products and services in the future?

Certainly! Here are a few additional ideas for promoting the brand's products and services in the future:

1. Promote the website or social media channels: You can promote the website or social media channels such as Facebook, Twitter, or Twitter to promote the brand's products and services in the future.

2. Use social media platforms: You can use social media platforms such as Instagram, Facebook, and Twitter to promote the brand's products and services to their followers.

3. Collaborate with influencers: Partnering with influencers could help increase the credibility of the brand's products and services and reach a wider audience.

4. Offer promotion: You can offer promotional discounts or promotions to their followers in

> hello

It's amazing how we can promote the brand's products and services in the future. Remember, the key is to be specific and understand the brand's culture and values. We should also prioritize influencers based on their unique values and values.
[stopped cleanly at <|end|> after 48 tokens]
```

---

## `v1` Series (and `v0` Baseline)

| Version | Change               | Params | Steps | Eval          | Val Loss ↓ | PPL* ↓ | BPC ↓ | vs Prev      | Commit  |
| :------ | :------------------- | -----: | ----: | :------------ | ---------: | -----: | ----: | :----------- | :------ |
| v0      | Bigram lookup        | 4.2K   | 5k    | Shake         | 2.582      | 13.22  | 3.725 | base         | 4185f62 |
| v1      | First Transformer    | 106K   | 10k   | Shake         | 1.932      | 6.90   | 2.79  | -0.94 (-25%) | 4185f62 |
| v1.1    | Byte-level BPE base  | 171K   | 10k   | Shake+Cosmo1k | 2.644      | 14.06  | 2.325 | new eval     | ed751ab |
| v1.2    | n_embd 32 -> 128     | 1.86M  | 10k   | Shake+Cosmo1k | 1.948      | 7.02   | 1.714 | -0.61 (-26%) | 7a62cb8 |
| v1.3    | LayerNorm -> RMSNorm | 1.86M  | 10k   | Shake+Cosmo1k | 1.947      | 7.01   | 1.713 | tie          | 8fd47db |
| v1.4    | ReLU -> SwiGLU       | 1.85M  | 10k   | Shake+Cosmo1k | 1.905      | 6.72   | 1.675 | -0.038       | 0f95024 |
| v1.5    | Learned pos -> RoPE  | 1.84M  | 10k   | Shake+Cosmo1k | 1.894      | 6.65   | 1.666 | -0.009       | 71a1aa1 |
| v1.6    | Scale+SDPA+UltraChat | 6.82M  | 10k   | 3-Source Mix  | 2.326      | 10.24  | 1.362 | new eval     | b727f06 |

*`v1.1–v1.5` is the controlled A/B series (identical data, `V=1024`, `T=128`, `B=64`, `10k` steps). `v1.6` changed the mix to Shakespeare 10% + Cosmo 12k (45%) + UltraChat 12k (45%).*

---

## `v1.6` — Scale Up + SDPA + Warmup/Cosine + Mixed 3-Source Data + Resumable Checkpoints

**What we changed**
- Scaled the model (`3.71×` larger): `block_size: 128 → 256`, `n_embd: 128 → 256`, `n_head: 4 → 8`, `n_layer: 8`.
- Switched attention in `Head.forward()` to `F.scaled_dot_product_attention(..., is_causal=True)`.
- Added training recipe upgrades: linear warmup (`5%`) + cosine decay (`6e-4 → 6e-5`), AdamW `weight_decay=0.01`, `grad_clip=1.0`, `zero_grad(set_to_none=True)`.
- Added **`HuggingFaceH4/ultrachat_200k`** (`split="train_sft"`, formatted as `Role:\ncontent` + `\n\n` to match `scripts/chat.py`), **per-source 90/10 split**, and **weighted mixed batches** (`shakespeare=0.10`, `cosmopedia=0.45`, `ultrachat=0.45`). Trained a fresh `v1024` BPE tokenizer (`200k` chars split evenly across all 3 sources) for the committed local RTX 5070 Ti checkpoint (`2.49` pooled chars/token vs the earlier Colab T4 run's `61.8M` train / `6.9M` val tokens).
- Added atomic resumable checkpointing every `1,000` steps (`MyDrive/NousGPT/v1.6/nousgpt_v1.6_resume.pt` on Colab, `models/checkpoints/` locally, plus `--save-every` / `--resume` in `scripts/train.py`).

**Numbers — committed checkpoint (`10,000` steps on local RTX 5070 Ti, PyTorch `2.16.0+cu132`, `163.8M` tokens seen)**
- Params: `1,837,184 → 6,818,048` (`3.71×` larger)
- Data: `114,878,272` chars (`41,523,078` train tokens / `4,613,677` val tokens)
- Mixed Val Loss: `7.106 →` **`2.326`** | Perplexity: **`10.24`** *(higher raw token loss than the Colab T4 run because the 3-source BPE tokenizer packs more chars/token — compare `bits/char` below)*
- **`bits/char`: `1.362`** *(weighted-mix exact val-slice `chars/token`; vs Colab T4 `v1.6`: `1.398`, **`−0.036` better**! Different data mix than `v1.5`.)*
- Per-source val breakdown (`eval_batches=20`, `eval_seed=456`, weighted avg `val_loss=2.312` | `PPL=10.09`):
  - `shakespeare`: `val_loss = 3.075` | `PPL = 21.64` | `2.222 chars/tok` | **`1.997 bpc`** *(Colab T4: `1.929 bpc`)*
  - `cosmopedia`: `val_loss = 2.185` | `PPL = 8.89` | `2.458 chars/tok` | **`1.282 bpc`** *(Colab T4: `1.335 bpc`, **`−0.053`**)*
  - `ultrachat`: `val_loss = 2.269` | `PPL = 9.67` | `2.517 chars/tok` | **`1.300 bpc`** *(Colab T4: `1.351 bpc`, **`−0.051`**)*
- Batch loss at step `10,000`: `2.335` (vs `2.326` val — **zero overfitting** on the mixed run!)
- Grad norm: steady `0.325–0.430` throughout training
- Time on RTX 5070 Ti: **`856.99s` (`14.3 min`, ~`86s` per `1,000` steps)** — **`5.9×` faster** than Colab T4 (`5028.6s` / `83.8 min`)
- Causal test: passed (verified at end of training and on reload on CUDA)
- Saved file: `models/v1/nousgpt_v1.6.pt` (`42.14 MB` — includes `~16.8 MB` of unused `self.tril` buffers kept for `v1.5` compat; replaced the earlier Colab T4 checkpoint)

**Training curve (RTX 5070 Ti)**
- `Step     1/10000 | Loss: 7.108 | LR: 0.0000024 | Grad Norm: 0.325`
- `Step  2000/10000 | Loss: 2.786 | LR: 0.0005675 | Grad Norm: 0.389`
- `Step  4000/10000 | Loss: 2.470 | LR: 0.0004385 | Grad Norm: 0.392`
- `Step  6000/10000 | Loss: 2.401 | LR: 0.0002637 | Grad Norm: 0.393`
- `Step  8000/10000 | Loss: 2.306 | LR: 0.0001169 | Grad Norm: 0.403`
- `Step 10000/10000 | Loss: 2.335 | LR: 0.0000600 | Grad Norm: 0.430`

**Comparison vs earlier Colab T4 run (replaced by local checkpoint)**
- Data tokens: `61,760,599` train / `6,862,290` val (`114.9M` chars)
- Mixed Val Loss: `7.065 → 1.612` | Perplexity: `5.01` | **`1.398 bpc`**
- Per-source: `shakespeare 1.929 bpc`, `cosmopedia 1.335 bpc`, `ultrachat 1.351 bpc`
- Time on T4: `5028.6s` (`83.8 min`, ~`503s` per `1,000` steps) | Batch loss @ 10k: `1.646` | Grad norm: `0.313–0.353`

**What we learned**
- **Big jump in quality & generalization:** scaling data (`114.9M` chars) + model (`6.82M`) + training recipe + tighter 3-source BPE hit `1.362 bpc` and erased `v1.5`'s `0.16` train/val memorization gap *(different data mix than `v1.5`, so not a strict A/B)*.
- **Massive local speedup:** moving from Colab T4 to the local RTX 5070 Ti dropped a 10k-step run from `83.8 min → 14.3 min` (`~4.6 GB` VRAM used out of `15.5 GB`).
- **Better compression helps `cosmopedia` & `ultrachat`:** tighter 3-source `v1024` BPE let each 256-token window cover more text, lowering `bits/char` by `−0.053` on `cosmopedia` and `−0.051` on `ultrachat` vs Colab T4, at a small cost on `shakespeare` (`1.997` vs `1.929`).
- **Next cleanup win (`v2`):** switch to a custom `V = 8,192` byte-level BPE (HF `tokenizers`, replacing the slow pure-Python encoder) + **weight tying** (`~8.39M` params, ~`2×` more text per `256`-token window), and drop the unused `self.tril` buffers (`−16.8 MB` checkpoint size).

**Sample output** (`"The "` at end of RTX 5070 Ti training)
```text
The Fastest

With its reputation, they couldn't that they could watch for their people's love and own occupance of whatever could take their passion for mental health. 

With the ability to figure out what we need to be inspired and avoided, I quickly realized that life had the 
```

**Sample output** (`"ROMEO:"`, reload check with `seed=42`)
```text
ROMEO::***
------------------

At its core, CALS provide fats and resources staffed by warm and exhaustion because they were accused as goes just too much.

CALL: At first glance, Apple updates the field of Lion Street Scho
```

**Sample output (earlier Colab T4 run, `"ROMEO:"`)**
```text
ROMEO:
Warwick that spirit be, which must be wish'd with feasts,
From hating best. My princes dares.

CATESBY:
How talk'd of death, break not ones as those
dumplings from their royal death, that the fatal streed
with bed of twenty-wine sulcension
That hates him, like an hour whom by the eye
At more unfair than E
```

---

## `v1.5` — `Learned Pos → RoPE` (A/B Test vs `v1.4`)

**What we changed**
- Added `RotaryEmbedding` (`persistent=False` cos/sin buffers) and `apply_rope()` in `src/modeling/layers.py`; rotated `q` and `k` inside `Head.forward()`.
- Removed `position_embedding_table` from `src/modeling/architectures.py` (`_embed()` now returns `token_embedding_table(idx)` directly).
- Kept **every other setting identical** to `v1.4` (`RMSNorm`, `SwiGLU`, `vocab_size=1024`, `T=128`, `B=64`, `C=128`, `H=4`, `L=8`, `seed=42`, `10,000` steps).

**Numbers (10k-step apples-to-apples vs `v1.4`)**
- Params: `1,853,568 → 1,837,184` (**`−16,384` fewer** — dropped `128 × 128` position table; `rope` buffers excluded from `.pt`)
- Val Loss: `7.136 → 1.894` *(vs `v1.4`: `1.905`, **`−0.011` better**!)*
- Perplexity: **`6.65`** *(vs `v1.4`: `6.72`)*
- **`bits/char`: `1.666`** *(vs `v1.4`: `1.675`, **`−0.009` better**!)*
- Batch loss at step `1,000`: **`2.221`** *(vs `v1.4`: `2.423`, **`−0.202` faster learning!**)*
- Batch loss at step `10,000`: **`1.732`** *(vs `v1.4`: `1.789`, **`−0.057`**!)*
- Time on T4: `957.1s` *(vs `v1.4`: `803.6s`, `+153.5s` — 32 Python-loop head calls + `apply_rope`)*
- Causal test: passed (verified on Colab and locally on CUDA)
- Saved file: `models/v1/nousgpt_v1.5.pt` (`9.1 MB`)

**What we learned**
- **Massive early speedup in learning:** RoPE dropped step-1k loss from `2.423 → 2.221` and reached our best score yet (`val_loss = 1.894`, `PPL = 6.65`, **`1.666 bits/char`**) with **`16,384` fewer parameters**.
- **Train vs val gap widened slightly** (`1.732` train vs `1.894` val, vs `v1.4`'s `1.789` vs `1.905`) — the stronger model is starting to memorize our `4.9M`-char corpus, which means **more data** (or higher dropout / weight decay) will pay off big next.
- **Speed takeaway:** Per-head Python `apply_rope` added `+153.5s` on T4. Packing QKV + `F.scaled_dot_product_attention` (Flash Attention) is the biggest speed win available for `v1.6`.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
I know trow more for my friend, for that I may
Be kneun a madness of this rice. Stoo good,
What that you can I have made crystal car to
friven in the gaddours?

DUKE VINCENTIO:
True, sacred, for that I have too fomed?

LORD STER:
You were all to fears, some appare of things now,
For yet enter them
```

---

## `v1.4` — `ReLU MLP → SwiGLU` (A/B Test vs `v1.3`)

**What we changed**
- Added `SwiGLU` (`F.silu(w_gate(x)) * w_val(x) → w_out`, `hidden_dim = int(2 * (4 * n_embd) / 3) = 341`, all `bias=False`) inside `FeedForward` (`src/modeling/layers.py`).
- Fixed accidental `from torch import dropout` import and removed duplicate dropout inside `FeedForward` (`Block` already applies dropout after `ffwd`).
- Kept **every other setting identical** to `v1.3` (`RMSNorm`, `vocab_size=1024`, `T=128`, `B=64`, `C=128`, `H=4`, `L=8`, `seed=42`, `10,000` steps).

**Numbers (10k-step apples-to-apples vs `v1.3`)**
- Params: `1,859,712 → 1,853,568` (**`−6,144` fewer**!)
- Val Loss: `7.080 → 1.905` *(vs `v1.3`: `1.947`, **`−0.042` better**!)*
- Perplexity: **`6.72`** *(vs `v1.3`: `7.01`)*
- **`bits/char`: `1.675`** *(vs `v1.3`: `1.713`, **`−0.038` better**!)*
- Time on T4: `803.6s` *(vs `v1.3`: `759.6s`, `+44.0s` — 3 matmuls + SiLU gate)*
- Causal test: passed (verified on Colab and locally on CUDA)
- Saved file: `models/v1/nousgpt_v1.4.pt` (`9.2 MB`)

**What we learned**
- **Clear real gain:** SwiGLU beat ReLU at **every single step** from 1,000 (`2.423` vs `2.515`) to 10,000 (`1.789` vs `1.840`) — with **6,144 fewer parameters**.
- Trade-off: `+44s` slower per 10k steps on T4 because of the extra gating projection (`w_gate` + `w_val` + `w_out`).

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
I am troyed, for my friend, for that I may
marvelles that may have often with thee! farewell,
If that you can priorute hurt improve
Like an intended buried our loyal age. By thinking upon my face,
Let's diversity and fresh estimudes, while custom'd,
These winds early fullers are his flower, their feebleent, re
```

---

## `v1.3` — `LayerNorm → RMSNorm` (A/B Test vs `v1.2`)

**What we changed**
- Added custom `RMSNorm` (`src/modeling/layers.py`) and replaced `ln1`, `ln2`, `ln_f` (`nn.LayerNorm`) with `norm1`, `norm2`, `norm_f` (`RMSNorm`) in `Block` and `NousGPT`.
- Kept **every other setting identical** to `v1.2` (`vocab_size=1024`, `T=128`, `B=64`, `C=128`, `H=4`, `L=8`, `seed=42`, `10,000` steps).

**Numbers (10k-step apples-to-apples vs `v1.2`)**
- Params: `1,861,888 → 1,859,712` (**`−2,176` fewer** — dropped 17 × 128 bias terms)
- Val Loss: `7.030 → 1.947` *(vs `v1.2` 10k: `1.948`, diff `−0.001`)*
- Perplexity: **`7.01`** *(vs `v1.2` 10k: `7.02`)*
- **`bits/char`: `1.713`** *(vs `v1.2` 10k: `1.714`)*
- Time on T4: `759.6s` *(vs `v1.2` 10k: `724.9s`, `+34.7s`)*
- Causal test: passed
- Saved file: `models/v1/nousgpt_v1.3.pt` (`9.18 MB`)

**What we learned**
- **Quality:** `RMSNorm` matched `LayerNorm` almost identically (`1.947` vs `1.948` at 10k steps) with fewer parameters — confirming why modern LLMs (LLaMA, DeepSeek, MiniMind) drop mean-centering and bias.
- **Speed gotcha:** Our hand-written Python `RMSNorm` (`x.pow(2).mean(...)`) was slightly **slower** than PyTorch's fused CUDA `nn.LayerNorm` kernel (`759.6s` vs `724.9s`). Switching to PyTorch's built-in fused **`nn.RMSNorm(dim)`** unlocks the real speedup.
- **Compatibility note:** Renaming `ln* → norm*` breaks loading older `v1`/`v1.1`/`v1.2` checkpoints unless `checkpoint.py` auto-detects `norm_type`.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
I know troy unwill be tood with his soul
And bring he our madness and passionric that helps.

LUCIO:
Well? he must never be all improved; and that if he had spiding more
Dave the gracious one else still across his very dower.

EXABET:
Come, to reinforce he was.

JULIET:
Dare his flower, now, it will enter him
```

---

## `v1.2` — Wider Model (`n_embd: 32 → 128`)

**What we changed**
- Widened `n_embd` from **`32 → 128`** (4× wider, ~11× more parameters: `170,560 → 1,861,888`).
- Kept everything else the same as `v1.1` (`vocab_size=1024`, `block_size=128`, `batch_size=64`, `n_head=4`, `n_layer=8`, `dropout=0.1`, `lm_head` `bias=False`).

**Numbers**
- Data: `4,904,096` chars → `2,989,878` BPE tokens (`100%` Shakespeare + `1,000` `cosmopedia-v2` rows, `1.64×` chars/tok)
- Run (`10,000` steps, `691.5s` / `11.5 min` on T4): val loss `7.023 → 1.948` | Perplexity **`7.02`** | **`bits/char`: `1.714`**
- Causal test: passed (Colab T4)
- Saved file: `models/v1/nousgpt_v1.2.pt` (`9.2 MB`, `10,000` steps)

**What we learned**
- Widening `n_embd` alone gave the **biggest single quality jump yet** — **`−0.61 bits/char` (−26%)** over `v1.1`.
- Output jumped from broken fragments (`"kebroting"`, `"structraad"`) to readable Shakespeare-style phrasing with speaker tags and line structure (`"The traitor will be more face knows never will make thee."`, `"My liege is..."`, `"Tell me, let's tell your true..."`). Grammar is still shaky.
- Loss was still falling at step `10,000` (batch loss `2.507 → 1.850` from step `1,000`), so more steps should help.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
And that no not she will have done, sir:
The traitor will be more face knows never will make thee.
My liege is unnotriremed straight.

First,
Now, let's tell me old kings about--still be words
Bore to us reverence with the hands,
In thy. Tell me, let's tell your true did so be in these curtail trends:
Could says
```

---

## `v1.1` — Byte-level BPE & More Data

**What we changed**
- Built our own byte-level **BPE tokenizer** (`src/preprocessing/bpe.py`, `vocab_size = 1024`) trained on `100k` Shakespeare + `100k` `cosmopedia-v2` chars (`1.64×` fewer tokens than raw characters).
- Added **HuggingFace streaming** (`src/preprocessing/sources.py`) with `FILE_SOURCES` and `HF_SOURCES` registries, so adding a dataset is 1 line.
- Added **BPE caching** under `data/cache/` (reuses saved merges; repeat startup dropped from `51.5s → 3.5s`).
- Set `lm_head` to `bias=False` (still loads `v1` automatically) and added BPE-aware checkpoint saving/loading.
- Scaled training on Colab **Tesla T4 GPU**: `block_size = 128`, `batch_size = 64`, `n_embd = 32`, `n_head = 4`, `n_layer = 8`, `dropout = 0.1`.

**Numbers**
- Data: `4,904,096` chars → `2,989,878` BPE tokens (`100%` Shakespeare + `1,000` `cosmopedia-v2` rows)
- Val Loss: `7.066 → 2.644` | Perplexity: `14.06` | **`bits/char`: `2.325`**
- Time: `565.9s` (`9.4 min`) | Causal test: passed
- Saved file: `models/v1/nousgpt_v1.1.pt` (`2.8 MB`)
- *(Earlier quick test with `VOCAB_SIZE=512`, `3,000` steps: `val_loss=2.823`, `1.46×` chars/token, `~2.80 bits/char`.)*

**What we learned**
- It learned **both** domains — `"ROMEO:"` triggers Shakespeare dialogue, while `"The "` triggers modern textbook-style prose.
- Still too narrow (`n_embd = 32`) for clean grammar — widening `n_embd` is the next big upgrade.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
Put stay with warnith, sir; wreements go know my kebroting kind me that are with who the my favor.

SY:
Wou good is structraad the would fest scas deligious:
But who brother too when our he how to des encounton,
we about off twourativies, nat
```

---

## `v1` — First Transformer (Character-Level)

**What we changed**
- Converted the learning notebook into a clean project under `src/{preprocessing,modeling,training,inference}/`, `configs/default.py`, and `scripts/{train,generate}.py` with `--version` support.
- Pre-LN Transformer decoder: token + position embeddings → 8 blocks (4-head causal attention + 4× ReLU MLP + LayerNorm + residuals + dropout `0.1`) → linear LM head.
- Added automated causal invariance check and checkpoint reload verification.

**Numbers**
- Data: TinyShakespeare (`1,115,394` chars, `65` unique chars)
- Config: `block_size = 30`, `batch_size = 10`, `n_embd = 32`, `n_head = 4`, `n_layer = 8`
- Val Loss: `1.932` | Perplexity: `6.90` | **`bits/char`: `~2.79`**
- Saved file: `models/v1/nousgpt_v1.pt` (`608 KB`)

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
Fir as foul this seg the meddy all of your conguesent me,
Yorse King will sayd but that twee muke I with,
God it ditles mange with pounshing.

KING Murd hath we me mach not shall he is wife:
Whose ca
```

---

## `v0` — Bigram Baseline

**Commit:** `4185f62`

**What we changed**
- Single lookup table (`nn.Embedding(65, 65)`) predicting the next character from only the current character.

**Numbers**
- Data: TinyShakespeare (`1,115,394` chars, `65` unique chars, val split `111,540` tokens)
- Val Loss: **`2.582`** (full val split) | Perplexity: **`13.22`** | **`bits/char`: `3.725`**
- Saved file: `models/bigram/bigram_model.pth` (`19 KB`)

**What we learned**
- Learns common 2-letter combos (`th`, `he`, `in`) and newlines, but has zero memory of previous words — lots of random uppercase noise (`ASzfannqn`, `GQO,uthoth`).

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
Kitloulfe
T:
Cay:
we my char n.
ASzfannqn nd fe tVI e tar ENTo lampir cqdrd FI be
thall k! gnl he?

D:
TEWTithu

ereie t

NUSQOf:
IFat nde lzJhocthino?
NI h-chow n?

W
Suavn if GQO,uthoth.U&SOVI:'sod
```

---

## Template for Next Version

```markdown
## `vX` — Short title

**What we changed**
- (1–2 clear bullet points)

**Numbers**
- Data / Tokenizer: ...
- Config: `T=...`, `B=...`, `C=...`, `H=...`, `L=...`
- Val Loss: `... → ...` | Perplexity: `...` | **`bits/char`: `...`**
- Saved file: `models/vX/nousgpt_vX.pt`

**What we learned**
- ...

**Sample output** (`"ROMEO:"`)
```text
...
