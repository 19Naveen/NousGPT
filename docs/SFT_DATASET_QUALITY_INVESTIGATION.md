# NousGPT SFT Dataset Quality Investigation

> **Scope:** Phases 1 & 2 of the SFT Dataset Quality Investigation & Pipeline Redesign for **NousGPT (`12L × 512`, `41.95M` params, `T=1024`, `V=8,192`)**.
> **Status:** Investigation complete — **training gate remains on `HOLD`**. No training launched; `data/sft/`, `data/sft_v2/`, `eval/`, and model checkpoints were left untouched.
>
> **Companion deliverables:**
> - [SFT_DATASET_SOURCE_COMPARISON.md](file:///home/naveen/Projects/NousGPT/docs/SFT_DATASET_SOURCE_COMPARISON.md) *(Phase 3 — 20 datasets & official references)*
> - [SFT_DATASET_ARCHITECTURE.md](file:///home/naveen/Projects/NousGPT/docs/SFT_DATASET_ARCHITECTURE.md) *(Phase 4 — 9-category 42M target architecture)*
> - [SFT_DATASET_PIPELINE_REDESIGN.md](file:///home/naveen/Projects/NousGPT/docs/SFT_DATASET_PIPELINE_REDESIGN.md) *(Phases 5–6 — 14-stage pipeline & Strategy A/B/C decision)*

---

## Executive Summary

1. **Both `v2.2_base.pt` and old `v2.2.pt` SFT contributed to poor conversational quality, for different reasons:**
   - **Measured:** `v2.2_base.pt` (`0.84B` toks, `60%` raw `fineweb`, `20` tok/param) has weak factual recall (`fact_capital` mean rank **`68.0`**, `' Paris'` rank **`149`**) and fails 2-entity binding (`binding_2ent` top-1 **`0.0%`**, rank **`2.0`**).
   - **Measured:** Old `v2.2` SFT (`80K` UltraChat `97%` + `16` hardcoded `CASUAL_TURNS` `3%`) improved chat formatting (`conv_overall` pass rate `2.9% → 30.8%`, stop rate `1.0% → 48.1%`) but caused severe factual regression: `probe_overall` mean rank degraded **`24.8 → 90.2` (`3.6×` worse)** and `fact_capital` mean rank degraded **`68.0 → 278.2` (`4.1×` worse)**.
2. **Structural filtering (`data/sft_v2/`) fixed real plumbing bugs, NOT the underlying source defects:**
   - **Measured:** `data/sft_v2/` removed `6,142` noisy/invalid/long/duplicate rows (`65,050 → 58,908`, `90.56%` retained), eliminated all `>1,024`-token rows, fixed `1,988` cloned greeting openers, cut regex-matched boilerplate from **`4.2% → 0.6%`**, caught **`10`** semantic eval contaminations, and capped `tool_calling` exposure from **`19.35 → 1.65` epochs**.
   - **Measured gap:** The 100-row audits over `data/sft/` sources found **`10–25%` factual/logic/hallucination errors** (`smol_magpie_ultra` `25/100`, `openhermes_100k` `14/100`, `alpaca_cleaned` `11/100`, `everyday_conversations` `10/100`) — and regex cleanup **cannot** reliably detect arbitrary subtle hallucinations.
3. **Methodology verdict:** Our problem is **source selection + capacity mismatch + exposure imbalance**, not just dirty text. Filtering existing sources further yields diminishing returns. The recommended path is **Strategy C (Curated Hybrid)** in [SFT_DATASET_PIPELINE_REDESIGN.md](file:///home/naveen/Projects/NousGPT/docs/SFT_DATASET_PIPELINE_REDESIGN.md), keeping `data/sft_v2/` frozen only as the Strategy A ablation baseline.

---

## 1. Phase 1 — Baseline Comparison (Historical `v2.2`, `data/sft/`, `data/sft_v2/`)

### 1.1 Historical `v2.2` SFT Provenance (`models/v2/nousgpt_v2.2.pt`, commit `b202710`)
Before the pipeline redesign, `nousgpt_v2.2.pt` was trained with:
- **Data:** `80,000` `HuggingFaceH4/ultrachat_200k` rows (`97%` mix) + `16` inline hardcoded `CASUAL_TURNS` (`3%` mix, repeated ~`1,500×` each — exact formula in `scripts/sft.py` prior to refactor).
- **Duration & precision:** `5,000` steps × `16,384` toks = **`81.9M` tokens seen** (`11.1 min` on RTX 5070 Ti, `assistant_only`, `78.7%` graded, `val_loss: 2.289 → 1.833`, `PPL 6.25`).
- **Known pipeline defects fixed in the current repo (`scripts/sft.py`, `src/preprocessing/sources.py`):**
  - Dropped `role=="system"` instead of mapping non-user roles to `<|assistant|>`.
  - Stripped `\u2028`/`\u2029`/`\x85`, zero-width chars, `\xa0`, and literal `<|user|>/<|assistant|>/<|end|>` collisions.
  - Replaced `CASUAL_TURNS` 3% loop with real `everyday_conversations` rows.
  - Replaced naive slicing with per-conversation encoding & padding (`pad_id=<|end|>`, masked out) and conversation-level train/val splitting (`0` overlap).
  - Reused `resolve_precision()` (`bf16` with `fp16` + `GradScaler` save/restore fallback) and logged per-category assistant-only val loss + draw/token exposure.

### 1.2 Baseline Model Scoreboard (`eval/conv_suite_v1.jsonl`, `120` items)
SHA-256: `84495ae3bd5ba6d9b07dbd4d0ffca9fcec4daf2d8ace3c5038239a1e200810a2`. Saved under `eval/reports/`:
[v2.2_base](file:///home/naveen/Projects/NousGPT/eval/reports/nousgpt_v2.2_base_conv_v1.json), [v2.2](file:///home/naveen/Projects/NousGPT/eval/reports/nousgpt_v2.2_conv_v1.json), [v2.1](file:///home/naveen/Projects/NousGPT/eval/reports/nousgpt_v2.1_conv_v1.json).

| Checkpoint | Conv Pass ↑ | Stop Rate ↑ | Rep Loop ↓ | Ref NLL ↓ | Ref BPB ↓ | Probe Top-1 ↑ | Probe Mean Rank ↓ | `fact_capital` Rank ↓ | `binding_2ent` Top-1 ↑ | `recall_1ent` Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v2.2_base.pt`** (`12L, 41.95M`) | `2.9%` | `1.0%` | `80.8%` | `3.101` | `1.151` | `12.5%` | **`24.8`** | **`68.0`** | `0.0%` | **`66.7%`** |
| **`v2.2.pt`** (`12L, 41.95M` + old SFT) | `30.8%` | `48.1%` | `17.3%` | `2.553` | `0.948` | `12.5%` | **`90.2`** *(3.6× worse)* | **`278.2`** *(4.1× worse)* | `0.0%` | **`66.7%`** |
| **`v2.1.pt`** (`8L, 29.36M` + old SFT) | **`38.5%`** | **`57.7%`** | **`14.4%`** | **`2.481`** | **`0.890`** | **`18.8%`** | `174.4` *(7.0× worse)* | `547.2` *(8.0× worse)* | **`66.7%`** | `33.3%` |

**Per-category `conv` pass rate (`n=13` per category):**

| Category | `v2.2_base.pt` | `v2.2.pt` (old SFT) | `v2.1.pt` (old SFT) |
|---|---:|---:|---:|
| `everyday` | `0.0%` | `84.6%` | **`92.3%`** |
| `explanation` | `0.0%` | **`53.8%`** | `46.2%` |
| `abstention` | `0.0%` | `30.8%` | **`46.2%`** |
| `multi_turn` | `0.0%` | `30.8%` | **`46.2%`** |
| `technical` | `7.7%` | `23.1%` | **`38.5%`** |
| `direct_qa` | `7.7%` | `7.7%` | **`15.4%`** |
| `instruction` | `0.0%` | **`7.7%`** | `0.0%` |
| `tool_calling` | `7.7%` | `7.7%` | **`23.1%`** |

**Raw base vs SFT factual/binding probe breakdown (`eval/reports/`):**

| Probe ID | Prompt | Target | `v2.2_base` rank (`p`, top-1) | `v2.2` SFT rank (`p`, top-1) | `v2.1` SFT rank (`p`) |
|---|---|---|---|---|---|
| `pr_01` | `'The capital of France is'` | `' Paris'` | `149` (`0.0009`, `' the'`) | `358` (`0.0003`, `' the'`) | `308` (`0.0004`) |
| `pr_02` | `'The capital of Japan is'` | `' Tokyo'` | `8` (`0.0109`, `' the'`) | `27` (`0.0039`, `' the'`) | `1593` (`0.0001`) |
| `pr_03` | `'The capital of Germany is'` | `' Berlin'` | `81` (`0.0019`, `' the'`) | `468` (`0.0002`, `' the'`) | `529` (`0.0002`) |
| `pr_04` | `'The capital of the United Kingdom is'` | `' London'` | `58` (`0.0026`, `' the'`) | `307` (`0.0004`, `' the'`) | `281` (`0.0005`) |
| `pr_05` | `'The capital of Italy is'` | `' Rome'` | `44` (`0.0034`, `' the'`) | `231` (`0.0005`, `' the'`) | `25` (`0.0046`) |
| `pr_06` | `'2 + 2 ='` | `' 4'` | `5` (`0.0635`, `' 2'`) | `6` (`0.0627`, `' 1'`) | `6` (`0.0301`) |
| `pr_07` | `'5 + 3 ='` | `' 8'` | `8` (`0.0333`, `' 4'`) | `8` (`0.0430`, `' 3'`) | `13` (`0.0172`) |
| `pr_08` | `'10 - 3 ='` | `' 7'` | `9` (`0.0309`, `' 1'`) | `8` (`0.0444`, `' 1'`) | `12` (`0.0240`) |
| `pr_09` | `'6 * 2 ='` | `' 12'` | `21` (`0.0080`, `' 1'`) | `14` (`0.0138`, `' 1'`) | `10` (`0.0175`) |
| `pr_10` | `'Water boils at 100 degrees'` | `' Celsius'` | `3` (`0.1066`, `' F'`) | `2` (`0.3257`, `' F'`) | `2` (`0.1967`) |
| `pr_11` | `'I am learning Rust. What am I learning? You are learning'` | `' Rust'` | **`1`** (`0.0967`, `' R'`) | **`1`** (`0.2542`, `' R'`) | **`1`** (`0.1988`) |
| `pr_12` | `'My favorite color is green. My favorite color is'` | `' green'` | **`1`** (`0.2516`, `' green'`) | **`1`** (`0.5128`, `' green'`) | `2` (`0.1188`) |
| `pr_13` | `'The meeting is in Madrid. The meeting is in'` | `' Madrid'` | `2` (`0.0771`, `' the'`) | `7` (`0.0225`, `' the'`) | `3` (`0.0590`) |
| `pr_14` | `'Alice is learning Python. Bob is learning Java. Alice is learning'` | `' Python'` | `2` (`0.0650`, `' J'`) | `2` (`0.1156`, `' J'`) | `3` (`0.0252`) |
| `pr_15` | `'Sam ordered tea. Mia ordered coffee. Sam ordered'` | `' tea'` | `2` (`0.1361`, `' a'`) | `2` (`0.2237`, `' co'`) | **`1`** (`0.3347`) |
| `pr_16` | `'Ben has a cat. Zoe has a dog. Ben has a'` | `' cat'` | `2` (`0.1350`, `' dog'`) | `2` (`0.1654`, `' dog'`) | **`1`** (`0.3157`) |

*Observation:* Every single `fact_capital` probe predicts `' the'` as top-1 in both `v2.2_base` and `v2.2` SFT, and SFT pushed **all 5 capitals** `3.4×–5.8×` worse in rank. **Important caveat:** raw completion prompts measure *unformatted base continuation* — part of the rank drop may be **stylistic drift** toward chat phrasing rather than erased world knowledge. Chat-wrapped factual QA must be evaluated alongside raw probes before claiming true catastrophic forgetting.

### 1.3 Direct Dataset Comparison: `data/sft/` (v1) vs `data/sft_v2/`
Measured directly from disk using the exact `models/v2/nousgpt_v2.2_base.pt` `V=8,192` tokenizer (`+2` special tokens per message) and regex scans:
- `BOILER_RE`: `\b(as an ai|i am an ai|as a language model|certainly!|of course!|i'd be happy to help|how can i assist you today|how can i help you today)\b`
- `CODE_RE`: `` (```|\bdef \w+\(|\bclass \w+[:(]|\bSELECT\b.+\bFROM\b|\bimport \w+\b) ``
- `MATH_RE`: `(\d+\s*[+\-*/=]\s*\d+|\\frac|\\sum|\\sqrt|\bequation\b|\bsolve for\b|\bproof\b|\btheorem\b)`
- `END_RE`: `\b(goodbye|bye|have a (great|good|nice) day|take care|see you|glad i could help|talk to you later)\b`

| Metric | Original `v2.2` SFT (UltraChat mix) | `data/sft/` (v1) | `data/sft_v2/` |
|---|---:|---:|---:|
| **Conversation count** | `80,000` + `16` hardcoded | `65,050` (`61,799` tr / `3,251` val) | **`58,908`** (`55,963` tr / `2,945` val) |
| **Unique full conversations** | Not measured (script discarded) | `65,050` (`0.00%` exact convo dup) | `58,908` (`0.00%` exact convo dup) |
| **Unique first-user prompts** | Not measured | `60,900` (`6.38%` prompt dup) | `55,919` (`5.07%` prompt dup) |
| **Total tokens (`V=8,192`)** | ~`117.9M` *(streamed slice)* | `19,634,581` | `16,747,268` |
| **Assistant tokens** | `~78.7%` graded | `14,398,060` (`73.3%`) | `12,330,955` (`73.6%`) |
| **User tokens** | `~21.3%` masked | `5,236,521` (`26.7%`) | `4,416,313` (`26.4%`) |
| **Avg tokens / convo** | Not measured | `301.8` (`max 7,317` in sample!) | **`284.3`** (`max 1,024`) |
| **Avg chars / convo** | Not measured | `1,070.8` | `1,027.5` |
| **Avg turns / convo** | Not measured | `2.52` | `2.46` |
| **Multi-turn % (`>2` turns)** | Not measured | `11.86%` (`7,714` rows) | `10.25%` (`6,041` rows) |
| **Train/val overlap** | Not verified (mid-convo split) | `0` | **`0`** |
| **Exact eval leaks** | Not checked | `0` *(6 blocked during build)* | **`0`** |
| **Semantic eval contam.** | Not checked | `28` flagged (`Jaccard >= 0.55`) | `10` removed / `20` ordinary kept |
| **Regex boilerplate %** | Not measured | `4.2%` (`2,742` rows) | **`0.6%`** (`327` rows) |
| **Code-signal %** | Not measured | `8.9%` (`5,817` rows) | `9.1%` (`5,370` rows) |
| **Math-signal %** | Not measured | `13.7%` (`8,919` rows) | `12.3%` (`7,268` rows) |
| **Assistant asks `?` %** | Not measured | `10.3%` (`6,716` rows) | `10.2%` (`5,986` rows) |
| **Natural ending %** | Not measured | `0.6%` (`369` rows) | `0.6%` (`343` rows) |
| **Factual quality (100-row/src audit)** | Not measured | `2.0–4.1 / 5` (`10–25%` errors) | **Not yet re-graded by human review*** |
| **Instruction quality (100-row audit)** | Not measured | `smol_constraints`: `3.0 / 5` compliance | **Not yet re-graded by human review*** |
| **Conversational naturalness** | Poor (`CASUAL_TURNS` collapse) | `2.0–3.1 / 5` (`100/100` cloned opener) | **Opener diversified (`1,988`), not yet re-graded*** |

*\*Per strict reporting rules: `data/sft_v2/` was cleaned programmatically by `scripts/clean_sft_v2.py` and verified by automated checks (`audit_report.json`), **not** yet re-graded with a fresh 500-row human/subagent sample review. Do not assume regex filtering raised factual scores to 5/5.*

**Source distribution (`data/sft/` → `data/sft_v2/`):**

| Source | `data/sft/` (v1) | `data/sft_v2/` | Retained % | `en` / `mixed` / `non_en` (in v1) |
|---|---:|---:|---:|---|
| `alpaca_cleaned` | `25,000` | `23,868` | `95.5%` | `24,987` / `10` / `3` |
| `openhermes_100k` | `20,000` | `18,023` | `90.1%` | `19,657` / `203` / `140` |
| `smol_constraints` | `12,000` | `10,641` | `88.7%` | `11,999` / `1` / `0` |
| `smol_magpie_ultra` | `5,107` | `3,451` | `67.6%` | `5,107` / `0` / `0` |
| `everyday_conversations` | `2,221` | `2,219` | `99.9%` | `2,221` / `0` / `0` |
| `synthetic_recall` | `357` | `355` | `99.4%` | `357` / `0` / `0` |
| `synthetic_abstention` | `250` | `238` | `95.2%` | `250` / `0` / `0` |
| `synthetic_tool` | `65` | `63` | `96.9%` | `65` / `0` / `0` |
| `synthetic_format` | `50` | `50` | `100.0%` | `50` / `0` / `0` |

**Category distribution — row count % vs assistant-token %:**

| Category | v1 Count (%) | v1 Asst Toks (%) | v2 Count (%) | v2 Asst Toks (%) | v2 P50 / P95 / Max Toks |
|---|---:|---:|---:|---:|---|
| `direct_qa` | `25,000` (`38.43%`) | `4,295,674` (`29.84%`) | `23,868` (`40.52%`) | `4,088,846` (`33.16%`) | `154 / 499 / 994` |
| `explanation` | `21,761` (`33.45%`) | `6,010,882` (`41.75%`) | `18,555` (`31.50%`) | `4,660,772` (`37.80%`) | `344 / 788 / 1,024` |
| `instruction` | `12,050` (`18.52%`) | `1,811,994` (`12.58%`) | `10,691` (`18.15%`) | `1,625,996` (`13.19%`) | `200 / 510 / 985` |
| `technical` | `2,379` (`3.66%`) | `1,425,879` (`9.90%`) | `1,987` (`3.37%`) | `1,151,539` (`9.34%`) | `743 / 960 / 1,024` |
| `everyday` | `2,221` (`3.41%`) | `295,315` (`2.05%`) | `2,219` (`3.77%`) | `295,784` (`2.40%`) | `207 / 274 / 392` |
| `multi_turn` | `1,324` (`2.04%`) | `553,111` (`3.84%`) | `1,287` (`2.18%`) | `503,046` (`4.08%`) | `643 / 868 / 972` |
| `abstention` | `250` (`0.38%`) | `4,050` (`0.03%`) | `238` (`0.40%`) | `3,852` (`0.03%`) | `37 / 46 / 50` |
| `tool_calling` | `65` (`0.10%`) | `1,155` (`0.01%`) | `63` (`0.11%`) | `1,120` (`0.01%`) | `36 / 49 / 52` |

**What `data/sft_v2/` fixed vs what still remains:**
- **Fixed (measured):** `0` rows `>1,024` tokens (`312` dropped), `0` `mixed`/`non_en` rows (`214` + `143` dropped), `1,201` severe repetition loops removed, `896` unfilled `[slot]` templates + `405` prompt echoes removed from `smol_constraints` (while **keeping `9,044` clean `4+`-constraint rows**), `889` cliché puzzles + `58` known math/logic errors removed, `1,988` `everyday` greeting openers diversified, `10` semantic eval leaks removed, boilerplate dropped `4.2% → 0.6%`.
- **Remaining problems (measured):**
  1. `direct_qa` + `explanation` + `instruction` still make up **`90.17%`** of rows (**`84.15%`** of assistant tokens).
  2. `multi_turn` is only **`10.25%`** of total rows (actually slightly *down* from `11.86%` after filtering long Magpie/OpenHermes rows).
  3. Subtle factual/math errors in `alpaca_cleaned`, `openhermes_100k`, and `smol_magpie_ultra` cannot be caught by regexes alone.
  4. `abstention` (`238` rows) and `tool_calling` (`63` rows) are tiny starter packs — safe only when heavily downweighted (`0.03%` and `0.01%` of raw pool tokens!).

---

## 2. Phase 2 — Root-Cause Investigation (5 Independent Axes)

### A. Source Dataset Quality (500-row Audit: 100 Random Rows per Major Source)
Source: [source_quality_report.json](file:///home/naveen/Projects/NousGPT/data/sft/source_quality_report.json) and [quality_samples.md](file:///home/naveen/Projects/NousGPT/data/sft/quality_samples.md).

| Source | Relevance | Factual / Compliance | Grammar | Completeness | Naturalness | Wrong / Unsupported | Generic / Template | Synthetic Artefact | Key Measured Defect | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`alpaca_cleaned`** | `4.5` | `4.1` | `4.3` | `4.3` | `3.1` | **`11/100`** | `23/100` | `10/100` | Logic/math errors, truncations, `**AI:**` inside fiction, `515` `"as an AI"` in full 25k | Filter / supplementary |
| **`everyday_conversations`** | `4.2` | `3.2` | `4.8` | `3.8` | **`2.2`** | **`10/100`** | **`100/100`** | `29/100` | `100/100` open with exact `"Hello! How can I help you today?"`; `10%` hallucinate live times/platforms; `39/100` genuine context dep. | Keep, diversify & filter |
| **`openhermes_100k`** | `3.9` | `3.7` | `4.0` | `4.1` | `2.8` | **`14/100`** | `11/100` | `29/100` | `220` non-EN (`1.10%`, up to `7,317` toks), `6/100` missing `system`, CoT wrappers, `['c','a','r']→'tacar'`; **no blanket license** | Replace / drop primary |
| **`smol_constraints`** | `4.0` | `3.0` | `4.0` | `4.0` | **`2.0`** | `3/100` (+`5` viol.) | `34/100` | `30/100` | `2,155` bracket placeholders in full 12k, prompt echoes, `49/100` `>=4` stacked rules | Keep clean subset |
| **`smol_magpie_ultra`** | `4.0` | **`2.0`** | `4.0` | `4.0` | **`2.0`** | **`25/100`** | `29/100` | `25/100` | **`25%` math/fact hallucinations** (e.g., snail well = `19 days`), cliché puzzles; **strongest multi-turn dep. (`73/100`)** | Aggressive filter / swap for `smol-smoltalk` short |

*Important note on the automated `rep_loop_5gram_x3` scan in `source_quality_report.json`:* Manual inspection showed many 3× 5-gram flags in `smol_magpie_ultra` (`2,542/5,107`) and `openhermes_100k` (`2,295/20,000`) were legitimate multi-turn callbacks or MCQ option phrasing rather than broken loops — demonstrating why heuristic scans require manual sampling before trusting them as ground truth.

*Crucial takeaway:* `OpenHermes` and `smol-magpie-ultra` were designed for larger instruction/CoT models (`7B+` or `135M–360M` *after* further filtering), **not** as raw drops into a `42M` model. And **synthetic teacher agreement ≠ factual verification**: Magpie outputs were generated by a strong teacher (`Llama-3-70B/8B` family per the [SmolLM2 paper](https://arxiv.org/abs/2502.02737)) yet still contained **`25/100`** wrong math/fact answers in our random sample.

### B. Model Capacity Mismatch (`41.95M` Params)
- **Measured exposure in data:**
  - `math`-signal rows: **`13.7%`** (v1) → **`12.3%`** (v2) — high for a model scoring `0.0%` top-1 on `2+2=`, `5+3=`, `10-3=`, `6*2=`!
  - `technical` rows average **`723.1` tokens** (`P95 = 960`, `80.2%` assistant tokens) — consuming far more gradient budget per row than simple conversation.
  - `smol_constraints` has **`49/100`** sampled rows stacking `>=4` simultaneous formatting rules (`9,044` retained in `sft_v2` because they were syntactically clean — **kept on purpose** instead of auto-dropped, though they belong in Tier 3 stretch skills rather than dominating Tier 1).
- **Hypothesis (to test via ablation):** Asking a `42M` model (only `20` tok/param of `60%`-raw-web pretraining) to imitate multi-step proofs, formal math, and 600-token technical essays wastes its narrow weight budget on low-signal surface mimicry ("confidently wrong fluency") instead of reliable short QA, natural dialogue, and 2-entity binding.
- **Recommended difficulty mix:** `45%` Tier 1 (core fluency, `32–256` toks), `40%` Tier 2 (conversational reasoning, `128–640` toks), `15%` Tier 3 (stretch skills, `256–960` toks) — detailed in [SFT_DATASET_ARCHITECTURE.md](file:///home/naveen/Projects/NousGPT/docs/SFT_DATASET_ARCHITECTURE.md).

### C. Conversation Quality (Measured Signals & Gaps)
- **Measured opener collapse:** `100/100` audited `everyday_conversations` rows start with the exact string `"Hello! How can I help you today?"` (mirrors the exact greeting memorization bug we saw with `CASUAL_TURNS`). `sft_v2` diversified **`1,988`** openers programmatically, which reduces collapse *syntactically* but is still inferior to genuine human openings (`OpenAssistant/oasst2`).
- **Measured boilerplate:** Regex boilerplate dropped from **`4.2%` (`2,742`) → `0.6%` (`327`)** between v1 and v2.
- **Measured conversational endings:** Only **`0.6%`** (`369` v1 / `343` v2) contain natural conversation-closing turns (`goodbye`, `take care`, `glad I could help`).
- **Measured follow-up questions:** `10.3%` v1 / `10.2%` v2 of conversations contain `?` in assistant text (note: includes rhetorical questions and quizzes, not only genuine clarification questions).
- **Structural gap:** `direct_qa` (`40.5%`), `instruction` (`18.2%`), and `91.7%` of `explanation` (`18,555` rows) are **single-turn (`2` messages)** — meaning **`~90%` of the corpus never teaches pronoun carryover, user corrections, or multi-turn topic retention**.

### D. Training-Data Distribution & Exposure Imbalance
From [quality_audit_report.json](file:///home/naveen/Projects/NousGPT/data/sft/quality_audit_report.json) and [data/sft_v2/audit_report.json](file:///home/naveen/Projects/NousGPT/data/sft_v2/audit_report.json):

| Category | v1 Proposed (`2,500×16 = 40K` draws) Weight / Epochs | v2 Exposure-Safe (`2,000×16 = 32K` draws) Weight / Epochs | v2 Expected Asst Toks |
|---|---:|---:|---:|
| `tool_calling` | `0.03` → **`19.35` epochs** (`62` rows!) | `0.0031` → **`1.65` epochs** | `1,763` (`0.02%`) |
| `abstention` | `0.04` → **`6.72` epochs** (`238` rows) | `0.0114` → **`1.61` epochs** | `5,885` (`0.08%`) |
| `multi_turn` | `0.12` → `3.82` epochs | `0.0619` → **`1.62` epochs** | `774,539` (`10.6%`) |
| `everyday` | `0.14` → `2.65` epochs | `0.0980` → **`1.49` epochs** | `418,196` (`5.7%`) |
| `technical` | `0.07` → `1.24` epochs | `0.0826` → **`1.40` epochs** | `1,530,980` (`20.9%`) |
| `instruction` | `0.18` → `0.63` epochs | `0.2270` → **`0.72` epochs** | `1,105,040` (`15.1%`) |
| `explanation` | `0.20` → `0.39` epochs | `0.2580` → **`0.47` epochs** | `2,073,891` (`28.3%`) |
| `direct_qa` | `0.22` → `0.37` epochs | `0.2580` → **`0.36` epochs** | `1,414,241` (`19.3%`) |

**Key lesson — draw share ≠ gradient-token share:** Even under the exposure-safe v2 plan, `technical` is only **`8.26%` of draws** yet **`20.9%` of assistant tokens** (nearly **`4×`** more gradient tokens than `everyday`!), while `abstention` (`1.14%` draws) is only **`0.08%` of assistant tokens**. Future sampling (`scripts/sft.py`) should always optimize and report **both** draw epochs and assistant-token shares.

### E. Evaluation Mismatch (`eval/conv_suite_v1.jsonl`)
`eval/conv_suite_v1.jsonl` (`104` conv + `16` probes) is a huge step up from eyeballing `"hi"` in chat, **but it still has real blind spots**:
1. **Small `n` per category (`13` items/cat, `1–5` probes/cat):** A single item flips a category by `±7.7%` (or `±33.3%` on `binding_2ent`!). It reliably catches big shifts (like `fact_capital` `68 → 278`), not subtle `±3%` deltas.
2. **Format-sensitivity bias:** Probes test raw completion (`"The capital of France is"` → `" Paris"`), while chat models are trained on `<|user|>`/`<|assistant|>` turns. Both raw and chat-wrapped factual QA should be tracked so stylistic drift (`"the"`) is separated from genuine forgetting.
3. **Rule/keyword pass criteria ≠ real helpfulness:** Keyword checks catch gross misses and stop/rep failures, **not** subtle factual errors inside fluent prose, tone/politeness, or creative quality.
4. **Thin coverage of math, code execution, and safety/hallucination:** No unit-tested Python execution (`mbpp`-style), no multi-step arithmetic suite, and only `13` abstention + `13` tool-calling items.
5. **Overfitting risk:** Do **not** optimize training data strictly to pass these `120` prompts — that is why [deduplication_report.json](file:///home/naveen/Projects/NousGPT/data/sft/deduplication_report.json) caught `28` semantic overlap flags and `sft_v2` removed `10` exact/paraphrased leaks (while preserving `20` ordinary format-template parallels).

---

## 3. Measured Findings vs Hypotheses

| Claim | Classification | Evidence |
|---|---|---|
| Old `v2.2` SFT degraded raw `fact_capital` rank from `68.0 → 278.2` (`4.1×`) | **Measured** | `eval/reports/nousgpt_v2.2_base_conv_v1.json` vs `nousgpt_v2.2_conv_v1.json` |
| `v2.2_base` achieves `0.0%` top-1 on `binding_2ent` and `66.7%` on `recall_1ent` | **Measured** | Same reports (`pr_11`–`pr_16`) |
| `everyday_conversations` has `100/100` identical `"Hello! How can I help you today?"` openers | **Measured** | `data/sft/source_quality_report.json` |
| `smol_magpie_ultra` has `25/100` wrong/unsupported math/fact rows in sampled audit | **Measured** | `data/sft/source_quality_report.json` |
| `openhermes_100k` contains `220` (`1.10%`) non-EN rows inflating byte BPE to `7,317` toks | **Measured** | `data/sft/source_quality_report.json` |
| `data/sft_v2` reduced boilerplate `4.2% → 0.6%` and capped epochs `<= 1.65` | **Measured** | `task-2165` scan + `data/sft_v2/audit_report.json` |
| Lower LR (`1e-5`/`2e-5`) will prevent factual forgetting during SFT | **Hypothesis** | Untested — requires planned LR sweep (`1e-5`, `2e-5`, `5e-5`) |
| Replacing `OpenHermes`/`Alpaca` with `smol-smoltalk` + `oasst2` will beat `sft_v2` on `conv_suite_v1` | **Hypothesis** | Untested — requires Strategy A vs C controlled ablation |
| Increasing `v3` pretraining to `2B–4B` higher-quality tokens will fix `' Paris'` rank `149` | **Hypothesis** | Supported by [SmolLM2](https://arxiv.org/abs/2502.02737) / [Chinchilla](https://arxiv.org/abs/2203.15556), untested on NousGPT |

---

## 4. Official References

1. **SmolLM2 / `smol-smoltalk` / `smoltalk`:** Allal et al. (2025), *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*, [arXiv:2502.02737](https://arxiv.org/abs/2502.02737) · [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
2. **OpenAssistant (`oasst1` / `oasst2`):** Köpf et al. (2023), *OpenAssistant Conversations — Democratizing Large Language Model Alignment*, [arXiv:2304.07327](https://arxiv.org/abs/2304.07327) · [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2)
3. **Compute-Optimal Scaling (Chinchilla):** Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
4. **Audited Existing Sources:**
   - [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned)
   - [teknium/OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5)
   - [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
   - [HuggingFaceTB/everyday-conversations-llama3.1-2k](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)
   - [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`smol-constraints`, `smol-magpie-ultra`)
