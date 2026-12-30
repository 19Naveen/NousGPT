# NousGPT SFT Dataset Pipeline Redesign & Strategy Decision

> Scope: Phase 5 (14-stage maintainable pipeline architecture) and Phase 6 (Strategies A/B/C comparison + recommendation).
> **Status:** Design complete — **no training launched, no existing data or eval files modified.**

---

## 1. 14-Stage Modular Pipeline Architecture

Design principle: **improve quality through source selection and verification first — not just increasingly aggressive regex filtering.** Raw datasets are immutable; every stage writes deterministic manifests and rejection logs so zero data is lost silently.

```mermaid
flowchart TD
    S1["1. Dataset Discovery<br/>(registry, license, intended use)"] --> S2["2. Source Ingestion<br/>(raw immutable cache + SHA-256)"]
    S2 --> S3["3. Schema Normalization<br/>(unified SourceRecord + provenance)"]
    S3 --> S4["4. Conversation Reconstruction<br/>(oasst trees, role checks, system handling)"]
    S4 --> S5["5. Language Validation<br/>(en / mixed / non_en; Unicode-safe)"]
    S5 --> S6["6. Quality Assessment<br/>(truncation, fences, echoes, template slots)"]
    S6 --> S7["7. Factual Verification<br/>(unit tests, math solvers, teacher audit)"]
    S7 --> S8["8. Deduplication & Leak Guard<br/>(exact + prompt+resp + MinHash + eval split)"]
    S8 --> S9["9. Difficulty Classification<br/>(Tier 1 / 2 / 3 via rules + token length)"]
    S9 --> S10["10. Category Assignment<br/>(9 canonical categories + multi-turn check)"]
    S10 --> S11["11. Tokenization<br/>(exact NousGPT V=8,192 tokenizer, T<=1024)"]
    S11 --> S12["12. Train/Val Splitting<br/>(stratified conversation-level, 0 overlap)"]
    S12 --> S13["13. Sampling Configuration<br/>(epoch-capped weights + token balance)"]
    S13 --> S14["14. Final Quality Reporting<br/>(audit JSON, samples MD, reject log, gate)"]
```

### Stage-by-Stage Specification

| # | Stage | Key Responsibilities | Deterministic Artifact / Gate |
|---|---|---|---|
| 1 | **Dataset Discovery** | Declarative YAML/Python registry: HF ID, subset, split, license, taxonomy (`pretrain`/`sft`/`conv`/`reasoning`/`preference`), priority | `configs/sft_sources.json` |
| 2 | **Source Ingestion** | Download/stream to `data/raw/<source>/<version>/`; never mutate in place | Raw snapshot + SHA-256 checksum |
| 3 | **Schema Normalization** | Map heterogeneous schemas (`instruction`/`input`/`output`, ShareGPT, `messages`, `oasst` rows) into one canonical record with `source`, `source_id`, `license`, `raw_meta` | Normalized intermediate JSONL |
| 4 | **Conversation Reconstruction** | Reassemble `oasst2` parent-child trees using **multi-signal quality gates** (`review_result`, `not deleted`, `not synthetic`, `labels` quality/helpfulness/toxicity/lang_mismatch, depth & coherence — do **not** blindly take every `rank == 0` branch!); strip/quarantine `role == "system"`-dependent rows (defer tool schemas to `<|system|>`); enforce user-first alternating turns ending in assistant | Validated turns + reject reason log |
| 5 | **Language Validation** | Proper conversation-level LID (`en`/`mixed`/`non_en`), ideally `lingua`/`fasttext` when installed (current script+stopword detector as zero-dep fallback); preserve valid Unicode English | Per-source language counts |
| 6 | **Quality Assessment (3 axes)** | Score **three separate dimensions** per example: (a) `data_quality` (correct, natural, complete), (b) `learning_suitability_42m` (complexity/length fit), and (c) `behavioural_diversity` (template family / opener uniqueness). Filter unclosed fences, truncation, unfilled `[slot]` tags, prompt echoes, AI-in-fiction artefacts, live-fact hallucinations | `rejected_samples.json` + per-row `scores` |
| 7 | **Factual Verification** | **Do not trust teacher agreement as truth.** Use deterministic verifiers where possible: sandboxed `python` test runner for `mbpp` (keep **only** passing solutions!), exact numeric checks for arithmetic/math, rule checks for `smol_constraints`, **diverse template-family + held-out entity checks** for programmatic packs, and **100-row audits** for prose | `verification_status` tag (`verified` / `audited` / `unverified`) |
| 8 | **Deduplication & Leak Guard** | Exact full-convo hash → cross-source `(prompt, response)` hash → MinHash LSH clustering (`>=0.92` & `asst>=0.70` auto-drop; `0.78–0.92` saved to review file). **Separate** semantic eval contamination (dropped) from ordinary similarity (kept) | `deduplication_report.json` + `near_dup_review.json` |
| 9 | **Difficulty Classification** | Assign Tier 1 / 2 / 3 from token length, turn count, constraint count, code/math density (never drop `4+` constraints automatically!) | Tier histogram |
| 10 | **Category Assignment** | Assign one of the 9 target categories; verify genuine context dependency on `multi_turn` rows (not just `len >= 4`!) | Category table |
| 11 | **Tokenization** | Encode with exact target checkpoint tokenizer (`tokenizer_hash` recorded); drop `total_tokens > block_size` or `asst_tokens == 0`; emit `P50/P90/P95/P99/max` | Per-row `n_tokens`, `n_asst_tokens` |
| 12 | **Train/Val Splitting** | Stratified **conversation-level** 95/5 split by `(category, source)`; hard assertion: `train_ids ∩ val_ids == ∅` | `train.jsonl`, `val.jsonl` + SHA-256 |
| 13 | **Sampling Configuration** | Compute draw-level **and** assistant-token-level exposure; cap small categories at `<= 1.5–2.0` epochs; emit exact CLI `--category-weights` | `sampling_plan.json` |
| 14 | **Final Quality Reporting** | Emit before/after counts, rejection reasons, language stats, token percentiles, exposure plan, 100-row sample review, and explicit `training_approved` gate flag | `audit_report.json` + `quality_report.md` |

### Key Engineering Rules
- **Plugin-style source adapters:** Adding a new dataset means registering 1 entry + writing a 15-line normalizer function — never rewriting the pipeline.
- **No silent drops:** Every removed row increments `rejected_by_reason[src][reason]` and stores up to 4 sample previews.
- **Reproducibility:** Pin `seed`, `tokenizer_hash`, `eval_suite_sha256`, and source commit/snapshot hash in `audit_report.json`.
- **Immutable evals:** `eval/conv_suite_v1.jsonl` and `eval/fixed_suite_v1.jsonl` are read-only inputs to Stage 8.

---

## 2. Comparison of Dataset Strategies (Phase 6)

| Criterion | **Strategy A:** Filter Existing Sources (`data/sft_v2`) | **Strategy B:** Replace Low-Quality Sources (`smol-smoltalk` + `oasst2`) | **Strategy C (Recommended):** Curated Hybrid (`smol-smoltalk` + `oasst2` + Verified Packs) |
|---|---|---|---|
| **Expected Quality (42M)** | **Low–Medium** — regex filters caught ~9.4% of noise, **cannot** fix `alpaca` 11% / `magpie` 25% / `openhermes` 14% factual errors | **Medium–High** — far cleaner conversational tone & capacity match, but still lacks explicit `abstention`, `tool_calling`, & `entity_binding` | **Highest** — matches SmolLM2 sub-1B recipe + real human multi-turn chat + **programmatically verified** recall/binding/abstention/code/format |
| **Factual Reliability** | Weak (synthetic math/logic errors slip past regex) | Moderate–Good (human `oasst2` + shorter `smol-smoltalk`) | **Best** (deterministic checks for code/math/binding/format + human review on prose) |
| **Implementation Complexity** | **Done** (`clean_sft_v2.py`) | Low–Medium (2 new adapters: `smol-smoltalk`, `oasst2` tree builder) | Medium (Strategy B + programmatic verified generators for binding/abstention/tool-need) |
| **Data Availability & License** | Mixed (`openhermes` has no blanket license!) | **Clean** (`Apache 2.0` for `smol-smoltalk` & `oasst2`) | **Clean** (`Apache 2.0` + `MIT` + `CC-BY-4.0` + own code) |
| **Computational Cost** | **Lowest** (already built, 0 downloads) | Low (~5 min CPU ingest + encode) | Low (~8–10 min CPU ingest + verify + encode) |
| **Key Risks** | Wastes GPU time training on noisy/hallucinated OpenHermes & Alpaca rows | Small exposure to abstention & tool-need; `everyday` still needs opener diversification | Programmatic packs could feel templated if not kept varied & `<= 1.5` epochs |
| **Suitability for 42M** | Acceptable only as a **quick baseline ablation** | Strong | **Best overall fit** |

---

## 3. Recommended Strategy: **Strategy C (Curated Hybrid)** — Phased Execution

### Technical Justification
1. **Fixes root cause, not symptoms:** Filtering `openhermes-100k` and `alpaca-cleaned` (`Strategy A`) still leaves an estimated `10–25%` subtle factual errors that regexes cannot catch, **and** keeps an unclear license (`OpenHermes`).
2. **Matches proven sub-1B research:** `HuggingFaceTB/smol-smoltalk` was built specifically for **SmolLM2-135M/360M** (same design constraints: drop heavy function-calling & advanced math, keep shorter dialogues).
3. **Fixes the human conversational gap:** `OpenAssistant/oasst2` (`lang == "en"`, `rank == 0` trees) supplies **genuine human phrasing, follow-ups, clarifications, and varied openings** — breaking the synthetic `"Hello! How can I help you today?"` monoculture.
4. **Targets `v2.2`'s exact measured failures with *verified* data:** Small, diverse, programmatically verified sets (disjoint from `eval/conv_suite_v1.jsonl`) directly teach `entity_binding`, `simple_arithmetic`, `exact_format`, `abstention`, and `tool_need` with **0% hallucination** and **`<= 1.5` epoch caps**.

### Implementation Roadmap (NO training until Step 4 passes audit)
1. **Keep `data/sft_v2/` frozen as Strategy A ablation baseline** (already built & verified). **Drop `OpenHermes` and `UltraChat` as primary sources.**
2. **Add dual factual evaluation support** (without modifying `eval/conv_suite_v1.jsonl`!): run **chat-wrapped factual QA** alongside raw completion probes to separate real forgetting from stylistic drift.
3. **Implement Strategy C adapters & build immutable `data/sft_v3_hybrid/`:**
   - `HuggingFaceTB/smol-smoltalk` (audited for `42M` learning suitability, `<=1024` tokens, math/puzzle verification)
   - `OpenAssistant/oasst2` (quality-gated tree reconstruction: `lang=="en"`, `review_result`, `not deleted`, `labels` thresholds — NOT blind `rank==0`!)
   - `mbpp` (sandbox-executed passing Python subset only!)
   - Diverse, template-capped verified packs for `entity_binding`, `simple_arithmetic`, `abstention`, and `tool_need` — disjoint from `eval/`, with held-out unseen templates to catch memorization.
4. **Emit individual-example quality report + 100-row sample audit** confirming **`< 5%` factual error rate**, bounded `learning_suitability_42m`, and high `behavioural_diversity` (opening entropy & template caps).
5. **Controlled SFT ablation on `nousgpt_v2.2_base.pt`** (fixed seed, fixed eval suites):
   - **LR sweep:** `1e-5`, `2e-5`, `5e-5`
   - **Multi-turn ratio ablation:** **`20%` vs `35%`** (do not assume `35%` wins!)
   - **Data ablation:** `Strategy A (data/sft_v2)` vs `Strategy C (data/sft_v3_hybrid)`
   - **Acceptance gate:** beat `v2.2.pt` (`30.8%` pass, `48.1%` stop, `17.3%` rep), **chat-wrapped factual QA improves or holds stable**, and raw completion probes are logged separately to monitor catastrophic forgetting (no requirement that every raw probe rank improves).
6. **Only after SFT gate passes → Track 2 (`NousGPT v3` pretraining):** shift away from `60%` raw `fineweb` toward `fineweb-edu` + `wikipedia` + `cosmopedia-v2` + verified math/code (`2B–4B` tokens with WSD + data annealing, and optional teacher response/logit distillation).

### Key Risks & Trade-Offs
- **Hard 42M ceiling:** Even with a spotless Strategy C dataset, `v2.2_base.pt` only saw `0.84B` tokens (`60%` raw web) and ranks `' Paris'` at **`149`** — SFT fixes *format, tone, context copying, abstention, and forgetting*, **not** missing encyclopedia facts. World-knowledge gains require Track 2 (`v3` pretraining).
- **Synthetic template overfitting:** Keep programmatic `entity_binding` / `abstention` / `tool_need` packs large/diverse (`>= 600–1,200` unique rows each) and strictly capped at `<= 1.5` epochs.
- **Tool calling deferred:** Full JSON tool-calling (`apigen-80k`) waits until a `<|system|>` role token and tool-output turn format are added in `v3`.
- **Teacher verification ≠ ground truth:** LLM-as-judge checks catch obvious errors, never certify facts as ground truth. Prefer deterministic checks (unit tests, arithmetic checks, exact eval) wherever possible.
