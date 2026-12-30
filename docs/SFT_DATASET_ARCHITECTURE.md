# NousGPT SFT Dataset Architecture (42M Target)

> Scope: Phase 4 target architecture for **NousGPT (`12L × 512`, `41.95M` params, `T=1024`, `V=8,192`)**.
> Every category weight and length cap is justified by **actual `42M` model capacity** and the **measured failure modes** in `eval/reports/nousgpt_v2.2_conv_v1.json`.

---

## 1. Design Principles (Why This Differs From `v2.2` and `sft_v1`)

1. **Right-size difficulty for `42M` (test, don't assume):** Start from `HuggingFaceTB/smol-smoltalk` (built for SmolLM2-135M/360M), noting that `135M/360M` fit does **not** prove `42M` optimality — verify length/complexity caps experimentally.
2. **Treat multi-turn share as an experimental knob, not gospel:** `35%` multi-turn is the **initial hypothesis**, NOT a proven optimum — ablate **`20%` vs `35%`** multi-turn draws on the same base checkpoint and eval suite.
3. **Never confuse conversation weight with token weight:** A `37`-token abstention row and a `743`-token technical row contribute `20×` different gradient tokens at equal draw count. Track **both** draw share and **assistant-token share**.
4. **Enforce diversity controls on programmatic packs:** Synthetic `entity_binding`, `arithmetic`, `abstention`, and `tool_need` examples can cause template memorization just like `CASUAL_TURNS`. Require multiple phrasing families, varied response structures, held-out unseen entity/slot templates, strict template-family caps, and hard epoch caps (`<= 1.5–2.0` epochs).
5. **Separate factual forgetting from stylistic drift:** Evaluate **both** raw completion probes (`eval/conv_suite_v1.jsonl` probes) **and** chat-wrapped factual QA (`<|user|> What is the capital of France? <|assistant|> ...`) so formatting shifts (`"the"` vs `"Paris"`) aren't misread as erased knowledge.
6. **Three independent quality dimensions (per-example scoring):**
   - **Data quality:** Is the answer correct, natural, complete, and useful?
   - **Learning suitability:** Can a `42M` model learn the behaviour from this example without being overwhelmed by length, nesting, or prerequisite knowledge?
   - **Behavioural diversity:** Does the dataset teach multiple valid ways to answer the same intent rather than repeating one rigid pattern?

*(Goal: build the **smallest** dataset that teaches the **largest** number of reliable, useful behaviours — not 60,000 merely clean rows.)*

---

## 2. Target Categories & Justified Distribution

Target corpus size: **`~40,000–60,000` verified English conversations** (smaller and cleaner than `65K` raw).
Target training budget (controlled SFT experiment): **`~20M–30M` real assistant tokens** (~`1.0` pass over broad categories, `<= 1.5` epochs on small categories).

| Category | Initial Draw Share* | Expected Asst-Token Share† | Target Pool Size | Behaviour Taught | Primary Sources |
|---|---:|---:|---:|---|---|
| **1. Natural Everyday Chat** | **`15%`** | `~10%` | `4,000–6,000` | Greetings, small talk, acknowledgements, transitions, natural endings (zero single-template collapse!) | `oasst2` (en, quality-gated tree path) + `everyday-conversations` (diversified) |
| **2. Multi-Turn Context & Follow-Ups** | **`20%`** *(ablate vs 5%→total 20%)* | `~26%` | `6,000–10,000` | Pronoun/topic carryover, follow-up questions, user corrections, entity binding | `smol-smoltalk` (short multi-turn) + `oasst2` (multi-turn) + verified recall pack |
| **3. Direct Factual QA** | **`15%`** | `~8%` | `6,000–10,000` | Crisp, direct, accurate answers without dodging (*"Paris."*) | Short `smol-smoltalk` QA + filtered `alpaca-cleaned` + verified encyclopedia QA |
| **4. Instruction Following** | **`15%`** | `~12%` | `6,000–8,000` | Explicit format, count, JSON, list, length, and exclusion constraints | Filtered `smol-constraints` (1–4 clean rules) + diverse exact-format examples |
| **5. Clear Explanations** | **`15%`** | `~22%` | `6,000–10,000` | Plain-English explanations at simple/moderate depth (no essay bloat) | `smol-smoltalk` + `oasst2` + clean `alpaca-cleaned` *(OpenHermes & UltraChat removed as primary)* |
| **6. Basic Technical & Coding** | **`8%`** | `~13%` | `3,000–5,000` | Beginner Python, SQL, HTTP, git, debugging, short iterative code edits | `mbpp` (sandbox-verified passing subset) + `smol-smoltalk` short code |
| **7. Entity Binding & Simple Reasoning** | **`6%`** | `~5%` | `2,000–3,500` | 1- and 2-entity binding (`Alice→X, Bob→Y`), 1–2 step arithmetic/logic (**verified + template-diverse!**) | Programmatically verified packs (held-out unseen templates!) + short verified `gsm8k`-style subset |
| **8. Clarification & Honest Abstention** | **`4%`** | `~2%` | `1,200–2,000` | Ask clarifying question when ambiguous; admit ignorance on live/private/future facts | Diverse verified abstention pack + `oasst2` clarification branches |
| **9. Tool-Need Recognition** *(deferred full schemas)* | **`2%`** | `~2%` | `600–1,000` | Recognize when calculator / search / calendar / SQL is required (no fabricated answers!) | Diverse verified tool-need pack *(defer `apigen-80k` until `<|system|>` role is added)* |

*\*`everyday + multi_turn = 35%` is an **initial experimental arm**, NOT assumed optimal — run a controlled `20%` vs `35%` multi-turn ablation before locking the final mix.*
*†Approximate assistant-token share based on measured token lengths in `data/sft_v2/audit_report.json`. Recompute exact shares once `data/sft_v3_hybrid/` is ingested.*

### Why These 9 Priorities Match Our Measured Weaknesses
- **`everyday` + `multi_turn` = `35%` draws (`~36%` asst toks):** Directly fixes `v2.2`'s core failure (single-turn QA bias + poor conversational feel) without memorizing 16 hardcoded lines.
- **`direct_qa` = `15%` (down from `38.4%` raw in `sft_v1`):** Stops Alpaca single-turn style from drowning conversation while preserving concise direct answers (*"Paris"*, not *"located in the heart of France"*).
- **`entity_binding` + `simple_reasoning` = `6%` (programmatically verified):** Targets the exact measured base weakness (`binding_2ent: 0.0%`, `arithmetic: 0.0%`) with **zero** math hallucination risk.
- **`abstention` (`4%`) + `tool_calling` (`2%`) backed by ≥`600–2,000` rows:** Keeps exposure **`<= 1.5` epochs** while actually growing the behavioral coverage beyond the `62`-row starter pack.

---

## 3. Difficulty Progression & Curriculum

For a **42M** model, avoid dumping 40% hard competition math or 300-line refactors in the same batch:

| Difficulty Tier | Target Share | Example Tasks | Length Budget (Total Tokens) |
|---|---:|---|---:|
| **Tier 1 — Core Fluency** | **`45%`** | Greetings, acknowledgements, direct facts, single-step QA, simple format lists, abstention | `32–256` tokens |
| **Tier 2 — Conversational Reasoning** | **`40%`** | 2–4 turn follow-ups, pronoun/entity binding, simple explanations, 1–3 constraints, basic Python/SQL | `128–640` tokens |
| **Tier 3 — Stretch Skills** | **`15%`** | 4–6 turn dialogues, 4+ clean constraints, 2-step arithmetic, iterative code debugging | `256–960` tokens |

*Optional curriculum:* Start SFT lightly weighted toward Tiers 1–2 in the first 30% of steps, or use uniform sampling across all three tiers first as the clean baseline (recommended before trying curriculum ordering!).

---

## 4. Length, Context & Deduplication Budgets

- **Hard context ceiling:** `max_tokens = 1,024` (measured with the **exact** NousGPT `V=8,192` tokenizer; never char-length alone!).
- **Soft assistant-length target:** `P50 ≈ 80–180` assistant tokens, `P95 <= 550` assistant tokens — concise, complete, natural replies.
- **No mid-conversation truncation:** Drop conversations `> 1,024` tokens rather than chopping off the final answer.
- **Padding:** Pad each conversation independently inside its own row with `pad_id = <|end|>` and `mask = False` (no cross-conversation bleed!).
- **Deduplication policy:**
  1. Exact normalized full-conversation hash (drop duplicates; keep highest-priority source).
  2. Identical `(first_user, last_assistant)` hash (cross-source dedup).
  3. MinHash LSH (`k=4` word shingles, `40` hashes): auto-drop **only** when `prompt_jaccard >= 0.92` **AND** `assistant_jaccard >= 0.70`; flag `0.78–0.92` pairs for review (preserves distinct constraints and legitimately different answers).

---

## 5. Per-Example Quality Schema & Hard Gates

Every row written into `data/sft_v3_hybrid/` must carry provenance **and** the three separate quality dimensions:

```json
{
  "id": "...",
  "source": "oasst2",
  "source_id": "...",
  "license": "apache-2.0",
  "category": "multi_turn",
  "difficulty_tier": 2,
  "template_family": null,
  "verification_status": "audited",
  "scores": {
    "data_quality": 4.0,
    "learning_suitability_42m": 4.5,
    "behavioural_diversity": 4.0
  },
  "n_tokens": 184,
  "n_asst_tokens": 112,
  "messages": [...]
}
```

**Hard gates required before approving `data/sft_v3_hybrid/` for training:**
1. **`0`** exact or verified-semantic eval-suite leaks against `eval/conv_suite_v1.jsonl` & `eval/fixed_suite_v1.jsonl`.
2. **`0`** train/val conversation ID or prompt-response overlaps (stratified conversation-level 95/5 split).
3. **`<= 0.5%`** non-English or unintended mixed-language rows (proper language ID, preserving Unicode English).
4. **`0`** rows exceeding `1,024` NousGPT tokens or containing `<|user|>/<|assistant|>/<|end|>` collisions, `\ufffd`, or unclosed code fences.
5. **`<= 2.0`** expected epochs for **every** category at the planned step budget, **plus** explicit template-family caps and distinct-opening entropy checks on synthetic/everyday packs.
6. **Per-example reporting + 100-row review per major source:** target **`< 5%`** wrong/hallucinated answers (down from `10–25%` in raw `v1` sources!) and verify `learning_suitability_42m` (no essay/proof bloat) and `behavioural_diversity`.
7. **Controlled acceptance check (dual factual eval!):** run LR sweep (`1e-5`, `2e-5`, `5e-5`) and multi-turn ablation (`20%` vs `35%`) on `nousgpt_v2.2_base.pt` and promote **only** if:
   - `conv_overall.pass_rate` improves over `v2.2.pt` (`30.8%`),
   - `stop_rate` improves over `48.1%` and `rep_rate` drops below `17.3%`,
   - **Chat-wrapped factual QA** improves or remains stable vs `v2.2_base.pt` / `v2.2.pt` *(primary knowledge-retention gate!)*,
   - **Raw completion factual probes** (`Paris`, `Tokyo`, `Berlin`, `2+2=4`, `Alice→Python`, `Rust`) are **monitored separately** to distinguish true forgetting from conversational formatting drift *(do NOT require every raw probe rank to improve over the base model after SFT!)*.
