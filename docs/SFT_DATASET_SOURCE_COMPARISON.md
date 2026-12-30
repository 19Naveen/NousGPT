# NousGPT SFT Dataset Source Comparison

> Scope: Phase 3 research evaluating publicly available datasets for a **42M-parameter** (`12L × 512`, `T=1024`, `V=8,192`) English-focused conversational model.
> **Rule:** Never mix pretraining, instruction, conversational, reasoning, and preference datasets indiscriminately. Suitability is evaluated separately from popularity.

---

## 1. Taxonomy at a Glance

| Dataset | Official Repo / Paper | Type | License | Size (Approx.) | 42M SFT Fit |
|---|---|---|---|---|---|
| `HuggingFaceFW/fineweb-edu` | [HF](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | **Pretraining** | `ODC-By 1.0` | `1.3T`–`5.4T` tokens | ❌ Pretrain only (NOT SFT) |
| `HuggingFaceTB/cosmopedia` (`v2`) | [HF](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | **Pretraining** (synthetic) | `Apache 2.0` | `30M+` docs / `25B` toks | ❌ Pretrain only (`prompt` col is web extract!) |
| `HuggingFaceTB/smol-smoltalk` | [HF](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) · [arXiv:2502.02737](https://arxiv.org/abs/2502.02737) | **Conversational + Instruction SFT** | `Apache 2.0` (HF parts; inherited otherwise) | `~485K` rows | ✅ **Strongest primary SFT base** |
| `HuggingFaceTB/smoltalk` | [HF](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) · [arXiv:2502.02737](https://arxiv.org/abs/2502.02737) | **Instruction + Reasoning + Tool SFT** | `Apache 2.0` (HF parts) | `~2.2M` rows | ⚠️ Selective subsets only |
| `HuggingFaceTB/smoltalk2` | [HF](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) | **Mid-train + SFT (`think`/`no_think`) + Preference** | `Apache 2.0` | Multi-million rows | ⚠️ Use `no_think` short subsets only |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | [HF](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) | **Conversational SFT** | Open (HF TB) | `~2,260` convos | ✅ **Keep, diversify opener & filter live facts** |
| `OpenAssistant/oasst2` | [HF](https://huggingface.co/datasets/OpenAssistant/oasst2) · [arXiv:2304.07327](https://arxiv.org/abs/2304.07327) | **Human Conversational SFT** | `Apache 2.0` | `135,174` msgs (`128.6K` train) | ✅ **Strong human multi-turn source** (filter `lang==en`, top-rank path) |
| `OpenAssistant/oasst1` | [HF](https://huggingface.co/datasets/OpenAssistant/oasst1) · [arXiv:2304.07327](https://arxiv.org/abs/2304.07327) | **Human Conversational SFT** | `Apache 2.0` | `88,838` msgs (`84.4K` train) | ✅ Superseded by `oasst2` (keep only deduped extras) |
| `HuggingFaceH4/no_robots` | [HF](https://huggingface.co/datasets/HuggingFaceH4/no_robots) | **Human Instruction SFT** | `CC-BY-NC-4.0` *(non-commercial!)* | `~9.5K–10K` rows | ⚠️ High quality, **non-commercial restriction** |
| `allenai/tulu-3-sft-mixture` | [HF](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | **General/Reasoning SFT** | `ODC-By` (subset terms vary) | `100K–1M` rows | ⚠️ Selective short subsets; many tasks too hard for `42M` |
| `HuggingFaceH4/ultrachat_200k` | [HF](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | **Conversational SFT** (synthetic) | `MIT` | `~207K` train / `23K` test | ⚠️ Verbose/essay-heavy; use sparingly if at all |
| `yahma/alpaca-cleaned` | [HF](https://huggingface.co/datasets/yahma/alpaca-cleaned) | **Single-turn Instruction SFT** | `CC-BY-4.0` | `51,760` rows (`44.3 MB`) | ⚠️ Supplementary only (short QA; filter logic/AI artefacts) |
| `teknium/OpenHermes-2.5` | [HF](https://huggingface.co/datasets/teknium/OpenHermes-2.5) | **Mixed Instruction/CoT SFT** | **No single formal blanket license** | `~1M` rows | ⚠️ Aggressive filtering required; **license ambiguity** |
| `Open-Orca/SlimOrca` | [HF](https://huggingface.co/datasets/Open-Orca/SlimOrca) | **FLAN-style Reasoning/QA SFT** | `MIT` | `~500K` rows | ⚠️ Short verified QA subsets only; CoT verbosity hurts `42M` |
| `google/boolq` | [HF](https://huggingface.co/datasets/google/boolq) | **Reading-Comp Yes/No QA** | `CC BY-SA 3.0` | `9,427` train / `3,270` dev | ⚠️ Narrow task; small grounding slice only |
| `openai/gsm8k` | [HF](https://huggingface.co/datasets/openai/gsm8k) | **Grade-School Math Reasoning** | `MIT` | `7,473` train / `1,319` test | ⚠️ **Verified answers** — great for `v3` pretrain/annealing; too hard for `42M` SFT alone |
| `mbpp` | [HF](https://huggingface.co/datasets/mbpp) | **Verified Python Code Tasks** | `CC-BY-4.0` | `974` tasks (`427` sanitized) | ✅ Small, unit-test-verified Python slice |
| `DataCreatorAI/Multi-Turn-Conversational-SFT` | [HF](https://huggingface.co/datasets/DataCreatorAI/Multi-Turn-Conversational-SFT) | **Domain Multi-Turn SFT** | `Apache 2.0` | `~1,300` dialogues | ⚠️ Needs independent quality audit before adopting |
| `HuggingFaceH4/ultrafeedback_binarized` | [HF](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | **Preference (DPO/RM)** | `MIT` | `~650 MB` (`100K–1M` tier) | ❌ Not SFT (use in optional post-SFT DPO phase) |
| `nvidia/HelpSteer2` | [HF](https://huggingface.co/datasets/nvidia/HelpSteer2) | **Preference / Rating** | `CC-BY-4.0` | `~21K` pairs | ❌ Not SFT (use for quality scoring or DPO) |

---

## 2. Detailed 10-Point Assessment of Priority Candidates

### 1. `HuggingFaceTB/smol-smoltalk` *(Top Candidate for 42M SFT)*
1. **Official source:** `HuggingFaceTB/smol-smoltalk` (SmolLM2 paper, arXiv:2502.02737).
2. **Intended purpose:** SFT specifically for sub-1B models (**SmolLM2-135M** and **SmolLM2-360M**).
3. **License / redistribution:** `Apache 2.0` for HF-created subsets; constituent public subsets inherit upstream terms.
4. **Size:** `~485,000` rows.
5. **Structure:** Standard `messages` (`user` / `assistant`, sometimes `system`).
6. **Language:** Primarily English.
7. **Quality characteristics:** Explicitly removes heavy function calling, complex rewriting, and advanced math; keeps shorter `smol-magpie-ultra-short` dialogues suited to tiny capacity.
8. **Known limitations:** Still inherits synthetic Magpie errors (our audit of full `smol-magpie-ultra` found 25% math/logic errors in hard rows) — requires factual/math filtering.
9. **Appropriate for 42M?** **Yes — closest publicly matched recipe to NousGPT's scale.**
10. **Preprocessing needed:** Language ID, token budget `<=1024`, math/puzzle verification, dedup, eval-leakage check, greeting-opener diversification.

### 2. `OpenAssistant/oasst2` *(Top Candidate for Human Multi-Turn Naturalness)*
1. **Official source:** `OpenAssistant/oasst2` (arXiv:2304.07327).
2. **Intended purpose:** Human-written, human-ranked multi-turn assistant conversations.
3. **License / redistribution:** `Apache 2.0` (clean redistribution).
4. **Size:** `135,174` messages (`128,575` train / `6,599` val), forming multi-branch conversation trees.
5. **Structure:** Flat rows with `message_id`, `parent_id`, `role` (`prompter`/`assistant`), `rank`, `lang`.
6. **Language:** Multilingual — **must filter `lang == "en"`**.
7. **Quality characteristics:** Genuine human phrasing, natural follow-ups, clarifications, and varied openings — far less robotic than single-template synthetic greetings!
8. **Known limitations:** Crowd-written answers vary in accuracy and tone; some branches are incomplete or off-topic; requires selecting **highest-ranked (`rank == 0`) root-to-leaf English paths** only.
9. **Appropriate for 42M?** **Yes — directly fixes the synthetic/repetitive tone problem.**
10. **Preprocessing needed:** Reconstruct conversation trees, keep `lang == "en"` and `rank == 0` assistant replies, filter toxicity/deleted/low-quality flags, token length `<=1024`.

### 3. `HuggingFaceTB/everyday-conversations-llama3.1-2k` *(Currently Used — Keep With Fixes)*
1. **Official source:** `HuggingFaceTB/everyday-conversations-llama3.1-2k` (also bundled in `smoltalk`).
2. **Intended purpose:** Teach greetings, persona, and short multi-turn everyday chat to tiny models.
3. **License / redistribution:** Open HF TB release (verify card metadata on redistribution).
4. **Size:** `~2,260` conversations (3–4 short turns each).
5. **Structure:** `full_topic`, `messages`.
6. **Language:** English.
7. **Quality characteristics:** Very clean grammar (`4.8/5` in our 100-row audit); `39/100` show genuine multi-turn context carryover.
8. **Known limitations (measured in our audit!):** **`100/100` open with `"Hello! How can I help you today?"`**, `10/100` fabricate live facts (train departure times, Platform 5), `29/100` contain synthetic user quirks.
9. **Appropriate for 42M?** **Yes — after filtering live hallucinations and diversifying openers.**
10. **Preprocessing needed:** Diversify Turn-2 greeting, drop live-schedule/weather hallucinations, preserve full multi-turn carryover.

### 4. `HuggingFaceH4/no_robots` *(High Quality, License Caution)*
1. **Official source:** `HuggingFaceH4/no_robots`.
2. **Intended purpose:** Human-annotated SFT (InstructGPT-style diverse categories: QA, chat, brainstorming, coding, rewrite, summarize).
3. **License / redistribution:** **`CC-BY-NC-4.0` (non-commercial only!).**
4. **Size:** `~9.5K–10K` rows.
5. **Structure:** `prompt`, `messages`, `category`.
6. **Language:** English.
7. **Quality characteristics:** Very high human polish; zero synthetic template bloat.
8. **Known limitations:** Small size; non-commercial license blocks commercial redistribution.
9. **Appropriate for 42M?** **Yes for non-commercial learning/research** — verify license fit before publishing derived weights.
10. **Preprocessing needed:** Language check, `<=1024` tokens, dedup, eval-leakage check.

### 5. `HuggingFaceH4/ultrachat_200k` *(Current `v2`/`v2.2` Source — Demote)*
1. **Official source:** `HuggingFaceH4/ultrachat_200k`.
2. **Intended purpose:** Large-scale synthetic multi-turn chat SFT.
3. **License / redistribution:** `MIT`.
4. **Size:** `~207K` train / `23K` test (`~3 GB` uncompressed).
5. **Structure:** `messages` (`user`/`assistant`).
6. **Language:** English.
7. **Quality characteristics:** Fluent formatting and numbered lists.
8. **Known limitations (measured in `v2` & `v2.2`!):** Essay/marketing-heavy, frequent canned refusals (*"I'm not able to provide personal information..."*), virtually zero natural greetings, and caused **`fact_capital` rank regression (`68 → 278`)** when used as 97% of SFT.
9. **Appropriate for 42M?** **Poor as primary SFT source** — demote or drop.
10. **Preprocessing needed:** If ever sampled, filter to short `<=500`-token dialogues without refusal boilerplate.

### 6. `yahma/alpaca-cleaned` *(Currently Used — Demote to Small Supplement)*
1. **Official source:** `yahma/alpaca-cleaned`.
2. **Intended purpose:** Single-turn instruction tuning (cleaned Stanford Alpaca).
3. **License / redistribution:** `CC-BY-4.0`.
4. **Size:** `51,760` rows (`44.3 MB`).
5. **Structure:** `instruction`, `input`, `output`.
6. **Language:** English (7 rows flagged non-ASCII/foreign in our audit).
7. **Quality characteristics:** Concise (`P50 = 154` toks), crisp QA style (`4.5/5` relevance).
8. **Known limitations (measured!):** **`0%` multi-turn**, `11%` wrong/unsupported (e.g., contradictory logic puzzles), `10%` synthetic artefacts (`**AI:**` inside fiction), `10%` malformed/truncated.
9. **Appropriate for 42M?** **Only as a small (≤15%) filtered supplement**, never 38%+.
10. **Preprocessing needed:** Remove logic puzzles/AI boilerplate/truncations, strict semantic eval decontamination.

### 7. `teknium/OpenHermes-2.5` *(Currently Used via `smoltalk` — Replace or Filter Hard)*
1. **Official source:** `teknium/OpenHermes-2.5` (subset included in `smoltalk`).
2. **Intended purpose:** Broad synthetic instruction/CoT SFT for 7B+ models.
3. **License / redistribution:** **No single formal blanket license** (aggregates mixed upstream licenses).
4. **Size:** `~1M` rows total (`100K` in `smoltalk`).
5. **Structure:** `messages` (often includes `role: "system"`).
6. **Language:** Mostly English, **with `1.10%` non-English contamination in our audit** (Chinese, Korean, Russian, Arabic→Japanese, Hindi→Telugu, Persian).
7. **Quality characteristics:** Diverse domains and explanations.
8. **Known limitations (measured!):** `14%` factual/logic errors (e.g. `['c','a','r'] → 'tacar'`), `29%` synthetic/CoT benchmark wrappers, `6%` broken when `role: "system"` is dropped, `17%` too complex for `42M`.
9. **Appropriate for 42M?** **Weak due to noise, license ambiguity, and 7B-level CoT tasks.** Prefer `smol-smoltalk` + `oasst2`!
10. **Preprocessing needed:** Full language ID, preserve/filter system-dependent rows, remove benchmark CoT wrappers, verify answers.

### 8. `Open-Orca/SlimOrca` *(FLAN-Style Alternative)*
1. **Official source:** `Open-Orca/SlimOrca`.
2. **Intended purpose:** Deduplicated, GPT-4-filtered FLAN reasoning/QA SFT.
3. **License / redistribution:** `MIT`.
4. **Size:** `~500K` rows.
5. **Structure:** ShareGPT-style conversations with `system`/`human`/`gpt`.
6. **Language:** Primarily English.
7. **Quality characteristics:** Cleaner than unfiltered FLAN; clean license.
8. **Known limitations:** Still heavily skewed toward long academic CoT & benchmark tasks — too verbose for a `42M` conversational assistant.
9. **Appropriate for 42M?** **Only small, short, direct-answer slices** (not primary chat).
10. **Preprocessing needed:** Convert roles, keep short `<=400`-tok non-CoT explanations, language ID, dedup.

### 9. Verified Math & Code (`openai/gsm8k`, `mbpp`)
- **`openai/gsm8k`** (`MIT`, `7,473` train): **verified** numeric answers, but multi-step word problems are **best placed in `v3` pretraining/annealing** (not dominating `42M` chat SFT, where they increase verbosity and hallucinations — matching SmolLM2's decision to strip advanced math from `smol-smoltalk`).
- **`mbpp`** (`CC-BY-4.0`, `974` tasks / `427` sanitized): **unit-test-verified** beginner Python functions — ideal as a small, verified coding slice (`<=2%` of SFT).

### 10. Pretraining & Preference Datasets *(DO NOT Mix Into SFT)*
- **`FineWeb-Edu`** (`ODC-By 1.0`, `1.3T–5.4T` toks): **Pretraining** backbone for `v3` (replaces raw `fineweb` majority!).
- **`Cosmopedia v2`** (`Apache 2.0`, `25B` toks): **Pretraining / WSD annealing** only (`prompt` column is `~1,700`-char scraped web text, not a chat prompt!).
- **`UltraFeedback`** (`MIT`) & **`HelpSteer2`** (`CC-BY-4.0`): **Preference / DPO / Reward scoring** — keep separate from SFT; optionally use **after** SFT passes the conversational quality gate.

---

## 3. Clear Recommendation Summary
- **Promote / Add:** `HuggingFaceTB/smol-smoltalk` (primary backbone), `OpenAssistant/oasst2` (`lang == "en"`, `rank == 0` trees for genuine human multi-turn dialogue), `everyday-conversations` (filtered + opener-diversified), `mbpp` (verified short Python).
- **Keep Only as Small Filtered Supplements:** `yahma/alpaca-cleaned`, `smol-constraints` (`1–3` rules, unfilled slots & echoes removed).
- **Demote / Remove:** `openhermes-100k` (noise + non-English + license ambiguity), `ultrachat_200k` (essay/refusal drift + factual forgetting), raw full `smol-magpie-ultra` math/logic proofs (25% error rate).
- **Defer Until Schema Ready:** `smoltalk/apigen-80k` (needs `<|system|>` role + tool-call/result serialization).
