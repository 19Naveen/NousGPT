<div align="center">

# NousGPT

![NousGPT](docs/banner.svg)

**Building a GPT-style language model from scratch — documenting every piece from the ground up.**

[Architecture](#architecture) · [Capabilities](#capabilities) · [Structure](#project-structure) · [Quick Start](#quick-start) · [Changelog](docs/CHANGELOG.md) · [Docs](#docs)

</div>

---

## Architecture

`NousGPT v2.3` is a **15-layer Pre-RMSNorm Transformer decoder** (47.46M params) with grouped-query attention (8 query heads, 4 key/value heads), QK-Norm, RoPE, SwiGLU feed-forward blocks, and weight-tied embeddings.

| Version | Context | What it does |
| :--- | ---: | :--- |
| `v2.3` | 1,024 | Chat model, trained from scratch on 2.52B tokens |
| `v2.3.3` | 4,096 | Same model with longer context and `@` tool calling. Weaker than `v2.3` on facts |

```mermaid
flowchart TB
    Input["Input Token IDs  (B, T)"] --> TokEmb["Token Embedding"]

    subgraph Block["Transformer Block  × n_layer"]
        direction TB
        LN1["RMSNorm"] --> MHA["Causal Grouped-Query Attention (QK-Norm + RoPE + SDPA)"]
        MHA --> Add1(("+"))
        Add1 --> LN2["RMSNorm"]
        LN2 --> FFN["SwiGLU Feed-Forward"]
        FFN --> Drop["Dropout"]
        Drop --> Add2(("+"))
    end

    Pos["Positions  (0 … T−1)"] -. RoPE .-> MHA
    TokEmb --> LN1
    TokEmb -. residual .-> Add1
    Add1 -. residual .-> Add2
    Add2 --> LNF["Final RMSNorm"]
    LNF --> Head["Weight-Tied LM Head"]
    Head --> Output["Logits  (B, T, vocab_size)"]

    classDef io fill:#0d1117,stroke:#58a6ff,color:#e6edf3,stroke-width:1.5px;
    classDef layer fill:#161b22,stroke:#30363d,color:#e6edf3;
    classDef op fill:#1f6feb,stroke:#58a6ff,color:#ffffff;
    class Input,Pos,Output io;
    class TokEmb,LN1,MHA,LN2,FFN,Drop,LNF,Head layer;
    class Add1,Add2 op;
```

- **Embeddings** — Token embeddings enter the residual stream directly (`std=0.02` init); position is encoded with RoPE instead of a learned position table.
- **Causal Grouped-Query Attention** — Packed QKV projection (`bias=False`) with 4 key/value heads shared by 8 query heads, which halves the KV cache. Q and K are RMS-normalized per head, then rotated with RoPE (`rope_base=10,000`, or `50,000` for the 4K context).
- **Feed-Forward Network** — Position-wise SwiGLU gated MLP (`SiLU(w_gate · x) ⊙ w_val(x) → w_out`, hidden dim `int(2·4·n_embd/3)`). Residual output projections (`proj`, `w_out`) use GPT-2 depth scaling (`0.02 / √(2·n_layer)`).
- **Pre-Norm Residuals** — Built-in `nn.RMSNorm` precedes each attention and MLP sublayer, keeping direct gradient paths through every block.
- **Output Head** — Final `nn.RMSNorm` followed by a weight-tied linear projection (`lm_head.weight = token_embedding_table.weight`) to `vocab_size` logits.

## Capabilities

- **Tokenization & Data** — Supports character-level, educational pure-Python byte-level BPE, and fast Rust-backed `hf_bpe` (HuggingFace `tokenizers`) with special chat/stop tokens (`<|user|>`, `<|assistant|>`, `<|end|>`). `v2.3` uses `scripts/data/prepare_data.py` to build an offline 5-source corpus (`fineweb_edu 50%`, `wikipedia 20%`, `cosmopedia 15%`, `python_code 10%`, `finemath 5%`): cross-source exact deduplication, per-source held-out splits, a train-only `V=8,192` tokenizer, `uint16` memmap shards, and a SHA-256 `manifest.json`. Also keeps live streaming (`HF_SOURCES`, `FILE_SOURCES`) for smaller runs.
- **2-Stage Training & Evaluation** — Decay/no-decay `AdamW(fused=True, betas=(0.9, 0.95), weight_decay=0.1)` with **BF16 AMP** (automatic FP16 + `GradScaler` fallback), **WSD** (warmup-stable-decay) or cosine LR schedule, gradient clipping, gradient accumulation (`--grad-accum`), wall-clock time budget (`--max-minutes`), live `tok/s` / GNorm / peak VRAM logging, per-source validation loss & perplexity, and **Stage-2 Chat SFT** (`scripts/sft.py`) with category-weighted sampling and assistant-only loss masking (`ignore_index=-100`).
- **Causal Verification** — Automated test before saving ensures future tokens never alter earlier predictions.
- **Checkpointing** — Atomic resumable backups (`--save-every` / `--resume`) plus `.pt` snapshots storing weights (optional `fp16`), embedded tokenizer JSON/merges, dimensions, resolved training recipe, full provenance (dataset IDs, SHA-256 hashes, normalized runtime mix ratios, seeds, tokens seen, git commit), and scheduler state, alongside a JSON config snapshot in `models/checkpoints/`.
- **Tool Calling (`v2.3.3`)** — The model writes one-line calls such as `@calc 48392*91734`, `@mem.save city: Chennai`, `@task.add`, `@time`, and `@search`. The Python functions in `tools/` run them and return an `[ok]` or `[err]` line for the model to answer from. Format: [`docs/TOOL_CONTRACTS.md`](docs/TOOL_CONTRACTS.md).
- **Runs in the Browser** — `web/` is a static site. The int8 model runs in JavaScript and `tools/*.py` runs in Pyodide, so there is no server.
- **Evaluation Suites** — `scripts/eval.py` has `conv` (104 chats + 16 probes), `factual`, and `fixed` suites. The fixed suite scores checkpoints against a hashed, tokenizer-agnostic suite (`eval/fixed_suite_v1.jsonl`) reporting separate `lm` and `assistant_only` tracks using `bits/byte` (BPB) and `bits/char` (BPC) instead of blending incompatible objectives.
- **Text Generation** — Autoregressive sampling from any prompt and saved checkpoint.
- **KV Cache** — Each token's keys/values are computed once and reused, across chat turns too. When the context fills up, the newest half is kept and re-evaluated.
- **Terminal Chat** — `llama-cli`-style chat with streaming, repetition penalty (`--rep-penalty`, default `1.15`, ignoring special tokens), `/regen`, `/clear`, speed stats, and automatic `<|user|> / <|assistant|> / <|end|>` handling for `v2.x` (keeps legacy `"\n\n"` mode for `v1.x`).

## Project Structure

```text
NousGPT/
├── configs/
│   └── default.py           # Hyperparameters, paths, and runtime config
├── src/
│   ├── preprocessing/
│   │   ├── sources.py         # FILE_SOURCES & HF_SOURCES loaders + cleaning/chat format
│   │   ├── bpe.py             # Educational pure-Python byte-level BPE
│   │   ├── hf_bpe.py          # Fast Rust-backed byte-level BPE (tokenizers)
│   │   ├── dataset.py         # Per-source caching, mixing, and batching
│   │   └── sharded_dataset.py # Offline dedup, uint16 memmap shards, SHA-256 manifest
│   ├── modeling/
│   │   ├── layers.py          # Attention, feed-forward, and Transformer blocks
│   │   └── architectures.py   # Language model architectures
│   ├── training/
│   │   ├── evaluator.py       # Per-source validation loss/PPL and causal test
│   │   ├── eval_suite.py      # Fixed suite & manifest eval (BPB/BPC by track)
│   │   ├── optimizer.py       # Decay/no-decay fused AdamW builder
│   │   ├── schedulers.py      # WSD / cosine LR schedulers & BF16/FP16 resolver
│   │   └── checkpoint.py      # Final & atomic resumable checkpoint I/O (RNG + provenance)
│   └── inference/
│       └── generator.py       # KV-cached session and text generation
├── scripts/
│   ├── train.py               # Stage 1: pretraining and context extension
│   ├── sft.py                 # Stage 2: chat and tool SFT
│   ├── eval.py                # Evaluator (--suite fixed|conv|factual or --manifest)
│   ├── chat.py                # Terminal chat (--tools enables the @ tool loop)
│   ├── export_web.py          # Export a checkpoint to int8 for web/
│   ├── remote.sh              # Slurm remote launcher, sync & GPU monitor
│   └── data/                  # Dataset builders
│       ├── prepare_data.py          # Pretraining corpus, tokenizer & shards
│       ├── prepare_sft.py           # Hybrid chat SFT dataset
│       ├── build_hand_dataset.py    # Hand-written tool chats with real tool results
│       ├── mix_tool_sft.py          # Tool chats + hybrid chat mix
│       └── validate_tool_dataset.py # Checks rows against docs/TOOL_CONTRACTS.md
├── tools/                   # Calculator, time, memory/tasks, web search (stdlib only)
├── eval/                    # Eval suites and saved reports
├── tests/                   # python -m unittest discover -s tests
├── data/                    # Datasets
├── models/                  # Saved weights, grouped by family (see models/README.md)
│   ├── bigram/              # v0 baseline bigram
│   ├── v1/                  # NousGPT v1 – v1.6 checkpoints
│   ├── v2/                  # NousGPT v2 base & SFT checkpoints
│   └── checkpoints/         # Resumable training state (gitignored)
├── web/                     # Static GitHub Pages site (browser chat + tokenizer)
│   ├── index.html           # Terminal-style chat UI, model engine, and Pyodide tools
│   ├── tokenizer.html       # Offline interactive tokenizer playground
│   ├── tools -> ../tools    # Symlink, so the site runs the same Python files
│   └── model/               # Exported int8 weights per version + models.json registry
├── docs/
│   ├── guide/               # Written study guides
│   ├── notebooks/           # Study notebooks and lessons
│   ├── CHANGELOG.md         # Scoreboards & per-version change notes
│   └── banner.svg           # README banner
├── pyproject.toml
├── uv.lock
└── README.md
```

## Quick Start

```bash
# Install dependencies (or, without uv: pip install -e .)
uv sync

# Chat in the terminal
.venv/bin/python scripts/chat.py --version v2.3

# Chat with the tool model
.venv/bin/python scripts/chat.py --version v2.3.3 --tools --temp 0 --rep-penalty 1.1

# One-shot generation
.venv/bin/python scripts/chat.py --version v2.3 --prompt "<|user|>\nExplain gravity.\n<|assistant|>\n" --tokens 200

# Run the tests
.venv/bin/python -m unittest discover -s tests
```

### Train it yourself

```bash
# 1. Corpus, tokenizer, and shards
.venv/bin/python scripts/data/prepare_data.py --out-dir data/v2.3_shards --total-tokens 3400000000

# 2. Pretrain (76,800 steps, 2.52B tokens), then keep the base weights
.venv/bin/python scripts/train.py --version v2.3 --manifest data/v2.3_shards/manifest.json --resume
mv models/v2/nousgpt_v2.3.pt models/v2/nousgpt_v2.3_base.pt

# 3. Chat SFT -> v2.3
.venv/bin/python scripts/sft.py --base models/v2/nousgpt_v2.3_base.pt --out models/v2/nousgpt_v2.3.pt \
  --train-jsonl data/sft_v2_hybrid/train.jsonl --val-jsonl data/sft_v2_hybrid/val.jsonl --steps 1250 --save-fp16

# 4. Score it
.venv/bin/python scripts/eval.py models/v2/nousgpt_v2.3.pt --suite conv
```

The `v2.3.3` tool SFT runs on a free Kaggle T4: [`06_nousgpt_v2.3.3_tool_sft_kaggle.ipynb`](docs/notebooks/06_nousgpt_v2.3.3_tool_sft_kaggle.ipynb).

### Run or host the web app

```bash
python3 -m http.server -d web 8000   # then open http://localhost:8000
```

Pushing to `master` deploys `web/` through [`.github/workflows/pages.yml`](.github/workflows/pages.yml) (set **Settings → Pages → Source** to **GitHub Actions** once). Web search needs your own [Tavily](https://tavily.com) key, entered with `/key`.

**Privacy:** chats, memories, and tasks stay in your browser. Search queries and your key go to Tavily, and Pyodide is downloaded from the jsDelivr CDN. `/memory` shows what is stored and `/forget` deletes it.

## Docs

- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — Scoreboards & per-version change notes
- [`docs/TOOL_CONTRACTS.md`](docs/TOOL_CONTRACTS.md) — Tool call format and dataset schema
- [`web/tokenizer.html`](web/tokenizer.html) — Interactive tokenizer playground
- [`docs/notebooks/`](docs/notebooks/) — Study notebooks and step-by-step lessons
- [`docs/guide/`](docs/guide/) — Written study guides
