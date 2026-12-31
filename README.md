<div align="center">

# NousGPT

![NousGPT](docs/banner.svg)

**Building a GPT-style language model from scratch — documenting every piece from the ground up.**

[Architecture](#architecture) · [Capabilities](#capabilities) · [Structure](#project-structure) · [Quick Start](#quick-start) · [Changelog](docs/CHANGELOG.md) · [Docs](#docs)

</div>

---

## Architecture

`NousGPT v2.2` uses a **12-layer Pre-RMSNorm Transformer decoder** (~41.95M params) with packed RoPE multi-head attention, SwiGLU feed-forward blocks, GPT-2 scaled residual init, and weight-tied embeddings for causal next-token prediction.

```mermaid
flowchart TB
    Input["Input Token IDs  (B, T)"] --> TokEmb["Token Embedding"]

    subgraph Block["Transformer Block  × n_layer"]
        direction TB
        LN1["RMSNorm"] --> MHA["Causal Multi-Head Attention (RoPE + SDPA)"]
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
- **Causal Multi-Head Attention** — Packed QKV projection (`bias=False`) + 4D PyTorch `F.scaled_dot_product_attention(..., is_causal=True)` with RoPE on Q/K and `bias=False` output projection.
- **Feed-Forward Network** — Position-wise SwiGLU gated MLP (`SiLU(w_gate · x) ⊙ w_val(x) → w_out`, hidden dim `int(2·4·n_embd/3)`). Residual output projections (`proj`, `w_out`) use GPT-2 depth scaling (`0.02 / √(2·n_layer)`).
- **Pre-Norm Residuals** — Built-in `nn.RMSNorm` precedes each attention and MLP sublayer, keeping direct gradient paths through every block.
- **Output Head** — Final `nn.RMSNorm` followed by a weight-tied linear projection (`lm_head.weight = token_embedding_table.weight`) to `vocab_size` logits.

## Capabilities

- **Tokenization & Data** — Supports character-level, educational pure-Python byte-level BPE, and fast Rust-backed `hf_bpe` (HuggingFace `tokenizers`) with special chat/stop tokens (`<|user|>`, `<|assistant|>`, `<|end|>`). `v2.2` uses `scripts/prepare_data.py` for offline 5-source English preprocessing (`fineweb 60%`, `fineweb_edu 20%`, `wikipedia 10%`, `cosmopedia 5%`, `gutenberg 5%`): cross-source exact deduplication, deterministic per-source held-out validation splits, train-only `V=8,192` tokenizer training, `uint16` memmap binary shards, and SHA-256 `manifest.json` integrity verification. Also keeps live streaming (`HF_SOURCES`, `FILE_SOURCES`) for smaller runs.
- **2-Stage Training & Evaluation** — Decay/no-decay `AdamW(fused=True, betas=(0.9, 0.95), weight_decay=0.1)` with **BF16 AMP** (automatic FP16 + `GradScaler` fallback), **WSD** (warmup-stable-decay) or cosine LR schedule, gradient clipping, gradient accumulation (`--grad-accum`), wall-clock time budget (`--max-minutes`), live `tok/s` / GNorm / peak VRAM logging, per-source validation loss & perplexity, and **Stage-2 Chat SFT** (`scripts/sft.py`) with `<|user|>`-aligned starts, casual greeting mix, and assistant-only loss masking (`ignore_index=-100`).
- **Causal Verification** — Automated test before saving ensures future tokens never alter earlier predictions.
- **Checkpointing** — Atomic resumable backups (`--save-every` / `--resume`) plus `.pt` snapshots storing weights (optional `fp16`), embedded tokenizer JSON/merges, dimensions, resolved training recipe, full provenance (dataset IDs, SHA-256 hashes, normalized runtime mix ratios, seeds, tokens seen, git commit), and scheduler state, alongside a JSON config snapshot in `models/checkpoints/`.
- **Fixed Evaluation Suite** — `scripts/eval.py` evaluates checkpoints against a hashed, tokenizer-agnostic suite (`eval/fixed_suite_v1.jsonl`) reporting separate `lm` and `assistant_only` tracks using `bits/byte` (BPB) and `bits/char` (BPC) instead of blending incompatible objectives.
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
│   ├── prepare_data.py        # Stage-1 5-source dedup, tokenizer & shard builder
│   ├── train.py               # Stage-1 pretraining entry point
│   ├── prepare_sft.py         # Stage-2 hybrid SFT dataset builder, cleaner & verified packs
│   ├── sft.py                 # Stage-2 chat SFT (assistant-only loss masking)
│   ├── eval.py                # Unified evaluator (--suite fixed|conv|factual or --manifest)
│   ├── chat.py                # Interactive terminal chat & one-shot --prompt generation
│   └── remote.sh              # SSH remote launcher, sync & GPU monitor
├── eval/
│   └── fixed_suite_v1.jsonl   # Fixed unseen eval suite (lm & assistant_only tracks)
├── tests/
│   ├── test_kv_cache.py       # Cached vs. full forward pass check
│   ├── test_reproducibility_and_eval.py
│   └── test_v22_pipeline.py   # 42M params, WSD, dedup, shards, exact resume
├── data/                    # Datasets
├── models/                  # Saved weights, grouped by family (see models/README.md)
│   ├── bigram/              # v0 baseline bigram
│   ├── v1/                  # NousGPT v1 – v1.6 checkpoints
│   ├── v2/                  # NousGPT v2 base & SFT checkpoints
│   └── checkpoints/         # Resumable training state (gitignored)
├── web/                     # Static GitHub Pages site (browser chat + tokenizer)
│   ├── index.html           # Terminal-style client-side chat UI (zero backend)
│   ├── tokenizer.html       # Offline interactive tokenizer playground
│   └── model/               # Exported int8 weights (model.bin, meta.json, tokenizer.json)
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

# Stage 0: Prepare deduplicated 5-source shards + fresh V=8,192 tokenizer
.venv/bin/python scripts/prepare_data.py --out-dir data/v2.2_shards --total-tokens 850000000

# Stage 1: Pretrain v2.2 base (12L / 41.95M, BF16 + WSD, 25,600 steps = 838.86M tokens)
.venv/bin/python scripts/train.py --version v2.2 --manifest data/v2.2_shards/manifest.json --max-minutes 175 --save-every-minutes 5 --eval-every 1000 --log-every 100 --resume

# Preserve base weights before SFT
mv models/v2/nousgpt_v2.2.pt models/v2/nousgpt_v2.2_base.pt

# Stage 2: Assistant-only Chat SFT on UltraChat (80k rows, 5,000 steps, saves ~93 MB fp16)
.venv/bin/python scripts/sft.py --base models/v2/nousgpt_v2.2_base.pt --out models/v2/nousgpt_v2.2.pt --rows 80000 --steps 5000 --save-every 500 --resume

# Evaluate on the fixed suite (outputs BPB/BPC separately for lm and assistant_only tracks)
.venv/bin/python scripts/eval.py models/v2/nousgpt_v2.1.pt models/v2/nousgpt_v2.2.pt

# Or evaluate on the held-out 5-source shards
.venv/bin/python scripts/eval.py models/v2/nousgpt_v2.1.pt models/v2/nousgpt_v2.2_base.pt models/v2/nousgpt_v2.2.pt --manifest data/v2.2_shards/manifest.json

# Chat in the terminal
.venv/bin/python scripts/chat.py --version v2.2

# Generate text from any saved version
.venv/bin/python scripts/chat.py --version v2.2 --prompt "<|user|>\nExplain gravity.\n<|assistant|>\n" --tokens 200
```

## Docs

- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — Scoreboards & per-version change notes
- [`web/index.html`](web/index.html) — Browser terminal chat running quantized `int8` NousGPT locally (serve with `python3 -m http.server -d web 8000`)
- [`web/tokenizer.html`](web/tokenizer.html) — Offline interactive tokenizer playground (`v2.1` / `v2.2` / `v2.3`)
- [`scripts/export_web.py`](scripts/export_web.py) — Export any `v2.x` checkpoint (MHA or GQA + QK-Norm) to `web/model/` for GitHub Pages
- [`docs/notebooks/`](docs/notebooks/) — Study notebooks and step-by-step lessons
- [`docs/guide/`](docs/guide/) — Written study guides
