<div align="center">

# NousGPT

![NousGPT](docs/banner.svg)

**Building a GPT-style language model from scratch — documenting every piece from the ground up.**

[Architecture](#architecture) · [Capabilities](#capabilities) · [Structure](#project-structure) · [Quick Start](#quick-start) · [Changelog](docs/CHANGELOG.md) · [Docs](#docs)

</div>

---

## Architecture

`NousGPT v2.1` uses a **Pre-RMSNorm Transformer decoder** with packed RoPE multi-head attention, SwiGLU feed-forward blocks, GPT-2 scaled residual init, and weight-tied embeddings for causal next-token prediction.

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

- **Tokenization & Data** — Supports character-level, educational pure-Python byte-level BPE, and fast Rust-backed `hf_bpe` (HuggingFace `tokenizers`) with special chat/stop tokens (`<|user|>`, `<|assistant|>`, `<|end|>`). Streams HuggingFace datasets (`HF_SOURCES`: `fineweb`, `cosmopedia`, `ultrachat`) and URL-backed files (`FILE_SOURCES`) with `<|end|>` document boundaries, weighted multi-dataset mixing (`--dataset`, `--weights`), per-source 90/10 splits, and chunked low-RAM caching under `data/cache/`.
- **2-Stage Training & Evaluation** — Decay/no-decay `AdamW(fused=True, betas=(0.9, 0.95), weight_decay=0.1)` with `AMP fp16` + `GradScaler`, linear warmup + cosine LR decay, gradient clipping, gradient accumulation (`--grad-accum`), validation perplexity tracking, and **Stage-2 Chat SFT** (`scripts/sft.py`) with `<|user|>`-aligned starts, casual greeting mix, and assistant-only loss masking (`ignore_index=-100`).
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
│   │   ├── sources.py       # FILE_SOURCES & HF_SOURCES loaders + chat formatting
│   │   ├── bpe.py           # Educational pure-Python byte-level BPE
│   │   ├── hf_bpe.py        # Fast Rust-backed byte-level BPE (tokenizers)
│   │   └── dataset.py       # Per-source caching, mixing, and batching
│   ├── modeling/
│   │   ├── layers.py        # Attention, feed-forward, and Transformer blocks
│   │   └── architectures.py # Language model architectures
│   ├── training/
│   │   ├── evaluator.py     # Validation loss and causal invariance tests
│   │   ├── eval_suite.py    # Fixed tokenizer-agnostic eval suite (BPB/BPC by track)
│   │   ├── optimizer.py     # Decay/no-decay fused AdamW builder
│   │   └── checkpoint.py    # Final & atomic resumable checkpoint I/O + provenance
│   └── inference/
│       └── generator.py     # KV-cached session and text generation
├── scripts/
│   ├── train.py             # Stage-1 pretraining entry point
│   ├── sft.py               # Stage-2 chat SFT (assistant-only loss masking)
│   ├── eval.py              # Fixed suite evaluation CLI
│   ├── generate.py          # Text generation from saved checkpoints
│   └── chat.py              # Interactive terminal chat
├── eval/
│   └── fixed_suite_v1.jsonl # Fixed unseen eval suite (lm & assistant_only tracks)
├── tests/
│   └── test_kv_cache.py     # Cached vs. full forward pass check
├── data/                    # Datasets
├── models/                  # Saved weights, grouped by family (see models/README.md)
│   ├── bigram/              # v0 baseline bigram
│   ├── v1/                  # NousGPT v1 – v1.6 checkpoints
│   ├── v2/                  # NousGPT v2 base & SFT checkpoints
│   └── checkpoints/         # Resumable training state (gitignored)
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

# Stage 1: Pretrain v2.1 base (FineWeb-Edu + Cosmopedia + UltraChat, T=1024)
python scripts/train.py --version v2.1_base --dataset fineweb cosmopedia ultrachat --weights 0.40 0.20 0.40 --rows 100000 --steps 20000 --batch-size 8 --grad-accum 2 --resume

# Stage 2: Chat SFT on UltraChat (<|user|>-aligned + casual greetings, saves fp16)
python scripts/sft.py --base models/v2/nousgpt_v2.1_base.pt --out models/v2/nousgpt_v2.1.pt --rows 80000 --steps 2500 --resume

# Evaluate on the fixed suite (outputs BPB/BPC separately for lm and assistant_only tracks)
uv run python scripts/eval.py models/v2/nousgpt_v2.1.pt --out eval/v2.1_report.json

# Chat in the terminal
uv run python scripts/chat.py --version v2.1

# Generate text from any saved version
uv run python scripts/generate.py --version v2.1 --prompt "<|user|>\nExplain gravity.\n<|assistant|>\n" --tokens 200
```

## Docs

- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — Scoreboards & per-version change notes
- [`docs/notebooks/`](docs/notebooks/) — Study notebooks and step-by-step lessons
- [`docs/guide/`](docs/guide/) — Written study guides
