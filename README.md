<div align="center">

# NousGPT

![NousGPT](docs/banner.svg)

**Building a GPT-style language model from scratch — documenting every piece from the ground up.**

[Architecture](#architecture) · [Capabilities](#capabilities) · [Structure](#project-structure) · [Quick Start](#quick-start) · [Changelog](docs/CHANGELOG.md) · [Docs](#docs)

</div>

---

## Architecture

`NousGPT v1.2` uses a **Pre-LN Transformer decoder** for causal next-token prediction.

```mermaid
flowchart TB
    Input["Input Token IDs  (B, T)"] --> TokEmb["Token Embedding"]
    Pos["Positions  (0 … T−1)"] --> PosEmb["Position Embedding"]
    TokEmb --> AddEmb(("+"))
    PosEmb --> AddEmb

    subgraph Block["Transformer Block  × n_layer"]
        direction TB
        LN1["LayerNorm"] --> MHA["Causal Multi-Head Attention"]
        MHA --> Add1(("+"))
        Add1 --> LN2["LayerNorm"]
        LN2 --> FFN["Feed-Forward MLP  (4×, ReLU)"]
        FFN --> Drop["Dropout"]
        Drop --> Add2(("+"))
    end

    AddEmb --> LN1
    AddEmb -. residual .-> Add1
    Add1 -. residual .-> Add2
    Add2 --> LNF["Final LayerNorm"]
    LNF --> Head["Linear LM Head"]
    Head --> Output["Logits  (B, T, vocab_size)"]

    classDef io fill:#0d1117,stroke:#58a6ff,color:#e6edf3,stroke-width:1.5px;
    classDef layer fill:#161b22,stroke:#30363d,color:#e6edf3;
    classDef op fill:#1f6feb,stroke:#58a6ff,color:#ffffff;
    class Input,Pos,Output io;
    class TokEmb,PosEmb,LN1,MHA,LN2,FFN,Drop,LNF,Head layer;
    class AddEmb,Add1,Add2 op;
```

- **Embeddings** — Token embeddings and learned positional embeddings are summed into the residual stream.
- **Causal Multi-Head Attention** — Parallel Q/K/V heads with scaled dot-product attention, lower-triangular causal masking, output projection, and dropout.
- **Feed-Forward Network** — Two-layer position-wise MLP expanding `n_embd` by `4×` with ReLU activation and dropout.
- **Pre-LN Residuals** — LayerNorm precedes each attention and MLP sublayer, keeping direct gradient paths through every block.
- **Output Head** — Final LayerNorm followed by a linear projection to `vocab_size` logits.

## Capabilities

- **Tokenization & Data** — Supports both character-level and byte-level BPE tokenizers, URL-backed files (`FILE_SOURCES`) and streamed HuggingFace datasets (`HF_SOURCES`), two-part BPE caching under `data/cache/`, and a 90/10 train/validation split.
- **Training & Evaluation** — `AdamW` optimization with cross-entropy loss and validation perplexity tracking.
- **Causal Verification** — Automated test before saving ensures future tokens never alter earlier predictions.
- **Checkpointing** — `.pt` snapshots storing weights, vocabulary, and model dimensions with reload verification.
- **Text Generation** — Autoregressive sampling from any prompt and saved checkpoint.

## Project Structure

```text
NousGPT/
├── configs/
│   └── default.py           # Hyperparameters, paths, and runtime config
├── src/
│   ├── preprocessing/
│   │   ├── sources.py       # FILE_SOURCES & HF_SOURCES loaders
│   │   ├── bpe.py           # Byte-level BPE tokenizer
│   │   └── dataset.py       # Caching, tokenization, and batching
│   ├── modeling/
│   │   ├── layers.py        # Attention, feed-forward, and Transformer blocks
│   │   └── architectures.py # Language model architectures
│   ├── training/
│   │   ├── evaluator.py     # Validation loss and causal invariance tests
│   │   └── checkpoint.py    # Checkpoint saving and loading
│   └── inference/
│       └── generator.py     # Autoregressive text generation
├── scripts/
│   ├── train.py             # Training entry point
│   └── generate.py          # Text generation from saved checkpoints
├── data/                    # Datasets
├── models/                  # Saved weights and checkpoints
├── docs/
│   ├── guide/               # Written study guides
│   ├── notebooks/           # Study notebooks and lessons
│   ├── CHANGELOG.md         # Version history, scores, and sample outputs
│   └── banner.svg           # README banner
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train the current model (v1.2)
python scripts/train.py --tokenizer bpe --dataset shakespeare --version v1.2 --steps 1000

# Generate text from the latest version
python scripts/generate.py --version v1.2 --prompt "ROMEO:" --tokens 200
```

## Docs

- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — Version history, scores (`bits/char`), and sample outputs
- [`docs/notebooks/`](docs/notebooks/) — Study notebooks and step-by-step lessons
- [`docs/guide/`](docs/guide/) — Written study guides
