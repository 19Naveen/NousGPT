# Saved Models

Checkpoints are grouped by model family:

```text
models/
├── bigram/       # v0 baseline
├── v1/           # NousGPT v1 – v1.6
├── v2/           # NousGPT v2 – v2.3 checkpoints
└── checkpoints/  # Resumable training state (gitignored)
```

`src/training/checkpoint.py` maps a `--version` label to its family folder, so
`python scripts/chat.py --version v1.6 --prompt "ROMEO:"` loads
`models/v1/nousgpt_v1.6.pt`. An explicit `--checkpoint <path>` overrides this.

## Checkpoints

| Model | File | Size | Notes |
| :--- | :--- | ---: | :--- |
| `v0` | `bigram/bigram_model.pth` | 19 KB | Bigram baseline on Shakespeare |
| `v1` | `v1/nousgpt_v1.pt` | 608 KB | First Transformer, char tokenizer |
| `v1.1` | `v1/nousgpt_v1.1.pt` | 2.8 MB | Byte-level BPE, longer context |
| `v1.2` | `v1/nousgpt_v1.2.pt` | 9.2 MB | Wider `n_embd=128` |
| `v1.3` | `v1/nousgpt_v1.3.pt` | 9.2 MB | RMSNorm |
| `v1.4` | `v1/nousgpt_v1.4.pt` | 9.2 MB | SwiGLU feed-forward |
| `v1.5` | `v1/nousgpt_v1.5.pt` | 9.1 MB | RoPE |
| `v1.6` | `v1/nousgpt_v1.6.pt` | 43 MB | Scaled up + SDPA + mixed data |
| `v2` | `v2/nousgpt_v2.pt` | 65 MB | `V=8,192` HF BPE, weight tying, `T=512`, `AMP fp16`, 2-stage SFT |
| `v2.1` | `v2/nousgpt_v2.1.pt` | 65 MB | Packed QKV, `T=1024`, `635M` unique toks, `<\|user\|>`-aligned SFT |
| `v2.2` | `v2/nousgpt_v2.2.pt` | 89 MB | `12L / 41.95M`, 5-source shards (`60%` raw FineWeb), old UltraChat SFT (superseded by `v2.3`) |
| `v2.3` | `v2/nousgpt_v2.3.pt` | 99 MB | `15L / 47.46M` GQA + QK-Norm, `2.52B` clean tokens, hybrid chat SFT |
| `v2.3.3` | `v2/nousgpt_v2.3.3.pt` | 99 MB | `v2.3` base extended to `4K` context, then `@` tool SFT |

Only the released checkpoint of each version is in git. Two files needed for retraining stay local and gitignored: `nousgpt_v2.3_base.pt` (pretrained base) and `nousgpt_v2.3_4k_abf.pt` (4K base for tool SFT).

See [`docs/CHANGELOG.md`](../docs/CHANGELOG.md) for version history and scores.
