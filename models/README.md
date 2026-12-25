# Saved Models

Checkpoints are grouped by model family:

```text
models/
├── bigram/       # v0 baseline
├── v1/           # NousGPT v1 – v1.6
├── v2/           # NousGPT v2 base + SFT (in progress)
└── checkpoints/  # Resumable training state (gitignored)
```

`src/training/checkpoint.py` maps a `--version` label to its family folder, so
`python scripts/generate.py --version v1.6 --prompt "ROMEO:"` loads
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
| `v1.6` | `v1/nousgpt_v1.6.pt` | 43 MB | Scaled up + SDPA + mixed data; latest released |

See [`docs/CHANGELOG.md`](../docs/CHANGELOG.md) for version history and scores.
