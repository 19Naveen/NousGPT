from dataclasses import dataclass
from pathlib import Path

import torch

MODELS_DIR = Path("models")


@dataclass
class Config:
    version: str = "v2.3"
    batch_size: int = 8          # micro-batch; 8 * 4 * 1024 = 32,768 tokens/step
    grad_accum: int = 4
    block_size: int = 1024
    n_embd: int = 512            # head_size = 512 / 8 = 64 (standard LLM head size)
    n_head: int = 8
    n_kv_head: int = 4           # GQA group_size=2 (50% smaller KV cache)
    qk_norm: bool = True         # Per-head RMSNorm on Q and K before RoPE (Qwen3/Gemma2)
    rope_base: float = 10000.0   # RoPE theta base (increase e.g. 50000.0 for 4K+ ABF extension)
    n_layer: int = 15            # ~47.46M params (GQA + QK-Norm + weight-tied, V=8192)
    dropout: float = 0.0         # modern single-pass pretrain standard (Llama/SmolLM/Qwen)
    learning_rate: float = 6e-4  # Stage-1 peak LR
    weight_decay: float = 0.1    # Applied to 2D+ tensors only (0.0 on 1D norms/biases)
    betas: tuple[float, float] = (0.9, 0.95)
    lr_schedule: str = "wsd"     # 'wsd' (warmup-stable-decay) or 'cosine'
    warmup_ratio: float = 0.05   # Learning rate schedule
    decay_ratio: float = 0.20    # WSD final decay fraction of train_steps
    min_lr_ratio: float = 0.10
    grad_clip: float = 1.0       # Gradient clipping
    train_steps: int = 76_800    # v2.3 target: 76,800 * 32,768 = 2.52B tokens
    max_minutes: float = 480.0   # Hard wall-clock limit (0 to disable)
    save_every_minutes: float = 5.0  # Time-based atomic resume checkpoint interval
    eval_batches: int = 20       # Eval batches per source
    seed: int = 42
    eval_seed: int = 456
    tokenizer_type: str = "hf_bpe"
    bpe_vocab_size: int = 8192
    bpe_train_chars: int = 0     # capped per-source in HFBPEDataset / prepare_data.py
    lm_head_bias: bool = False
    tie_weights: bool = True     # Share token_embedding_table & lm_head weights
    use_amp: bool = True
    precision: str = "bf16"      # 'bf16' (auto-falls back to fp16 if CUDA lacks BF16), 'fp16', or 'fp32'
    data_source: str = "fineweb_edu+wikipedia+cosmopedia+python_code+finemath"
    data_weights: tuple[float, ...] = (0.50, 0.20, 0.15, 0.10, 0.05)
    manifest_path: Path | None = None  # Offline sharded manifest from scripts/data/prepare_data.py
    data_path: Path = Path("data/input.txt")
    stream_rows: int = 100_000
    checkpoint_dir: Path = MODELS_DIR / "checkpoints"
    sample_prompts: tuple[str, ...] = (
        "The history of",
        "In physics, energy is",
        "def binary_search(items, target):",
        "Once upon a time, in a quiet harbor town,",
    )
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    