from dataclasses import dataclass
from pathlib import Path

import torch

MODELS_DIR = Path("models")


@dataclass
class Config:
    version: str = "v2"
    batch_size: int = 16         # micro-batch; 16 * 2 * 512 = 16,384 toks/step (~7 GB VRAM on T4)
    grad_accum: int = 2
    block_size: int = 512
    n_embd: int = 512            # head_size = 512 / 8 = 64 (standard LLM head size)
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.1
    learning_rate: float = 5e-4  # Stage-1 pretrain LR (Stage-2 SFT uses 1e-4 -> 1e-5)
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05   # Learning rate schedule
    min_lr_ratio: float = 0.10
    grad_clip: float = 1.0       # Gradient clipping
    train_steps: int = 20000     # 327.7M tokens seen (~11.2 tok/param)
    eval_batches: int = 20
    seed: int = 42
    eval_seed: int = 456
    tokenizer_type: str = "hf_bpe"
    bpe_vocab_size: int = 8192
    bpe_train_chars: int = 0     # 0 = train on all text (fast in Rust tokenizers)
    lm_head_bias: bool = False
    tie_weights: bool = True     # Share token_embedding_table & lm_head weights
    use_amp: bool = True         # fp16 mixed precision on CUDA
    data_source: str = "cosmopedia"  # Stage 1 CLI: --dataset cosmopedia ultrachat --weights 0.45 0.55
    data_path: Path = Path("data/input.txt")
    stream_rows: int = 50_000    # ~475M chars / ~114M tokens (~3.8 / ~2.8 epochs at 20k steps)
    checkpoint_dir: Path = MODELS_DIR / "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
