from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Config:
    version: str = "v1.6"
    batch_size: int = 64
    block_size: int = 256
    n_embd: int = 256
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.1
    learning_rate: float = 6e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05   # Learning rate schedule
    min_lr_ratio: float = 0.10
    grad_clip: float = 1.0       # Gradient clipping
    train_steps: int = 10000
    eval_batches: int = 20
    seed: int = 42
    eval_seed: int = 456
    tokenizer_type: str = "bpe"
    bpe_vocab_size: int = 1024
    bpe_train_chars: int = 200_000
    lm_head_bias: bool = False
    data_source: str = "cosmopedia"
    data_path: Path = Path("data/input.txt")
    stream_rows: int = 12_000
    checkpoint_dir: Path = Path("models/checkpoints")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
