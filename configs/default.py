from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Config:
    version: str = "v1.2"
    batch_size: int = 64
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 8
    dropout: float = 0.1
    learning_rate: float = 1e-3
    train_steps: int = 10000
    eval_batches: int = 20
    seed: int = 42
    eval_seed: int = 456
    tokenizer_type: str = "bpe"
    bpe_vocab_size: int = 1024
    bpe_train_chars: int = 200_000
    lm_head_bias: bool = False
    data_source: str = "shakespeare"
    data_path: Path = Path("data/input.txt")
    stream_rows: int = 200
    checkpoint_dir: Path = Path("models/checkpoints")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
