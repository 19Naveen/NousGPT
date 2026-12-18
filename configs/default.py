from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Config:
    version: str = "v1"
    batch_size: int = 10
    block_size: int = 30
    n_embd: int = 32
    n_head: int = 4
    n_layer: int = 8
    dropout: float = 0.1
    learning_rate: float = 1e-3
    train_steps: int = 1000
    eval_batches: int = 10
    seed: int = 42
    eval_seed: int = 456
    data_path: Path = Path("data/input.txt")
    checkpoint_dir: Path = Path("models/checkpoints")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
