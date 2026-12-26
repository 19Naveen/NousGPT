from dataclasses import dataclass
from pathlib import Path

import torch

MODELS_DIR = Path("models")


@dataclass
class Config:
    version: str = "v2.1"
    batch_size: int = 8          # micro-batch; 8 * 2 * 1024 = 16,384 tokens/step
    grad_accum: int = 2
    block_size: int = 1024       # 2x longer context than v2 (512 -> 1024)
    n_embd: int = 512            # head_size = 512 / 8 = 64 (standard LLM head size)
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.0         # modern single-pass pretrain standard (Llama/SmolLM/Qwen)
    learning_rate: float = 6e-4  # Stage-1 pretrain LR matching v2.1 Kaggle run (Stage-2 SFT uses 1e-4 -> 1e-5)
    weight_decay: float = 0.1    # Applied to 2D+ tensors only (0.0 on 1D norms/biases)
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_ratio: float = 0.05   # Learning rate schedule
    min_lr_ratio: float = 0.10
    grad_clip: float = 1.0       # Gradient clipping
    train_steps: int = 20000     # 327.7M tokens seen (~11.2 tok/param) at eff_batch=16,384
    eval_batches: int = 20
    seed: int = 42
    eval_seed: int = 456
    tokenizer_type: str = "hf_bpe"
    bpe_vocab_size: int = 8192
    bpe_train_chars: int = 0     # capped per-source in HFBPEDataset (<=10M chars/source)
    lm_head_bias: bool = False
    tie_weights: bool = True     # Share token_embedding_table & lm_head weights
    use_amp: bool = True         # fp16 mixed precision on CUDA
    data_source: str = "fineweb+cosmopedia+ultrachat"
    data_weights: tuple[float, ...] = (0.40, 0.20, 0.40)  # Matches v2.1 Kaggle checkpoint
    data_path: Path = Path("data/input.txt")
    stream_rows: int = 100_000   # fresh non-repeating data mix
    checkpoint_dir: Path = MODELS_DIR / "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    