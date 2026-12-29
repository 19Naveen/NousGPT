"""Learning-rate schedules for NousGPT (WSD and warmup+cosine)."""

import math
import torch


def resolve_precision(requested: str, device: str) -> tuple[bool, torch.dtype, bool, str]:
    """Return (use_amp, amp_dtype, use_scaler, label) with CUDA BF16 -> FP16 fallback."""
    req = requested.lower()
    if req not in ("bf16", "fp16", "fp32"):
        raise ValueError(f"Unsupported precision {requested!r} (expected bf16/fp16/fp32)")
    if device != "cuda" or req == "fp32":
        return False, torch.float32, False, "fp32"
    if req == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False, "bf16"
        return True, torch.float16, True, "fp16 (bf16 fallback)"
    return True, torch.float16, True, "fp16"


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    schedule: str = "wsd",
    warmup_ratio: float = 0.05,
    decay_ratio: float = 0.20,
    min_lr_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build either a WSD (warmup-stable-decay) or warmup-cosine LambdaLR scheduler."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    mode = schedule.lower()
    if mode not in ("wsd", "cosine"):
        raise ValueError(f"Unsupported schedule {schedule!r} (expected 'wsd' or 'cosine')")
    if mode == "wsd" and (not 0.0 <= decay_ratio < 1.0 or warmup_ratio + decay_ratio > 1.0):
        raise ValueError("decay_ratio must be in [0, 1) with warmup_ratio + decay_ratio <= 1.0")

    warmup_steps = int(total_steps * warmup_ratio)
    decay_steps = int(total_steps * decay_ratio) if mode == "wsd" else max(1, total_steps - warmup_steps)
    decay_start = total_steps - decay_steps if mode == "wsd" else warmup_steps

    def lr_lambda(step: int) -> float:
        # Phase 1: linear warmup
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        # Phase 2 (WSD only): flat stable plateau
        if mode == "wsd" and step < decay_start:
            return 1.0
        # Phase 3: smooth cosine decay down to min_lr_ratio
        if decay_steps <= 0:
            return 1.0
        progress = min(max((step - decay_start) / max(1, decay_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
