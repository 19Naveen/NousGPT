from pathlib import Path
import torch
import torch.nn as nn

from ..modeling.architectures import NousGPT, build_model


def model_family(version: str) -> str:
    """Return the family folder for a version label (e.g. 'v1.6' -> 'v1', 'v2_base' -> 'v2')."""
    return version.split("_", 1)[0].split(".")[0]


def checkpoint_path(version: str, models_dir: Path = Path("models")) -> Path:
    """Return the saved checkpoint path for a version."""
    return models_dir / model_family(version) / f"nousgpt_{version}.pt"


def save_checkpoint(
    path: Path,
    model: nn.Module,
    dataset,
    cfg,
    steps: int,
    val_loss: float,
    fp16: bool = False,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = (
        {k: v.half().cpu() for k, v in model.state_dict().items()}
        if fp16
        else model.state_dict()
    )
    payload = {
        "weights": weights,
        "tokenizer_type": dataset.tokenizer_type,
        "vocab_size": dataset.vocab_size,
        "architecture": model.__class__.__name__,
        "dimensions": [cfg.block_size, cfg.n_embd, cfg.n_head, cfg.n_layer],
        "dropout": cfg.dropout,
        "lm_head_bias": model.lm_head.bias is not None,
        "tie_weights": getattr(cfg, "tie_weights", False),
        "steps": steps,
        "val_loss": val_loss,
        "training_recipe": {
            "optimizer": "AdamW",
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "scheduler": "linear_warmup_cosine",
            "warmup_ratio": cfg.warmup_ratio,
            "min_lr_ratio": cfg.min_lr_ratio,
            "grad_clip": cfg.grad_clip,
            "amp": "fp16" if getattr(cfg, "use_amp", False) else "fp32",
        },
    }
    if dataset.tokenizer_type == "hf_bpe":
        payload["tokenizer_json"] = dataset.tokenizer.to_json()
    elif dataset.tokenizer_type == "bpe":
        payload["merges"] = dataset.tokenizer.export_merges()
    else:
        payload["chars"] = dataset.chars
    torch.save(payload, path)
    return path


def load_checkpoint(path: Path, device: str):
    saved = torch.load(path, map_location=device, weights_only=True)
    arch = saved["architecture"]
    if arch != NousGPT.__name__:
        raise ValueError(
            f"Unsupported checkpoint architecture {arch!r}. "
            "src/ only supports the final NousGPT model; "
            "the incremental checkpoints remain in docs/notebooks/."
        )

    block_size, n_embd, n_head, n_layer = saved["dimensions"]
    tokenizer_type = saved.get("tokenizer_type", "char")
    if tokenizer_type in ("bpe", "hf_bpe"):
        vocab_size = saved["vocab_size"]
    else:
        vocab_size = len(saved["chars"])

    class _Cfg:
        pass

    cfg = _Cfg()
    cfg.block_size = block_size
    cfg.n_embd = n_embd
    cfg.n_head = n_head
    cfg.n_layer = n_layer
    cfg.dropout = saved.get("dropout", 0.1)
    cfg.lm_head_bias = saved.get("lm_head_bias", "lm_head.bias" in saved["weights"])
    cfg.tie_weights = saved.get("tie_weights", False)

    model = build_model(vocab_size, cfg).to(device)
    weights = {k: v for k, v in saved["weights"].items() if not k.endswith(".tril")}
    model.load_state_dict(weights)
    model.eval()
    return model, saved


def save_resume_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    elapsed: float,
) -> Path:
    """Save resumable training state atomically (safe if interrupted mid-write)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "weights": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "elapsed": elapsed,
        },
        tmp_path,
    )
    tmp_path.replace(path)
    return path


def load_resume_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: str,
) -> tuple[int, float]:
    """Restore model, optimizer, scheduler state and return (step, elapsed)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["weights"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return int(ckpt["step"]), float(ckpt.get("elapsed", 0.0))
