import json
import subprocess
from pathlib import Path

import torch
from torch import nn

from ..modeling.architectures import NousGPT, build_model


def _git_commit() -> str | None:
    """Return the current git short commit SHA if available."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def model_family(version: str) -> str:
    """Return the family folder for a version label (e.g. 'v1.6' -> 'v1', 'v2_base' -> 'v2')."""
    return version.split("_", 1)[0].split(".")[0]


def checkpoint_path(version: str, models_dir: Path = Path("models")) -> Path:
    """Return the saved checkpoint path for a version."""
    return models_dir / model_family(version) / f"nousgpt_{version}.pt"


def build_provenance(
    dataset,
    cfg,
    steps: int,
    tokens_seen: int | None = None,
    seed: int | None = None,
    eval_seed: int | None = None,
    stage: str = "pretrain",
    extra: dict | None = None,
) -> dict:
    """Build structured training provenance metadata from dataset + runtime config."""
    grad_accum = max(1, int(getattr(cfg, "grad_accum", 1)))
    batch_size = int(getattr(cfg, "batch_size", 1))
    eff_toks_per_step = batch_size * grad_accum * int(cfg.block_size)
    resolved_tokens_seen = (
        int(tokens_seen) if tokens_seen is not None else int(steps) * eff_toks_per_step
    )
    train_seed = seed if seed is not None else getattr(cfg, "seed", None)
    val_seed = eval_seed if eval_seed is not None else getattr(cfg, "eval_seed", None)

    source_names = getattr(dataset, "source_names", None)
    weights = getattr(dataset, "weights", None)
    mix_weights = (
        {name: float(w) for name, w in zip(source_names, weights)}
        if source_names is not None and weights is not None
        else {}
    )

    provenance = {
        "stage": stage,
        "version": getattr(cfg, "version", None),
        "git_commit": _git_commit(),
        "datasets": getattr(dataset, "source_provenance", []),
        "mix_weights": mix_weights,
        "unique_tokens": dict(getattr(dataset, "unique_tokens", {})),
        "chars_per_tok": dict(getattr(dataset, "chars_per_tok", {})),
        "tokenizer_type": dataset.tokenizer_type,
        "tokenizer_hash": getattr(dataset, "tokenizer_hash", None),
        "vocab_size": int(dataset.vocab_size),
        "seeds": {
            "train_seed": train_seed,
            "eval_seed": val_seed,
        },
        "steps": int(steps),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "block_size": int(cfg.block_size),
        "eff_toks_per_step": eff_toks_per_step,
        "tokens_seen": resolved_tokens_seen,
    }
    if extra:
        provenance.update(extra)
    return provenance


def save_run_config(path: Path, payload: dict) -> Path:
    """Persist a human-readable JSON snapshot of runtime config and provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def save_checkpoint(
    path: Path,
    model: nn.Module,
    dataset,
    cfg,
    steps: int,
    val_loss: float,
    fp16: bool = False,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    tokens_seen: int | None = None,
    seed: int | None = None,
    eval_seed: int | None = None,
    extra_provenance: dict | None = None,
    save_config_path: Path | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = (
        {k: v.half().cpu() for k, v in model.state_dict().items()}
        if fp16
        else model.state_dict()
    )
    provenance = build_provenance(
        dataset,
        cfg,
        steps=steps,
        tokens_seen=tokens_seen,
        seed=seed,
        eval_seed=eval_seed,
        stage="pretrain",
        extra=extra_provenance,
    )
    betas = list(getattr(cfg, "betas", (0.9, 0.95)))
    training_recipe = {
        "optimizer": "AdamW",
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "betas": betas,
        "scheduler": "linear_warmup_cosine",
        "warmup_ratio": cfg.warmup_ratio,
        "min_lr_ratio": cfg.min_lr_ratio,
        "grad_clip": cfg.grad_clip,
        "amp": "fp16" if getattr(cfg, "use_amp", False) else "fp32",
        "batch_size": provenance["batch_size"],
        "grad_accum": provenance["grad_accum"],
        "eff_toks_per_step": provenance["eff_toks_per_step"],
        "seed": provenance["seeds"]["train_seed"],
        "eval_seed": provenance["seeds"]["eval_seed"],
    }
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
        "tokens_seen": provenance["tokens_seen"],
        "val_loss": val_loss,
        "sources": [d["name"] for d in provenance["datasets"]],
        "mix_weights": provenance["mix_weights"],
        "unique_tokens": provenance["unique_tokens"],
        "chars_per_tok": provenance["chars_per_tok"],
        "seeds": provenance["seeds"],
        "training_recipe": training_recipe,
        "provenance": provenance,
    }
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if dataset.tokenizer_type == "hf_bpe":
        payload["tokenizer_json"] = dataset.tokenizer.to_json()
    elif dataset.tokenizer_type == "bpe":
        payload["merges"] = dataset.tokenizer.export_merges()
    else:
        payload["chars"] = dataset.chars
    torch.save(payload, path)

    if save_config_path is not None:
        snapshot = {
            "checkpoint": str(path),
            "architecture": payload["architecture"],
            "dimensions": payload["dimensions"],
            "dropout": payload["dropout"],
            "lm_head_bias": payload["lm_head_bias"],
            "tie_weights": payload["tie_weights"],
            "val_loss": val_loss,
            "training_recipe": training_recipe,
            "provenance": provenance,
        }
        if scheduler is not None:
            snapshot["scheduler_state"] = payload["scheduler_state"]
        save_run_config(save_config_path, snapshot)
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
    tokens_seen: int | None = None,
    seeds: dict | None = None,
    provenance: dict | None = None,
) -> Path:
    """Save resumable training state atomically (safe if interrupted mid-write)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "weights": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "elapsed": elapsed,
    }
    if tokens_seen is not None:
        payload["tokens_seen"] = int(tokens_seen)
    if seeds is not None:
        payload["seeds"] = seeds
    if provenance is not None:
        payload["provenance"] = provenance
    torch.save(payload, tmp_path)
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
