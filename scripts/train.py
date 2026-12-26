"""Train NousGPT."""

import argparse
from dataclasses import asdict
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from configs.default import MODELS_DIR, Config
from src.inference import generate
from src.modeling import build_model
from src.preprocessing import FILE_SOURCES, HF_SOURCES, load_dataset
from src.training import (
    build_optimizer,
    build_provenance,
    causal_test,
    load_checkpoint,
    load_resume_checkpoint,
    model_family,
    save_checkpoint,
    save_resume_checkpoint,
    save_run_config,
    validation_loss,
)


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Config,
):
    if cfg.train_steps <= 0:
        raise ValueError("train_steps must be positive")

    if not 0.0 <= cfg.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")

    if not 0.0 <= cfg.min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")

    warmup_steps = int(cfg.train_steps * cfg.warmup_ratio)

    def lr_lambda(step: int) -> float:
        # Stage 1: Linear warmup
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps

        # Stage 2: Cosine decay
        decay_steps = max(1, cfg.train_steps - warmup_steps)
        progress = (step - warmup_steps) / decay_steps
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


def train_one(
    dataset,
    val_batches,
    cfg: Config,
    prompt: str,
    use_default_out_dir: bool = True,
    save_every: int = 1000,
    resume: bool = False,
) -> tuple[int, float, float, int]:
    print(f"\n=== Training NousGPT ({cfg.version} | {dataset.tokenizer_type}) ===")

    torch.manual_seed(cfg.seed)
    model = build_model(dataset.vocab_size, cfg).to(cfg.device)
    use_amp = cfg.use_amp and cfg.device == "cuda"
    optimizer = build_optimizer(
        model,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
        device=cfg.device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    scheduler = get_lr_scheduler(optimizer, cfg)

    resume_path = cfg.checkpoint_dir / f"nousgpt_{cfg.version}_resume.pt"
    config_out_path = cfg.checkpoint_dir / f"nousgpt_{cfg.version}_config.json"
    grad_accum = max(1, getattr(cfg, "grad_accum", 1))
    eff_toks_per_step = cfg.batch_size * grad_accum * cfg.block_size
    total_tokens_planned = cfg.train_steps * eff_toks_per_step

    runtime_provenance = build_provenance(
        dataset,
        cfg,
        steps=cfg.train_steps,
        tokens_seen=total_tokens_planned,
        seed=cfg.seed,
        eval_seed=cfg.eval_seed,
        stage="pretrain",
    )
    print("Runtime config:")
    print(f"  version={cfg.version} | device={cfg.device} | amp={'fp16' if use_amp else 'fp32'} | tie_weights={cfg.tie_weights}")
    print(f"  dims: T={cfg.block_size}, C={cfg.n_embd}, H={cfg.n_head}, L={cfg.n_layer}, dropout={cfg.dropout}")
    print(f"  optimizer: AdamW(lr={cfg.learning_rate}, weight_decay={cfg.weight_decay}, betas={cfg.betas}, grad_clip={cfg.grad_clip})")
    print(f"  scheduler: linear_warmup_cosine(warmup_ratio={cfg.warmup_ratio} [{int(cfg.train_steps * cfg.warmup_ratio)} steps], min_lr_ratio={cfg.min_lr_ratio} [min_lr={cfg.learning_rate * cfg.min_lr_ratio}])")
    print(f"  seeds: train_seed={cfg.seed}, eval_seed={cfg.eval_seed}")
    print(f"  batch: {cfg.batch_size} x {grad_accum} accum = {eff_toks_per_step:,} tokens/step | planned={total_tokens_planned:,} tokens")
    if runtime_provenance["mix_weights"]:
        mix_str = ", ".join(
            f"{k}={v:.4f}" for k, v in runtime_provenance["mix_weights"].items()
        )
        print(f"  mix_weights (normalized runtime): {mix_str}")
    for ds_meta in runtime_provenance["datasets"]:
        h = ds_meta["sha256"][:12] if ds_meta.get("sha256") else "n/a"
        print(
            f"  dataset[{ds_meta['name']}]: id={ds_meta.get('identifier')} "
            f"subset={ds_meta.get('subset')} split={ds_meta.get('split')} "
            f"rows={ds_meta.get('rows')} sha256={h} tok={ds_meta.get('tokens', 0):,} "
            f"cpt={ds_meta.get('chars_per_tok', 0):.3f}"
        )
    if save_every > 0:
        print(f"Resumable checkpoint: every {save_every} steps -> {resume_path}")
    save_run_config(
        config_out_path,
        {
            "status": "running",
            "config": asdict(cfg),
            "provenance": runtime_provenance,
        },
    )
    print(f"Saved runtime config snapshot: {config_out_path}")

    start_step = 0
    elapsed_prev = 0.0
    if resume and resume_path.exists():
        start_step, elapsed_prev = load_resume_checkpoint(
            resume_path, model, optimizer, scheduler, cfg.device
        )
        print(f"Resumed from {resume_path} at step {start_step}/{cfg.train_steps}")

    torch.manual_seed(cfg.eval_seed)
    before = validation_loss(model, val_batches, dataset.vocab_size, use_amp=use_amp)

    model.train()
    if cfg.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    log_every = max(1, cfg.train_steps // 5)
    for step in range(start_step, cfg.train_steps):
        optimizer.zero_grad(set_to_none=True)
        loss_val = 0.0
        
        for _ in range(grad_accum):
            xb, yb = dataset.get_batch("train")
            # 1. Forward pass (fp16 autocast on CUDA for ~2-3x faster Tensor Cores)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.reshape(-1, dataset.vocab_size), yb.reshape(-1)
                )
            loss_val += loss.item() / grad_accum
            # 2. Backpropagation (scaled to avoid fp16 underflow, averaged over accum steps)
            scaler.scale(loss / grad_accum).backward()
        # 3. Unscale & clip gradients
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=cfg.grad_clip
        )
        # 4. Update model weights
        scaler.step(optimizer)
        scaler.update()
        # 5. Update learning rate
        scheduler.step()
        # 6. Training logs & periodic resumable checkpoint
        step_num = step + 1
        if step == start_step or step_num % log_every == 0 or step_num == cfg.train_steps:
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"Step {step_num:5d}/{cfg.train_steps} | "
                f"Loss: {loss_val:.3f} | "
                f"LR: {current_lr:.7f} | "
                f"Grad Norm: {grad_norm.item():.3f}"
            )
        if save_every > 0 and step_num % save_every == 0 and step_num < cfg.train_steps:
            elapsed_now = elapsed_prev + (time.perf_counter() - start)
            save_resume_checkpoint(
                resume_path,
                model,
                optimizer,
                scheduler,
                step_num,
                elapsed_now,
                tokens_seen=step_num * eff_toks_per_step,
                seeds={"train_seed": cfg.seed, "eval_seed": cfg.eval_seed},
                provenance=runtime_provenance,
            )
            print(f"  Saved resume checkpoint at step {step_num} -> {resume_path}")

    if cfg.device == "cuda":
        torch.cuda.synchronize()
    elapsed = elapsed_prev + (time.perf_counter() - start)

    after = validation_loss(model, val_batches, dataset.vocab_size, use_amp=use_amp)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    print(
        f"Validation loss: {before:.3f} -> {after:.3f} | PPL: {math.exp(after):.2f} | Time: {elapsed:.2f}s"
    )

    xb_val, _ = dataset.get_batch("val")
    causal_test(model, xb_val, dataset.vocab_size)
    print("Causal test passed")

    ckpt_dir = (
        MODELS_DIR / model_family(cfg.version)
        if use_default_out_dir
        else cfg.checkpoint_dir
    )
    ckpt_path = ckpt_dir / f"nousgpt_{cfg.version}.pt"
    tokens_seen = cfg.train_steps * eff_toks_per_step
    save_checkpoint(
        ckpt_path,
        model,
        dataset,
        cfg,
        cfg.train_steps,
        after,
        scheduler=scheduler,
        tokens_seen=tokens_seen,
        seed=cfg.seed,
        eval_seed=cfg.eval_seed,
        extra_provenance={"elapsed_sec": elapsed, "val_loss_before": before},
        save_config_path=config_out_path,
    )
    loaded, saved = load_checkpoint(ckpt_path, cfg.device)
    if dataset.tokenizer_type == "hf_bpe":
        assert saved["tokenizer_json"] == dataset.tokenizer.to_json()
    elif dataset.tokenizer_type == "bpe":
        assert saved["merges"] == dataset.tokenizer.export_merges()
    else:
        assert saved["chars"] == dataset.chars
    with torch.no_grad():
        torch.testing.assert_close(model(xb_val), loaded(xb_val))
    print(f"Saved and reload verified: {ckpt_path}")

    sample = generate(
        model,
        prompt,
        dataset.encode,
        dataset.decode,
        cfg.block_size,
        cfg.device,
        count=100,
    )
    print(f"\nSample:\n{sample}")

    return params, after, elapsed, cfg.train_steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NousGPT.")
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Version label for saving final model (e.g. v1, v2).",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["char", "bpe", "hf_bpe"],
        default=None,
        help="Tokenizer type ('char', educational byte-level 'bpe', or fast 'hf_bpe').",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=[*FILE_SOURCES.keys(), *HF_SOURCES.keys()],
        default=None,
        help="One or more data sources to mix (any keys in FILE_SOURCES or HF_SOURCES).",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional mixing weights matching --dataset (defaults to token-count ratio).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Target vocabulary size for BPE (default: 512).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Number of streamed rows to fetch for cosmopedia (default: 200).",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override training steps.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation micro-steps.")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=None, help="Override training random seed.")
    parser.add_argument("--eval-seed", type=int, default=None, help="Override eval random seed.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/cuda).")
    parser.add_argument("--data", type=Path, default=None, help="Path to training text file.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoint output directory.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=1000,
        help="Save resumable checkpoint every N steps (0 to disable).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest resumable checkpoint in --out-dir if present.",
    )
    args = parser.parse_args()

    cfg = Config()
    if args.version is not None:
        cfg.version = args.version
    if args.tokenizer is not None:
        cfg.tokenizer_type = args.tokenizer
    if args.dataset is not None:
        sources = args.dataset
        weights = args.weights
    else:
        sources = [s.strip() for s in cfg.data_source.split("+") if s.strip()]
        if args.weights is not None:
            weights = args.weights
        elif len(sources) == len(cfg.data_weights):
            weights = list(cfg.data_weights)
        else:
            weights = None
    cfg.data_source = "+".join(sources)
    if args.vocab_size is not None:
        cfg.bpe_vocab_size = args.vocab_size
    if args.rows is not None:
        cfg.stream_rows = args.rows
    if args.steps is not None:
        cfg.train_steps = args.steps
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.grad_accum = args.grad_accum
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.seed is not None:
        cfg.seed = args.seed
    if args.eval_seed is not None:
        cfg.eval_seed = args.eval_seed
    if args.device is not None:
        cfg.device = args.device
    if args.data is not None:
        cfg.data_path = args.data
    if args.out_dir is not None:
        cfg.checkpoint_dir = args.out_dir

    torch.manual_seed(cfg.seed)
    if cfg.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Device:", cfg.device)

    dataset = load_dataset(
        cfg.data_path,
        cfg.block_size,
        cfg.batch_size,
        cfg.device,
        tokenizer_type=cfg.tokenizer_type,
        bpe_vocab_size=cfg.bpe_vocab_size,
        bpe_train_chars=cfg.bpe_train_chars,
        source=sources,
        stream_rows=cfg.stream_rows,
        weights=weights,
    )
    mix_info = ", ".join(
        f"{name}={w:.2f}" for name, w in zip(sources, dataset.weights)
    )
    print(
        f"Loaded {cfg.data_source} ({mix_info}) | tokenizer={dataset.tokenizer_type} "
        f"| vocab_size={dataset.vocab_size} | chars={len(dataset.text):,} "
        f"| train_tokens={len(dataset.train_data):,}"
    )

    val_batches = [dataset.get_batch("val") for _ in range(cfg.eval_batches)]
    if dataset.tokenizer_type in ("bpe", "hf_bpe"):
        prompt = "ROMEO:" if sources == ["shakespeare"] else "The "
    else:
        prompt = (
            "ROMEO:" if all(c in dataset.stoi for c in "ROMEO:") else dataset.chars[0]
        )

    train_one(
        dataset,
        val_batches,
        cfg,
        prompt,
        use_default_out_dir=args.out_dir is None,
        save_every=args.save_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
