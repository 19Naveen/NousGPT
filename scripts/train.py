"""Train NousGPT (Stage-1 pretraining)."""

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
from src.preprocessing import FILE_SOURCES, HF_SOURCES, ShardedTextDataset, load_dataset
from src.training import (
    build_lr_scheduler,
    build_optimizer,
    build_provenance,
    causal_test,
    load_checkpoint,
    load_resume_checkpoint,
    model_family,
    resolve_precision,
    save_checkpoint,
    save_resume_checkpoint,
    save_run_config,
    validation_loss,
    validation_loss_by_source,
)


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Config,
) -> torch.optim.lr_scheduler.LambdaLR:
    return build_lr_scheduler(
        optimizer,
        total_steps=cfg.train_steps,
        schedule=getattr(cfg, "lr_schedule", "wsd"),
        warmup_ratio=cfg.warmup_ratio,
        decay_ratio=getattr(cfg, "decay_ratio", 0.20),
        min_lr_ratio=cfg.min_lr_ratio,
    )


def _format_per_source_val(val_report: dict) -> str:
    parts = [
        f"{name}={stats['val_loss']:.3f} (PPL {stats['ppl']:.2f})"
        for name, stats in val_report["per_source"].items()
    ]
    overall = val_report["overall"]
    return f"overall={overall['val_loss']:.3f} (PPL {overall['ppl']:.2f}) | " + ", ".join(parts)


def _peak_vram_str(device: str) -> str:
    if device != "cuda":
        return "n/a"
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    return f"{peak_gb:.2f}GB"


def _sample_fixed_prompts(model, dataset, cfg: Config, prompts: tuple[str, ...]) -> None:
    print("\nFixed prompt samples:")
    for p in prompts:
        if dataset.tokenizer_type == "char":
            safe_p = "".join(c for c in p if c in dataset.stoi) or dataset.chars[0]
        else:
            safe_p = p
        out = generate(
            model,
            safe_p,
            dataset.encode,
            dataset.decode,
            cfg.block_size,
            cfg.device,
            count=80,
        )
        preview = out.replace("\n", "\\n")
        print(f"  [{safe_p!r}] -> {preview}")


def train_one(
    dataset,
    val_batches,
    cfg: Config,
    prompt: str,
    use_default_out_dir: bool = True,
    save_every: int = 1000,
    save_every_minutes: float = 0.0,
    max_minutes: float = 0.0,
    eval_every: int = 0,
    log_every: int = 0,
    resume: bool = False,
    val_batches_by_source: dict | None = None,
    save_fp16: bool = False,
    init_from: Path | None = None,
) -> tuple[int, float, float, int]:
    print(f"\n=== Training NousGPT ({cfg.version} | {dataset.tokenizer_type}) ===")

    torch.manual_seed(cfg.seed)
    model = build_model(dataset.vocab_size, cfg).to(cfg.device)
    if init_from is not None:
        _, saved_init = load_checkpoint(init_from, cfg.device)
        init_vocab = int(saved_init["vocab_size"])
        init_dims = saved_init["dimensions"]
        if init_vocab != dataset.vocab_size:
            raise ValueError(f"init_from vocab_size={init_vocab} != dataset vocab_size={dataset.vocab_size}")
        if list(init_dims[1:]) != [cfg.n_embd, cfg.n_head, cfg.n_layer]:
            raise ValueError(f"init_from dims={init_dims} incompatible with C={cfg.n_embd}, H={cfg.n_head}, L={cfg.n_layer}")
        model.load_state_dict(saved_init["weights"], strict=True)
        print(f"Initialized weights from {init_from} (orig T={init_dims[0]} -> new T={cfg.block_size})")
    params = sum(p.numel() for p in model.parameters())

    precision_req = cfg.precision if cfg.use_amp else "fp32"
    use_amp, amp_dtype, use_scaler, precision_label = resolve_precision(
        precision_req, cfg.device
    )
    optimizer = build_optimizer(
        model,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
        device=cfg.device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scheduler = get_lr_scheduler(optimizer, cfg)

    resume_path = cfg.checkpoint_dir / f"nousgpt_{cfg.version}_resume.pt"
    config_out_path = cfg.checkpoint_dir / f"nousgpt_{cfg.version}_config.json"
    grad_accum = max(1, getattr(cfg, "grad_accum", 1))
    eff_toks_per_step = cfg.batch_size * grad_accum * cfg.block_size
    total_tokens_planned = cfg.train_steps * eff_toks_per_step
    source_weights = dict(zip(getattr(dataset, "source_names", []), getattr(dataset, "weights", [])))

    runtime_provenance = build_provenance(
        dataset,
        cfg,
        steps=cfg.train_steps,
        tokens_seen=total_tokens_planned,
        seed=cfg.seed,
        eval_seed=cfg.eval_seed,
        stage="pretrain",
        extra={
            "precision": precision_label,
            "scheduler": cfg.lr_schedule,
            "decay_ratio": cfg.decay_ratio,
            "max_minutes": max_minutes,
            "params": params,
            "rope_base": float(getattr(cfg, "rope_base", 10000.0)),
            "init_from": str(init_from) if init_from is not None else None,
        },
    )
    if hasattr(dataset, "manifest_sha256"):
        runtime_provenance["manifest_sha256"] = dataset.manifest_sha256

    print("Runtime config:")
    print(
        f"  version={cfg.version} | params={params:,} | device={cfg.device} "
        f"| precision={precision_label} | tie_weights={cfg.tie_weights}"
    )
    print(
        f"  dims: T={cfg.block_size}, C={cfg.n_embd}, H={cfg.n_head}, H_kv={getattr(cfg, 'n_kv_head', cfg.n_head)}, qk_norm={getattr(cfg, 'qk_norm', False)}, "
        f"L={cfg.n_layer}, dropout={cfg.dropout}"
    )
    print(
        f"  optimizer: AdamW(lr={cfg.learning_rate}, weight_decay={cfg.weight_decay}, "
        f"betas={cfg.betas}, grad_clip={cfg.grad_clip})"
    )
    if cfg.lr_schedule == "wsd":
        warmup_s = int(cfg.train_steps * cfg.warmup_ratio)
        decay_s = int(cfg.train_steps * cfg.decay_ratio)
        stable_s = cfg.train_steps - warmup_s - decay_s
        print(
            f"  scheduler: WSD(warmup={warmup_s}, stable={stable_s}, decay={decay_s}, "
            f"min_lr={cfg.learning_rate * cfg.min_lr_ratio})"
        )
    else:
        print(
            f"  scheduler: cosine(warmup={int(cfg.train_steps * cfg.warmup_ratio)}, "
            f"min_lr={cfg.learning_rate * cfg.min_lr_ratio})"
        )
    print(f"  seeds: train_seed={cfg.seed}, eval_seed={cfg.eval_seed}")
    print(
        f"  batch: {cfg.batch_size} x {grad_accum} accum = {eff_toks_per_step:,} tokens/step "
        f"| target={cfg.train_steps:,} steps ({total_tokens_planned:,} tokens)"
    )
    if max_minutes > 0:
        print(f"  wall-clock limit: {max_minutes:.1f} min")
    if save_every > 0 or save_every_minutes > 0:
        print(
            f"  resume ckpt: {resume_path} "
            f"(every {save_every} steps"
            + (f" / {save_every_minutes:.1f} min)" if save_every_minutes > 0 else ")")
        )
    if runtime_provenance["mix_weights"]:
        mix_str = ", ".join(
            f"{k}={v:.4f}" for k, v in runtime_provenance["mix_weights"].items()
        )
        print(f"  mix_weights (normalized runtime): {mix_str}")
    for ds_meta in runtime_provenance["datasets"]:
        h = ds_meta["sha256"][:12] if ds_meta.get("sha256") else "sharded"
        print(
            f"  dataset[{ds_meta['name']}]: id={ds_meta.get('identifier')} "
            f"subset={ds_meta.get('subset')} split={ds_meta.get('split')} "
            f"tok={ds_meta.get('tokens', 0):,} cpt={ds_meta.get('chars_per_tok', 0):.3f} sha={h}"
        )

    save_run_config(
        config_out_path,
        {
            "status": "running",
            "config": asdict(cfg),
            "precision_resolved": precision_label,
            "provenance": runtime_provenance,
        },
    )
    print(f"Saved runtime config snapshot: {config_out_path}")

    start_step = 0
    elapsed_prev = 0.0
    if resume and resume_path.exists():
        start_step, elapsed_prev = load_resume_checkpoint(
            resume_path, model, optimizer, scheduler, cfg.device, scaler=scaler, restore_rng=True
        )
        print(f"Resumed from {resume_path} at step {start_step}/{cfg.train_steps} (elapsed={elapsed_prev:.1f}s)")

    if cfg.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def run_val() -> tuple[float, dict | None]:
        if val_batches_by_source:
            rep = validation_loss_by_source(
                model,
                val_batches_by_source,
                dataset.vocab_size,
                source_weights=source_weights,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            return float(rep["overall"]["val_loss"]), rep
        loss_v = validation_loss(
            model, val_batches, dataset.vocab_size, use_amp=use_amp, amp_dtype=amp_dtype
        )
        return loss_v, None

    # Run initial validation without disturbing restored training RNG state.
    saved_rng = torch.get_rng_state()
    saved_cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(cfg.eval_seed)
        before, before_rep = run_val()
    finally:
        torch.set_rng_state(saved_rng)
        if saved_cuda_rng is not None:
            torch.cuda.set_rng_state_all(saved_cuda_rng)
    if before_rep:
        print(f"Initial val: {_format_per_source_val(before_rep)}")
    else:
        print(f"Initial val loss: {before:.3f}")

    # Only seed training when starting fresh; resumed runs keep their exact restored RNG state.
    if start_step == 0:
        torch.manual_seed(cfg.seed)

    model.train()
    if cfg.device == "cuda":
        torch.cuda.synchronize()
    session_start = time.perf_counter()
    last_ckpt_time = session_start
    last_log_time = session_start
    last_log_step = start_step
    completed_steps = start_step
    stopped_early_reason = None

    log_every = log_every if log_every > 0 else max(1, cfg.train_steps // 20)
    max_seconds = max_minutes * 60.0 if max_minutes > 0 else 0.0
    save_interval_sec = save_every_minutes * 60.0 if save_every_minutes > 0 else 0.0

    for step in range(start_step, cfg.train_steps):
        optimizer.zero_grad(set_to_none=True)
        loss_val = 0.0

        for _ in range(grad_accum):
            xb, yb = dataset.get_batch("train")
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.reshape(-1, dataset.vocab_size), yb.reshape(-1)
                )
            loss_val += loss.item() / grad_accum
            if use_scaler:
                scaler.scale(loss / grad_accum).backward()
            else:
                (loss / grad_accum).backward()

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=cfg.grad_clip
        )
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()

        step_num = step + 1
        completed_steps = step_num
        now = time.perf_counter()
        elapsed_total = elapsed_prev + (now - session_start)

        if step == start_step or step_num % log_every == 0 or step_num == cfg.train_steps:
            dt = max(1e-6, now - last_log_time)
            d_steps = max(1, step_num - last_log_step) if step > start_step else 1
            tok_s = (d_steps * eff_toks_per_step) / dt
            avg_step_s = elapsed_total / max(1, step_num)
            eta_min = (avg_step_s * (cfg.train_steps - step_num)) / 60.0
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"Step {step_num:5d}/{cfg.train_steps} | "
                f"Loss: {loss_val:.3f} | "
                f"LR: {current_lr:.7f} | "
                f"GNorm: {grad_norm.item():.3f} | "
                f"{tok_s:,.0f} tok/s | "
                f"VRAM: {_peak_vram_str(cfg.device)} | "
                f"Elapsed: {elapsed_total/60:.1f}m ETA: {eta_min:.1f}m"
            )
            last_log_time = now
            last_log_step = step_num

        if eval_every > 0 and step_num % eval_every == 0 and step_num < cfg.train_steps:
            _, mid_rep = run_val()
            model.train()
            if mid_rep:
                print(f"  [Eval @ {step_num}] {_format_per_source_val(mid_rep)}")

        time_due = save_interval_sec > 0 and (now - last_ckpt_time) >= save_interval_sec
        step_due = save_every > 0 and step_num % save_every == 0
        if (step_due or time_due) and step_num < cfg.train_steps:
            save_resume_checkpoint(
                resume_path,
                model,
                optimizer,
                scheduler,
                step_num,
                elapsed_total,
                tokens_seen=step_num * eff_toks_per_step,
                seeds={"train_seed": cfg.seed, "eval_seed": cfg.eval_seed},
                provenance=runtime_provenance,
                scaler=scaler,
                config=asdict(cfg),
            )
            last_ckpt_time = now
            print(f"  Saved resume checkpoint at step {step_num} -> {resume_path}")

        if max_seconds > 0 and elapsed_total >= max_seconds and step_num < cfg.train_steps:
            stopped_early_reason = f"wall-clock limit ({max_minutes:.1f} min) reached"
            save_resume_checkpoint(
                resume_path,
                model,
                optimizer,
                scheduler,
                step_num,
                elapsed_total,
                tokens_seen=step_num * eff_toks_per_step,
                seeds={"train_seed": cfg.seed, "eval_seed": cfg.eval_seed},
                provenance=runtime_provenance,
                scaler=scaler,
                config=asdict(cfg),
            )
            print(f"  Stopping cleanly: {stopped_early_reason}. Resume saved -> {resume_path}")
            break

    if cfg.device == "cuda":
        torch.cuda.synchronize()
    elapsed = elapsed_prev + (time.perf_counter() - session_start)

    after, after_rep = run_val()
    tokens_seen = completed_steps * eff_toks_per_step
    avg_tok_s = tokens_seen / max(1e-6, elapsed)
    print(f"Parameters: {params:,}")
    if after_rep:
        print(f"Final val: {_format_per_source_val(after_rep)}")
    print(
        f"Validation loss: {before:.3f} -> {after:.3f} | PPL: {math.exp(after):.2f} "
        f"| Steps: {completed_steps}/{cfg.train_steps} | Tokens: {tokens_seen:,} "
        f"| Avg: {avg_tok_s:,.0f} tok/s | Peak VRAM: {_peak_vram_str(cfg.device)} "
        f"| Time: {elapsed:.2f}s"
    )

    xb_val, _ = (
        val_batches_by_source[next(iter(val_batches_by_source))][0]
        if val_batches_by_source
        else dataset.get_batch("val")
    )
    causal_test(model, xb_val, dataset.vocab_size)
    print("Causal test passed")

    ckpt_dir = (
        MODELS_DIR / model_family(cfg.version)
        if use_default_out_dir
        else cfg.checkpoint_dir
    )
    ckpt_path = ckpt_dir / f"nousgpt_{cfg.version}.pt"
    extra = {
        "elapsed_sec": elapsed,
        "val_loss_before": before,
        "avg_tokens_per_sec": avg_tok_s,
        "precision": precision_label,
        "scheduler": cfg.lr_schedule,
        "stopped_early": stopped_early_reason,
    }
    if after_rep:
        extra["per_source_val"] = after_rep["per_source"]
    if cfg.device == "cuda":
        extra["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 4)

    save_checkpoint(
        ckpt_path,
        model,
        dataset,
        cfg,
        completed_steps,
        after,
        fp16=save_fp16,
        scheduler=scheduler,
        tokens_seen=tokens_seen,
        seed=cfg.seed,
        eval_seed=cfg.eval_seed,
        extra_provenance=extra,
        save_config_path=config_out_path,
    )
    loaded, saved = load_checkpoint(ckpt_path, cfg.device)
    if dataset.tokenizer_type == "hf_bpe":
        assert saved["tokenizer_json"] == dataset.tokenizer.to_json()
    elif dataset.tokenizer_type == "bpe":
        assert saved["merges"] == dataset.tokenizer.export_merges()
    else:
        assert saved["chars"] == dataset.chars
    if not save_fp16:
        with torch.no_grad():
            torch.testing.assert_close(model(xb_val), loaded(xb_val))
    print(f"Saved and reload verified: {ckpt_path}")

    prompts = cfg.sample_prompts if dataset.tokenizer_type in ("bpe", "hf_bpe") else (prompt,)
    _sample_fixed_prompts(model, dataset, cfg, prompts)

    return params, after, elapsed, completed_steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NousGPT.")
    parser.add_argument("--version", type=str, default=None, help="Version label (e.g. v2.2).")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to offline sharded manifest.json created by scripts/data/prepare_data.py.",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["char", "bpe", "hf_bpe"],
        default=None,
        help="Tokenizer type for non-manifest runs.",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=[*FILE_SOURCES.keys(), *HF_SOURCES.keys()],
        default=None,
        help="One or more data sources to mix (used when --manifest is omitted).",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional mixing weights matching --dataset or manifest sources.",
    )
    parser.add_argument("--vocab-size", type=int, default=None, help="Target BPE vocabulary size.")
    parser.add_argument("--rows", type=int, default=None, help="Rows to stream per HF dataset.")
    parser.add_argument("--steps", type=int, default=None, help="Override training steps.")
    parser.add_argument("--lr", type=float, default=None, help="Override peak learning rate.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--block-size", type=int, default=None, help="Override context length (e.g. 4096 or 8192 for CPT).")
    parser.add_argument("--rope-base", type=float, default=None, help="Override RoPE theta base (e.g. 50000.0 for ABF context extension).")
    parser.add_argument("--init-from", type=Path, default=None, help="Initialize weights from a pretrained checkpoint (allows RoPE context extension).")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay.")
    parser.add_argument(
        "--scheduler",
        choices=["wsd", "cosine"],
        default=None,
        help="LR schedule ('wsd' or 'cosine').",
    )
    parser.add_argument("--warmup-ratio", type=float, default=None, help="Warmup fraction.")
    parser.add_argument("--decay-ratio", type=float, default=None, help="WSD decay fraction.")
    parser.add_argument("--min-lr-ratio", type=float, default=None, help="Minimum LR fraction.")
    parser.add_argument(
        "--precision",
        choices=["bf16", "fp16", "fp32"],
        default=None,
        help="Compute precision (bf16 auto-falls back to fp16 on GPUs lacking BF16).",
    )
    parser.add_argument("--max-minutes", type=float, default=None, help="Hard wall-clock limit in minutes (0 to disable).")
    parser.add_argument("--save-every", type=int, default=1000, help="Step interval for resume checkpoint (0 to disable).")
    parser.add_argument("--save-every-minutes", type=float, default=None, help="Time interval (min) for resume checkpoint.")
    parser.add_argument("--eval-every", type=int, default=0, help="Periodic per-source eval step interval (0 to disable).")
    parser.add_argument("--log-every", type=int, default=0, help="Print training log every N steps (0 for ~20 logs total).")
    parser.add_argument("--save-fp16", action="store_true", help="Save final checkpoint weights in fp16.")
    parser.add_argument("--no-verify-hashes", action="store_true", help="Skip shard SHA-256 verification on startup.")
    parser.add_argument("--seed", type=int, default=None, help="Override training random seed.")
    parser.add_argument("--eval-seed", type=int, default=None, help="Override eval random seed.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/cuda).")
    parser.add_argument("--data", type=Path, default=None, help="Path to local text file source.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoint output directory.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest resume checkpoint if present.")
    args = parser.parse_args()

    cfg = Config()
    if args.version is not None:
        cfg.version = args.version
    if args.tokenizer is not None:
        cfg.tokenizer_type = args.tokenizer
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
    if args.block_size is not None:
        cfg.block_size = args.block_size
    if args.rope_base is not None:
        cfg.rope_base = args.rope_base
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.scheduler is not None:
        cfg.lr_schedule = args.scheduler
    if args.warmup_ratio is not None:
        cfg.warmup_ratio = args.warmup_ratio
    if args.decay_ratio is not None:
        cfg.decay_ratio = args.decay_ratio
    if args.min_lr_ratio is not None:
        cfg.min_lr_ratio = args.min_lr_ratio
    if args.precision is not None:
        cfg.precision = args.precision
        cfg.use_amp = args.precision != "fp32"
    if args.max_minutes is not None:
        cfg.max_minutes = args.max_minutes
    if args.save_every_minutes is not None:
        cfg.save_every_minutes = args.save_every_minutes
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
    if args.manifest is not None:
        cfg.manifest_path = args.manifest

    torch.manual_seed(cfg.seed)
    if cfg.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Device:", cfg.device)

    val_batches_by_source = None
    if cfg.manifest_path is not None:
        dataset = ShardedTextDataset(
            cfg.manifest_path,
            block_size=cfg.block_size,
            batch_size=cfg.batch_size,
            device=cfg.device,
            weights_override=args.weights,
            verify_hashes=not args.no_verify_hashes,
        )
        cfg.data_source = "+".join(dataset.source_names)
        val_batches_by_source = dataset.get_val_batches_by_source(
            cfg.eval_batches, cfg.eval_seed
        )
        val_batches = [b for bs in val_batches_by_source.values() for b in bs]
        mix_info = ", ".join(
            f"{name}={w:.2f}" for name, w in zip(dataset.source_names, dataset.weights)
        )
        print(
            f"Loaded manifest {cfg.manifest_path} ({mix_info}) | vocab_size={dataset.vocab_size} "
            f"| train_tokens={dataset.train_data_len:,} | val_tokens={dataset.val_data_len:,}"
        )
        prompt = cfg.sample_prompts[0]
    else:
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
            prompt = "ROMEO:" if sources == ["shakespeare"] else cfg.sample_prompts[0]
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
        save_every_minutes=cfg.save_every_minutes,
        max_minutes=cfg.max_minutes,
        eval_every=args.eval_every,
        log_every=args.log_every,
        resume=args.resume,
        val_batches_by_source=val_batches_by_source,
        save_fp16=args.save_fp16,
        init_from=args.init_from,
    )


if __name__ == "__main__":
    main()
