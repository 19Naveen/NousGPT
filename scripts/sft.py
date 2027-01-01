"""Stage-2 Supervised Fine-Tuning (SFT) on curated, conversation-split JSONL datasets."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.preprocessing import HFBPE, format_messages
from src.training import (
    build_lr_scheduler,
    build_optimizer,
    checkpoint_path,
    load_checkpoint,
    load_resume_checkpoint,
    resolve_precision,
    save_resume_checkpoint,
    save_run_config,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def build_assistant_mask(
    token_ids: torch.Tensor, user_id: int, assistant_id: int, end_id: int
) -> torch.Tensor:
    """Return bool mask: True on tokens inside an assistant reply (including <|end|>)."""
    mask = torch.zeros(len(token_ids), dtype=torch.bool)
    in_assistant = False
    for i, tid in enumerate(token_ids.tolist()):
        if tid == assistant_id:
            in_assistant = True
        elif tid == end_id:
            if in_assistant:
                mask[i] = True
            in_assistant = False
        elif tid == user_id:
            in_assistant = False
        elif in_assistant:
            mask[i] = True
    return mask


def encode_conversation_rows(
    rows: list[dict], tokenizer: HFBPE, block_size: int
) -> tuple[list[tuple[list[int], list[bool]]], dict[str, int]]:
    """Encode individual conversations (never crossing boundaries across splits!)."""
    user_id = tokenizer.token_id("<|user|>")
    assistant_id = tokenizer.token_id("<|assistant|>")
    end_id = tokenizer.token_id("<|end|>")
    if None in (user_id, assistant_id, end_id):
        raise ValueError("Base tokenizer is missing <|user|>, <|assistant|>, or <|end|>.")

    encoded: list[tuple[list[int], list[bool]]] = []
    skipped = 0
    truncated = 0
    for row in rows:
        text = format_messages(row["messages"])
        if not text:
            skipped += 1
            continue
        ids = tokenizer.encode(text)
        if len(ids) < 4:
            skipped += 1
            continue
        if len(ids) > block_size + 1:
            ids = ids[: block_size + 1]
            truncated += 1
        mask = build_assistant_mask(
            torch.tensor(ids, dtype=torch.int32), user_id, assistant_id, end_id
        ).tolist()
        if not any(mask[1:]):
            skipped += 1
            continue
        encoded.append((ids, mask))
    return encoded, {"kept": len(encoded), "skipped": skipped, "truncated": truncated}


def pack_by_category(
    rows: list[dict], tokenizer: HFBPE, block_size: int, pad_id: int
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, dict]]:
    """Pad each conversation inside its own category tensor so sequences never bleed."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row.get("category", "general")].append(row)

    packed: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    stats: dict[str, dict] = {}
    for cat, cat_rows in sorted(grouped.items()):
        encoded, s = encode_conversation_rows(cat_rows, tokenizer, block_size)
        if not encoded:
            continue
        n = len(encoded)
        # Store (N, block_size + 1) x/y slices cleanly padded with pad_id (mask=False on padding).
        ids_mat = torch.full((n, block_size + 1), pad_id, dtype=torch.int32)
        msk_mat = torch.zeros((n, block_size + 1), dtype=torch.bool)
        asst_toks = 0
        real_toks = 0
        for i, (ids, msk) in enumerate(encoded):
            L = len(ids)
            ids_mat[i, :L] = torch.tensor(ids, dtype=torch.int32)
            msk_mat[i, :L] = torch.tensor(msk, dtype=torch.bool)
            asst_toks += sum(msk[1:])
            real_toks += max(1, L - 1)
        packed[cat] = (ids_mat, msk_mat)
        stats[cat] = {
            **s,
            "assistant_token_fraction": round(asst_toks / max(1, real_toks), 4),
            "avg_tokens": round(real_toks / max(1, n), 1),
        }
    return packed, stats


def split_conversations(
    rows: list[dict], val_ratio: float = 0.05, seed: int = 456
) -> tuple[list[dict], list[dict]]:
    """Stratified conversation-level split by category (zero cross-split leakage)."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r.get("category", "general")].append(r)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for cat in sorted(by_cat):
        bucket = by_cat[cat][:]
        rng.shuffle(bucket)
        if len(bucket) < 2:
            train_rows.extend(bucket)
            continue
        n_val = max(1, min(len(bucket) // 2, int(round(len(bucket) * val_ratio))))
        val_rows.extend(bucket[:n_val])
        train_rows.extend(bucket[n_val:])
    return train_rows, val_rows


def parse_weights(spec: str | None, categories: list[str]) -> dict[str, float]:
    if not spec:
        return {c: 1.0 / len(categories) for c in categories}
    raw: dict[str, float] = {}
    for part in spec.split(","):
        k, v = part.split("=", 1)
        raw[k.strip()] = float(v.strip())
    weights = {c: raw.get(c, 0.0) for c in categories}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"Category weights sum to 0 for categories {categories}: {spec!r}")
    return {c: w / total for c, w in weights.items()}


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 Chat SFT on curated conversation JSONL.")
    parser.add_argument("--base", type=Path, default=checkpoint_path("v2.2_base"))
    parser.add_argument("--out", type=Path, default=checkpoint_path("v2.2_sft_v2"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/sft/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/sft/val.jsonl"))
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Used only if --val-jsonl is missing.")
    parser.add_argument("--category-weights", type=str, default=None, help="e.g. everyday=0.12,direct_qa=0.18,...")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--schedule", default="cosine", choices=("cosine", "wsd"))
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--decay-ratio", type=float, default=0.20)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--precision", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=456)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-fp16", action="store_true", help="Save weights as fp16 (<100MB for GitHub).")
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="Also write an inference snapshot `<stem>_step<N>.pt` at each --save-every checkpoint.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.train_jsonl.exists():
        raise FileNotFoundError(
            f"{args.train_jsonl} not found. Run scripts/data/prepare_sft.py first."
        )

    torch.manual_seed(args.seed)
    model, saved = load_checkpoint(args.base, args.device)
    model.train()
    tokenizer = HFBPE.from_json(saved["tokenizer_json"])
    tok_hash = hashlib.sha256(saved["tokenizer_json"].encode("utf-8")).hexdigest()
    block_size = saved["dimensions"][0]
    vocab_size = saved["vocab_size"]
    end_id = tokenizer.token_id("<|end|>")
    use_amp, amp_dtype, use_scaler, precision_label = resolve_precision(args.precision, args.device)
    betas = (0.9, 0.95)
    eff_seqs_per_step = args.batch_size * max(1, args.grad_accum)
    eff_toks_per_step = eff_seqs_per_step * block_size

    if args.val_jsonl.exists():
        train_rows = load_jsonl(args.train_jsonl)
        val_rows = load_jsonl(args.val_jsonl)
        split_mode = "precomputed_jsonl"
    else:
        all_rows = load_jsonl(args.train_jsonl)
        train_rows, val_rows = split_conversations(all_rows, args.val_ratio, args.eval_seed)
        split_mode = f"stratified_conv_{args.val_ratio}"

    print(f"Encoding SFT conversations (block_size={block_size}, split={split_mode})...")
    train_packed, train_stats = pack_by_category(train_rows, tokenizer, block_size, end_id)
    val_packed, val_stats = pack_by_category(val_rows, tokenizer, block_size, end_id)
    categories = sorted(train_packed.keys())
    weights = parse_weights(args.category_weights, categories)
    mix_probs = torch.tensor([weights[c] for c in categories], dtype=torch.float)

    print("SFT categories:")
    for c in categories:
        ts = train_stats[c]
        vs = val_stats.get(c, {"kept": 0})
        print(
            f"  {c:<15} train={ts['kept']:6,} | val={vs['kept']:5,} | "
            f"weight={weights[c]:.3f} | asst={ts['assistant_token_fraction']*100:4.1f}% | avg_tok={ts['avg_tokens']:.1f}"
        )

    def _trim_pad(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid_cols = (y != -100).any(dim=0).nonzero(as_tuple=False)
        if valid_cols.numel() == 0:
            return x[:, :1], y[:, :1]
        max_len = min(x.size(1), int(valid_cols[-1].item()) + 1)
        return x[:, :max_len], y[:, :max_len]

    def sample_cat(
        pool: dict[str, tuple[torch.Tensor, torch.Tensor]],
        cat: str,
        k: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_mat, msk_mat = pool[cat]
        ix = torch.randint(ids_mat.size(0), (k,), generator=generator)
        x = ids_mat[ix, :-1].long()
        y = ids_mat[ix, 1:].long().masked_fill(~msk_mat[ix, 1:], -100)
        x, y = _trim_pad(x, y)
        return x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True), ix

    def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, torch.Tensor, int, int]]]:
        pool = train_packed if split == "train" else val_packed
        active = categories if split == "train" else [c for c in categories if c in pool]
        probs = torch.tensor([weights[c] for c in active], dtype=torch.float)
        probs = probs / probs.sum()
        counts = torch.multinomial(probs, args.batch_size, replacement=True).bincount(minlength=len(active))
        xs, ys, meta = [], [], []
        for cat, k in zip(active, counts.tolist()):
            if k > 0:
                x, y, ix = sample_cat(pool, cat, k)
                xs.append(x)
                ys.append(y)
                asst_t = int((y != -100).sum().item())
                ids_slice = pool[cat][0][ix, :-1]
                real_t = int((ids_slice != end_id).sum().item())
                user_t = max(0, real_t - asst_t)
                meta.append((cat, ix, asst_t, user_t))
        if len(xs) == 1:
            return xs[0], ys[0], meta
        max_len = max(t.size(1) for t in xs)
        px = [F.pad(t, (0, max_len - t.size(1)), value=end_id) for t in xs]
        py = [F.pad(t, (0, max_len - t.size(1)), value=-100) for t in ys]
        return torch.cat(px), torch.cat(py), meta

    @torch.no_grad()
    def eval_by_category(n_batches: int) -> dict:
        model.eval()
        eval_gen = torch.Generator().manual_seed(args.eval_seed)
        per_cat: dict[str, dict] = {}
        tot_nll = 0.0
        tot_toks = 0
        for cat in sorted(val_packed):
            cat_nll = 0.0
            cat_toks = 0
            for _ in range(n_batches):
                xb, yb, _ = sample_cat(val_packed, cat, args.batch_size, generator=eval_gen)
                valid = int((yb != -100).sum().item())
                if valid == 0:
                    continue
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(xb)
                    loss_sum = F.cross_entropy(
                        logits.reshape(-1, vocab_size),
                        yb.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    ).item()
                cat_nll += loss_sum
                cat_toks += valid
            if cat_toks > 0:
                avg = cat_nll / cat_toks
                per_cat[cat] = {"val_loss": round(avg, 4), "ppl": round(math.exp(min(avg, 20.0)), 2), "tokens": cat_toks}
                tot_nll += cat_nll
                tot_toks += cat_toks
        model.train()
        overall = tot_nll / max(1, tot_toks)
        return {
            "overall": {"val_loss": round(overall, 4), "ppl": round(math.exp(min(overall, 20.0)), 2), "tokens": tot_toks},
            "per_category": per_cat,
        }

    def _fmt_eval(rep: dict) -> str:
        o = rep["overall"]
        parts = [f"{c}={d['val_loss']:.3f}" for c, d in rep["per_category"].items()]
        return f"overall={o['val_loss']:.3f} (PPL {o['ppl']:.2f}) | " + ", ".join(parts)

    sft_training_recipe = {
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "betas": list(betas),
        "scheduler": args.schedule,
        "warmup_ratio": args.warmup_ratio,
        "decay_ratio": args.decay_ratio if args.schedule == "wsd" else None,
        "min_lr_ratio": args.min_lr_ratio,
        "grad_clip": args.grad_clip,
        "precision": precision_label,
        "batch_size": args.batch_size,
        "grad_accum": max(1, args.grad_accum),
        "eff_seqs_per_step": eff_seqs_per_step,
        "eff_toks_per_step": eff_toks_per_step,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "split_mode": split_mode,
        "category_weights": weights,
    }
    sft_provenance = {
        "stage": "sft",
        "git_commit": _git_commit(),
        "base_checkpoint": str(args.base),
        "train_jsonl": str(args.train_jsonl),
        "train_sha256": _sha256_file(args.train_jsonl),
        "val_jsonl": str(args.val_jsonl) if args.val_jsonl.exists() else None,
        "val_sha256": _sha256_file(args.val_jsonl) if args.val_jsonl.exists() else None,
        "tokenizer_hash": tok_hash,
        "train_category_stats": train_stats,
        "val_category_stats": val_stats,
        "seeds": {"train_seed": args.seed, "eval_seed": args.eval_seed},
        "steps": args.steps,
        "tokens_seen_padded": args.steps * eff_toks_per_step,
    }
    print(f"SFT config: base={args.base} -> out={args.out} | device={args.device} | precision={precision_label} (scaler={use_scaler})")

    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, betas=betas, device=args.device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    sched = build_lr_scheduler(
        opt,
        total_steps=args.steps,
        schedule=args.schedule,
        warmup_ratio=args.warmup_ratio,
        decay_ratio=args.decay_ratio,
        min_lr_ratio=args.min_lr_ratio,
    )

    resume_path = args.out.with_name(f"{args.out.stem}_sft_resume.pt")
    sft_config_path = args.out.with_name(f"{args.out.stem}_sft_config.json")
    save_run_config(sft_config_path, {"status": "running", "sft_training_recipe": sft_training_recipe, "sft_provenance": sft_provenance})

    start_step, elapsed_prev = 0, 0.0
    if args.resume and resume_path.exists():
        start_step, elapsed_prev = load_resume_checkpoint(
            resume_path, model, opt, sched, args.device, scaler=scaler
        )
        print(f"Resumed SFT from {resume_path} at step {start_step}/{args.steps}")

    before = eval_by_category(args.eval_batches)
    print(f"Initial val (assistant-only): {_fmt_eval(before)}")

    torch.manual_seed(args.seed + start_step)
    seen_convos: dict[str, set[int]] = defaultdict(set)
    draws_by_cat: dict[str, int] = defaultdict(int)
    asst_toks_by_cat: dict[str, int] = defaultdict(int)
    user_toks_by_cat: dict[str, int] = defaultdict(int)
    optimizer_steps_run = 0
    t0 = time.perf_counter()
    log_every = max(1, args.steps // 10)
    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(max(1, args.grad_accum)):
            xb, yb, meta = get_batch("train")
            for cat, ix, a_t, u_t in meta:
                draws_by_cat[cat] += int(ix.numel())
                seen_convos[cat].update(ix.tolist())
                asst_toks_by_cat[cat] += a_t
                user_toks_by_cat[cat] += u_t
            if (yb != -100).sum().item() == 0:
                continue
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100
                )
            loss_val += loss.item() / max(1, args.grad_accum)
            scaler.scale(loss / max(1, args.grad_accum)).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        lr_now = sched.get_last_lr()[0]
        scaler.step(opt)
        scaler.update()
        sched.step()
        optimizer_steps_run += 1

        step_num = step + 1
        if step == start_step or step_num % log_every == 0 or step_num == args.steps:
            print(f"SFT {step_num:5d}/{args.steps} | Loss: {loss_val:.3f} | LR: {lr_now:.7f} | GN: {gn.item():.3f}", flush=True)
        if args.eval_every > 0 and step_num % args.eval_every == 0 and step_num < args.steps:
            mid = eval_by_category(args.eval_batches)
            print(f"  [val @ {step_num}] {_fmt_eval(mid)}", flush=True)
        if args.save_every > 0 and step_num % args.save_every == 0 and step_num < args.steps:
            save_resume_checkpoint(
                resume_path,
                model,
                opt,
                sched,
                step_num,
                elapsed_prev + (time.perf_counter() - t0),
                tokens_seen=step_num * eff_toks_per_step,
                seeds={"train_seed": args.seed, "eval_seed": args.eval_seed},
                provenance=sft_provenance,
                scaler=scaler,
                config=sft_training_recipe,
            )
            if args.save_snapshots:
                snap_path = args.out.with_name(f"{args.out.stem}_step{step_num}.pt")
                snap_payload = dict(saved)
                snap_payload["weights"] = (
                    {k: v.half().cpu() for k, v in model.state_dict().items()}
                    if args.save_fp16
                    else {k: v.cpu() for k, v in model.state_dict().items()}
                )
                snap_payload["stage"] = "sft"
                snap_payload["sft_steps"] = step_num
                snap_payload["sft_training_recipe"] = sft_training_recipe
                snap_payload["sft_provenance"] = sft_provenance
                torch.save(snap_payload, snap_path)
                print(f"  Saved snapshot -> {snap_path}", flush=True)

    after = eval_by_category(args.eval_batches)
    elapsed = elapsed_prev + (time.perf_counter() - t0)
    exposure = {
        "optimizer_steps": optimizer_steps_run,
        "total_assistant_tokens": sum(asst_toks_by_cat.values()),
        "total_user_tokens": sum(user_toks_by_cat.values()),
        "total_draws": sum(draws_by_cat.values()),
        "unique_convos_sampled": sum(len(v) for v in seen_convos.values()),
        "repeated_draws": sum(max(0, draws_by_cat[c] - len(seen_convos[c])) for c in draws_by_cat),
        "per_category": {
            c: {
                "draws": draws_by_cat[c],
                "unique_seen": len(seen_convos[c]),
                "repeated_draws": max(0, draws_by_cat[c] - len(seen_convos[c])),
                "assistant_tokens": asst_toks_by_cat[c],
                "user_tokens": user_toks_by_cat[c],
            }
            for c in sorted(draws_by_cat)
        },
    }
    print(f"FINAL val (assistant-only): {_fmt_eval(after)} | Time: {elapsed:.1f}s")
    print(
        f"Exposure: steps={exposure['optimizer_steps']} | asst_toks={exposure['total_assistant_tokens']:,} | "
        f"user_toks={exposure['total_user_tokens']:,} | unique={exposure['unique_convos_sampled']:,}/{exposure['total_draws']:,} draws"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_payload = dict(saved)
    out_payload["weights"] = (
        {k: v.half().cpu() for k, v in model.state_dict().items()}
        if args.save_fp16
        else {k: v.cpu() for k, v in model.state_dict().items()}
    )
    out_payload["stage"] = "sft"
    out_payload["sft_steps"] = args.steps
    out_payload["sft_val_loss"] = after["overall"]["val_loss"]
    out_payload["sft_val_by_category"] = after["per_category"]
    out_payload["sft_val_before"] = before
    out_payload["sft_exposure"] = exposure
    out_payload["sft_seeds"] = {"train_seed": args.seed, "eval_seed": args.eval_seed}
    out_payload["sft_training_recipe"] = sft_training_recipe
    out_payload["sft_provenance"] = {**sft_provenance, "elapsed_sec": elapsed}
    out_payload["sft_scheduler_state"] = sched.state_dict()
    torch.save(out_payload, args.out)
    save_run_config(
        sft_config_path,
        {
            "status": "completed",
            "checkpoint": str(args.out),
            "sft_val_before": before,
            "sft_val_after": after,
            "sft_exposure": exposure,
            "sft_training_recipe": sft_training_recipe,
            "sft_provenance": out_payload["sft_provenance"],
        },
    )
    print(f"Saved SFT model ({args.out.stat().st_size/1e6:.2f} MB): {args.out}")


if __name__ == "__main__":
    main()
