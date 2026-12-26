"""Stage-2 Supervised Fine-Tuning (SFT) on UltraChat with assistant-only loss masking."""

import argparse
import hashlib
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.preprocessing import HFBPE, format_messages
from src.training import (
    build_optimizer,
    checkpoint_path,
    load_checkpoint,
    load_resume_checkpoint,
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

# Short casual turns missing from UltraChat so the model handles everyday greetings naturally.
CASUAL_TURNS: list[list[dict[str, str]]] = [
    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hi! How can I help you today?"}],
    [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Hello! What would you like to talk about or work on?"}],
    [{"role": "user", "content": "hey"}, {"role": "assistant", "content": "Hey there! How can I help?"}],
    [{"role": "user", "content": "good morning"}, {"role": "assistant", "content": "Good morning! What can I help you with today?"}],
    [{"role": "user", "content": "good evening"}, {"role": "assistant", "content": "Good evening! How can I assist you?"}],
    [{"role": "user", "content": "how are you?"}, {"role": "assistant", "content": "I'm doing well, thanks for asking! How can I help you today?"}],
    [{"role": "user", "content": "what can you do?"}, {"role": "assistant", "content": "I can answer questions, explain concepts simply, help brainstorm ideas, and assist with writing or coding. What would you like to try?"}],
    [{"role": "user", "content": "who are you?"}, {"role": "assistant", "content": "I'm NousGPT, a small language model trained from scratch to chat and answer questions."}],
    [{"role": "user", "content": "thanks"}, {"role": "assistant", "content": "You're welcome! Let me know if there's anything else I can help with."}],
    [{"role": "user", "content": "thank you"}, {"role": "assistant", "content": "Happy to help! Feel free to ask another question anytime."}],
    [{"role": "user", "content": "bye"}, {"role": "assistant", "content": "Goodbye! Have a great day."}],
    [{"role": "user", "content": "can you help me?"}, {"role": "assistant", "content": "Of course! Tell me what you need help with."}],
    [{"role": "user", "content": "what is your name?"}, {"role": "assistant", "content": "My name is NousGPT. How can I help you today?"}],
    [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "Sounds good! Let me know what you'd like to do next."}],
    [{"role": "user", "content": "hello, how are you doing?"}, {"role": "assistant", "content": "Hello! I'm doing great and ready to help. What's on your mind?"}],
    [{"role": "user", "content": "nice to meet you"}, {"role": "assistant", "content": "Nice to meet you too! What can I help you with today?"}],
]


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


def load_ultrachat_tokens(
    tokenizer: HFBPE, num_rows: int, cache_path: Path
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream UltraChat, format with special tokens, and return (token_ids, assistant_mask)."""
    user_id = tokenizer.token_id("<|user|>")
    assistant_id = tokenizer.token_id("<|assistant|>")
    end_id = tokenizer.token_id("<|end|>")
    if None in (user_id, assistant_id, end_id):
        raise ValueError("Base tokenizer is missing <|user|>, <|assistant|>, or <|end|>.")

    if not cache_path.exists():
        from datasets import load_dataset as hf_load_dataset

        ds = hf_load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            for i, sample in enumerate(ds):
                if i >= num_rows:
                    break
                if i > 0:
                    f.write("\n")
                f.write(format_messages(sample["messages"]))

    chunks: list[torch.Tensor] = []
    buf, buf_len = [], 0
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            buf_len += len(line)
            if buf_len >= 2_000_000:
                chunks.append(torch.tensor(tokenizer.encode("".join(buf)), dtype=torch.int32))
                buf, buf_len = [], 0
        if buf:
            chunks.append(torch.tensor(tokenizer.encode("".join(buf)), dtype=torch.int32))

    ids = torch.cat(chunks)
    mask = build_assistant_mask(ids, user_id, assistant_id, end_id)
    return ids, mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 Chat SFT on UltraChat.")
    parser.add_argument("--base", type=Path, default=checkpoint_path("v2.1_base"))
    parser.add_argument("--out", type=Path, default=checkpoint_path("v2.1"))
    parser.add_argument("--rows", type=int, default=80_000)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--greeting-prob", type=float, default=0.03)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=456)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model, saved = load_checkpoint(args.base, args.device)
    model.train()
    tokenizer = HFBPE.from_json(saved["tokenizer_json"])
    tok_hash = hashlib.sha256(saved["tokenizer_json"].encode("utf-8")).hexdigest()
    block_size = saved["dimensions"][0]
    vocab_size = saved["vocab_size"]
    use_amp = args.device == "cuda"
    betas = (0.9, 0.95)
    eff_toks_per_step = args.batch_size * max(1, args.grad_accum) * block_size
    sft_tokens_seen = args.steps * eff_toks_per_step

    # Reuse Stage 1's cached UltraChat file (formatted identically by format_messages()).
    cache_path = Path("data") / f"ultrachat_{args.rows}rows.txt"
    ids, mask = load_ultrachat_tokens(tokenizer, args.rows, cache_path)
    cache_sha256 = _sha256_file(cache_path)
    n = int(0.9 * len(ids))
    train_ids, val_ids = ids[:n], ids[n:]
    train_mask, val_mask = mask[:n], mask[n:]
    assistant_frac = float(train_mask.float().mean())
    print(
        f"SFT data: train={len(train_ids):,} toks ({assistant_frac*100:.1f}% assistant) "
        f"| val={len(val_ids):,} toks | sha256={cache_sha256[:12]}"
    )

    greet_text = "\n".join(format_messages(t) for t in CASUAL_TURNS) + "\n"
    greet_sha256 = hashlib.sha256(greet_text.encode("utf-8")).hexdigest()
    sft_training_recipe = {
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "betas": list(betas),
        "scheduler": "linear_warmup_cosine",
        "warmup_ratio": args.warmup_ratio,
        "min_lr_ratio": args.min_lr_ratio,
        "grad_clip": args.grad_clip,
        "amp": "fp16" if use_amp else "fp32",
        "batch_size": args.batch_size,
        "grad_accum": max(1, args.grad_accum),
        "eff_toks_per_step": eff_toks_per_step,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "greeting_prob": args.greeting_prob,
        "sft_user_aligned": True,
    }
    sft_provenance = {
        "stage": "sft",
        "git_commit": _git_commit(),
        "base_checkpoint": str(args.base),
        "datasets": [
            {
                "name": "ultrachat",
                "source_type": "huggingface",
                "identifier": "HuggingFaceH4/ultrachat_200k",
                "split": "train_sft",
                "rows": args.rows,
                "path": str(cache_path),
                "sha256": cache_sha256,
                "tokens": int(len(ids)),
                "train_tokens": int(len(train_ids)),
                "val_tokens": int(len(val_ids)),
                "mix_weight": 1.0 - args.greeting_prob,
                "assistant_token_fraction": round(assistant_frac, 4),
            },
            {
                "name": "casual_greetings",
                "source_type": "inline",
                "identifier": "scripts/sft.py:CASUAL_TURNS",
                "rows": len(CASUAL_TURNS),
                "sha256": greet_sha256,
                "mix_weight": args.greeting_prob,
            },
        ],
        "mix_weights": {
            "ultrachat": 1.0 - args.greeting_prob,
            "casual_greetings": args.greeting_prob,
        },
        "tokenizer_hash": tok_hash,
        "seeds": {"train_seed": args.seed, "eval_seed": args.eval_seed},
        "steps": args.steps,
        "eff_toks_per_step": eff_toks_per_step,
        "tokens_seen": sft_tokens_seen,
    }
    print("SFT runtime config:")
    print(f"  base={args.base} -> out={args.out} | device={args.device} | amp={'fp16' if use_amp else 'fp32'}")
    print(f"  optimizer: AdamW(lr={args.lr}, weight_decay={args.weight_decay}, betas={betas}, grad_clip={args.grad_clip})")
    print(f"  seeds: train_seed={args.seed}, eval_seed={args.eval_seed} | mix: ultrachat={1.0 - args.greeting_prob:.3f}, greetings={args.greeting_prob:.3f}")
    print(f"  batch: {args.batch_size} x {max(1, args.grad_accum)} accum = {eff_toks_per_step:,} tokens/step | planned={sft_tokens_seen:,} tokens")

    user_id = tokenizer.token_id("<|user|>")
    assistant_id = tokenizer.token_id("<|assistant|>")
    end_id = tokenizer.token_id("<|end|>")

    # Align sequence starts to <|user|> boundaries so SFT never begins mid-reply.
    def user_starts(ids_t: torch.Tensor) -> torch.Tensor:
        limit = len(ids_t) - block_size - 1
        pos = (ids_t[:limit] == user_id).nonzero(as_tuple=True)[0]
        return pos if len(pos) > 0 else torch.arange(max(1, limit))

    train_starts = user_starts(train_ids)
    val_starts = user_starts(val_ids)
    print(f"SFT <|user|>-aligned starts: train={len(train_starts):,} | val={len(val_starts):,}")

    # Repeat casual greetings into a contiguous token buffer for light mixing.
    greet_unit = torch.tensor(
        tokenizer.encode("\n".join(format_messages(t) for t in CASUAL_TURNS) + "\n"),
        dtype=torch.int32,
    )
    repeats = max(2, (block_size + 1) // max(1, len(greet_unit)) + 2)
    greet_ids = greet_unit.repeat(repeats)
    greet_mask = build_assistant_mask(greet_ids, user_id, assistant_id, end_id)
    greet_starts = user_starts(greet_ids)

    def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
        src_ids = train_ids if split == "train" else val_ids
        src_mask = train_mask if split == "train" else val_mask
        starts = train_starts if split == "train" else val_starts
        while True:
            pick = starts[torch.randint(len(starts), (args.batch_size,))]
            xs = [src_ids[i : i + block_size] for i in pick.tolist()]
            ys = [src_ids[i + 1 : i + block_size + 1] for i in pick.tolist()]
            ms = [src_mask[i + 1 : i + block_size + 1] for i in pick.tolist()]
            if split == "train" and args.greeting_prob > 0:
                for b in range(args.batch_size):
                    if torch.rand(()) < args.greeting_prob:
                        gi = int(greet_starts[torch.randint(len(greet_starts), (1,))])
                        xs[b] = greet_ids[gi : gi + block_size]
                        ys[b] = greet_ids[gi + 1 : gi + block_size + 1]
                        ms[b] = greet_mask[gi + 1 : gi + block_size + 1]
            x = torch.stack(xs).long()
            y = torch.stack(ys).long().masked_fill(~torch.stack(ms), -100)
            if (y != -100).any():
                return x.to(args.device), y.to(args.device)

    @torch.no_grad()
    def eval_sft(batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
        model.eval()
        total = 0.0
        for xb, yb in batches:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                total += F.cross_entropy(
                    logits.reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100
                ).item()
        model.train()
        return total / len(batches)

    torch.manual_seed(args.eval_seed)
    val_batches = [get_batch("val") for _ in range(20)]
    torch.manual_seed(args.seed)
    opt = build_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=betas,
        device=args.device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warmup = int(args.steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        p = min(max((step - warmup) / max(1, args.steps - warmup), 0.0), 1.0)
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    resume_path = args.out.with_name(f"{args.out.stem}_sft_resume.pt")
    sft_config_path = args.out.with_name(f"{args.out.stem}_sft_config.json")
    save_run_config(
        sft_config_path,
        {
            "status": "running",
            "sft_training_recipe": sft_training_recipe,
            "sft_provenance": sft_provenance,
        },
    )
    start_step, elapsed_prev = 0, 0.0
    if args.resume and resume_path.exists():
        start_step, elapsed_prev = load_resume_checkpoint(
            resume_path, model, opt, sched, args.device
        )
        print(f"Resumed SFT from {resume_path} at step {start_step}/{args.steps}")

    before = eval_sft(val_batches)
    print(f"Initial SFT val loss (assistant-only): {before:.3f}")
    t0 = time.perf_counter()
    log_every = max(1, args.steps // 5)
    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(args.grad_accum):
            xb, yb = get_batch("train")
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100
                )
            loss_val += loss.item() / args.grad_accum
            scaler.scale(loss / args.grad_accum).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        lr_now = sched.get_last_lr()[0]
        scaler.step(opt)
        scaler.update()
        sched.step()

        step_num = step + 1
        if step == start_step or step_num % log_every == 0 or step_num == args.steps:
            print(f"SFT {step_num:5d}/{args.steps} | Loss: {loss_val:.3f} | LR: {lr_now:.7f} | Grad Norm: {gn.item():.3f}")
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
            )

    after = eval_sft(val_batches)
    elapsed = elapsed_prev + (time.perf_counter() - t0)
    print(f"SFT val loss: {before:.3f} -> {after:.3f} | PPL: {math.exp(after):.2f} | Time: {elapsed:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_payload = dict(saved)
    out_payload["weights"] = {k: v.half().cpu() for k, v in model.state_dict().items()}
    out_payload["stage"] = "sft"
    out_payload["sft_steps"] = args.steps
    out_payload["sft_tokens_seen"] = sft_tokens_seen
    out_payload["sft_val_loss"] = after
    out_payload["sft_seeds"] = {"train_seed": args.seed, "eval_seed": args.eval_seed}
    out_payload["sft_training_recipe"] = sft_training_recipe
    out_payload["sft_provenance"] = {**sft_provenance, "elapsed_sec": elapsed, "val_loss_before": before}
    out_payload["sft_scheduler_state"] = sched.state_dict()
    torch.save(out_payload, args.out)
    save_run_config(
        sft_config_path,
        {
            "status": "completed",
            "checkpoint": str(args.out),
            "sft_val_loss": after,
            "sft_training_recipe": sft_training_recipe,
            "sft_provenance": out_payload["sft_provenance"],
            "sft_scheduler_state": out_payload["sft_scheduler_state"],
        },
    )
    print(f"Saved SFT model ({args.out.stat().st_size/1e6:.2f} MB): {args.out}")


if __name__ == "__main__":
    main()
