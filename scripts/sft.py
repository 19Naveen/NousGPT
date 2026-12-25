"""Stage-2 Supervised Fine-Tuning (SFT) on UltraChat with assistant-only loss masking."""

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.preprocessing import HFBPE, format_messages
from src.training import (
    checkpoint_path,
    load_checkpoint,
    load_resume_checkpoint,
    save_resume_checkpoint,
)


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
    parser.add_argument("--base", type=Path, default=checkpoint_path("v2_base"))
    parser.add_argument("--out", type=Path, default=checkpoint_path("v2"))
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, saved = load_checkpoint(args.base, args.device)
    model.train()
    tokenizer = HFBPE.from_json(saved["tokenizer_json"])
    block_size = saved["dimensions"][0]
    vocab_size = saved["vocab_size"]
    use_amp = args.device == "cuda"

    # Reuse Stage 1's cached UltraChat file (formatted identically by format_messages()).
    cache_path = Path("data") / f"ultrachat_{args.rows}rows.txt"
    ids, mask = load_ultrachat_tokens(tokenizer, args.rows, cache_path)
    n = int(0.9 * len(ids))
    train_ids, val_ids = ids[:n], ids[n:]
    train_mask, val_mask = mask[:n], mask[n:]
    print(
        f"SFT data: train={len(train_ids):,} toks ({train_mask.float().mean()*100:.1f}% assistant) "
        f"| val={len(val_ids):,} toks"
    )

    def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
        src_ids = train_ids if split == "train" else val_ids
        src_mask = train_mask if split == "train" else val_mask
        while True:
            ix = torch.randint(len(src_ids) - block_size - 1, (args.batch_size,))
            x = torch.stack([src_ids[i : i + block_size] for i in ix]).long()
            y = torch.stack([src_ids[i + 1 : i + block_size + 1] for i in ix]).long()
            m = torch.stack([src_mask[i + 1 : i + block_size + 1] for i in ix])
            y = y.masked_fill(~m, -100)  # ignore_index=-100 -> grade only assistant tokens!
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

    val_batches = [get_batch("val") for _ in range(20)]
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=(args.device == "cuda"),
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
                resume_path, model, opt, sched, step_num, elapsed_prev + (time.perf_counter() - t0)
            )

    after = eval_sft(val_batches)
    elapsed = elapsed_prev + (time.perf_counter() - t0)
    print(f"SFT val loss: {before:.3f} -> {after:.3f} | PPL: {math.exp(after):.2f} | Time: {elapsed:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_payload = dict(saved)
    out_payload["weights"] = {k: v.half().cpu() for k, v in model.state_dict().items()}
    out_payload["stage"] = "sft"
    out_payload["sft_steps"] = args.steps
    out_payload["sft_val_loss"] = after
    torch.save(out_payload, args.out)
    print(f"Saved SFT model ({args.out.stat().st_size/1e6:.2f} MB): {args.out}")


if __name__ == "__main__":
    main()
