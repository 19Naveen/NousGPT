"""Train one or all NousGPT V1 checkpoints."""

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from configs.default import Config
from src.preprocessing import load_dataset
from src.inference import generate
from src.modeling import MODEL_REGISTRY, build_model
from src.training import (
    causal_test,
    load_checkpoint,
    save_checkpoint,
    validation_loss,
)


def train_one(
    name: str,
    dataset,
    val_batches,
    cfg: Config,
    prompt: str,
    use_default_out_dir: bool = True,
) -> tuple[int, float, float, int]:
    filename_stem, _ = MODEL_REGISTRY[name]
    print(f"\n=== Training {filename_stem} ({name}) ===")

    torch.manual_seed(cfg.seed)
    model = build_model(name, dataset.vocab_size, cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    torch.manual_seed(cfg.eval_seed)
    before = validation_loss(model, val_batches, dataset.vocab_size)

    model.train()
    if cfg.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    log_every = max(1, cfg.train_steps // 5)
    for step in range(cfg.train_steps):
        xb, yb = dataset.get_batch("train")
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, dataset.vocab_size), yb.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % log_every == 0 or step == cfg.train_steps - 1:
            print(f"Step {step + 1:4d}/{cfg.train_steps} | batch loss: {loss.item():.3f}")

    if cfg.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    after = validation_loss(model, val_batches, dataset.vocab_size)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    print(f"Validation loss: {before:.3f} -> {after:.3f} | PPL: {math.exp(after):.2f} | Time: {elapsed:.2f}s")

    xb_val, _ = dataset.get_batch("val")
    causal_test(model, xb_val, dataset.vocab_size)
    print("Causal test passed")

    if name == "final" and use_default_out_dir:
        ckpt_path = cfg.checkpoint_dir.parent / f"nousgpt_{cfg.version}.pt"
    else:
        ckpt_path = cfg.checkpoint_dir / f"{filename_stem}.pt"
    save_checkpoint(ckpt_path, model, name, dataset.chars, cfg, cfg.train_steps, after)
    loaded, saved = load_checkpoint(ckpt_path, cfg.device)
    assert saved["chars"] == dataset.chars
    with torch.no_grad():
        torch.testing.assert_close(model(xb_val), loaded(xb_val))
    print(f"Saved and reload verified: {ckpt_path}")

    sample = generate(model, prompt, dataset.encode, dataset.decode, cfg.block_size, cfg.device, count=100)
    print(f"\nSample:\n{sample}")

    return params, after, elapsed, cfg.train_steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NousGPT V1 checkpoints.")
    parser.add_argument(
        "--model",
        default="final",
        choices=[*MODEL_REGISTRY.keys(), "all"],
        help="Model checkpoint to train, or 'all' to run the full progression.",
    )
    parser.add_argument("--version", type=str, default=None, help="Version label for saving final model (e.g. v1, v2).")
    parser.add_argument("--steps", type=int, default=None, help="Override training steps.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/cuda).")
    parser.add_argument("--data", type=Path, default=None, help="Path to training text file.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoint output directory.")
    args = parser.parse_args()

    cfg = Config()
    if args.version is not None:
        cfg.version = args.version
    if args.steps is not None:
        cfg.train_steps = args.steps
    if args.lr is not None:
        cfg.learning_rate = args.lr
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

    dataset = load_dataset(cfg.data_path, cfg.block_size, cfg.batch_size, cfg.device)
    print(f"Loaded {cfg.data_path} | vocab_size={dataset.vocab_size} | chars={len(dataset.text):,}")

    val_batches = [dataset.get_batch("val") for _ in range(cfg.eval_batches)]
    prompt = "ROMEO:" if all(c in dataset.stoi for c in "ROMEO:") else dataset.chars[0]

    targets = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]
    results = {}
    for name in targets:
        results[MODEL_REGISTRY[name][0]] = train_one(
            name, dataset, val_batches, cfg, prompt, use_default_out_dir=args.out_dir is None
        )

    if len(results) > 1:
        print(f"\n{'Checkpoint':20s} {'Params':>9s} {'Val loss':>9s} {'PPL':>8s} {'Seconds':>9s} {'Steps':>8s}")
        for label, (p, v, seconds, steps) in sorted(results.items()):
            print(f"{label:20s} {p:9,d} {v:9.3f} {math.exp(v):8.2f} {seconds:9.2f} {steps:8d}")


if __name__ == "__main__":
    main()
