"""Train NousGPT."""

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
from src.inference import generate
from src.modeling import build_model
from src.preprocessing import FILE_SOURCES, HF_SOURCES, load_dataset
from src.training import (
    causal_test,
    load_checkpoint,
    save_checkpoint,
    validation_loss,
)


def train_one(
    dataset,
    val_batches,
    cfg: Config,
    prompt: str,
    use_default_out_dir: bool = True,
) -> tuple[int, float, float, int]:
    print(f"\n=== Training NousGPT ({cfg.version} | {dataset.tokenizer_type}) ===")

    torch.manual_seed(cfg.seed)
    model = build_model(dataset.vocab_size, cfg).to(cfg.device)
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
    print(
        f"Validation loss: {before:.3f} -> {after:.3f} | PPL: {math.exp(after):.2f} | Time: {elapsed:.2f}s"
    )

    xb_val, _ = dataset.get_batch("val")
    causal_test(model, xb_val, dataset.vocab_size)
    print("Causal test passed")

    ckpt_dir = cfg.checkpoint_dir.parent if use_default_out_dir else cfg.checkpoint_dir
    ckpt_path = ckpt_dir / f"nousgpt_{cfg.version}.pt"
    save_checkpoint(ckpt_path, model, dataset, cfg, cfg.train_steps, after)
    loaded, saved = load_checkpoint(ckpt_path, cfg.device)
    if dataset.tokenizer_type == "bpe":
        assert saved["merges"] == dataset.tokenizer.export_merges()
    else:
        assert saved["chars"] == dataset.chars
    with torch.no_grad():
        torch.testing.assert_close(model(xb_val), loaded(xb_val))
    print(f"Saved and reload verified: {ckpt_path}")

    sample = generate(
        model, prompt, dataset.encode, dataset.decode, cfg.block_size, cfg.device, count=100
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
        choices=["char", "bpe"],
        default=None,
        help="Tokenizer type ('char' or byte-level 'bpe').",
    )
    parser.add_argument(
        "--dataset",
        choices=[*FILE_SOURCES.keys(), *HF_SOURCES.keys()],
        default=None,
        help="Training data source (any key in FILE_SOURCES or HF_SOURCES).",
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
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/cuda).")
    parser.add_argument("--data", type=Path, default=None, help="Path to training text file.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoint output directory.")
    args = parser.parse_args()

    cfg = Config()
    if args.version is not None:
        cfg.version = args.version
    if args.tokenizer is not None:
        cfg.tokenizer_type = args.tokenizer
    if args.dataset is not None:
        cfg.data_source = args.dataset
    if args.vocab_size is not None:
        cfg.bpe_vocab_size = args.vocab_size
    if args.rows is not None:
        cfg.stream_rows = args.rows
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

    dataset = load_dataset(
        cfg.data_path,
        cfg.block_size,
        cfg.batch_size,
        cfg.device,
        tokenizer_type=cfg.tokenizer_type,
        bpe_vocab_size=cfg.bpe_vocab_size,
        bpe_train_chars=cfg.bpe_train_chars,
        source=cfg.data_source,
        stream_rows=cfg.stream_rows,
    )
    print(
        f"Loaded {cfg.data_source} | tokenizer={dataset.tokenizer_type} "
        f"| vocab_size={dataset.vocab_size} | chars={len(dataset.text):,} "
        f"| train_tokens={len(dataset.train_data):,}"
    )

    val_batches = [dataset.get_batch("val") for _ in range(cfg.eval_batches)]
    if dataset.tokenizer_type == "bpe":
        prompt = "ROMEO:" if cfg.data_source == "shakespeare" else "The "
    else:
        prompt = "ROMEO:" if all(c in dataset.stoi for c in "ROMEO:") else dataset.chars[0]

    train_one(dataset, val_batches, cfg, prompt, use_default_out_dir=args.out_dir is None)


if __name__ == "__main__":
    main()
