"""Offline dataset preparation for NousGPT v2.2 (download, dedup, tokenize, shard).

Run this BEFORE starting the GPU training session so GPU time is spent training.
Example:
    python scripts/data/prepare_data.py --out-dir data/v2.2_shards --total-tokens 850000000
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from configs.default import Config
from src.preprocessing.sharded_dataset import prepare_sharded_corpus


def main() -> None:
    cfg = Config()
    default_sources = [s.strip() for s in cfg.data_source.split("+") if s.strip()]
    parser = argparse.ArgumentParser(
        description="Prepare deduplicated, sharded binary datasets and tokenizer before training."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/v2.3_shards"),
        help="Output directory for shards, tokenizer.json, and manifest.json.",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=default_sources,
        help="Source names from HF_SOURCES.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=list(cfg.data_weights),
        help="Mixing weights matching --dataset.",
    )
    parser.add_argument(
        "--total-tokens",
        type=int,
        default=2_600_000_000,
        help="Approximate total tokens to prepare across all sources (default: 2.6B for 2.52B run).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=cfg.bpe_vocab_size,
        help="Target vocabulary size for fresh HF BPE tokenizer.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.01,
        help="Deterministic hash-based held-out validation fraction per source.",
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=50_000_000,
        help="Maximum tokens per binary shard file.",
    )
    parser.add_argument(
        "--tokenizer-sample-chars",
        type=int,
        default=5_000_000,
        help="Total train-only characters sampled across sources to train the tokenizer.",
    )
    parser.add_argument(
        "--max-docs-per-source",
        type=int,
        default=None,
        help="Optional safety cap on streamed documents inspected per source.",
    )
    parser.add_argument(
        "--min-doc-chars",
        type=int,
        default=50,
        help="Skip documents shorter than this many characters.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=None,
        help="Optional existing tokenizer.json to reuse instead of training a fresh one.",
    )
    args = parser.parse_args()

    manifest = prepare_sharded_corpus(
        out_dir=args.out_dir,
        sources=args.dataset,
        weights=args.weights,
        target_total_tokens=args.total_tokens,
        vocab_size=args.vocab_size,
        val_ratio=args.val_ratio,
        shard_tokens=args.shard_tokens,
        tokenizer_sample_chars=args.tokenizer_sample_chars,
        max_docs_per_source=args.max_docs_per_source,
        min_doc_chars=args.min_doc_chars,
        existing_tokenizer_path=args.tokenizer_path,
    )
    print(f"Done. Pass --manifest {manifest} to scripts/train.py.")


if __name__ == "__main__":
    main()
