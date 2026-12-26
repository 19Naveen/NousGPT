"""Evaluate one or more NousGPT checkpoints on a fixed, tokenizer-agnostic suite."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.training.eval_suite import DEFAULT_SUITE_PATH, evaluate_checkpoint


def _fmt(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate NousGPT checkpoints on a fixed, comparable evaluation suite."
    )
    parser.add_argument(
        "checkpoints",
        nargs="+",
        type=Path,
        help="One or more checkpoint paths to evaluate.",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=DEFAULT_SUITE_PATH,
        help=f"Path to fixed JSONL eval suite (default: {DEFAULT_SUITE_PATH}).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable fp16 autocast on CUDA.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save full JSON evaluation report.",
    )
    args = parser.parse_args()

    results = []
    skipped = []
    for ckpt in args.checkpoints:
        try:
            res = evaluate_checkpoint(
                ckpt, suite_path=args.suite, device=args.device, use_amp=args.amp
            )
            results.append(res)
        except ValueError as exc:
            skipped.append((str(ckpt), str(exc)))
            print(f"[SKIPPED] {ckpt}: {exc}", file=sys.stderr)

    if not results:
        raise SystemExit(1)

    suite_sha = results[0]["suite_sha256"][:12]
    print(f"\n=== NousGPT Fixed Eval Suite ({results[0]['suite_version']} | {args.suite} | sha256={suite_sha}) ===")
    print("Note: Only BPB (bits/byte) and BPC (bits/char) are comparable across tokenizers.")
    print("      Tracks are reported separately — never blend 'lm' and 'assistant_only'.\n")

    tracks = sorted({t for r in results for t in r["tracks"]})
    for track in tracks:
        print(f"--- Track: {track} ---")
        header = f"{'Checkpoint':<34} {'Stage':<9} {'Tok':<7} {'V':>6} {'T':>5} {'BPB ↓':>8} {'BPC ↓':>8} {'PPL*':>8} {'Toks':>7}"
        print(header)
        print("-" * len(header))
        for r in results:
            if track not in r["tracks"]:
                continue
            m = r["model"]
            o = r["tracks"][track]["overall"]
            dims = m["dimensions"]
            name = Path(m["checkpoint"]).name
            print(
                f"{name:<34} {m['stage']:<9} {m['tokenizer_type']:<7} "
                f"{m['vocab_size']:>6} {dims['block_size']:>5} "
                f"{_fmt(o['bits_per_byte']):>8} {_fmt(o['bits_per_char']):>8} "
                f"{_fmt(o['ppl_per_token'], 2):>8} {o['tokens_scored']:>7}"
            )
            for domain, d in r["tracks"][track]["domains"].items():
                print(
                    f"  └─ {domain:<31} {'':<9} {'':<7} {'':>6} {'':>5} "
                    f"{_fmt(d['bits_per_byte']):>8} {_fmt(d['bits_per_char']):>8} "
                    f"{_fmt(d['ppl_per_token'], 2):>8} {d['tokens_scored']:>7}"
                )
        print("* PPL is per-token and only comparable between runs with the exact same tokenizer.\n")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"results": results, "skipped": skipped}
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved evaluation report: {args.out}")


if __name__ == "__main__":
    main()
