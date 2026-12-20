"""Generate text from a trained NousGPT checkpoint."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from configs.default import Config
from src.inference import generate
from src.preprocessing import BPETokenizer
from src.training import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate text from a NousGPT checkpoint."
    )
    parser.add_argument(
        "--version",
        type=str,
        default=Config.version,
        help="Model version to load from models/nousgpt_<version>.pt.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to a saved .pt checkpoint (overrides --version).",
    )
    parser.add_argument("--prompt", type=str, default="ROMEO:", help="Prompt string.")
    parser.add_argument(
        "--tokens", type=int, default=200, help="Number of tokens to generate."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device (cpu/cuda).",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or Path(f"models/nousgpt_{args.version}.pt")
    model, saved = load_checkpoint(checkpoint_path, args.device)
    block_size = saved["dimensions"][0]
    tokenizer_type = saved.get("tokenizer_type", "char")

    if tokenizer_type == "bpe":
        tokenizer = BPETokenizer.from_merges(saved["merges"])
        encode = tokenizer.encode
        decode = tokenizer.decode
        prompt = args.prompt
    else:
        chars = saved["chars"]
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}

        def encode(s: str) -> list[int]:
            return [stoi[c] for c in s]

        def decode(ids: list[int]) -> str:
            return "".join(itos[i] for i in ids)

        prompt = args.prompt if all(c in stoi for c in args.prompt) else chars[0]

    text = generate(
        model, prompt, encode, decode, block_size, args.device, count=args.tokens
    )
    print(text)


if __name__ == "__main__":
    main()
