"""Generate text from a trained NousGPT checkpoint."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from configs.default import Config
from src.inference import generate, load_tokenizer
from src.training import checkpoint_path, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate text from a NousGPT checkpoint."
    )
    parser.add_argument(
        "--version",
        type=str,
        default=Config.version,
        help="Model version to load from models/<family>/nousgpt_<version>.pt.",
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

    ckpt = args.checkpoint or checkpoint_path(args.version, ROOT / "models")
    model, saved = load_checkpoint(ckpt, args.device)
    block_size = saved["dimensions"][0]
    encode, decode = load_tokenizer(saved)
    prompt = args.prompt
    if "chars" in saved and not set(prompt) <= set(saved["chars"]):
        prompt = saved["chars"][0]

    text = generate(
        model, prompt, encode, decode, block_size, args.device, count=args.tokens
    )
    print(text)


if __name__ == "__main__":
    main()
