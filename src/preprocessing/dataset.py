"""Dataset wrappers that tokenize text and serve train/val batches."""

import hashlib
from pathlib import Path

import torch

from .bpe import BPETokenizer
from .sources import FILE_SOURCES, HF_SOURCES, load_hf_sample, load_text_file

CACHE_DIR = Path("data/cache")


class _BaseTextDataset:
    def _init_splits(
        self, token_ids: list[int] | torch.Tensor, block_size: int, batch_size: int, device: str
    ) -> None:
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        data = (
            token_ids.to(dtype=torch.long)
            if isinstance(token_ids, torch.Tensor)
            else torch.tensor(token_ids, dtype=torch.long)
        )
        n = int(0.9 * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        source = self.train_data if split == "train" else self.val_data
        ix = torch.randint(len(source) - self.block_size, (self.batch_size,))
        x = torch.stack([source[i : i + self.block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + self.block_size + 1] for i in ix])
        return x.to(self.device), y.to(self.device)


class CharDataset(_BaseTextDataset):
    tokenizer_type = "char"

    def __init__(self, text: str, block_size: int, batch_size: int, device: str):
        self.text = text
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self._init_splits(self.encode(text), block_size, batch_size, device)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


class BPEDataset(_BaseTextDataset):
    tokenizer_type = "bpe"

    def __init__(
        self,
        text: str,
        block_size: int,
        batch_size: int,
        device: str,
        vocab_size: int = 512,
        bpe_train_chars: int = 100_000,
        cache_name: str = "default",
    ):
        self.text = text
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        shared_key = f"v{vocab_size}_t{bpe_train_chars}"
        merges_path = CACHE_DIR / f"bpe_merges_{shared_key}.pt"
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        tokens_path = CACHE_DIR / f"bpe_tokens_{cache_name}_{shared_key}_{text_hash}.pt"

        if merges_path.exists():
            merges = torch.load(merges_path, weights_only=True)
            self.tokenizer = BPETokenizer.from_merges(merges)
            print(f"Loaded cached BPE merges: {merges_path}")
        else:
            train_slice = text[:bpe_train_chars] if bpe_train_chars > 0 else text
            self.tokenizer = BPETokenizer.train(train_slice, vocab_size=vocab_size)
            torch.save(self.tokenizer.export_merges(), merges_path)
            print(f"Trained and cached BPE merges: {merges_path}")

        self.vocab_size = self.tokenizer.vocab_size

        if tokens_path.exists():
            token_ids = torch.load(tokens_path, weights_only=True)
            print(f"Loaded cached BPE tokens: {tokens_path}")
        else:
            token_ids = torch.tensor(self.encode(text), dtype=torch.long)
            torch.save(token_ids, tokens_path)
            print(f"Encoded and cached BPE tokens: {tokens_path}")

        self._init_splits(token_ids, block_size, batch_size, device)

    def encode(self, s: str) -> list[int]:
        return self.tokenizer.encode(s)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)


def load_dataset(
    data_path: Path,
    block_size: int,
    batch_size: int,
    device: str,
    tokenizer_type: str = "char",
    bpe_vocab_size: int = 512,
    bpe_train_chars: int = 100_000,
    source: str = "shakespeare",
    stream_rows: int = 200,
) -> CharDataset | BPEDataset:
    if source in FILE_SOURCES:
        default_path, url = FILE_SOURCES[source]
        text = load_text_file(data_path or default_path, url=url)
    elif source in HF_SOURCES:
        dataset_name, subset, text_column = HF_SOURCES[source]
        label = subset or source
        cache_path = Path("data") / f"{label}_{stream_rows}rows.txt"
        text = load_hf_sample(
            cache_path,
            dataset_name=dataset_name,
            subset=subset,
            num_rows=stream_rows,
            text_column=text_column,
        )
    else:
        valid = ", ".join([*FILE_SOURCES, *HF_SOURCES])
        raise ValueError(f"Unknown dataset source {source!r}. Choose from: {valid}")

    if tokenizer_type == "bpe":
        return BPEDataset(
            text,
            block_size=block_size,
            batch_size=batch_size,
            device=device,
            vocab_size=bpe_vocab_size,
            bpe_train_chars=bpe_train_chars,
            cache_name=source,
        )
    return CharDataset(text, block_size=block_size, batch_size=batch_size, device=device)
