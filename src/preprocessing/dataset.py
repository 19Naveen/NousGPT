"""Dataset wrappers that tokenize text and serve train/val batches."""

import hashlib
import json
import os
from pathlib import Path

import torch

from .bpe import BPETokenizer
from .hf_bpe import HFBPE
from .sources import (
    FILE_SOURCES,
    HF_SOURCES,
    load_hf_sample,
    load_text_file,
    source_metadata,
)

CACHE_DIR = Path("data/cache")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _attach_provenance(
    dataset,
    named_texts: list[tuple[str, str]],
    splits: list[tuple[torch.Tensor, torch.Tensor]],
    tokenizer_hash: str,
    source_meta: list[dict] | None = None,
) -> None:
    meta_by_name = {m["name"]: dict(m) for m in (source_meta or [])}
    dataset.source_names = [name for name, _ in named_texts]
    dataset.tokenizer_hash = tokenizer_hash
    dataset.unique_tokens = {}
    dataset.chars_per_tok = {}
    dataset.source_provenance = []

    for (name, raw_text), (tr, va), weight in zip(
        named_texts, splits, dataset.weights
    ):
        total_toks = int(len(tr) + len(va))
        chars = len(raw_text)
        cpt = round(chars / total_toks, 4) if total_toks > 0 else 0.0
        dataset.unique_tokens[name] = total_toks
        dataset.chars_per_tok[name] = cpt

        entry = meta_by_name.get(
            name,
            {
                "name": name,
                "source_type": "inline",
                "identifier": name,
                "subset": None,
                "split": None,
                "path": None,
                "rows": None,
            },
        )
        entry.update(
            {
                "sha256": _sha256_text(raw_text),
                "chars": chars,
                "tokens": total_toks,
                "train_tokens": int(len(tr)),
                "val_tokens": int(len(va)),
                "chars_per_tok": cpt,
                "mix_weight": float(weight),
            }
        )
        dataset.source_provenance.append(entry)


class _BaseTextDataset:
    def _init_splits(
        self,
        token_ids: list[int] | torch.Tensor,
        block_size: int,
        batch_size: int,
        device: str,
    ) -> None:
        self._init_split_list(
            [self._split_tensor(token_ids)], block_size, batch_size, device
        )

    @staticmethod
    def _split_tensor(
        token_ids: list[int] | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = (
            token_ids.to(dtype=torch.long)
            if isinstance(token_ids, torch.Tensor)
            else torch.tensor(token_ids, dtype=torch.long)
        )
        n = int(0.9 * len(data))
        return data[:n], data[n:]

    def _init_split_list(
        self,
        splits: list[tuple[torch.Tensor, torch.Tensor]],
        block_size: int,
        batch_size: int,
        device: str,
        weights: list[float] | None = None,
    ) -> None:
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.train_splits = [tr for tr, _ in splits]
        self.val_splits = [va for _, va in splits]
        self.train_data = torch.cat(self.train_splits)
        self.val_data = torch.cat(self.val_splits)

        if weights is None:
            sizes = [len(t) for t in self.train_splits]
            total = sum(sizes)
            self.weights = [s / total for s in sizes]
        else:
            if len(weights) != len(splits):
                raise ValueError(
                    f"Expected {len(splits)} weights for {len(splits)} sources, got {len(weights)}"
                )
            if any(w < 0 for w in weights) or sum(weights) <= 0:
                raise ValueError("weights must be non-negative and sum to > 0")
            total = sum(weights)
            self.weights = [w / total for w in weights]

    def _sample_from(
        self, pool: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(pool) <= self.block_size:
            raise ValueError(
                f"Split has {len(pool)} tokens, must be > block_size ({self.block_size})"
            )
        ix = torch.randint(len(pool) - self.block_size, (count,))
        x = torch.stack([pool[i : i + self.block_size] for i in ix])
        y = torch.stack([pool[i + 1 : i + self.block_size + 1] for i in ix])
        return x, y

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        pools = self.train_splits if split == "train" else self.val_splits
        if len(pools) == 1:
            x, y = self._sample_from(pools[0], self.batch_size)
            return x.to(self.device), y.to(self.device)

        counts = torch.multinomial(
            torch.tensor(self.weights, dtype=torch.float),
            self.batch_size,
            replacement=True,
        ).bincount(minlength=len(pools))
        xs, ys = [], []
        for pool, k in zip(pools, counts.tolist()):
            if k > 0:
                x, y = self._sample_from(pool, k)
                xs.append(x)
                ys.append(y)
        return torch.cat(xs).to(self.device), torch.cat(ys).to(self.device)


class CharDataset(_BaseTextDataset):
    tokenizer_type = "char"

    def __init__(
        self,
        text: str | list[tuple[str, str]],
        block_size: int,
        batch_size: int,
        device: str,
        weights: list[float] | None = None,
        source_meta: list[dict] | None = None,
    ):
        named_texts = text if isinstance(text, list) else [("default", text)]
        self.text = "\n\n".join(t for _, t in named_texts)
        self.chars = sorted(set(self.text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        splits = [self._split_tensor(self.encode(t)) for _, t in named_texts]
        self._init_split_list(splits, block_size, batch_size, device, weights=weights)
        tok_hash = _sha256_text(json.dumps(self.chars, ensure_ascii=False))
        _attach_provenance(self, named_texts, splits, tok_hash, source_meta=source_meta)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


class BPEDataset(_BaseTextDataset):
    tokenizer_type = "bpe"

    def __init__(
        self,
        text: str | list[tuple[str, str]],
        block_size: int,
        batch_size: int,
        device: str,
        vocab_size: int = 512,
        bpe_train_chars: int = 100_000,
        cache_name: str = "default",
        weights: list[float] | None = None,
        source_meta: list[dict] | None = None,
    ):
        named_texts = text if isinstance(text, list) else [(cache_name, text)]
        self.text = "\n\n".join(t for _, t in named_texts)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        shared_key = f"v{vocab_size}_t{bpe_train_chars}"
        merges_path = CACHE_DIR / f"bpe_merges_{shared_key}.pt"

        if merges_path.exists():
            merges = torch.load(merges_path, weights_only=True)
            self.tokenizer = BPETokenizer.from_merges(merges)
            print(f"Loaded cached BPE merges: {merges_path}")
        else:
            if bpe_train_chars > 0:
                per_source = max(1, bpe_train_chars // len(named_texts))
                train_slice = "\n\n".join(t[:per_source] for _, t in named_texts)
            else:
                train_slice = self.text
            self.tokenizer = BPETokenizer.train(train_slice, vocab_size=vocab_size)
            torch.save(self.tokenizer.export_merges(), merges_path)
            print(f"Trained and cached BPE merges: {merges_path}")

        self.vocab_size = self.tokenizer.vocab_size

        splits: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name, source_text in named_texts:
            text_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:12]
            tokens_path = CACHE_DIR / f"bpe_tokens_{name}_{shared_key}_{text_hash}.pt"
            if tokens_path.exists():
                token_ids = torch.load(tokens_path, weights_only=True)
                print(f"Loaded cached BPE tokens: {tokens_path}")
            else:
                token_ids = torch.tensor(self.encode(source_text), dtype=torch.long)
                torch.save(token_ids, tokens_path)
                print(f"Encoded and cached BPE tokens: {tokens_path}")
            splits.append(self._split_tensor(token_ids))

        self._init_split_list(splits, block_size, batch_size, device, weights=weights)
        merges_serial = json.dumps(
            [[list(pair), idx] for pair, idx in self.tokenizer.export_merges()]
        )
        tok_hash = _sha256_text(merges_serial)
        _attach_provenance(self, named_texts, splits, tok_hash, source_meta=source_meta)

    def encode(self, s: str) -> list[int]:
        return self.tokenizer.encode(s)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)


class HFBPEDataset(_BaseTextDataset):
    """Fast byte-level BPE dataset backed by HuggingFace `tokenizers`."""

    tokenizer_type = "hf_bpe"

    def __init__(
        self,
        text: str | list[tuple[str, str]],
        block_size: int,
        batch_size: int,
        device: str,
        vocab_size: int = 8192,
        bpe_train_chars: int = 0,
        cache_name: str = "default",
        weights: list[float] | None = None,
        source_meta: list[dict] | None = None,
    ):
        named_texts = text if isinstance(text, list) else [(cache_name, text)]
        self.text = "\n\n".join(t for _, t in named_texts)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        sources_hash = hashlib.sha256(
            "|".join(name for name, _ in named_texts).encode("utf-8")
        ).hexdigest()[:8]
        tok_path = CACHE_DIR / f"hf_bpe_v{vocab_size}_{sources_hash}.json"

        if tok_path.exists():
            self.tokenizer = HFBPE.from_json(tok_path.read_text(encoding="utf-8"))
            print(f"Loaded cached HF BPE tokenizer: {tok_path}")
        else:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            # Cap per-source sample to 10M chars (~20 MB total) so Rust BpeTrainer stays <1 GB RAM.
            per_source = (
                max(1, bpe_train_chars // len(named_texts))
                if bpe_train_chars > 0
                else 10_000_000
            )
            train_texts = [t[:per_source] for _, t in named_texts]
            self.tokenizer = HFBPE.train(train_texts, vocab_size=vocab_size)
            tok_path.write_text(self.tokenizer.to_json(), encoding="utf-8")
            print(f"Trained and cached HF BPE tokenizer: {tok_path}")

        self.vocab_size = self.tokenizer.vocab_size

        splits: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name, source_text in named_texts:
            text_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:12]
            tokens_path = CACHE_DIR / f"hf_bpe_tokens_{name}_v{vocab_size}_{text_hash}.pt"
            if tokens_path.exists():
                token_ids = torch.load(tokens_path, weights_only=True)
                print(f"Loaded cached HF BPE tokens: {tokens_path}")
            else:
                chunks: list[torch.Tensor] = []
                step = 2_000_000
                start = 0
                while start < len(source_text):
                    end = min(start + step, len(source_text))
                    if end < len(source_text):
                        nl = source_text.find("\n", end)
                        if nl != -1:
                            end = nl + 1
                    chunks.append(
                        torch.tensor(self.encode(source_text[start:end]), dtype=torch.long)
                    )
                    start = end
                token_ids = torch.cat(chunks)
                torch.save(token_ids, tokens_path)
                print(f"Encoded and cached HF BPE tokens: {tokens_path}")
            splits.append(self._split_tensor(token_ids))

        self._init_split_list(splits, block_size, batch_size, device, weights=weights)
        tok_hash = _sha256_text(self.tokenizer.to_json())
        _attach_provenance(self, named_texts, splits, tok_hash, source_meta=source_meta)

    def encode(self, s: str) -> list[int]:
        return self.tokenizer.encode(s)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)


def _load_source_text(source: str, data_path: Path, stream_rows: int) -> str:
    if source in FILE_SOURCES:
        default_path, url = FILE_SOURCES[source]
        return load_text_file(data_path or default_path, url=url)
    if source in HF_SOURCES:
        dataset_name, subset, text_column, split = HF_SOURCES[source]
        label = subset or source
        cache_path = Path("data") / f"{label}_{stream_rows}rows.txt"
        return load_hf_sample(
            cache_path,
            dataset_name=dataset_name,
            subset=subset,
            num_rows=stream_rows,
            text_column=text_column,
            split=split,
        )
    valid = ", ".join([*FILE_SOURCES, *HF_SOURCES])
    raise ValueError(f"Unknown dataset source {source!r}. Choose from: {valid}")


def load_dataset(
    data_path: Path,
    block_size: int,
    batch_size: int,
    device: str,
    tokenizer_type: str = "char",
    bpe_vocab_size: int = 512,
    bpe_train_chars: int = 100_000,
    source: str | list[str] = "shakespeare",
    stream_rows: int = 200,
    weights: list[float] | None = None,
) -> CharDataset | BPEDataset | HFBPEDataset:
    sources = [source] if isinstance(source, str) else list(source)
    if not sources:
        raise ValueError("At least one dataset source is required")
    source_meta = [
        source_metadata(name, data_path=data_path if name in FILE_SOURCES else None, stream_rows=stream_rows)
        for name in sources
    ]
    named_texts = [
        (name, _load_source_text(name, data_path, stream_rows)) for name in sources
    ]

    if tokenizer_type == "hf_bpe":
        return HFBPEDataset(
            named_texts,
            block_size=block_size,
            batch_size=batch_size,
            device=device,
            vocab_size=bpe_vocab_size,
            bpe_train_chars=bpe_train_chars,
            cache_name=sources[0],
            weights=weights,
            source_meta=source_meta,
        )
    if tokenizer_type == "bpe":
        return BPEDataset(
            named_texts,
            block_size=block_size,
            batch_size=batch_size,
            device=device,
            vocab_size=bpe_vocab_size,
            bpe_train_chars=bpe_train_chars,
            cache_name=sources[0],
            weights=weights,
            source_meta=source_meta,
        )
    return CharDataset(
        named_texts,
        block_size=block_size,
        batch_size=batch_size,
        device=device,
        weights=weights,
        source_meta=source_meta,
    )
