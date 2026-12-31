"""Offline deduplicated, sharded binary dataset builder and memmap loader for NousGPT."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch

from .hf_bpe import HFBPE, SPECIAL_TOKENS
from .sources import HF_SOURCES, clean_document, source_metadata


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_doc_hash(text: str) -> bytes:
    """Compact SHA-256 digest of whitespace-normalized lowercase text for exact dedup."""
    norm = " ".join(text.lower().split())
    return hashlib.sha256(norm.encode("utf-8")).digest()


def _is_val_doc(doc_digest: bytes, val_ratio: float) -> bool:
    """Deterministic hash-based split so train/val stay stable across reruns."""
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    bucket = int.from_bytes(doc_digest[:4], "big") / 2**32
    return bucket < val_ratio


def _iter_hf_documents(source_name: str, max_docs: int | None = None) -> Iterable[str]:
    from datasets import load_dataset as hf_load_dataset

    dataset_name, subset, text_column, split = HF_SOURCES[source_name]
    ds = hf_load_dataset(
        dataset_name,
        subset,
        split=split,
        streaming=True,
    )
    for i, sample in enumerate(ds):
        if max_docs is not None and i >= max_docs:
            break
        val = sample.get(text_column)
        if isinstance(val, str):
            yield val


class _ShardWriter:
    """Streams token IDs into fixed-size binary shards (`uint16` or `int32`)."""

    def __init__(self, out_dir: Path, prefix: str, shard_tokens: int, dtype: np.dtype):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_tokens = max(1, shard_tokens)
        self.dtype = np.dtype(dtype)
        self.buf: list[int] = []
        self.shard_idx = 0
        self.total_tokens = 0
        self.shards: list[dict] = []
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, ids: list[int]) -> None:
        self.buf.extend(ids)
        while len(self.buf) >= self.shard_tokens:
            self._flush_chunk(self.buf[: self.shard_tokens])
            del self.buf[: self.shard_tokens]

    def _flush_chunk(self, chunk: list[int]) -> None:
        if not chunk:
            return
        name = f"{self.prefix}_{self.shard_idx:03d}.bin"
        path = self.out_dir / name
        arr = np.asarray(chunk, dtype=self.dtype)
        arr.tofile(path)
        self.shards.append(
            {
                "path": name,
                "tokens": int(arr.size),
                "bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            }
        )
        self.total_tokens += int(arr.size)
        self.shard_idx += 1

    def finalize(self) -> list[dict]:
        if self.buf:
            self._flush_chunk(self.buf)
            self.buf.clear()
        return self.shards


def _normalize_weights(weights: list[float]) -> list[float]:
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("weights must be non-negative and sum to > 0")
    total = sum(weights)
    return [float(w / total) for w in weights]


def prepare_sharded_corpus(
    out_dir: Path,
    sources: list[str],
    weights: list[float],
    target_total_tokens: int,
    vocab_size: int = 8192,
    val_ratio: float = 0.01,
    shard_tokens: int = 50_000_000,
    tokenizer_sample_chars: int = 5_000_000,
    max_docs_per_source: int | None = None,
    min_doc_chars: int = 50,
    source_iterators: dict[str, Callable[[], Iterable[str]]] | None = None,
    existing_tokenizer_path: Path | None = None,
) -> Path:
    """Download/collect sources, deduplicate globally, train a fresh HF BPE tokenizer on train docs only,
    write sharded binary train/val files per source, and save `manifest.json`.
    """
    if len(sources) != len(weights):
        raise ValueError(
            f"Expected {len(weights)} sources for weights, got {len(sources)}"
        )
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be in (0, 0.5)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_weights = _normalize_weights(weights)
    dtype = np.uint16 if vocab_size <= 65_535 else np.int32

    seen_hashes: set[bytes] = set()
    global_dedup = {"total_seen": 0, "skipped_empty": 0, "skipped_short": 0, "skipped_dup": 0, "kept": 0}
    raw_dir = out_dir / "_raw_tmp"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: clean, globally deduplicate, split deterministically into train/val raw temp files,
    # and collect a balanced train-only sample for tokenizer training.
    per_source_stats: dict[str, dict] = {}
    tok_samples: list[str] = []
    per_source_tok_cap = max(1, tokenizer_sample_chars // len(sources))
    est_chars_per_tok = 4.0

    for name, w in zip(sources, norm_weights):
        target_toks = max(1, int(round(target_total_tokens * w)))
        # Collect slightly over target_toks for val headroom (approx chars).
        target_train_chars = int(target_toks * est_chars_per_tok * 1.15)
        train_raw = raw_dir / f"{name}_train.jsonl"
        val_raw = raw_dir / f"{name}_val.jsonl"

        stats = {
            "total_seen": 0,
            "skipped_empty": 0,
            "skipped_short": 0,
            "skipped_dup": 0,
            "docs_train": 0,
            "docs_val": 0,
            "chars_train": 0,
            "chars_val": 0,
            "target_tokens": target_toks,
        }
        tok_buf: list[str] = []
        tok_chars = 0

        if source_iterators is not None:
            docs_iter = source_iterators[name]()
        else:
            docs_iter = _iter_hf_documents(name, max_docs=max_docs_per_source)

        with train_raw.open("w", encoding="utf-8") as f_tr, val_raw.open(
            "w", encoding="utf-8"
        ) as f_va:
            for raw_doc in docs_iter:
                stats["total_seen"] += 1
                global_dedup["total_seen"] += 1
                if not isinstance(raw_doc, str):
                    stats["skipped_empty"] += 1
                    global_dedup["skipped_empty"] += 1
                    continue
                doc = clean_document(raw_doc)
                if not doc:
                    stats["skipped_empty"] += 1
                    global_dedup["skipped_empty"] += 1
                    continue
                if len(doc) < min_doc_chars:
                    stats["skipped_short"] += 1
                    global_dedup["skipped_short"] += 1
                    continue

                digest = _norm_doc_hash(doc)
                if digest in seen_hashes:
                    stats["skipped_dup"] += 1
                    global_dedup["skipped_dup"] += 1
                    continue
                seen_hashes.add(digest)
                global_dedup["kept"] += 1

                is_val = _is_val_doc(digest, val_ratio)
                record = json.dumps(doc, ensure_ascii=False) + "\n"
                if is_val:
                    f_va.write(record)
                    stats["docs_val"] += 1
                    stats["chars_val"] += len(doc)
                else:
                    f_tr.write(record)
                    stats["docs_train"] += 1
                    stats["chars_train"] += len(doc)
                    if existing_tokenizer_path is None and tok_chars < per_source_tok_cap:
                        take = doc[: per_source_tok_cap - tok_chars]
                        tok_buf.append(take)
                        tok_chars += len(take)

                if stats["chars_train"] >= target_train_chars and stats["docs_val"] >= 1:
                    break
                if stats["total_seen"] % 50_000 == 0:
                    pct = stats["chars_train"] / max(1, target_train_chars) * 100
                    print(
                        f"[prepare] {name} progress: seen={stats['total_seen']:,} "
                        f"train={stats['docs_train']:,} dup={stats['skipped_dup']:,} ({pct:.1f}%)",
                        flush=True,
                    )

        if tok_buf:
            tok_samples.append("\n".join(tok_buf))
        per_source_stats[name] = stats
        print(
            f"[prepare] {name}: train_docs={stats['docs_train']:,} val_docs={stats['docs_val']:,} "
            f"dup_skipped={stats['skipped_dup']:,} chars_train={stats['chars_train']:,}",
            flush=True,
        )

    # Train (or load) tokenizer from training split ONLY (zero val leakage).
    tok_path = out_dir / "tokenizer.json"
    if existing_tokenizer_path is not None:
        tokenizer = HFBPE.from_json(Path(existing_tokenizer_path).read_text(encoding="utf-8"))
        tok_path.write_text(tokenizer.to_json(), encoding="utf-8")
        print(f"[prepare] Copied existing tokenizer from {existing_tokenizer_path} -> {tok_path}")
    else:
        if not tok_samples:
            raise ValueError("No training documents collected to train tokenizer")
        tokenizer = HFBPE.train(
            tok_samples, vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS
        )
        tok_path.write_text(tokenizer.to_json(), encoding="utf-8")
        print(f"[prepare] Trained fresh HF BPE tokenizer (V={tokenizer.vocab_size}) -> {tok_path}")

    tok_sha256 = _sha256_file(tok_path)
    end_id = tokenizer.token_id("<|end|>")
    if end_id is None:
        raise ValueError("Tokenizer is missing <|end|> special token")

    # Pass 2: tokenize into sharded uint16/int32 binary files per source and clean up temp JSONL.
    manifest_sources = []
    for name, w in zip(sources, norm_weights):
        stats = per_source_stats[name]
        src_dir = out_dir / name
        train_writer = _ShardWriter(src_dir, "train", shard_tokens=shard_tokens, dtype=dtype)
        val_writer = _ShardWriter(src_dir, "val", shard_tokens=shard_tokens, dtype=dtype)

        train_raw = raw_dir / f"{name}_train.jsonl"
        val_raw = raw_dir / f"{name}_val.jsonl"

        with train_raw.open("r", encoding="utf-8") as f_tr:
            for line in f_tr:
                doc = json.loads(line)
                ids = tokenizer.encode(doc)
                ids.append(end_id)
                train_writer.add(ids)
        with val_raw.open("r", encoding="utf-8") as f_va:
            for line in f_va:
                doc = json.loads(line)
                ids = tokenizer.encode(doc)
                ids.append(end_id)
                val_writer.add(ids)

        train_shards = train_writer.finalize()
        val_shards = val_writer.finalize()
        train_raw.unlink(missing_ok=True)
        val_raw.unlink(missing_ok=True)

        total_toks = train_writer.total_tokens + val_writer.total_tokens
        total_chars = stats["chars_train"] + stats["chars_val"]
        cpt = round(total_chars / total_toks, 4) if total_toks > 0 else 0.0

        meta = (
            source_metadata(name, stream_rows=stats["total_seen"])
            if name in HF_SOURCES
            else {
                "name": name,
                "source_type": "custom",
                "identifier": name,
                "subset": None,
                "split": "train",
                "path": None,
                "rows": stats["total_seen"],
            }
        )
        meta.update(
            {
                "mix_weight": w,
                "docs_train": stats["docs_train"],
                "docs_val": stats["docs_val"],
                "dedup": {
                    "total_seen": stats["total_seen"],
                    "skipped_empty": stats["skipped_empty"],
                    "skipped_short": stats["skipped_short"],
                    "skipped_dup": stats["skipped_dup"],
                },
                "chars_train": stats["chars_train"],
                "chars_val": stats["chars_val"],
                "tokens_train": train_writer.total_tokens,
                "tokens_val": val_writer.total_tokens,
                "chars_per_tok": cpt,
                "train_shards": [
                    {**s, "path": f"{name}/{s['path']}"} for s in train_shards
                ],
                "val_shards": [
                    {**s, "path": f"{name}/{s['path']}"} for s in val_shards
                ],
            }
        )
        print(
            f"[prepare] Tokenized {name}: train={train_writer.total_tokens:,} "
            f"val={val_writer.total_tokens:,} toks ({cpt:.2f} ch/tok)",
            flush=True,
        )
        manifest_sources.append(meta)

    try:
        raw_dir.rmdir()
    except OSError:
        pass

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dtype": np.dtype(dtype).name,
        "doc_boundary_token": "<|end|>",
        "doc_boundary_id": end_id,
        "val_ratio": val_ratio,
        "target_total_tokens": int(target_total_tokens),
        "tokenizer": {
            "type": "hf_bpe",
            "path": "tokenizer.json",
            "vocab_size": tokenizer.vocab_size,
            "sha256": tok_sha256,
        },
        "mix_weights": {name: w for name, w in zip(sources, norm_weights)},
        "dedup": {
            "method": "sha256(lowercase_collapsed_whitespace)",
            "cross_source": True,
            **global_dedup,
        },
        "sources": manifest_sources,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[prepare] Wrote manifest -> {manifest_path}")
    return manifest_path


class _MemmapPool:
    """Presents one or more binary shards as a single sliceable token pool."""

    def __init__(self, arrays: list[np.ndarray]):
        self.arrays = arrays
        self.lengths = [int(a.size) for a in arrays]
        self.total = sum(self.lengths)

    def __len__(self) -> int:
        return self.total

    def sample_windows(self, count: int, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.total <= block_size:
            raise ValueError(
                f"Shard pool has {self.total} tokens, must be > block_size ({block_size})"
            )
        # Pick shards proportional to valid window counts so sampling is uniform.
        valid = [max(0, n - block_size) for n in self.lengths]
        total_valid = sum(valid)
        if total_valid <= 0:
            raise ValueError(
                f"No individual shard exceeds block_size ({block_size}); lengths={self.lengths}"
            )
        probs = torch.tensor(valid, dtype=torch.float) / total_valid
        shard_picks = torch.multinomial(probs, count, replacement=True).tolist()

        xs = np.empty((count, block_size), dtype=np.int64)
        ys = np.empty((count, block_size), dtype=np.int64)
        for row, s_idx in enumerate(shard_picks):
            arr = self.arrays[s_idx]
            start = int(torch.randint(arr.size - block_size, (1,)).item())
            chunk = arr[start : start + block_size + 1]
            xs[row] = chunk[:-1]
            ys[row] = chunk[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


class ShardedTextDataset:
    """Memmap-backed multi-source dataset loaded from a `prepare_data.py` manifest."""

    tokenizer_type = "hf_bpe"

    def __init__(
        self,
        manifest_path: Path,
        block_size: int,
        batch_size: int,
        device: str,
        weights_override: list[float] | None = None,
        verify_hashes: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Shard manifest not found: {self.manifest_path}. "
                "Run scripts/data/prepare_data.py before starting the GPU training session."
            )
        raw_bytes = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        self.manifest = json.loads(raw_bytes.decode("utf-8"))
        self.root = self.manifest_path.parent
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

        tok_info = self.manifest["tokenizer"]
        tok_path = self.root / tok_info["path"]
        if verify_hashes and _sha256_file(tok_path) != tok_info["sha256"]:
            raise ValueError(f"Tokenizer hash mismatch for {tok_path}")
        self.tokenizer = HFBPE.from_json(tok_path.read_text(encoding="utf-8"))
        self.tokenizer_hash = tok_info["sha256"]
        self.vocab_size = self.tokenizer.vocab_size

        dtype = np.dtype(self.manifest["dtype"])
        self.source_names: list[str] = []
        self.train_pools: dict[str, _MemmapPool] = {}
        self.val_pools: dict[str, _MemmapPool] = {}
        self.unique_tokens: dict[str, int] = {}
        self.chars_per_tok: dict[str, float] = {}
        self.source_provenance: list[dict] = []
        manifest_weights: list[float] = []

        for src in self.manifest["sources"]:
            name = src["name"]
            self.source_names.append(name)
            manifest_weights.append(float(src["mix_weight"]))

            tr_arrays = []
            for s in src["train_shards"]:
                p = self.root / s["path"]
                if verify_hashes and _sha256_file(p) != s["sha256"]:
                    raise ValueError(f"Train shard hash mismatch for {p}")
                tr_arrays.append(np.memmap(p, dtype=dtype, mode="r"))
            va_arrays = []
            for s in src["val_shards"]:
                p = self.root / s["path"]
                if verify_hashes and _sha256_file(p) != s["sha256"]:
                    raise ValueError(f"Val shard hash mismatch for {p}")
                va_arrays.append(np.memmap(p, dtype=dtype, mode="r"))

            self.train_pools[name] = _MemmapPool(tr_arrays)
            self.val_pools[name] = _MemmapPool(va_arrays)
            tot = int(src["tokens_train"] + src["tokens_val"])
            self.unique_tokens[name] = tot
            self.chars_per_tok[name] = float(src.get("chars_per_tok", 0.0))

            self.source_provenance.append(
                {
                    "name": name,
                    "source_type": src.get("source_type"),
                    "identifier": src.get("identifier"),
                    "subset": src.get("subset"),
                    "split": src.get("split"),
                    "rows": src.get("rows"),
                    "docs_train": src.get("docs_train"),
                    "docs_val": src.get("docs_val"),
                    "dedup": src.get("dedup"),
                    "train_tokens": int(src["tokens_train"]),
                    "val_tokens": int(src["tokens_val"]),
                    "tokens": tot,
                    "chars_per_tok": float(src.get("chars_per_tok", 0.0)),
                    "train_shards": [s["sha256"][:16] for s in src["train_shards"]],
                    "val_shards": [s["sha256"][:16] for s in src["val_shards"]],
                }
            )

        if weights_override is not None:
            if len(weights_override) != len(self.source_names):
                raise ValueError(
                    f"Expected {len(self.source_names)} weights, got {len(weights_override)}"
                )
            self.weights = _normalize_weights(weights_override)
        else:
            self.weights = _normalize_weights(manifest_weights)

        for entry, w in zip(self.source_provenance, self.weights):
            entry["mix_weight"] = w

        self.train_data_len = sum(len(p) for p in self.train_pools.values())
        self.val_data_len = sum(len(p) for p in self.val_pools.values())

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def get_source_batch(
        self, source_name: str, split: str, count: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pool = self.train_pools[source_name] if split == "train" else self.val_pools[source_name]
        x, y = pool.sample_windows(count or self.batch_size, self.block_size)
        return x.to(self.device), y.to(self.device)

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.source_names) == 1:
            return self.get_source_batch(self.source_names[0], split, self.batch_size)
        counts = torch.multinomial(
            torch.tensor(self.weights, dtype=torch.float),
            self.batch_size,
            replacement=True,
        ).bincount(minlength=len(self.source_names))
        xs, ys = [], []
        for name, k in zip(self.source_names, counts.tolist()):
            if k > 0:
                x, y = self.get_source_batch(name, split, k)
                xs.append(x)
                ys.append(y)
        return torch.cat(xs), torch.cat(ys)

    def get_val_batches_by_source(
        self, eval_batches: int, eval_seed: int
    ) -> dict[str, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Deterministically sample held-out validation batches for each source separately."""
        prev_state = torch.get_rng_state()
        try:
            torch.manual_seed(eval_seed)
            out: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            for name in self.source_names:
                pool = self.val_pools[name]
                if len(pool) <= self.block_size:
                    continue
                out[name] = [
                    self.get_source_batch(name, "val", self.batch_size)
                    for _ in range(eval_batches)
                ]
            return out
        finally:
            torch.set_rng_state(prev_state)
