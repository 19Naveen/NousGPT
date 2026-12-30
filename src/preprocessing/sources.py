"""Raw text source loaders (local/URL files and HuggingFace streaming)."""

from pathlib import Path
from urllib.request import urlretrieve

# Add new URL-backed text file sources here: name -> (default_path, download_url)
FILE_SOURCES: dict[str, tuple[Path, str]] = {
    "shakespeare": (
        Path("data/input.txt"),
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    ),
}

# Add new HuggingFace streaming sources here: name -> (dataset_name, subset, text_column, split)
HF_SOURCES: dict[str, tuple[str, str | None, str, str]] = {
    "fineweb": ("HuggingFaceFW/fineweb", "sample-10BT", "text", "train"),
    "fineweb_edu": ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "text", "train"),
    "wikipedia": ("wikimedia/wikipedia", "20231101.en", "text", "train"),
    "cosmopedia": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text", "train"),
    "python_code": ("codeparrot/codeparrot-clean", None, "content", "train"),
    "finemath": ("HuggingFaceTB/finemath", "finemath-4plus", "text", "train"),
    "gutenberg": ("sedthh/gutenberg_english", None, "TEXT", "train"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", None, "messages", "train_sft"),
}


import re

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_UNICODE_NL_RE = re.compile(r"[\u2028\u2029\x85]")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_document(text: str, special_tokens: tuple[str, ...] = ("<|user|>", "<|assistant|>", "<|end|>")) -> str:
    """Normalize raw text and strip invisible/special markers before appending real boundaries."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").replace("\xa0", " ")
    text = _UNICODE_NL_RE.sub("\n", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    for tok in special_tokens:
        if tok in text:
            text = text.replace(tok, "")
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def normalize_text_key(text: str) -> str:
    """Canonical lowercase alphanumeric key for exact dedup & eval-leakage checks."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def source_metadata(
    source: str,
    data_path: Path | None = None,
    stream_rows: int | None = None,
) -> dict:
    """Return canonical dataset identifier metadata for a configured source name."""
    if source in FILE_SOURCES:
        default_path, url = FILE_SOURCES[source]
        return {
            "name": source,
            "source_type": "file",
            "identifier": str(url),
            "subset": None,
            "split": "file",
            "path": str(data_path or default_path),
            "rows": None,
        }
    if source in HF_SOURCES:
        dataset_name, subset, text_column, split = HF_SOURCES[source]
        label = subset or source
        cache_path = (
            Path("data") / f"{label}_{stream_rows}rows.txt"
            if stream_rows is not None
            else None
        )
        return {
            "name": source,
            "source_type": "huggingface",
            "identifier": dataset_name,
            "subset": subset,
            "text_column": text_column,
            "split": split,
            "path": str(cache_path) if cache_path is not None else None,
            "rows": stream_rows,
        }
    valid = ", ".join([*FILE_SOURCES, *HF_SOURCES])
    raise ValueError(f"Unknown dataset source {source!r}. Choose from: {valid}")


def load_text_file(data_path: Path, url: str | None = None) -> str:
    """Read a local UTF-8 text file, downloading from `url` if missing."""
    data_path = Path(data_path)
    if not data_path.exists():
        if url is None:
            raise FileNotFoundError(f"Text file not found: {data_path}")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, data_path)
    return data_path.read_text(encoding="utf-8")


def format_messages(messages: list[dict[str, str]]) -> str:
    """Format validated user/assistant turns with special role/stop tokens.

    Returns an empty string for malformed conversations (empty turns, missing
    assistant reply, or fewer than 2 valid turns) so callers can skip & count them.
    """
    turns: list[str] = []
    has_assistant = False
    for m in messages:
        role = (m.get("role") or "").lower().strip()
        if role not in ("user", "assistant"):
            continue
        content = clean_document(m.get("content") or "")
        if not content:
            continue
        if role == "user":
            turns.append(f"<|user|>\n{content}")
        else:
            has_assistant = True
            turns.append(f"<|assistant|>\n{content}<|end|>")
    if not has_assistant or len(turns) < 2:
        return ""
    return "\n".join(turns)


def load_hf_sample(
    out_path: Path,
    dataset_name: str,
    subset: str | None = None,
    num_rows: int = 200,
    text_column: str = "text",
    split: str = "train",
) -> str:
    """Stream `num_rows` from any HuggingFace dataset without downloading the full corpus."""
    out_path = Path(out_path)
    if out_path.exists():
        return out_path.read_text(encoding="utf-8")

    from datasets import load_dataset as hf_load_dataset

    ds = hf_load_dataset(dataset_name, subset, split=split, streaming=True)
    parts: list[str] = []
    for i, sample in enumerate(ds):
        if i >= num_rows:
            break
        value = sample[text_column]
        if isinstance(value, list):
            value = format_messages(value)
        else:
            # Mark plain-document boundaries so the model stops bleeding across articles.
            value = f"{value}<|end|>"
        parts.append(value)

    text = "\n\n".join(parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text
