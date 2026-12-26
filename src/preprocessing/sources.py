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
    "cosmopedia": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text", "train"),
    "fineweb": ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "text", "train"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", None, "messages", "train_sft"),
}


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
    """Format chat turns using special role/stop tokens for Stage-1 pretrain & Stage-2 SFT."""
    turns = []
    for m in messages:
        role = m["role"].lower()
        marker = "<|user|>" if role == "user" else "<|assistant|>"
        content = m["content"]
        suffix = "<|end|>" if role == "assistant" else ""
        turns.append(f"{marker}\n{content}{suffix}")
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
