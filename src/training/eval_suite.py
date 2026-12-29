"""Fixed, tokenizer-agnostic evaluation suite for comparing NousGPT versions fairly.

Design rules:
1. Never mix distinct objectives (e.g., plain next-token LM vs. assistant-only SFT)
   into a single score or leaderboard.
2. Score every model on the exact same UTF-8 documents (identified by suite SHA-256)
   and report bits/byte (BPB) and bits/char (BPC) alongside per-token NLL/PPL.
   Only BPB and BPC are comparable across different tokenizers; per-token PPL is not.
"""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from ..preprocessing import BPETokenizer, HFBPE, format_messages
from .checkpoint import load_checkpoint

DEFAULT_SUITE_PATH = Path("eval/fixed_suite_v1.jsonl")
SUITE_VERSION = "nousgpt_eval_v1"


def load_eval_suite(path: Path = DEFAULT_SUITE_PATH) -> tuple[list[dict], str]:
    """Load JSONL evaluation suite and return (items, sha256_hex)."""
    path = Path(path)
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    items = []
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        track = item.get("track")
        domain = item.get("domain", "default")
        if track not in ("lm", "assistant_only"):
            raise ValueError(
                f"{path}:{line_no}: unsupported track {track!r} (expected 'lm' or 'assistant_only')"
            )
        if track == "lm" and "text" not in item:
            raise ValueError(f"{path}:{line_no}: 'lm' item requires 'text'")
        if track == "assistant_only" and "messages" not in item:
            raise ValueError(f"{path}:{line_no}: 'assistant_only' item requires 'messages'")
        item["domain"] = domain
        items.append(item)
    if not items:
        raise ValueError(f"Evaluation suite {path} is empty")
    return items, sha256


class _CharAdapter:
    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def token_id(self, token: str) -> int | None:
        return None


class _BPEAdapter:
    def __init__(self, merges):
        self.tok = BPETokenizer.from_merges(merges)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def token_id(self, token: str) -> int | None:
        return None


def _build_tokenizer(saved: dict):
    tok_type = saved.get("tokenizer_type", "char")
    if tok_type == "hf_bpe":
        return HFBPE.from_json(saved["tokenizer_json"]), hashlib.sha256(
            saved["tokenizer_json"].encode("utf-8")
        ).hexdigest()
    if tok_type == "bpe":
        merges = saved["merges"]
        h = hashlib.sha256(
            json.dumps([[list(p), i] for p, i in merges]).encode("utf-8")
        ).hexdigest()
        return _BPEAdapter(merges), h
    chars = saved["chars"]
    h = hashlib.sha256(json.dumps(chars, ensure_ascii=False).encode("utf-8")).hexdigest()
    return _CharAdapter(chars), h


def _build_assistant_mask(
    token_ids: list[int], user_id: int, assistant_id: int, end_id: int
) -> list[bool]:
    mask = [False] * len(token_ids)
    in_assistant = False
    for i, tid in enumerate(token_ids):
        if tid == assistant_id:
            in_assistant = True
        elif tid == end_id:
            if in_assistant:
                mask[i] = True
            in_assistant = False
        elif tid == user_id:
            in_assistant = False
        elif in_assistant:
            mask[i] = True
    return mask


def _encode_chat_fallback(
    messages: list[dict[str, str]], tokenizer
) -> tuple[list[int], list[bool], int, int]:
    """Encode Role:\ncontent chat turns for tokenizers without special role tokens."""
    ids: list[int] = []
    mask: list[bool] = []
    assistant_chars = 0
    assistant_bytes = 0
    for i, m in enumerate(messages):
        prefix = ("\n\n" if i > 0 else "") + f"{m['role'].capitalize()}:\n"
        content = m["content"]
        p_ids = tokenizer.encode(prefix)
        c_ids = tokenizer.encode(content)
        ids.extend(p_ids)
        mask.extend([False] * len(p_ids))
        ids.extend(c_ids)
        is_asst = m["role"].lower() == "assistant"
        mask.extend([is_asst] * len(c_ids))
        if is_asst:
            assistant_chars += len(content)
            assistant_bytes += len(content.encode("utf-8"))
    return ids, mask, assistant_chars, assistant_bytes


@torch.no_grad()
def score_token_sequence(
    model: torch.nn.Module,
    token_ids: list[int],
    block_size: int,
    device: str,
    target_mask: list[bool] | None = None,
    use_amp: bool = False,
) -> tuple[float, int]:
    """Score every target token exactly once using sliding context windows.

    Returns (total_nll_nats, num_tokens_scored).
    """
    n = len(token_ids)
    if n < 2:
        return 0.0, 0

    ids = torch.tensor(token_ids, dtype=torch.long)
    mask = (
        torch.tensor(target_mask, dtype=torch.bool)
        if target_mask is not None
        else torch.ones(n, dtype=torch.bool)
    )
    stride = max(1, block_size // 2)
    total_nll = 0.0
    total_tokens = 0
    prev_end = 0

    for begin in range(0, n - 1, stride):
        end = min(begin + block_size + 1, n)
        x = ids[begin : end - 1].unsqueeze(0).to(device)
        y = ids[begin + 1 : end].clone()
        m = mask[begin + 1 : end].clone()

        # Score only tokens beyond prev_end so each target token is counted once.
        skip = max(0, prev_end - (begin + 1))
        if skip > 0:
            m[:skip] = False

        if m.any():
            y_masked = y.masked_fill(~m, -100).to(device)
            with torch.amp.autocast(
                "cuda", dtype=torch.float16, enabled=use_amp and x.is_cuda
            ):
                logits = model(x)
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y_masked.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            total_nll += float(nll.item())
            total_tokens += int(m.sum().item())

        prev_end = end
        if end == n:
            break

    return total_nll, total_tokens


def _finalize_bucket(bucket: dict) -> dict:
    toks = bucket["tokens_scored"]
    chars = bucket["chars_scored"]
    nbytes = bucket["bytes_scored"]
    nll = bucket["total_nll_nats"]
    mean_nll = (nll / toks) if toks > 0 else float("nan")
    bpc = (nll / (math.log(2.0) * chars)) if chars > 0 else float("nan")
    bpb = (nll / (math.log(2.0) * nbytes)) if nbytes > 0 else float("nan")
    return {
        "docs": bucket["docs"],
        "tokens_scored": toks,
        "chars_scored": chars,
        "bytes_scored": nbytes,
        "total_nll_nats": round(nll, 4),
        "nll_nats_per_token": round(mean_nll, 6) if toks > 0 else None,
        "ppl_per_token": round(math.exp(mean_nll), 4) if toks > 0 and mean_nll < 50 else None,
        "bits_per_char": round(bpc, 6) if chars > 0 else None,
        "bits_per_byte": round(bpb, 6) if nbytes > 0 else None,
    }


def _new_bucket() -> dict:
    return {
        "docs": 0,
        "tokens_scored": 0,
        "chars_scored": 0,
        "bytes_scored": 0,
        "total_nll_nats": 0.0,
    }


def _add_to_bucket(bucket: dict, nll: float, toks: int, chars: int, nbytes: int) -> None:
    bucket["docs"] += 1
    bucket["total_nll_nats"] += nll
    bucket["tokens_scored"] += toks
    bucket["chars_scored"] += chars
    bucket["bytes_scored"] += nbytes


def evaluate_checkpoint(
    ckpt_path: Path,
    suite_path: Path = DEFAULT_SUITE_PATH,
    device: str = "cpu",
    use_amp: bool = False,
) -> dict:
    """Evaluate a saved NousGPT checkpoint against a fixed evaluation suite."""
    ckpt_path = Path(ckpt_path)
    items, suite_sha256 = load_eval_suite(suite_path)

    try:
        model, saved = load_checkpoint(ckpt_path, device)
    except RuntimeError as exc:
        if "attention.heads." in str(exc) or "attention.qkv.weight" in str(exc):
            raise ValueError(
                f"{ckpt_path} uses a legacy unpacked attention layout (pre-v2.1). "
                "The current loader and fixed eval suite target packed-QKV checkpoints (v2.1+)."
            ) from exc
        raise

    tokenizer, tok_hash = _build_tokenizer(saved)
    block_size, n_embd, n_head, n_layer = saved["dimensions"]
    user_id = tokenizer.token_id("<|user|>")
    assistant_id = tokenizer.token_id("<|assistant|>")
    end_id = tokenizer.token_id("<|end|>")
    has_special_chat = None not in (user_id, assistant_id, end_id)

    tracks_raw: dict[str, dict[str, dict]] = {}
    for item in items:
        track = item["track"]
        domain = item["domain"]
        tracks_raw.setdefault(track, {})
        tracks_raw[track].setdefault(domain, _new_bucket())

        if track == "lm":
            text = item["text"]
            ids = tokenizer.encode(text)
            if len(ids) < 2:
                continue
            first_tok_text = tokenizer.decode([ids[0]])
            chars_scored = max(1, len(text) - len(first_tok_text))
            bytes_scored = max(
                1, len(text.encode("utf-8")) - len(first_tok_text.encode("utf-8"))
            )
            nll, toks = score_token_sequence(
                model, ids, block_size, device, target_mask=None, use_amp=use_amp
            )
            _add_to_bucket(tracks_raw[track][domain], nll, toks, chars_scored, bytes_scored)
        else:
            messages = item["messages"]
            if has_special_chat:
                formatted = format_messages(messages)
                ids = tokenizer.encode(formatted)
                mask = _build_assistant_mask(ids, user_id, assistant_id, end_id)
                asst_chars = sum(
                    len(m["content"]) for m in messages if m["role"].lower() == "assistant"
                )
                asst_bytes = sum(
                    len(m["content"].encode("utf-8"))
                    for m in messages
                    if m["role"].lower() == "assistant"
                )
            else:
                ids, mask, asst_chars, asst_bytes = _encode_chat_fallback(
                    messages, tokenizer
                )
            if len(ids) < 2 or not any(mask[1:]):
                continue
            nll, toks = score_token_sequence(
                model, ids, block_size, device, target_mask=mask, use_amp=use_amp
            )
            _add_to_bucket(tracks_raw[track][domain], nll, toks, asst_chars, asst_bytes)

    tracks_out: dict[str, dict] = {}
    for track, domains in tracks_raw.items():
        overall = _new_bucket()
        domain_results = {}
        for domain, b in sorted(domains.items()):
            domain_results[domain] = _finalize_bucket(b)
            overall["docs"] += b["docs"]
            overall["tokens_scored"] += b["tokens_scored"]
            overall["chars_scored"] += b["chars_scored"]
            overall["bytes_scored"] += b["bytes_scored"]
            overall["total_nll_nats"] += b["total_nll_nats"]
        tracks_out[track] = {
            "overall": _finalize_bucket(overall),
            "domains": domain_results,
            "chat_format": "special_tokens" if (track == "assistant_only" and has_special_chat) else ("role_prefix" if track == "assistant_only" else None),
        }

    params = sum(p.numel() for p in model.parameters())
    return {
        "suite_version": SUITE_VERSION,
        "suite_path": str(suite_path),
        "suite_sha256": suite_sha256,
        "notes": {
            "comparability": "Only bits_per_byte and bits_per_char are comparable across tokenizers. Compare tracks separately (never blend 'lm' and 'assistant_only').",
        },
        "model": {
            "checkpoint": str(ckpt_path),
            "architecture": saved.get("architecture"),
            "stage": saved.get("stage", "pretrain"),
            "tokenizer_type": saved.get("tokenizer_type", "char"),
            "tokenizer_hash": tok_hash,
            "vocab_size": saved.get("vocab_size"),
            "dimensions": {
                "block_size": block_size,
                "n_embd": n_embd,
                "n_head": n_head,
                "n_layer": n_layer,
            },
            "params": params,
            "steps": saved.get("steps"),
            "sft_steps": saved.get("sft_steps"),
            "tokens_seen": saved.get("tokens_seen"),
            "mix_weights": saved.get("mix_weights"),
        },
        "tracks": tracks_out,
    }


@torch.no_grad()
def evaluate_checkpoint_on_manifest(
    ckpt_path: Path,
    manifest_path: Path,
    eval_batches: int = 20,
    batch_size: int = 8,
    eval_seed: int = 456,
    device: str = "cpu",
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    verify_hashes: bool = True,
) -> dict:
    """Evaluate a checkpoint per-source on the exact same held-out manifest val text.

    Decodes each sampled shard window with the manifest tokenizer and re-encodes with
    the checkpoint's own tokenizer when the two tokenizers differ, keeping BPB/BPC fair
    even across models trained with different vocabularies (e.g. v2.1 vs v2.2).
    """
    from ..preprocessing.sharded_dataset import ShardedTextDataset

    ckpt_path = Path(ckpt_path)
    manifest_path = Path(manifest_path)
    try:
        model, saved = load_checkpoint(ckpt_path, device)
    except RuntimeError as exc:
        if "attention.heads." in str(exc) or "attention.qkv.weight" in str(exc):
            raise ValueError(
                f"{ckpt_path} uses a legacy unpacked attention layout (pre-v2.1)."
            ) from exc
        raise

    model.eval()
    ckpt_tok, ckpt_tok_hash = _build_tokenizer(saved)
    block_size, n_embd, n_head, n_layer = saved["dimensions"]
    ds = ShardedTextDataset(
        manifest_path,
        block_size=block_size,
        batch_size=batch_size,
        device="cpu",
        verify_hashes=verify_hashes,
    )
    same_tok = ckpt_tok_hash == ds.tokenizer_hash
    val_by_src = ds.get_val_batches_by_source(eval_batches, eval_seed)

    per_source: dict[str, dict] = {}
    overall = _new_bucket()
    for name, batches in val_by_src.items():
        b = _new_bucket()
        for xb, yb in batches:
            if same_tok:
                text_chars = sum(len(ds.decode(row.tolist())) for row in yb)
                text_bytes = sum(len(ds.decode(row.tolist()).encode("utf-8")) for row in yb)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device == "cuda"):
                    logits = model(xb.to(device))
                    nll = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        yb.to(device).reshape(-1),
                        reduction="sum",
                    )
                toks = int(yb.numel())
                _add_to_bucket(b, float(nll.item()), toks, max(1, text_chars), max(1, text_bytes))
            else:
                for row in torch.cat([xb, yb[:, -1:]], dim=1):
                    text = ds.decode(row.tolist())
                    ids = ckpt_tok.encode(text)
                    if len(ids) < 2:
                        continue
                    first = ckpt_tok.decode([ids[0]])
                    nll_v, toks_v = score_token_sequence(
                        model, ids, block_size, device, target_mask=None, use_amp=use_amp
                    )
                    _add_to_bucket(
                        b,
                        nll_v,
                        toks_v,
                        max(1, len(text) - len(first)),
                        max(1, len(text.encode("utf-8")) - len(first.encode("utf-8"))),
                    )
        b["docs"] = len(batches) * batch_size
        per_source[name] = _finalize_bucket(b)
        overall["docs"] += b["docs"]
        overall["tokens_scored"] += b["tokens_scored"]
        overall["chars_scored"] += b["chars_scored"]
        overall["bytes_scored"] += b["bytes_scored"]
        overall["total_nll_nats"] += b["total_nll_nats"]

    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": ds.manifest_sha256,
        "same_tokenizer_as_manifest": same_tok,
        "eval_batches_per_source": eval_batches,
        "eval_seed": eval_seed,
        "model": {
            "checkpoint": str(ckpt_path),
            "stage": saved.get("stage", "pretrain"),
            "tokenizer_type": saved.get("tokenizer_type", "char"),
            "tokenizer_hash": ckpt_tok_hash,
            "vocab_size": saved.get("vocab_size"),
            "dimensions": {
                "block_size": block_size,
                "n_embd": n_embd,
                "n_head": n_head,
                "n_layer": n_layer,
            },
            "params": sum(p.numel() for p in model.parameters()),
        },
        "overall": _finalize_bucket(overall),
        "per_source": per_source,
    }
