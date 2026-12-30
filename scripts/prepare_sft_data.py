"""Pull, clean, deduplicate, leak-check, split, and audit a curated SFT dataset.

Run with an environment that has `datasets` installed (e.g. conda `llm-core`):
    /home/naveen/.conda/envs/llm-core/bin/python scripts/prepare_sft_data.py
"""

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing.sources import (
    clean_document,
    format_messages,
    normalize_text_key,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_eval_blocklist(eval_paths: list[Path], min_len: int = 12) -> set[str]:
    """Build normalized blocklist of substantive eval prompts (skips tiny 1-word greetings like 'hi')."""
    blocked: set[str] = set()
    for p in eval_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                if "messages" in item:
                    for m in item["messages"]:
                        if m.get("role", "").lower() == "user":
                            k = normalize_text_key(m.get("content", ""))
                            if len(k) >= min_len:
                                blocked.add(k)
                if "prompt" in item:
                    k = normalize_text_key(item["prompt"])
                    if len(k) >= min_len:
                        blocked.add(k)
                if "text" in item:
                    k = normalize_text_key(item["text"][:160])
                    if len(k) >= min_len:
                        blocked.add(k)
    return blocked


def _clean_convo(messages: list[dict]) -> list[dict[str, str]]:
    """Keep valid user/assistant turns, clean text, enforce user-first and assistant-present."""
    cleaned: list[dict[str, str]] = []
    for m in messages:
        role = (m.get("role") or "").lower().strip()
        if role not in ("user", "assistant"):
            continue
        content = clean_document(m.get("content") or "")
        if not content:
            continue
        # Drop leading assistant turn with no prompt
        if not cleaned and role != "user":
            continue
        # Merge consecutive same-role turns cleanly
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] = f"{cleaned[-1]['content']}\n\n{content}"
        else:
            cleaned.append({"role": role, "content": content})
    # Trim trailing unanswered user turn
    while cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()
    if len(cleaned) < 2 or not any(m["role"] == "assistant" for m in cleaned):
        return []
    return cleaned


def _convo_chars(messages: list[dict[str, str]]) -> int:
    return sum(len(m["content"]) for m in messages)


def _convo_dedup_key(messages: list[dict[str, str]]) -> str:
    first_u = normalize_text_key(messages[0]["content"])
    last_a = normalize_text_key(messages[-1]["content"])
    return hashlib.sha1(f"{first_u}||{last_a}".encode()).hexdigest()


def _leaks_eval(messages: list[dict[str, str]], blocked: set[str]) -> bool:
    for m in messages:
        if m["role"] == "user":
            k = normalize_text_key(m["content"])
            if k in blocked:
                return True
    return False


def _map_magpie_category(raw_cat: str | None) -> str:
    c = (raw_cat or "").lower().strip()
    if c in ("coding", "coding & debugging", "data-analysis", "math"):
        return "technical"
    if c in ("information-seeking", "reasoning"):
        return "explanation"
    if c in ("advice-seeking", "brainstorming", "planning", "editing", "creative-writing", "role-playing"):
        return "general_chat"
    return "general_chat"


def _ingest_messages_dataset(
    name: str,
    category_fn,
    dataset_name: str,
    subset: str | None,
    split: str,
    max_keep: int | None,
    max_scan: int | None,
    max_chars: int,
    seen_keys: set[str],
    eval_blocked: set[str],
    streaming: bool = True,
    extra_filter=None,
) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset(dataset_name, subset, split=split, streaming=streaming)
    kept: list[dict] = []
    stats = Counter()
    for i, row in enumerate(ds):
        if max_scan and i >= max_scan:
            break
        if max_keep and len(kept) >= max_keep:
            break
        stats["scanned"] += 1
        if extra_filter is not None and not extra_filter(row):
            stats["filtered_meta"] += 1
            continue
        raw_msgs = row.get("messages") or []
        msgs = _clean_convo(raw_msgs)
        if not msgs:
            stats["skipped_invalid"] += 1
            continue
        n_chars = _convo_chars(msgs)
        if n_chars < 15:
            stats["skipped_short"] += 1
            continue
        if n_chars > max_chars:
            stats["skipped_long"] += 1
            continue
        if not format_messages(msgs):
            stats["skipped_format"] += 1
            continue
        if _leaks_eval(msgs, eval_blocked):
            stats["skipped_eval_leak"] += 1
            continue
        key = _convo_dedup_key(msgs)
        if key in seen_keys:
            stats["skipped_dup"] += 1
            continue
        seen_keys.add(key)
        cat = category_fn(row, msgs)
        kept.append({"source": name, "category": cat, "messages": msgs})
        stats["kept"] += 1
        if stats["scanned"] % 20_000 == 0:
            print(f"  [{name}] scanned={stats['scanned']:,} kept={stats['kept']:,} ({time.perf_counter()-t0:.0f}s)")
    dt = round(time.perf_counter() - t0, 1)
    print(f"[{name}] DONE in {dt}s | {dict(stats)}")
    return kept, {"dataset": dataset_name, "subset": subset, "split": split, "seconds": dt, **dict(stats)}


def _ingest_alpaca(
    max_keep: int,
    max_chars: int,
    seen_keys: set[str],
    eval_blocked: set[str],
) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    kept: list[dict] = []
    stats = Counter()
    for row in ds:
        if len(kept) >= max_keep:
            break
        stats["scanned"] += 1
        inst = clean_document(row.get("instruction") or "")
        inp = clean_document(row.get("input") or "")
        out = clean_document(row.get("output") or "")
        if not inst or not out:
            stats["skipped_invalid"] += 1
            continue
        user = f"{inst}\n\n{inp}" if inp else inst
        msgs = _clean_convo([{"role": "user", "content": user}, {"role": "assistant", "content": out}])
        if not msgs:
            stats["skipped_invalid"] += 1
            continue
        n_chars = _convo_chars(msgs)
        if n_chars < 15:
            stats["skipped_short"] += 1
            continue
        if n_chars > max_chars:
            stats["skipped_long"] += 1
            continue
        if _leaks_eval(msgs, eval_blocked):
            stats["skipped_eval_leak"] += 1
            continue
        key = _convo_dedup_key(msgs)
        if key in seen_keys:
            stats["skipped_dup"] += 1
            continue
        seen_keys.add(key)
        kept.append({"source": "alpaca_cleaned", "category": "direct_qa", "messages": msgs})
        stats["kept"] += 1
    dt = round(time.perf_counter() - t0, 1)
    print(f"[alpaca_cleaned] DONE in {dt}s | {dict(stats)}")
    return kept, {"dataset": "yahma/alpaca-cleaned", "subset": None, "split": "train", "seconds": dt, **dict(stats)}


def _split_stratified(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    train, val = [], []
    for cat in sorted(by_cat):
        bucket = by_cat[cat][:]
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * val_ratio))) if len(bucket) >= 2 else 0
        val.extend(bucket[:n_val])
        train.extend(bucket[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _summarize_split(rows: list[dict]) -> dict:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    out = {}
    for cat, items in sorted(by_cat.items()):
        chars = sorted(_convo_chars(r["messages"]) for r in items)
        turns = [len(r["messages"]) for r in items]
        multi = sum(1 for t in turns if t >= 4)
        p95 = chars[min(len(chars) - 1, int(0.95 * len(chars)))]
        out[cat] = {
            "count": len(items),
            "multi_turn_pct": round(100.0 * multi / len(items), 1),
            "avg_turns": round(sum(turns) / len(items), 2),
            "avg_chars": round(sum(chars) / len(chars), 1),
            "p95_chars": p95,
        }
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated, audited SFT dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--max-chars", type=int, default=3200, help="Keep convos fitting cleanly inside T=1024.")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--max-magpie", type=int, default=25_000)
    parser.add_argument("--max-openhermes", type=int, default=20_000)
    parser.add_argument("--max-constraints", type=int, default=12_000)
    parser.add_argument("--max-alpaca", type=int, default=25_000)
    args = parser.parse_args()

    eval_paths = [Path("eval/conv_suite_v1.jsonl"), Path("eval/fixed_suite_v1.jsonl")]
    eval_blocked = _load_eval_blocklist(eval_paths)
    print(f"Loaded eval blocklist: {len(eval_blocked):,} normalized prompts/docs")

    seen_keys: set[str] = set()
    all_rows: list[dict] = []
    source_audit: dict[str, dict] = {}

    # 1. Real everyday conversations (natural greetings, small talk, multi-turn)
    rows, st = _ingest_messages_dataset(
        name="everyday_conversations",
        category_fn=lambda r, m: "everyday",
        dataset_name="HuggingFaceTB/smoltalk",
        subset="everyday-conversations",
        split="train",
        max_keep=None,
        max_scan=None,
        max_chars=args.max_chars,
        seen_keys=seen_keys,
        eval_blocked=eval_blocked,
        streaming=False,
    )
    all_rows.extend(rows)
    source_audit["everyday_conversations"] = st

    # 2. Explicit instruction following (counts, formats, keywords, length limits)
    rows, st = _ingest_messages_dataset(
        name="smol_constraints",
        category_fn=lambda r, m: "instruction",
        dataset_name="HuggingFaceTB/smoltalk",
        subset="smol-constraints",
        split="train",
        max_keep=args.max_constraints,
        max_scan=args.max_constraints * 3,
        max_chars=args.max_chars,
        seen_keys=seen_keys,
        eval_blocked=eval_blocked,
        streaming=True,
    )
    all_rows.extend(rows)
    source_audit["smol_constraints"] = st

    # 3. Crisp short Q&A & instructions (alpaca-cleaned)
    rows, st = _ingest_alpaca(args.max_alpaca, args.max_chars, seen_keys, eval_blocked)
    all_rows.extend(rows)
    source_audit["alpaca_cleaned"] = st

    # 4. Quality-filtered modern chat curated for small models (smol-magpie-ultra)
    def _magpie_ok(row: dict) -> bool:
        q = (row.get("quality") or "").lower()
        ct = row.get("conversation_tokens")
        if q and q not in ("good", "excellent", "very good"):
            return False
        if ct is not None and ct > 850:
            return False
        return True

    rows, st = _ingest_messages_dataset(
        name="smol_magpie_ultra",
        category_fn=lambda r, m: _map_magpie_category(r.get("category")),
        dataset_name="HuggingFaceTB/smoltalk",
        subset="smol-magpie-ultra",
        split="train",
        max_keep=args.max_magpie,
        max_scan=args.max_magpie * 5,
        max_chars=args.max_chars,
        seen_keys=seen_keys,
        eval_blocked=eval_blocked,
        streaming=True,
        extra_filter=_magpie_ok,
    )
    all_rows.extend(rows)
    source_audit["smol_magpie_ultra"] = st

    # 5. OpenHermes-100k (system messages stripped cleanly by _clean_convo; short diverse QA/reasoning)
    rows, st = _ingest_messages_dataset(
        name="openhermes_100k",
        category_fn=lambda r, m: "multi_turn" if len(m) >= 4 else "explanation",
        dataset_name="HuggingFaceTB/smoltalk",
        subset="openhermes-100k",
        split="train",
        max_keep=args.max_openhermes,
        max_scan=args.max_openhermes * 4,
        max_chars=args.max_chars,
        seen_keys=seen_keys,
        eval_blocked=eval_blocked,
        streaming=True,
    )
    all_rows.extend(rows)
    source_audit["openhermes_100k"] = st

    # Conversation-level stratified split + hard zero-overlap assertion!
    train_rows, val_rows = _split_stratified(all_rows, args.val_ratio, args.seed)
    tr_keys = {_convo_dedup_key(r["messages"]) for r in train_rows}
    va_keys = {_convo_dedup_key(r["messages"]) for r in val_rows}
    assert not (tr_keys & va_keys), "Train/val conversation overlap detected!"

    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(val_path, val_rows)

    audit = {
        "total_kept": len(all_rows),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "max_chars": args.max_chars,
        "train_val_overlap": 0,
        "train_sha256": _sha256_file(train_path),
        "val_sha256": _sha256_file(val_path),
        "eval_blocklist_size": len(eval_blocked),
        "eval_suites": {str(p): _sha256_file(p) for p in eval_paths if p.exists()},
        "skipped_datasets": {
            "smoltalk/apigen-80k": "Requires tool-schema <system> prompt serialization (deferred until tool-calling format is added)."
        },
        "sources": source_audit,
        "train_by_category": _summarize_split(train_rows),
        "val_by_category": _summarize_split(val_rows),
    }
    audit_path = args.out_dir / "audit_report.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== AUDIT SUMMARY ({audit_path}) ===")
    print(f"Total: {len(all_rows):,} | Train: {len(train_rows):,} | Val: {len(val_rows):,} | Overlap: 0")
    print("Train by category:")
    for cat, s in audit["train_by_category"].items():
        print(f"  {cat:<14} n={s['count']:6,} | multi={s['multi_turn_pct']:4.1f}% | avg_turns={s['avg_turns']:.2f} | avg_ch={s['avg_chars']:6.1f} | p95={s['p95_chars']:5d}")


if __name__ == "__main__":
    main()
