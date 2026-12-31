"""Mix compact @ tool_sft_hand dataset with curated sft_v2_hybrid chat/explanation rows.

Preserves natural greetings, rich explanations, technical QA, and balanced abstention
WITHOUT bringing in conflicting tool refusals ("I don't have a calculator/clock/internet").

Usage:
  python scripts/mix_tool_sft.py
  python scripts/mix_tool_sft.py --hand-dir data/tool_sft_hand --out-dir data/sft_v2.3_mix
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Map sft_v2_hybrid categories into canonical docs/TOOL_CONTRACTS.md categories.
HYBRID_QUOTAS = {
    "everyday": (1200, 65, "conversation_multiturn"),
    "explanation": (1200, 65, "conversation_multiturn"),
    "multi_turn": (1000, 55, "conversation_multiturn"),
    "technical": (800, 40, "conversation_multiturn"),
    "direct_qa": (450, 25, "conversation_multiturn"),
    "abstention": (300, 15, "abstention"),
}

# Skip tool-refusal rows that conflict with @calc / @time / @search.
CONFLICT_RE = re.compile(
    r"(?:can't|cannot|don't have|do not have|unable to)\s+(?:access\s+)?(?:the\s+)?(?:internet|web|real[- ]?time|current\s+(?:date|time|news|weather|year)|live\s+(?:data|info)|a\s+calculator|calculate|check\s+the\s+time|search\s+the\s+web)",
    re.IGNORECASE,
)
TOOL_CMD_RE = re.compile(
    r"^[ \t]*@(mem\.(?:save|find|update|del)|task\.(?:add|list|done)|calc|time|search)\b",
    re.MULTILINE,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _first_user_key(row: dict) -> str:
    for m in row.get("messages", []):
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", m.get("content", "").strip().lower())
    return ""


def _dedupe_key(row: dict) -> str:
    u = _first_user_key(row)
    if len(u) <= 15:
        for m in row.get("messages", []):
            if m.get("role") == "assistant":
                a = re.sub(r"\s+", " ", m.get("content", "").strip().lower())[:60]
                return f"{u}||{a}"
    return u


def _has_valid_alternating_msgs(msgs: list[dict]) -> bool:
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    if msgs[0].get("role") != "user" or msgs[-1].get("role") != "assistant":
        return False
    for i, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            return False
        if i > 0 and role == msgs[i - 1].get("role"):
            return False
        # Avoid false triggers from stray [ok]/[err] or @cmd prefixes inside plain hybrid rows.
        s = content.strip()
        if role == "assistant" and (s.startswith("[ok]") or s.startswith("[err]") or TOOL_CMD_RE.search(s)):
            return False
        if role == "user" and (s.startswith("[ok]") or s.startswith("[err]") or TOOL_CMD_RE.search(s)):
            return False
    return True


def _load_eval_prompts(eval_files: list[Path]) -> set[str]:
    prompts: set[str] = set()
    generic_greetings = {
        "hi", "hi!", "hi.", "hello", "hello!", "hello.", "hey", "hey!", "hey there",
        "good morning", "good evening", "good afternoon", "how are you", "how are you?",
    }
    for fp in eval_files:
        if not fp.exists():
            continue
        for it in _load_jsonl(fp):
            if it.get("messages"):
                p = re.sub(r"\s+", " ", it["messages"][0].get("content", "").strip().lower())
                if p not in generic_greetings:
                    prompts.add(p)
            if it.get("prompt"):
                p = re.sub(r"\s+", " ", it["prompt"].strip().lower())
                if p not in generic_greetings:
                    prompts.add(p)
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Mix tool_sft_hand with curated sft_v2_hybrid rows.")
    parser.add_argument("--hand-dir", type=Path, default=Path("data/tool_sft_hand"))
    parser.add_argument("--hybrid-dir", type=Path, default=Path("data/sft_v2_hybrid"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft_v2.3_mix"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    eval_prompts = _load_eval_prompts([
        Path("eval/conv_suite_v1.jsonl"),
        Path("eval/factual_chat_suite_v1.jsonl"),
    ])

    hand_train = _load_jsonl(args.hand_dir / "train.jsonl")
    hand_val = _load_jsonl(args.hand_dir / "val.jsonl")

    # Dedupe train vs val first-user prompt overlaps cleanly (drop overlapping val duplicates from train? No, keep val pure -> drop overlap from val).
    seen_ids: set[str] = set()
    final_train: list[dict] = []
    final_val: list[dict] = []
    train_keys: set[str] = set()
    skipped_stats: Counter = Counter()

    for r in hand_train:
        rid = str(r["id"])
        k = _first_user_key(r)
        dk = _dedupe_key(r)
        if rid in seen_ids or k in eval_prompts:
            skipped_stats["hand_train_leak_or_dup"] += 1
            continue
        seen_ids.add(rid)
        train_keys.add(dk)
        final_train.append(r)

    for r in hand_val:
        rid = str(r["id"])
        k = _first_user_key(r)
        dk = _dedupe_key(r)
        if rid in seen_ids or k in eval_prompts:
            skipped_stats["hand_val_leak_or_dup"] += 1
            continue
        if dk in train_keys:
            skipped_stats["hand_val_train_overlap_dropped"] += 1
            continue
        seen_ids.add(rid)
        final_val.append(r)

    val_keys = {_dedupe_key(r) for r in final_val}

    # Add curated sft_v2_hybrid rows (strict train->train, val->val).
    hyb_added_tr: Counter = Counter()
    hyb_added_va: Counter = Counter()

    for split, target_list, added_counter, quota_idx in [
        ("train", final_train, hyb_added_tr, 0),
        ("val", final_val, hyb_added_va, 1),
    ]:
        rows = _load_jsonl(args.hybrid_dir / f"{split}.jsonl")
        by_cat: dict[str, list[dict]] = {}
        for r in rows:
            cat = r.get("category", "")
            if cat in HYBRID_QUOTAS:
                by_cat.setdefault(cat, []).append(r)

        for cat, quota_info in HYBRID_QUOTAS.items():
            quota = quota_info[quota_idx]
            mapped_cat = quota_info[2]
            pool = by_cat.get(cat, [])[:]
            rng.shuffle(pool)
            kept = 0
            for idx, r in enumerate(pool):
                if kept >= quota:
                    break
                msgs = r.get("messages", [])
                if not _has_valid_alternating_msgs(msgs):
                    skipped_stats[f"hyb_{cat}_bad_msgs"] += 1
                    continue
                k = _first_user_key(r)
                dk = _dedupe_key(r)
                if not k or k in eval_prompts:
                    skipped_stats[f"hyb_{cat}_eval_leak"] += 1
                    continue
                if split == "train" and dk in val_keys:
                    skipped_stats[f"hyb_{cat}_overlap"] += 1
                    continue
                if split == "val" and dk in train_keys:
                    skipped_stats[f"hyb_{cat}_overlap"] += 1
                    continue
                if split == "train" and dk in train_keys:
                    continue
                if split == "val" and dk in val_keys:
                    continue
                asst_all = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
                if CONFLICT_RE.search(asst_all):
                    skipped_stats[f"hyb_{cat}_tool_conflict"] += 1
                    continue
                rid = f"hyb_{cat}_{split}_{kept:05d}"
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                if split == "train":
                    train_keys.add(dk)
                else:
                    val_keys.add(dk)
                target_list.append({
                    "id": rid,
                    "source": f"sft_v2_hybrid:{r.get('source', cat)}",
                    "orig_category": cat,
                    "category": mapped_cat,
                    "split": split,
                    "synthetic": bool(r.get("synthetic", False)),
                    "requires_tool": False,
                    "expect_error": False,
                    "tools_used": [],
                    "messages": [{"role": m["role"], "content": m["content"].strip()} for m in msgs],
                })
                kept += 1
                added_counter[cat] += 1

    # Deterministic shuffle
    rng.shuffle(final_train)
    rng.shuffle(final_val)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr_path = args.out_dir / "train.jsonl"
    va_path = args.out_dir / "val.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for r in final_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with va_path.open("w", encoding="utf-8") as f:
        for r in final_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary stats
    cmd_counts: Counter = Counter()
    for r in final_train + final_val:
        for m in r["messages"]:
            if m["role"] == "assistant":
                for match in TOOL_CMD_RE.finditer(m["content"]):
                    cmd_counts[match.group(1)] += 1

    tr_cats = Counter(r["category"] for r in final_train)
    va_cats = Counter(r["category"] for r in final_val)
    report = {
        "hand_dir": str(args.hand_dir),
        "hybrid_dir": str(args.hybrid_dir),
        "seed": args.seed,
        "train_rows": len(final_train),
        "val_rows": len(final_val),
        "train_sha256": _sha256(tr_path),
        "val_sha256": _sha256(va_path),
        "train_categories": dict(sorted(tr_cats.items())),
        "val_categories": dict(sorted(va_cats.items())),
        "hybrid_added_train": dict(sorted(hyb_added_tr.items())),
        "hybrid_added_val": dict(sorted(hyb_added_va.items())),
        "tool_command_counts": dict(cmd_counts.most_common()),
        "skipped": dict(sorted(skipped_stats.items())),
        "train_val_dedupe_overlap": len(
            {_dedupe_key(r) for r in final_train} & {_dedupe_key(r) for r in final_val}
        ),
    }
    (args.out_dir / "mix_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {tr_path} ({len(final_train):,} rows) and {va_path} ({len(final_val):,} rows)")
    print(f"Train categories: {report['train_categories']}")
    print(f"Val   categories: {report['val_categories']}")
    print(f"Hybrid added (train): {report['hybrid_added_train']}")
    print(f"Tool command counts: {report['tool_command_counts']}")
    print(f"Skipped: {report['skipped']}")
    print(f"Train/val overlap (dedupe key): {report['train_val_dedupe_overlap']}")


if __name__ == "__main__":
    main()
