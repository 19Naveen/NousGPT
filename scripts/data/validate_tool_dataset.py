"""Validate JSONL SFT datasets against docs/TOOL_CONTRACTS.md (v1.1 compact @ format).

Usage:
  python scripts/data/validate_tool_dataset.py path/to/file.jsonl [...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import TOOL_GUIDE, TOOL_SPECS, parse_tool_call

VALID_CATEGORIES = {
    "conversation_multiturn",
    "memory_tasks",
    "tool_calling",
    "instruction_following",
    "arithmetic_reasoning",
    "abstention",
}
REQUIRED_ROW_KEYS = {"id", "source", "category", "split", "messages"}
VALID_SPLITS = {"train", "val", "test"}
RESULT_PREFIX_RE = re.compile(r"^\[(ok|err)\]\s+.+", re.DOTALL)
ERR_CODE_RE = re.compile(r"^\[err\]\s+[A-Z_]+:\s+.+", re.DOTALL)
HEADER_RE = re.compile(r"^\[saved:\s*[^\]|]+\|\s*tasks:\s*\d+\]\n", re.DOTALL)


def validate_file(path: Path, require_headers: bool = False) -> tuple[int, list[str], Counter]:
    errors: list[str] = []
    counts: Counter = Counter()
    seen_ids: set[str] = set()
    rows = 0

    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{lineno}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(row, dict):
                errors.append(f"{path}:{lineno}: row must be a JSON object")
                continue

            missing = REQUIRED_ROW_KEYS - row.keys()
            if missing:
                errors.append(f"{path}:{lineno}: missing keys {sorted(missing)}")
                continue

            rid = str(row["id"])
            if rid in seen_ids:
                errors.append(f"{path}:{lineno}: duplicate id '{rid}'")
            seen_ids.add(rid)

            cat = row["category"]
            if cat not in VALID_CATEGORIES:
                errors.append(f"{path}:{lineno}: unknown category '{cat}'")
            counts[cat] += 1

            if row["split"] not in VALID_SPLITS:
                errors.append(f"{path}:{lineno}: invalid split '{row['split']}'")

            msgs = row["messages"]
            if not isinstance(msgs, list) or len(msgs) < 2:
                errors.append(f"{path}:{lineno}: messages must be a list of >=2 turns")
                continue
            if msgs[0].get("role") != "user" or msgs[-1].get("role") != "assistant":
                errors.append(f"{path}:{lineno}: messages must start with user and end with assistant")

            pending_call: dict | None = None
            for idx, msg in enumerate(msgs):
                role = msg.get("role")
                content = msg.get("content")
                if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
                    errors.append(f"{path}:{lineno}: turn {idx} invalid role/content")
                    continue
                if idx > 0 and role == msgs[idx - 1].get("role"):
                    errors.append(f"{path}:{lineno}: turn {idx} does not alternate roles")

                stripped = content.strip()
                if role == "assistant":
                    if RESULT_PREFIX_RE.match(stripped):
                        errors.append(f"{path}:{lineno}: turn {idx} assistant must never emit [ok]/[err] tool result")
                    call, parse_err = parse_tool_call(stripped)
                    if parse_err is not None:
                        errors.append(f"{path}:{lineno}: turn {idx} bad @ tool call: {parse_err['error']['message']}")
                        continue
                    if call is not None:
                        if call["tool"] not in TOOL_SPECS or call["action"] not in TOOL_SPECS[call["tool"]]:
                            errors.append(f"{path}:{lineno}: turn {idx} unknown tool/action '{call['tool']}.{call['action']}'")
                        pending_call = call
                else:
                    user_check = stripped
                    if idx == 0 and user_check.startswith(TOOL_GUIDE + "\n"):
                        user_check = user_check[len(TOOL_GUIDE) + 1 :]
                    call, _ = parse_tool_call(user_check)
                    if call is not None:
                        errors.append(f"{path}:{lineno}: turn {idx} user must never emit @ tool call")
                    if user_check.startswith("[ok]") or user_check.startswith("[err]"):
                        if not RESULT_PREFIX_RE.match(user_check):
                            errors.append(f"{path}:{lineno}: turn {idx} empty [ok]/[err] tool result")
                        elif user_check.startswith("[err]") and not ERR_CODE_RE.match(user_check):
                            errors.append(f"{path}:{lineno}: turn {idx} [err] must follow '[err] CODE: message'")
                        if pending_call is None:
                            errors.append(f"{path}:{lineno}: turn {idx} [ok]/[err] without preceding @ tool call")
                        pending_call = None
                    else:
                        if require_headers and not HEADER_RE.match(user_check):
                            errors.append(f"{path}:{lineno}: turn {idx} missing '[saved: ... | tasks: N]' header")
                        if pending_call is not None:
                            errors.append(f"{path}:{lineno}: turn {idx} expected [ok]/[err] result after @ tool call")
                            pending_call = None

            if pending_call is not None:
                errors.append(f"{path}:{lineno}: dangling @ tool call without [ok]/[err] result and reply")

    return rows, errors, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate JSONL tool datasets against docs/TOOL_CONTRACTS.md.")
    parser.add_argument("files", nargs="+", type=Path, help="JSONL file(s) to validate.")
    parser.add_argument(
        "--require-headers",
        action="store_true",
        help="Require '[saved: ... | tasks: N]' header on every non-tool user turn.",
    )
    args = parser.parse_args()

    total_rows = 0
    total_errors = 0
    all_counts: Counter = Counter()
    for fp in args.files:
        if not fp.exists():
            print(f"[ERROR] File not found: {fp}")
            sys.exit(1)
        rows, errs, counts = validate_file(fp, require_headers=args.require_headers)
        total_rows += rows
        total_errors += len(errs)
        all_counts.update(counts)
        print(f"{fp}: {rows} rows, {len(errs)} errors | {dict(counts)}")
        for e in errs[:20]:
            print(f"  - {e}")
        if len(errs) > 20:
            print(f"  ... ({len(errs) - 20} more errors)")

    print(f"\nTOTAL: {total_rows} rows, {total_errors} errors | {dict(all_counts)}")
    sys.exit(1 if total_errors else 0)


if __name__ == "__main__":
    main()
