"""Build the hand-authored SFT set, taking every [ok]/[err] line from the real tools.

Sources in data/tool_sft_hand/ (all conversation text is written by hand):
  slice_*.jsonl   full JSON rows; typed result lines are replayed and corrected
  src/*.txt       compact rows; result lines are never typed

Compact format, one block per row:
  == conv|mem|tool|instr|arith|abst
  MEM city: Chennai                      memory saved before this chat (optional)
  TASK pending|completed title | 2027-01-08   task saved before this chat (optional)
  NOW 2026-12-31 14:07:22                IST clock for @time (optional)
  HIT Title | https://url | snippet      @search result (repeatable)
  FAIL MISSING_API_KEY|TIMEOUT|HTTP 503|NETWORK|BADJSON
  U: user text
  A: reply text, or one @call            (other lines continue the previous turn)

Usage:
  python scripts/data/build_hand_dataset.py                 merge all -> train.jsonl, val.jsonl
  python scripts/data/build_hand_dataset.py FILE.txt [...]  check files and show tool traces
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import tempfile
import urllib.error
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/data"))

import tools.datetime_tool as datetime_tool  # noqa: E402
from tools import format_tool_result, parse_tool_call, run_tool_call_text  # noqa: E402
from validate_tool_dataset import validate_file  # noqa: E402

HAND = ROOT / "data/tool_sft_hand"
CATS = {
    "conv": ("conversation_multiturn", 3000),
    "mem": ("memory_tasks", 2000),
    "tool": ("tool_calling", 2000),
    "instr": ("instruction_following", 1500),
    "arith": ("arithmetic_reasoning", 1000),
    "abst": ("abstention", 500),
}
TOOL_NAMES = {"@mem": "personal_data", "@task": "personal_data", "@calc": "calculator",
              "@time": "datetime", "@search": "web_search"}
IST = ZoneInfo("Asia/Kolkata")
MEM_RE = re.compile(r"(mem_\d+) ([^:;]+): ([^;]+)")
TASK_RE = re.compile(r'(task_\d+) (pending|completed) "([^"]*)"(?: due=(\S+?))?(?=;|$)')
TIME_RE = re.compile(r"\[ok\] (\S+) (\d\d:\d\d:\d\d) \w+ (\S+) \(")
# Organisation format rules apply to prose only; tool wire lines keep the contract's format.
OFF_FORMAT = re.compile(
    r"(?<!S)\$\s?\d|\b(?:dollars?|rupees?|euros?|USD|miles?|mph|Fahrenheit|pounds?|inch(?:es)?|ounces?|gallons?|teaspoons?|tablespoons?|tsp|tbsp)\b"
    r"|(?:\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|few|several|hundred|thousand))[ -]*(?:feet|foot)\b"
    r"|°F|[₹€£]|[\w.+-]+@[\w-]+\.\w+|\b[STFGM]\d{7}[A-Z]\b|\+\d{1,3}[ -]?\d{4}[ -]?\d{4}"
    # Latin script only: the 8k tokenizer spends about 3 tokens per character on other scripts.
    r"|[\u0400-\u052f\u0590-\u06ff\u0900-\u0eff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]", re.I)


def localise(text: str) -> str:
    # Dates keep the format the author wrote (ISO echoes of [ok] dates must not flip); currency is normalised.
    return re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s*(?:rupees|dollars|euros)\b", r"S$\1", text)


def set_clock(moment: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.astimezone(tz)
    datetime_tool.datetime = Clock


def execute(call: str, store: Path, hits: list, fail: str) -> str:
    def transport(payload, timeout):
        if fail == "TIMEOUT":
            raise TimeoutError
        if fail.startswith("HTTP"):
            raise urllib.error.HTTPError("", int(fail.split()[-1]), "", None, None)
        if fail == "NETWORK":
            raise urllib.error.URLError("Name or service not known")
        if fail == "BADJSON":
            raise json.JSONDecodeError("Expecting value", "", 0)
        return {"results": [{"title": t, "url": u, "content": s} for t, u, s in hits]}

    key = "" if fail == "MISSING_API_KEY" else "test-key"
    return format_tool_result(run_tool_call_text(call, data_path=store, search_transport=transport, api_key=key))


def write_store(store: Path, mems: list, tasks: list) -> None:
    store.write_text(json.dumps({
        "memories": [dict(zip(("id", "key", "value"), m)) for m in sorted(mems)],
        "tasks": [dict(zip(("id", "status", "title", "due_at"), t)) for t in sorted(tasks)],
    }))


def seed_from_results(msgs: list) -> tuple[list, list]:
    """Recover state that existed before the chat from the hand-typed result lines."""
    mems, tasks, made_k, made_t = {}, {}, set(), set()

    def need_mem(mid, key, value):
        if key.lower() not in made_k:
            mems.setdefault(key.lower(), (mid or f"mem_{len(mems) + 1:03d}", key, value))

    for i, msg in enumerate(msgs[:-1]):
        call, _ = parse_tool_call(msg["content"]) if msg["role"] == "assistant" else (None, None)
        if not call:
            continue
        res, action, args = msgs[i + 1]["content"], call["action"], call["args"]
        if action == "memory.store":
            if res.startswith("[ok]"):
                made_k.add(args["key"].lower())
            elif "DUPLICATE_KEY" in res:
                need_mem(None, args["key"], "saved")
            continue
        if action == "task.create":
            made_t.add(args["title"].lower())
            continue
        if res.startswith("[ok] deleted"):
            _, _, mid, key = res.split(" ", 3)
            need_mem(mid, key, "saved")
        elif res.startswith("[ok]"):
            for mid, key, value in MEM_RE.findall(res):
                need_mem(mid, key.strip(), value.strip())
            for tid, status, title, due in TASK_RE.findall(res):
                if title.lower() not in made_t:
                    status = "pending" if action == "task.complete" else status
                    tasks.setdefault(title.lower(), (tid, status, title, due or None))
        elif hint := re.search(r"\(saved: ([^)]*)\)", res):
            for key in hint.group(1).split(", "):
                need_mem(None, key, "saved")
    return list(mems.values()), list(tasks.values())


def agrees(typed: str, real: str) -> bool:
    # IDs may differ when records existed before the chat; finish() rejects replies citing a stale one.
    if re.sub(r"\b(mem|task)_\d+", r"\1", typed) == re.sub(r"\b(mem|task)_\d+", r"\1", real):
        return True
    if typed.startswith("[err]"):
        return real.startswith("[err]") and typed.split(":")[0] == real.split(":")[0]
    try:
        return round(float(typed[5:]), 2) == float(real[5:])
    except ValueError:
        return False


def replay(row: dict, store: Path) -> str | None:
    """Replace typed result lines with real tool output; return why a row is unusable."""
    msgs = row["messages"]
    write_store(store, *seed_from_results(msgs))
    for i, msg in enumerate(msgs[:-1]):
        if msg["role"] != "assistant" or not msg["content"].startswith("@"):
            continue
        typed, hits, fail = msgs[i + 1]["content"], [], ""
        set_clock(datetime(2026, 12, 31, 16, 0, tzinfo=IST))
        if msg["content"].startswith("@time") and (m := TIME_RE.match(typed)):
            set_clock(datetime.fromisoformat(f"{m[1]}T{m[2]}").replace(tzinfo=ZoneInfo(m[3])))
        if msg["content"].startswith("@search"):
            if typed.startswith("[ok] "):
                hits = [re.sub(r"^\d+\. ", "", p).split(" | ", 2) for p in typed[5:].split(" ; ")]
            else:
                code = typed.split(":")[0][6:]
                fail = {"HTTP_ERROR": "HTTP 503", "NETWORK_ERROR": "NETWORK", "INVALID_RESPONSE": "BADJSON"}.get(code, code)
        real = execute(msg["content"], store, hits, fail)
        if "(saved:" in typed and "(saved:" not in real:
            return f"reply may quote saved keys the real error does not list: {msg['content']}"
        if not agrees(typed, real):
            return f"result mismatch: {msg['content']} | typed {typed} | real {real}"
        msgs[i + 1]["content"] = real
    return None


def parse_compact(path: Path, tmp: Path):
    """Yield (number, row, problem) for each block of a compact source file."""
    blocks = re.split(r"(?m)^== *", path.read_text(encoding="utf-8"))[1:]
    stem = path.stem.replace("slice_", "hand")
    for n, block in enumerate(blocks, 1):
        lines = block.rstrip().split("\n")
        code, store = lines[0].strip(), tmp / "store.json"
        mems, tasks, hits, fail, turns, problem = [], [], [], "", [], None
        set_clock(datetime(2026, 12, 31, 16, 0, tzinfo=IST))
        try:
            for line in lines[1:]:
                if line.startswith(("U:", "A:")):
                    turns.append(["user" if line[0] == "U" else "assistant", line[2:].strip()])
                elif turns:
                    if re.match(r"(MEM |TASK (pending|completed)|NOW \d|HIT |FAIL [A-Z]{4})", line):
                        raise ValueError(f"setup line must come before the first U: {line}")
                    turns[-1][1] += "\n" + line.rstrip()
                elif line.startswith("MEM "):
                    key, value = line[4:].split(":", 1)
                    mems.append((f"mem_{len(mems) + 1:03d}", key.strip(), value.strip()))
                elif line.startswith("TASK "):
                    status, rest = line[5:].split(" ", 1)
                    title, _, due = (p.strip() for p in rest.partition("|"))
                    if status not in ("pending", "completed") or "|" in due:
                        raise ValueError(f"write 'TASK pending|completed title | date': {line}")
                    tasks.append((f"task_{len(tasks) + 1:03d}", status, title, due or None))
                elif line.startswith("NOW "):
                    set_clock(datetime.fromisoformat(line[4:].strip()).replace(tzinfo=IST))
                elif line.startswith("HIT "):
                    title, url, snippet = (p.strip() for p in line[4:].split("|"))
                    if not url.startswith("https://"):
                        raise ValueError(f"HIT url must be https: {url}")
                    hits.append((title, url, snippet))
                elif line.startswith("FAIL "):
                    fail = line[5:].strip()
                elif line.strip():
                    raise ValueError(f"unknown line: {line}")
            write_store(store, mems, tasks)
            msgs = []
            for role, content in turns:
                content = content.strip()
                msgs.append({"role": role, "content": content})
                if role == "assistant" and content.startswith("@"):
                    call, error = parse_tool_call(content)
                    if error or not call or "\n" in content:
                        raise ValueError(f"bad call: {content}")
                    if content.startswith("@search") and not (hits or fail):
                        raise ValueError("@search needs a HIT or FAIL line")
                    msgs.append({"role": "user", "content": execute(content, store, hits, fail)})
                    needs_clock = content.startswith("@time") and msgs[-1]["content"].startswith("[ok]")
                    if needs_clock and not any(line.startswith("NOW ") for line in lines):
                        raise ValueError("@time needs a NOW line with a varied date")
            for value in [m[2] for m in mems] + [t[2] for t in tasks]:
                mention = re.compile(rf"(?<!\w){re.escape(value)}(?!\w)", re.I)
                first = next((m for m in msgs if mention.search(m["content"])), None)
                if first and first["role"] == "assistant" and not first["content"].startswith("@"):
                    raise ValueError(f"reply uses saved '{value}' before any result shows it")
        except (ValueError, KeyError) as exc:
            msgs, problem = [], str(exc)
        row = {"id": f"{stem}t_{n:05d}", "source": f"hand_authored_{path.stem.replace('_', '')}",
               "category": CATS.get(code, (code,))[0], "split": "train", "synthetic": True, "messages": msgs}
        yield n, row, problem or (None if code in CATS else f"unknown category '{code}'")


def finish(row: dict) -> str | None:
    """Apply format rules and grounding checks; return why a row is unusable."""
    msgs = row["messages"]
    roles = [m["role"] for m in msgs]
    if not msgs or roles != ["user", "assistant"] * (len(msgs) // 2):
        return "turns must alternate user/assistant and end with assistant"
    for i, m in enumerate(msgs):
        text = m["content"]
        if not text:
            return "empty turn"
        if text.startswith(("@", "[ok]", "[err]")):
            continue
        m["content"] = localise(text)
        if found := OFF_FORMAT.search(m["content"]):
            return f"format/PII rule: '{found[0]}'"
    calls = [m["content"] for m in msgs if m["role"] == "assistant" and m["content"].startswith("@")]
    results = " ".join(m["content"] for m in msgs if m["content"].startswith("[ok]"))
    for i, m in enumerate(msgs[:-2]):
        if m["content"].startswith("@calc") and msgs[i + 1]["content"].startswith("[ok]") and not msgs[i + 2]["content"].startswith("@"):
            value = float(msgs[i + 1]["content"][5:])
            said = re.findall(r"-?\d+(?:\.\d+)?", msgs[i + 2]["content"].replace(",", ""))
            if not any(math.isclose(float(x), value, abs_tol=0.01) for x in said):
                return f"reply omits calc result {value}: {msgs[i + 2]['content']}"
        if m["content"].startswith("@time") and msgs[i + 1]["content"].startswith("[ok]") and not msgs[i + 2]["content"].startswith("@"):
            date, clock, day = msgs[i + 1]["content"].split()[1:4]
            reply = re.sub(r"[+-]\d\d:\d\d", "", msgs[i + 2]["content"])
            times = [f"{int(h) % 12 + 12 * (p.lower() == 'p') if p else int(h):02d}:{mins}" for h, mins, p in
                     re.findall(r"\b(\d{1,2}):(\d\d)(?::\d\d)?(?:\s*([ap])\.?m\b)?", reply, re.I)]
            said_dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", reply) + ["-".join(reversed(d.split("/")))
                                                                      for d in re.findall(r"\b\d\d/\d\d/\d{4}\b", reply)]
            for said, true in ((times, clock[:5]),
                               (re.findall(r"\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b", reply), day),
                               (said_dates, date)):
                if said and true not in said:
                    return f"reply says {said}, tool said {true}: {reply}"
    for i, m in enumerate(msgs):
        if m["content"].startswith("@task.done "):
            seen = " ".join(x["content"] for x in msgs[:i]).lower()
            words = set(re.findall(r"[a-z0-9_]+", m["content"][11:].lower())) - {"a", "an", "the", "to", "for", "of", "my", "on", "in", "and"}
            if guessed := sorted(w for w in words if w not in seen):
                return f"@task.done guesses words the chat never showed {guessed}: {m['content']}"
    shown = " ".join(m["content"] for m in msgs if m["role"] == "user")
    for m in msgs:
        if m["role"] == "assistant" and not m["content"].startswith("@"):
            for url in re.findall(r"https?://[^\s\"'<>)]+", m["content"]):
                if url.rstrip(".,;:!?") not in shown:
                    return f"reply cites a URL the chat never showed: {url}"
    for m in msgs:
        if not m["content"].startswith(("@", "[")):
            for ref in re.findall(r"\b(?:mem|task)_\d+", m["content"]):
                if ref not in results:
                    return f"reply cites {ref}, which no result shows"
    row["requires_tool"] = bool(calls)
    row["expect_error"] = any(m["content"].startswith("[err]") for m in msgs)
    row["tools_used"] = sorted({TOOL_NAMES[re.match(r"@\w+", c)[0]] for c in calls})
    return None


def banned_prompts() -> set[str]:
    return {" ".join(m["content"].lower().split())
            for p in (ROOT / "eval").glob("*.jsonl") for line in p.open(encoding="utf-8") if line.strip()
            for m in json.loads(line).get("messages", []) if m["role"] == "user"}


def main(argv: list[str]) -> int:
    check = bool(argv)
    files = [Path(a) for a in argv] or sorted(HAND.glob("slice_*.jsonl")) + sorted(HAND.glob("src/*.txt"))
    rows, seen, drops, banned = [], set(), [], banned_prompts()
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        for path in files:
            if path.suffix == ".txt":
                items = parse_compact(path, tmp)
            else:
                lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
                items = ((n, row, replay(row, tmp / "store.json")) for n, row in enumerate(map(json.loads, lines), 1))
            for n, row, problem in items:
                problem = problem or finish(row)
                if not problem:
                    msgs = row["messages"]
                    first = " ".join(msgs[0]["content"].lower().split())
                    key = (first, tuple(m["content"] for m in msgs if m["role"] == "assistant"))
                    problem = "eval prompt leak" if first in banned else "duplicate" if key in seen else None
                    seen.add(key)
                if problem:
                    drops.append(f"{path.name} #{n}: {problem}")
                    continue
                rows.append(row)
                if check and row["requires_tool"]:
                    print(f"#{n} " + " | ".join(m["content"] for m in row["messages"]))

    counts = Counter(r["category"] for r in rows)
    print(f"usable rows: {len(rows)} | rejected: {len(drops)}")
    for line in drops if check else drops[:15]:
        print("  -", line[:300])
    print("counts:", {c: f"{counts[c]}/{target}" for c, target in CATS.values()})
    if check:
        return 1 if drops else 0

    rng = random.Random(20261231)
    parts = {"train": [], "val": []}
    for category, _ in CATS.values():
        group = [r for r in rows if r["category"] == category]
        rng.shuffle(group)
        cut = round(len(group) * 0.95)
        for j, row in enumerate(group):
            row["split"] = "train" if j < cut else "val"
            parts[row["split"]].append(row)
    failed = 0
    for split, part in parts.items():
        rng.shuffle(part)
        out = HAND / f"{split}.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
        _, errors, _ = validate_file(out)
        failed += len(errors)
        print(f"{out.relative_to(ROOT)}: {len(part)} rows, {len(errors)} validator errors")
    print("unique final replies:", f"{len({r['messages'][-1]['content'] for r in rows}) / max(1, len(rows)):.1%}",
          "| tool rows:", sum(r["requires_tool"] for r in rows), "| error rows:", sum(r["expect_error"] for r in rows))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
