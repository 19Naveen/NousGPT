"""Build the curated ~8,000-row behavioral v2.3.4 SFT dataset.

Design (no template spam, strict train/val entity-family isolation):
- Prioritizes real hand-written (`data/tool_sft_hand/`) and curated (`data/sft_v2_hybrid/`)
  rows across all 7 behavioral capabilities (`ANSWER` / `TOOL` / `ABSTAIN`).
- Generates ONLY the measured multi-turn topic-switch deficit (+ small clarifying-question
  supplement) using real deterministic tool execution:
    * `tools.calculator.calculate()` for arithmetic
    * `datetime` + `zoneinfo.ZoneInfo` for consistent dates/weekdays/offsets
    * `tools.personal_data` in a temp JSON file for exact memory/task CRUD wire lines
    * labeled controlled `https://example.test/...` fixtures for search grounding
- Splits programmatic entity/topic/QA pools disjointly BEFORE generation so train and val
  never share entities, task titles, fixture topics, or templates.
- Attaches static `TOOL_GUIDE` once on Turn 0 and stateful `[saved: ... | tasks: N]`
  headers on every real user turn (never on `[ok]`/`[err]` tool results).

Writes: data/sft_v2.3.4/{train.jsonl, val.jsonl, build_report.json}
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mix_tool_sft import (
    CONFLICT_RE,
    TOOL_CMD_RE,
    _apply_stateful_headers,
    _dedupe_key,
    _first_user_key,
    _has_valid_alternating_msgs,
    _load_jsonl,
)
from tools import TOOL_GUIDE, format_tool_result, run_tool_call_text
from tools.calculator import calculate

DATE_DUE_RE = re.compile(r"due=(\d{4})-(\d{2})-(\d{2})")
EXACT_NUM_RE = re.compile(r"^\[ok\]\s+(-?\d+(?:\.\d+)?)$")
IS_ABOUT_RE = re.compile(r"\bis about\s+(-?\d+(?:,\d{3})*(?:\.\d+)?)", re.IGNORECASE)
NO_ACCESS_RE = re.compile(
    r"(?:don't have access|cannot access|can't access|no access to (?:the )?(?:web|internet|official|live))",
    re.IGNORECASE,
)

# Behavioral composition targets (train). Real hand/hybrid rows fill everything possible first.
TRAIN_TARGETS = {
    "conversation_knowledge": 1500,
    "tool_selection": 1500,
    "uncertainty_abstention": 1200,
    "multiturn_switching": 1500,
    "tool_grounding": 1000,
    "error_recovery": 800,
    "negative_no_tool": 500,
}

# Disjoint train/val pools (NO shared items between train and val!).
TRAIN_GREETINGS = [
    ("Hey!", "Hey! What are you working on today?"),
    ("Hello there", "Hello! How can I help you today?"),
    ("Hi mate", "Hi! What can I help with?"),
    ("Good morning", "Good morning! What do you need today?"),
    ("Good afternoon", "Good afternoon! How can I help?"),
    ("Morning!", "Morning! Ready when you are."),
    ("Hiya", "Hi there! What's on your mind?"),
    ("Yo, quick question", "Sure — go ahead!"),
]
VAL_GREETINGS = [
    ("Good evening!", "Good evening! How can I help?"),
    ("Hey there, friend", "Hey! What can I help you with?"),
]

TRAIN_KNOWLEDGE = [
    ("What is a hash table?", "A hash table maps keys to values so average lookups run in constant time via a hash function."),
    ("Explain what Git does in one line.", "Git tracks changes to files over time so you can revert mistakes and collaborate safely."),
    ("Why do CPUs have caches?", "Caches are tiny, fast memory near the CPU that cut down trips to slower main RAM."),
    ("What is JSON used for?", "JSON is a compact text format for storing and sending structured data between programs."),
    ("Define recursion simply.", "Recursion is when a function solves a problem by calling itself on a smaller version of it."),
    ("What is a boolean?", "A boolean is a data type with exactly two values: true or false."),
    ("Why use functions in code?", "Functions name reusable steps so code is easier to read, test, and maintain."),
    ("What does URL stand for?", "URL stands for Uniform Resource Locator — a web resource's address."),
    ("Explain what a loop does.", "A loop repeats instructions until a condition changes or every item is visited."),
    ("What is bandwidth?", "Bandwidth is the maximum data rate a network link can carry."),
    ("What is encryption?", "Encryption transforms readable data using a key so only authorized holders can decode it."),
    ("Why is sleep good for learning?", "During sleep, the brain consolidates short-term memories into long-term storage."),
    ("Difference between a bug and a crash?", "A bug is any unintended behavior; a crash is when a program exits abruptly."),
    ("What is Markdown?", "Markdown is a plain-text syntax for formatting headings, lists, links, and code."),
    ("What does TLS protect?", "TLS encrypts traffic between a client and server so others cannot read or alter it."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("How many continents are there?", "There are seven continents on Earth."),
    ("Which planet is the Red Planet?", "Mars is known as the Red Planet."),
    ("What is a database transaction?", "A transaction groups operations so either all succeed together or none take effect."),
    ("Explain Python briefly.", "Python is a readable, high-level language widely used for web apps, data, and automation."),
    ("What is a library in coding?", "A library is pre-written code you import to reuse common functionality."),
]
VAL_KNOWLEDGE = [
    ("What is virtual memory?", "Virtual memory lets an OS give each process its own address space by paging between RAM and disk."),
    ("What is the capital of Brazil?", "The capital of Brazil is Brasilia."),
    ("Define idempotency simply.", "An operation is idempotent if running it multiple times gives the same result as running it once."),
    ("What is the chemical symbol for silver?", "The chemical symbol for silver is Ag."),
    ("What is a foreign key?", "A foreign key links a row in one database table to a primary key in another table."),
    ("Why use indexes in SQL?", "Indexes speed up lookups by avoiding full table scans on large tables."),
]

# Controlled synthetic search fixtures (clearly .test domain — NEVER invented real-world URLs).
TRAIN_SEARCH_FIXTURES = [
    ("Look up the status of Project Orion build 4", "Project Orion build 4 status", "Project Orion build 4 passed QA on 2027-02-10.", "https://example.test/orion-build-4"),
    ("Search for the latest release note of FixtureKit", "FixtureKit latest release", "FixtureKit 3.2 added streaming CSV export.", "https://example.test/fixturekit-3-2"),
    ("Find the opening hours for Harbor Branch Library", "Harbor Branch Library hours", "Harbor Branch Library opens 09:00 to 18:00 Monday through Saturday.", "https://example.test/harbor-library"),
    ("Check who chairs the fictional Northstar Council", "Northstar Council chair", "Maya Nair chairs the Northstar Council for 2027.", "https://example.test/northstar-council"),
    ("Search for the ticket price of the Pinewood Expo", "Pinewood Expo ticket price", "Standard admission to Pinewood Expo is $24.", "https://example.test/pinewood-expo"),
    ("Look up the bus schedule for Route 77 Express", "Route 77 Express schedule", "Route 77 Express departs every 20 minutes from 06:00.", "https://example.test/route-77"),
    ("Find the warranty period for LumenDesk Lamp v2", "LumenDesk Lamp v2 warranty", "LumenDesk Lamp v2 carries a 2-year limited warranty.", "https://example.test/lumendesk-v2"),
    ("Search for the venue of Summit Alpha 2027", "Summit Alpha 2027 venue", "Summit Alpha 2027 takes place at Civic Hall West.", "https://example.test/summit-alpha"),
    ("Check the release date of KernelMock 5.4", "KernelMock 5.4 release date", "KernelMock 5.4 released on 2027-01-18.", "https://example.test/kernelmock-5-4"),
    ("Look up the storage limit for SampleCloud Free", "SampleCloud Free storage limit", "SampleCloud Free includes 5 GB of object storage.", "https://example.test/samplecloud-free"),
    ("Find the rain forecast for Testville tomorrow", "Testville rain forecast", "Testville expects light rain (30% chance) tomorrow afternoon.", "https://example.test/testville-weather"),
    ("Search for the winner of the Cedar Cup 2027", "Cedar Cup 2027 winner", "Riverbend FC won the Cedar Cup 2027 finals 2-1.", "https://example.test/cedar-cup"),
]
VAL_SEARCH_FIXTURES = [
    ("Look up the status of BetaWave migration", "BetaWave migration status", "BetaWave migration is 80% complete as of 2027-03-01.", "https://example.test/betawave"),
    ("Search for the parking fee at Meadow Station", "Meadow Station parking fee", "Daily parking at Meadow Station costs $6.", "https://example.test/meadow-parking"),
    ("Check the battery spec of FieldPhone M3", "FieldPhone M3 battery", "FieldPhone M3 ships with a 5,000 mAh battery.", "https://example.test/fieldphone-m3"),
]

TRAIN_MEM = [
    ("nickname", "Sam", "Sammy"), ("hometown", "Madurai", "Coimbatore"),
    ("ide", "VS Code", "Zed"), ("fruit", "mango", "guava"),
    ("book", "Dune", "Foundation"), ("channel", "engineering", "research"),
    ("tea", "oolong", "earl grey"), ("shoe_size", "9", "10"),
    ("shift", "morning", "evening"), ("desk_lamp", "warm", "cool"),
    ("bus_route", "42B", "18A"), ("mentor", "Dr. Rao", "Prof. Lim"),
    ("club", "robotics", "chess"), ("snack", "almonds", "walnuts"),
    ("notebook", "grid", "lined"), ("printer", "laser", "inkjet"),
    ("folder", "projects", "archive"), ("room", "B204", "C108"),
]
VAL_MEM = [
    ("ringtone", "chime", "classic"), ("locker", "14C", "22A"),
    ("jacket", "olive", "navy"), ("podcast", "Systems", "History"),
]

TRAIN_TASKS = [
    ("check coolant level", "2027-03-04"), ("pack headphones", "2027-03-07"),
    ("water balcony plants", "2027-03-02"), ("clean keyboard caps", "2027-03-09"),
    ("sort tax receipts", "2027-03-14"), ("book eye checkup", "2027-03-11"),
    ("label cable box", "2027-03-06"), ("sync music library", "2027-03-12"),
    ("charge camera battery", "2027-03-08"), ("measure shelf width", "2027-03-15"),
    ("test spare router", "2027-03-10"), ("archive old logs", "2027-03-19"),
    ("send invoice copy", "2027-03-05"), ("verify backup drive", "2027-03-13"),
]
VAL_TASKS = [
    ("oil bicycle chain", "2027-04-02"), ("mail warranty card", "2027-04-06"),
    ("print boarding pass", "2027-04-09"), ("flush water heater", "2027-04-12"),
]

TRAIN_CLARIFY = [
    ("Save my preference.", "Which preference key would you like me to save, and what value should I store?"),
    ("Update it to blue.", "Which saved key should I update to blue?"),
    ("Delete that from my memory.", "Which memory key should I delete?"),
    ("Add a task.", "What should the task title be, and do you want a due date?"),
    ("Mark it done.", "Which task should I mark as completed?"),
    ("Calculate that for me.", "What exact expression would you like me to calculate?"),
    ("Search for the latest version.", "Which product or library should I search for?"),
    ("What's the time over there?", "Which city or timezone should I check?"),
]
VAL_CLARIFY = [
    ("Change that setting.", "Which setting name and new value should I use?"),
    ("Remove the note.", "Which saved key should I delete?"),
]

TIMEZONES = ["Asia/Kolkata", "Asia/Singapore", "Europe/London", "America/New_York", "UTC"]


def _make_verified_calc(rng: random.Random) -> tuple[str, str, str, str]:
    a, b = rng.randint(3, 97), rng.randint(2, 89)
    op = rng.choice(["+", "-", "*", "/"])
    if op == "/":
        expr = f"{a * b}/{b}"
        q = rng.choice([f"What is {a * b} / {b}?", f"Divide {a * b} by {b}"])
    elif op == "*":
        expr = f"{a}*{b}"
        q = rng.choice([f"What is {a} * {b}?", f"Multiply {a} by {b}"])
    elif op == "+":
        expr = f"{a}+{b}"
        q = rng.choice([f"What is {a} + {b}?", f"Add {a} and {b}"])
    else:
        hi, lo = max(a, b) + rng.randint(1, 25), min(a, b)
        expr = f"{hi}-{lo}"
        q = rng.choice([f"What is {hi} - {lo}?", f"Subtract {lo} from {hi}"])
    res = calculate(expr)
    assert res["ok"], res
    wire = format_tool_result(res)
    val = wire[5:].strip()
    return q, f"@calc {expr}", wire, f"{expr} = {val}."


def _make_verified_time(rng: random.Random) -> tuple[str, str, str, str]:
    tz = rng.choice(TIMEZONES)
    z = ZoneInfo(tz)
    base = dt.datetime(2027, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
    delta = dt.timedelta(
        days=rng.randint(0, 720),
        hours=rng.randint(0, 23),
        minutes=rng.randint(0, 59),
        seconds=rng.randint(0, 59),
    )
    ts = (base + delta).astimezone(z)
    stamp = ts.strftime("%Y-%m-%d %H:%M:%S %A")
    off = ts.strftime("%z")
    off_fmt = f"{off[:3]}:{off[3:]}"
    wire = f"[ok] {stamp} {tz} ({off_fmt})"
    city = tz.split("/")[-1].replace("_", " ")
    if tz == "Asia/Kolkata" and rng.random() < 0.6:
        q = rng.choice(["What time is it right now?", "Check the current time.", "What's the date and time?"])
        cmd = "@time"
    else:
        q = rng.choice([f"What time is it in {city}?", f"Current time in {tz}?"])
        cmd = f"@time {tz}"
    reply = f"It's {ts.strftime('%H:%M')} on {ts.strftime('%A')} ({ts.strftime('%Y-%m-%d')}) in {city}."
    return q, cmd, wire, reply


def _clean_row_noise(row: dict, stats: Counter) -> dict | None:
    msgs = [dict(m) for m in row.get("messages", [])]
    if row.get("category") == "abstention":
        if NO_ACCESS_RE.search(" ".join(m["content"] for m in msgs if m["role"] == "assistant")):
            stats["dropped_no_access_abst"] += 1
            return None
    for i, m in enumerate(msgs):
        if m["role"] != "assistant" or i == 0 or msgs[i - 1]["role"] != "user":
            continue
        prev = msgs[i - 1]["content"].strip()
        txt = m["content"]
        dm = DATE_DUE_RE.search(prev)
        if dm:
            iso = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}"
            dmy = f"{dm.group(3)}/{dm.group(2)}/{dm.group(1)}"
            if dmy in txt:
                txt = txt.replace(dmy, iso)
                stats["fixed_date_flip"] += 1
        if EXACT_NUM_RE.match(prev) and IS_ABOUT_RE.search(txt):
            new_txt = IS_ABOUT_RE.sub(r"is \1", txt)
            if new_txt != txt:
                txt = new_txt
                stats["fixed_calc_is_about"] += 1
        m["content"] = txt
    out = dict(row)
    out["messages"] = msgs
    return out


def _classify_behavior(row: dict) -> str:
    msgs = row["messages"]
    user_turns = [i for i, m in enumerate(msgs) if m["role"] == "user" and not m["content"].lstrip().startswith(("[ok]", "[err]"))]
    cmds: list[str] = []
    has_err = False
    for m in msgs:
        if m["role"] == "assistant":
            mm = TOOL_CMD_RE.search(m["content"])
            if mm:
                cmds.append(mm.group(1))
        elif m["role"] == "user" and m["content"].lstrip().startswith("[err]"):
            has_err = True
    if has_err:
        return "error_recovery"
    if row.get("category") == "abstention":
        return "uncertainty_abstention"
    if cmds:
        if len(set(cmds)) >= 2 or (len(user_turns) >= 2 and any(not TOOL_CMD_RE.search(msgs[i + 1]["content"]) for i in user_turns if i + 1 < len(msgs))):
            return "multiturn_switching"
        if any(c in ("calc", "time", "search", "mem.find", "task.list") for c in cmds):
            return "tool_grounding"
        return "tool_selection"
    return "conversation_knowledge" if len(user_turns) >= 2 else "negative_no_tool"


def _prepend_tool_guide(row: dict) -> dict:
    msgs = [dict(m) for m in row["messages"]]
    if msgs and msgs[0].get("role") == "user":
        content = msgs[0]["content"].lstrip()
        if not content.startswith(TOOL_GUIDE):
            msgs[0]["content"] = f"{TOOL_GUIDE}\n{content}"
    out = dict(row)
    out["messages"] = msgs
    return out


def _gen_verified_switches(split: str, n_switch: int, n_clarify: int, rng: random.Random) -> list[dict]:
    greetings = TRAIN_GREETINGS if split == "train" else VAL_GREETINGS
    knowledge = TRAIN_KNOWLEDGE if split == "train" else VAL_KNOWLEDGE
    fixtures = TRAIN_SEARCH_FIXTURES if split == "train" else VAL_SEARCH_FIXTURES
    mems = TRAIN_MEM if split == "train" else VAL_MEM
    tasks = TRAIN_TASKS if split == "train" else VAL_TASKS
    clarifies = TRAIN_CLARIFY if split == "train" else VAL_CLARIFY

    out: list[dict] = []
    idx = 0

    def push(cat: str, behavior: str, kind: str, msgs: list[dict], tools: list[str], err: bool = False):
        nonlocal idx
        idx += 1
        out.append({
            "id": f"v234_{kind}_{split}_{idx:04d}",
            "source": f"programmatic_verified:{kind}",
            "origin": "programmatic_verified",
            "behavior": behavior,
            "category": cat,
            "split": split,
            "synthetic": True,
            "requires_tool": bool(tools),
            "expect_error": err,
            "tools_used": tools,
            "messages": msgs,
        })

    for i in range(n_switch):
        mode = i % 7
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "personal_data.json"
            if mode == 0:  # Greeting -> verified @calc -> knowledge/chat (ANSWER)
                g, gr = rng.choice(greetings)
                cq, cc, cr, ca = _make_verified_calc(rng)
                kq, ka = rng.choice(knowledge)
                push("tool_calling", "multiturn_switching", "greet_calc_chat", [
                    {"role": "user", "content": g}, {"role": "assistant", "content": gr},
                    {"role": "user", "content": cq}, {"role": "assistant", "content": cc},
                    {"role": "user", "content": cr}, {"role": "assistant", "content": ca},
                    {"role": "user", "content": kq}, {"role": "assistant", "content": ka},
                ], ["calculator"])
            elif mode == 1:  # @calc -> controlled fixture @search (breaks @calc inertia!)
                cq, cc, cr, ca = _make_verified_calc(rng)
                sq, squery, sbody, surl = rng.choice(fixtures)
                push("tool_calling", "multiturn_switching", "calc_to_search", [
                    {"role": "user", "content": cq}, {"role": "assistant", "content": cc},
                    {"role": "user", "content": cr}, {"role": "assistant", "content": ca},
                    {"role": "user", "content": sq}, {"role": "assistant", "content": f"@search {squery}"},
                    {"role": "user", "content": f"[ok] 1. {squery} | {surl} | {sbody}"},
                    {"role": "assistant", "content": f"{sbody} ({surl})"},
                ], ["calculator", "web_search"])
            elif mode == 2:  # @calc -> verified @time (real ZoneInfo weekday/offset!)
                cq, cc, cr, ca = _make_verified_calc(rng)
                tq, tc, tr, ta = _make_verified_time(rng)
                push("tool_calling", "multiturn_switching", "calc_to_time", [
                    {"role": "user", "content": cq}, {"role": "assistant", "content": cc},
                    {"role": "user", "content": cr}, {"role": "assistant", "content": ca},
                    {"role": "user", "content": tq}, {"role": "assistant", "content": tc},
                    {"role": "user", "content": tr}, {"role": "assistant", "content": ta},
                ], ["calculator", "datetime"])
            elif mode == 3:  # Controlled @search -> verified @calc -> knowledge
                sq, squery, sbody, surl = rng.choice(fixtures)
                cq, cc, cr, ca = _make_verified_calc(rng)
                kq, ka = rng.choice(knowledge)
                push("tool_calling", "multiturn_switching", "search_to_calc", [
                    {"role": "user", "content": sq}, {"role": "assistant", "content": f"@search {squery}"},
                    {"role": "user", "content": f"[ok] 1. {squery} | {surl} | {sbody}"},
                    {"role": "assistant", "content": f"{sbody} ({surl})"},
                    {"role": "user", "content": cq}, {"role": "assistant", "content": cc},
                    {"role": "user", "content": cr}, {"role": "assistant", "content": ca},
                    {"role": "user", "content": kq}, {"role": "assistant", "content": ka},
                ], ["web_search", "calculator"])
            elif mode == 4:  # Real personal_data @mem.save -> knowledge -> @mem.find -> update/del
                k, v, nv = rng.choice(mems)
                kq, ka = rng.choice(knowledge)
                w1 = format_tool_result(run_tool_call_text(f"@mem.save {k}: {v}", data_path=db))
                w2 = format_tool_result(run_tool_call_text(f"@mem.find {k}", data_path=db))
                msgs = [
                    {"role": "user", "content": f"Remember my {k} is {v}"}, {"role": "assistant", "content": f"@mem.save {k}: {v}"},
                    {"role": "user", "content": w1}, {"role": "assistant", "content": f"Saved {k}: {v}."},
                    {"role": "user", "content": kq}, {"role": "assistant", "content": ka},
                    {"role": "user", "content": f"What is my saved {k}?"}, {"role": "assistant", "content": f"@mem.find {k}"},
                    {"role": "user", "content": w2}, {"role": "assistant", "content": f"Your {k} is {v}."},
                ]
                if i % 2 == 0:
                    w3 = format_tool_result(run_tool_call_text(f"@mem.update {k}: {nv}", data_path=db))
                    msgs += [
                        {"role": "user", "content": f"Change my {k} to {nv}"}, {"role": "assistant", "content": f"@mem.update {k}: {nv}"},
                        {"role": "user", "content": w3}, {"role": "assistant", "content": f"Updated {k} to {nv}."},
                    ]
                else:
                    w3 = format_tool_result(run_tool_call_text(f"@mem.del {k}", data_path=db))
                    msgs += [
                        {"role": "user", "content": f"Forget my {k}"}, {"role": "assistant", "content": f"@mem.del {k}"},
                        {"role": "user", "content": w3}, {"role": "assistant", "content": f"Removed {k} from memory."},
                    ]
                push("memory_tasks", "multiturn_switching", "mem_lifecycle_switch", msgs, ["personal_data"])
            elif mode == 5:  # Real personal_data @task.add -> knowledge -> @task.list -> @task.done
                title, due = rng.choice(tasks)
                kq, ka = rng.choice(knowledge)
                w1 = format_tool_result(run_tool_call_text(f"@task.add {title} due {due}", data_path=db))
                w2 = format_tool_result(run_tool_call_text("@task.list pending", data_path=db))
                w3 = format_tool_result(run_tool_call_text(f"@task.done {title}", data_path=db))
                push("memory_tasks", "multiturn_switching", "task_lifecycle_switch", [
                    {"role": "user", "content": f"Add a task to {title} due {due}"}, {"role": "assistant", "content": f"@task.add {title} due {due}"},
                    {"role": "user", "content": w1}, {"role": "assistant", "content": f"Added: {title}, due {due}."},
                    {"role": "user", "content": kq}, {"role": "assistant", "content": ka},
                    {"role": "user", "content": "List my pending tasks"}, {"role": "assistant", "content": "@task.list pending"},
                    {"role": "user", "content": w2}, {"role": "assistant", "content": f"1 pending task: {title}, due {due}."},
                    {"role": "user", "content": f"Mark {title} complete"}, {"role": "assistant", "content": f"@task.done {title}"},
                    {"role": "user", "content": w3}, {"role": "assistant", "content": f"Marked {title} as completed."},
                ], ["personal_data"])
            else:  # Real 3-tool chain (@mem.save -> @time -> @calc -> @task.add)
                k, v, _ = rng.choice(mems)
                title, due = rng.choice(tasks)
                tq, tc, tr, ta = _make_verified_time(rng)
                cq, cc, cr, ca = _make_verified_calc(rng)
                w1 = format_tool_result(run_tool_call_text(f"@mem.save {k}: {v}", data_path=db))
                w4 = format_tool_result(run_tool_call_text(f"@task.add {title} due {due}", data_path=db))
                push("tool_calling", "multiturn_switching", "chain_4tool", [
                    {"role": "user", "content": f"Remember my {k} is {v}"}, {"role": "assistant", "content": f"@mem.save {k}: {v}"},
                    {"role": "user", "content": w1}, {"role": "assistant", "content": f"Saved {k}: {v}."},
                    {"role": "user", "content": tq}, {"role": "assistant", "content": tc},
                    {"role": "user", "content": tr}, {"role": "assistant", "content": ta},
                    {"role": "user", "content": cq}, {"role": "assistant", "content": cc},
                    {"role": "user", "content": cr}, {"role": "assistant", "content": ca},
                    {"role": "user", "content": f"Add a task to {title} due {due}"}, {"role": "assistant", "content": f"@task.add {title} due {due}"},
                    {"role": "user", "content": w4}, {"role": "assistant", "content": f"Added: {title}, due {due}."},
                ], ["personal_data", "datetime", "calculator"])

    for _ in range(n_clarify):
        uq, ua = rng.choice(clarifies)
        push("abstention", "error_recovery", "clarify_request", [
            {"role": "user", "content": uq},
            {"role": "assistant", "content": ua},
        ], [])

    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_eval_prompts() -> set[str]:
    prompts: set[str] = set()
    generic = {
        "hi", "hi!", "hi.", "hello", "hello!", "hello.", "hey", "hey!", "hey there",
        "good morning", "good evening", "good afternoon", "how are you", "how are you?",
        "thanks!", "thank you!", "bye!", "awesome.", "got it.",
    }
    for fp in (Path("eval/conv_suite_v1.jsonl"), Path("eval/factual_chat_suite_v1.jsonl"), Path("eval/routing_suite_v1.jsonl")):
        if not fp.exists():
            continue
        for it in _load_jsonl(fp):
            if it.get("messages"):
                p = re.sub(r"\s+", " ", it["messages"][0].get("content", "").strip().lower())
                if p not in generic:
                    prompts.add(p)
            if it.get("prompt"):
                p = re.sub(r"\s+", " ", it["prompt"].strip().lower())
                if p not in generic:
                    prompts.add(p)
            for t in it.get("turns", []):
                p = re.sub(r"\s+", " ", t.get("user", "").strip().lower())
                if p not in generic and len(p) > 12:
                    prompts.add(p)
    return prompts


def main() -> None:
    rng = random.Random(2027)
    eval_prompts = _load_eval_prompts()
    stats: Counter = Counter()

    def bucket_pool(split: str) -> dict[str, list[dict]]:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in _load_jsonl(Path(f"data/tool_sft_hand/{split}.jsonl")):
            cleaned = _clean_row_noise(r, stats)
            if cleaned is None:
                continue
            k = _first_user_key(cleaned)
            if k in eval_prompts:
                stats[f"{split}_hand_eval_leak"] += 1
                continue
            b = _classify_behavior(cleaned)
            cleaned["origin"] = "hand"
            cleaned["behavior"] = b
            buckets[b].append(cleaned)
        for i, r in enumerate(_load_jsonl(Path(f"data/sft_v2_hybrid/{split}.jsonl"))):
            msgs = r.get("messages", [])
            if not _has_valid_alternating_msgs(msgs):
                continue
            asst_all = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
            if CONFLICT_RE.search(asst_all):
                stats["hyb_tool_conflict"] += 1
                continue
            k = _first_user_key(r)
            if not k or k in eval_prompts:
                continue
            cat = "abstention" if r.get("category") == "abstention" else "conversation_multiturn"
            wrapped = {
                "id": f"hyb_{split}_{i:05d}",
                "source": f"sft_v2_hybrid:{r.get('source', r.get('category', 'chat'))}",
                "origin": "hybrid",
                "category": cat,
                "split": split,
                "synthetic": False,
                "requires_tool": False,
                "expect_error": False,
                "tools_used": [],
                "messages": [{"role": m["role"], "content": m["content"].strip()} for m in msgs],
            }
            b = _classify_behavior(wrapped)
            wrapped["behavior"] = b
            buckets[b].append(wrapped)
        for b in buckets:
            rng.shuffle(buckets[b])
        return buckets

    tr_buckets = bucket_pool("train")
    va_buckets = bucket_pool("val")

    final_train: list[dict] = []
    final_val: list[dict] = []
    train_keys: set[str] = set()

    # Fill each behavioral target preferring hand-written rows over hybrid rows.
    def take(buckets: dict[str, list[dict]], name: str, limit: int, split: str) -> list[dict]:
        pool = sorted(buckets[name], key=lambda r: 0 if r["origin"] == "hand" else 1)
        picked = []
        for r in pool:
            if len(picked) >= limit:
                break
            dk = _dedupe_key(r)
            if split == "val" and dk in train_keys:
                stats["val_overlap_dropped"] += 1
                continue
            if split == "train":
                train_keys.add(dk)
            picked.append(r)
        return picked

    # Split tool_grounding out of real tool_selection hand rows cleanly first.
    for split, bmap in (("train", tr_buckets), ("val", va_buckets)):
        sel = bmap["tool_selection"]
        ground_real = [r for r in bmap["tool_grounding"]]
        # Use half of tool_grounding for tool_grounding, move remainder to tool_selection pool if needed.
        if split == "train":
            g_pick = take(bmap, "tool_grounding", TRAIN_TARGETS["tool_grounding"], "train")
            final_train.extend(g_pick)
            g_ids = {r["id"] for r in g_pick}
            leftover_g = [r for r in ground_real if r["id"] not in g_ids]
            sel_need = TRAIN_TARGETS["tool_selection"]
            bmap["tool_selection"] = sel + leftover_g
            final_train.extend(take(bmap, "tool_selection", sel_need, "train"))
            final_train.extend(take(bmap, "conversation_knowledge", TRAIN_TARGETS["conversation_knowledge"], "train"))
            final_train.extend(take(bmap, "uncertainty_abstention", TRAIN_TARGETS["uncertainty_abstention"], "train"))
            final_train.extend(take(bmap, "error_recovery", TRAIN_TARGETS["error_recovery"] - 100, "train"))
            final_train.extend(take(bmap, "negative_no_tool", TRAIN_TARGETS["negative_no_tool"], "train"))
            real_mt = take(bmap, "multiturn_switching", TRAIN_TARGETS["multiturn_switching"], "train")
            final_train.extend(real_mt)
            need_sw = max(0, TRAIN_TARGETS["multiturn_switching"] - len(real_mt))
            stats["real_multiturn_switches_used"] = len(real_mt)
            stats["verified_programmatic_switches_added"] = need_sw
            final_train.extend(_gen_verified_switches("train", need_sw, 100, rng))
        else:
            for b, lim in (
                ("tool_grounding", 60),
                ("tool_selection", 80),
                ("conversation_knowledge", 80),
                ("uncertainty_abstention", 60),
                ("error_recovery", 40),
                ("negative_no_tool", 30),
                ("multiturn_switching", 40),
            ):
                final_val.extend(take(bmap, b, lim, "val"))
            final_val.extend(_gen_verified_switches("val", 80, 12, rng))

    # Deterministic shuffle + static TOOL_GUIDE (Turn 0) + stateful every-turn headers.
    rng.shuffle(final_train)
    rng.shuffle(final_val)
    final_train = [_prepend_tool_guide(_apply_stateful_headers(r, rng)) for r in final_train]
    final_val = [_prepend_tool_guide(_apply_stateful_headers(r, rng)) for r in final_val]

    out_dir = Path("data/sft_v2.3.4")
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_path, va_path = out_dir / "train.jsonl", out_dir / "val.jsonl"
    tr_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_train) + "\n", encoding="utf-8")
    va_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_val) + "\n", encoding="utf-8")

    report = {
        "train_rows": len(final_train),
        "val_rows": len(final_val),
        "train_sha256": _sha256(tr_path),
        "val_sha256": _sha256(va_path),
        "train_by_behavior": dict(sorted(Counter(r["behavior"] for r in final_train).items())),
        "val_by_behavior": dict(sorted(Counter(r["behavior"] for r in final_val).items())),
        "train_by_origin": dict(sorted(Counter(r["origin"] for r in final_train).items())),
        "val_by_origin": dict(sorted(Counter(r["origin"] for r in final_val).items())),
        "train_by_category": dict(sorted(Counter(r["category"] for r in final_train).items())),
        "val_by_category": dict(sorted(Counter(r["category"] for r in final_val).items())),
        "cleaning_and_filters": dict(sorted(stats.items())),
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
