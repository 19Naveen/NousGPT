"""Build the v2.3.4 SFT dataset: stateful every-turn headers + noise fixes + multi-turn topic switching.

Preserves `data/tool_sft_hand/` and `data/sft_v2_hybrid/` untouched and writes:
  data/sft_v2.3.4/{train.jsonl, val.jsonl, build_report.json}

Usage:
  .venv/bin/python scripts/data/build_v234_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mix_tool_sft import (
    CONFLICT_RE,
    HYBRID_QUOTAS,
    TOOL_CMD_RE,
    _apply_stateful_headers,
    _dedupe_key,
    _first_user_key,
    _has_valid_alternating_msgs,
    _load_jsonl,
)
from tools import TOOL_GUIDE

DATE_DUE_RE = re.compile(r"due=(\d{4})-(\d{2})-(\d{2})")
EXACT_NUM_RE = re.compile(r"^\[ok\]\s+(-?\d+(?:\.\d+)?)$")
IS_ABOUT_RE = re.compile(r"\bis about\s+(-?\d+(?:,\d{3})*(?:\.\d+)?)", re.IGNORECASE)
NO_ACCESS_RE = re.compile(
    r"(?:don't have access|cannot access|can't access|no access to (?:the )?(?:web|internet|official|live))",
    re.IGNORECASE,
)

_GREETINGS = [
    "Hey!", "Hello there", "Hi mate", "Good morning", "Good afternoon",
    "Yo, how is it going?", "Hi, hope you're well", "Hey, quick help please",
    "Hello, ready to chat?", "Morning!", "Good evening", "Hiya",
]
_GREET_REPLIES = [
    "Hello! How can I help you today?",
    "Hey! What are you working on today?",
    "Hi there! What can I help with?",
    "Good to hear from you. What do you need?",
]
_CHATS = [
    ("Thanks, that makes sense.", "Glad that helped! Let me know if anything else comes up."),
    ("Awesome, cheers!", "Anytime!"),
    ("Got it, appreciate the help.", "You're welcome!"),
    ("What is a hash table?", "A hash table stores key-value pairs so lookups take constant time on average using a hash function."),
    ("Explain what Git does in one sentence.", "Git tracks changes to your files over time so you can revert mistakes and collaborate safely."),
    ("Why do CPUs have caches?", "Caches are small, fast memory next to the CPU that reduce trips to slower main RAM."),
    ("What is JSON used for?", "JSON is a lightweight text format for storing and sending structured data between programs."),
    ("Define recursion simply.", "Recursion is when a function solves a problem by calling itself on a smaller version of the same problem."),
    ("What is a boolean?", "A boolean is a data type with only two possible values: true or false."),
    ("Why use functions in code?", "Functions group reusable steps under a clear name, making code easier to read, test, and fix."),
    ("What does URL stand for?", "URL stands for Uniform Resource Locator — the address of a resource on the web."),
    ("Explain what a loop does.", "A loop repeats a block of code until a condition changes or every item in a collection is processed."),
    ("What is bandwidth?", "Bandwidth is the maximum amount of data a network connection can carry in a given time."),
    ("What is encryption?", "Encryption scrambles readable data using a key so only someone with the right key can read it."),
    ("Why is sleep helpful for learning?", "During sleep, your brain consolidates short-term memories into longer-term knowledge."),
    ("What is the difference between a bug and a crash?", "A bug is any unintended behavior in a program, while a crash is when the program stops abruptly."),
    ("Explain what an index in a book does.", "An index maps topics to page numbers so you can jump straight to what you need without scanning every page."),
    ("What is a library in programming?", "A library is a collection of pre-written code you can reuse instead of building common tools from scratch."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("How many continents are there on Earth?", "There are seven continents on Earth."),
    ("What planet is known as the Red Planet?", "Mars is known as the Red Planet."),
    ("Explain what Python is.", "Python is a high-level programming language known for readable syntax and a huge ecosystem for web, data, and AI."),
    ("What is a database transaction?", "A transaction groups database operations so either all of them succeed together or none of them take effect."),
    ("Why is dark mode popular?", "Many people find dark mode easier on the eyes in dim rooms, and it can save battery on OLED screens."),
    ("What is Markdown?", "Markdown is a simple plain-text markup syntax for formatting headings, lists, links, and code cleanly."),
    ("What does SSL/TLS protect?", "TLS encrypts data traveling between your browser and a website so others cannot read or tamper with it."),
]
_SEARCH_TOPICS = [
    ("Who won the 2023 Cricket World Cup?", "2023 Cricket World Cup winner", "Australia won the 2023 Cricket World Cup.", "https://www.icc-cricket.com"),
    ("When was Blender 4.2 released?", "Blender 4.2 release date", "Blender 4.2 LTS was released in July 2024.", "https://www.blender.org"),
    ("Who is the current CEO of Nvidia?", "Nvidia CEO", "Jensen Huang is the CEO of Nvidia.", "https://www.nvidia.com"),
    ("Latest release of Bun JavaScript runtime?", "Bun latest release", "Bun 1.2 shipped with major Node.js compatibility upgrades.", "https://bun.sh"),
    ("Who won Best Picture at the 2024 Oscars?", "2024 Oscars Best Picture winner", "Oppenheimer won Best Picture at the 2024 Academy Awards.", "https://www.oscars.org"),
    ("When did Kubernetes 1.31 come out?", "Kubernetes 1.31 release", "Kubernetes 1.31 launched in August 2024.", "https://kubernetes.io"),
    ("Look up the latest Firefox ESR version", "Firefox ESR latest version", "Firefox ESR 128 is the current extended support release.", "https://www.mozilla.org"),
    ("Search for news on the Euclid space telescope", "Euclid space telescope news", "Euclid released its first full-color deep-space mosaic images in 2024.", "https://www.esa.int"),
    ("Check who won the 2024 Formula 1 Drivers' Championship", "2024 F1 champion", "Max Verstappen won the 2024 Formula 1 Drivers' Championship.", "https://www.formula1.com"),
    ("Find when Godot 4.3 was released", "Godot 4.3 release date", "Godot 4.3 was released in August 2024.", "https://godotengine.org"),
    ("Search for the latest Ubuntu LTS release", "Ubuntu LTS latest release", "Ubuntu 24.04 LTS (Noble Numbat) is the latest LTS release.", "https://ubuntu.com"),
    ("Who leads OpenAI's board?", "OpenAI board chair", "Bret Taylor chairs the OpenAI board.", "https://openai.com"),
    ("What is the latest stable version of Redis?", "Redis latest version", "Redis 7.4 is available as a stable release.", "https://redis.io"),
    ("When was Django 5.1 released?", "Django 5.1 release date", "Django 5.1 was released in August 2024.", "https://www.djangoproject.com"),
    ("Search for recent updates to Neovim 0.10", "Neovim 0.10 release", "Neovim 0.10 added built-in inlay hints and default OSC 52 clipboard support.", "https://neovim.io"),
    ("Who won the 2024 Tour de France?", "2024 Tour de France winner", "Tadej Pogacar won the 2024 Tour de France.", "https://www.letour.fr"),
]
_MEM_ITEMS = [
    ("nickname", "Sam", "Sammy"), ("hometown", "Madurai", "Coimbatore"),
    ("ide", "VS Code", "Zed"), ("fruit", "mango", "guava"),
    ("book", "Dune", "Foundation"), ("channel", "engineering", "research"),
    ("tea", "oolong", "earl grey"), ("shoe_size", "9", "10"),
    ("shift", "morning", "evening"), ("desk_lamp", "warm", "cool"),
    ("bus_route", "42B", "18A"), ("mentor", "Dr. Rao", "Prof. Lim"),
    ("club", "robotics", "chess"), ("snack", "almonds", "walnuts"),
    ("notebook", "grid", "lined"), ("printer", "laser", "inkjet"),
    ("folder", "projects", "archive"), ("room", "B204", "C108"),
    ("host", "server01", "node02"), ("car_color", "silver", "green"),
]
_TASK_ITEMS = [
    ("check coolant level", "2027-03-04"), ("pack headphones", "2027-03-07"),
    ("water balcony plants", "2027-03-02"), ("clean keyboard caps", "2027-03-09"),
    ("sort tax receipts", "2027-03-14"), ("book eye checkup", "2027-03-11"),
    ("label cable box", "2027-03-06"), ("trim hedge", "2027-03-18"),
    ("sync music library", "2027-03-12"), ("charge camera battery", "2027-03-08"),
    ("measure shelf width", "2027-03-15"), ("test spare router", "2027-03-10"),
    ("archive old logs", "2027-03-19"), ("send invoice copy", "2027-03-05"),
    ("verify backup drive", "2027-03-13"), ("pick up prescription", "2027-03-03"),
]
_TIMEZONES = [
    ("Asia/Kolkata", "+05:30", "Kolkata"),
    ("Asia/Singapore", "+08:00", "Singapore"),
    ("Europe/London", "+00:00", "London"),
    ("America/New_York", "-05:00", "New York"),
    ("UTC", "+00:00", "UTC"),
]


def _make_calc(rng: random.Random) -> tuple[str, str, str, str]:
    a = rng.randint(2, 95)
    b = rng.randint(2, 85)
    op = rng.choice(["+", "-", "*", "/"])
    if op == "/":
        ans = a
        num = a * b
        expr = f"{num}/{b}"
        res = str(ans)
        prompts = [f"What is {num} / {b}?", f"Divide {num} by {b}", f"Calculate {num}/{b}"]
    elif op == "*":
        expr = f"{a}*{b}"
        res = str(a * b)
        prompts = [f"What is {a} * {b}?", f"Multiply {a} by {b}", f"What's {a}x{b}?"]
    elif op == "+":
        expr = f"{a}+{b}"
        res = str(a + b)
        prompts = [f"What is {a} + {b}?", f"Add {a} and {b}", f"Calculate {a}+{b}"]
    else:
        hi, lo = max(a, b) + rng.randint(1, 30), min(a, b)
        expr = f"{hi}-{lo}"
        res = str(hi - lo)
        prompts = [f"What is {hi} - {lo}?", f"Compute {hi}-{lo}", f"Subtract {lo} from {hi}"]
    return rng.choice(prompts), f"@calc {expr}", f"[ok] {res}", f"{expr} = {res}."


def _make_time(rng: random.Random) -> tuple[str, str, str, str]:
    tz, off, city = rng.choice(_TIMEZONES)
    yr = rng.choice([2027, 2028])
    mo = rng.randint(1, 12)
    dy = rng.randint(1, 28)
    hh = rng.randint(0, 23)
    mm = rng.randint(0, 59)
    ss = rng.randint(0, 59)
    day = rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    wire = f"[ok] {yr:04d}-{mo:02d}-{dy:02d} {hh:02d}:{mm:02d}:{ss:02d} {day} {tz} ({off})"
    if tz == "Asia/Kolkata" and rng.random() < 0.6:
        q = rng.choice(["What time is it?", "Check the current time.", "What's the time now?"])
        return q, "@time", wire, f"It's {hh:02d}:{mm:02d} on {day} ({yr:04d}-{mo:02d}-{dy:02d}) in {city}."
    q = rng.choice([f"What time is it in {city}?", f"Current time in {tz}?"])
    return q, f"@time {tz}", wire, f"It's {hh:02d}:{mm:02d} on {day} ({yr:04d}-{mo:02d}-{dy:02d}) in {city}."


def _clean_row_noise(row: dict, stats: Counter) -> dict | None:
    """Fix ISO->DMY date flips, exact-calc 'is about' hedges, and no-access web refusals."""
    cat = row.get("category", "")
    msgs = [dict(m) for m in row.get("messages", [])]

    if cat == "abstention":
        asst_txt = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
        if NO_ACCESS_RE.search(asst_txt):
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

        nm = EXACT_NUM_RE.match(prev)
        if nm and IS_ABOUT_RE.search(txt):
            new_txt = IS_ABOUT_RE.sub(r"is \1", txt)
            if new_txt != txt:
                txt = new_txt
                stats["fixed_calc_is_about"] += 1

        m["content"] = txt

    out = dict(row)
    out["messages"] = msgs
    return out


_CLARIFY_CASES = [
    ("Save my preference.", "Sure — which setting or preference would you like me to save, and what value should I store?"),
    ("Update it to blue.", "Which saved setting should I update to blue?"),
    ("Delete that from my memory.", "Which memory key would you like me to delete?"),
    ("Add a task.", "What task title should I add, and does it have a due date?"),
    ("Mark it done.", "Which task would you like me to mark as completed?"),
    ("Calculate that for me.", "Sure — what exact expression would you like me to calculate?"),
    ("Search for the latest version.", "Which tool, library, or product should I search the latest version for?"),
    ("What's the time over there?", "Which city or timezone would you like me to check?"),
    ("Remind me about the meeting.", "What should the task title be, and what date is the meeting?"),
    ("Look that up.", "What topic or question would you like me to search for?"),
]
_UNVERIFIED_SEARCH_CASES = [
    ("Who won the fictional 2029 HyperCup finals?", "2029 HyperCup finals winner"),
    ("What is the current share price of Zylox Corp?", "Zylox Corp share price"),
    ("When will Python 5.0 release officially?", "Python 5.0 official release date"),
    ("Did the Moonville subway line open today?", "Moonville subway line opening"),
    ("Check the latest firmware version of NovaRouter X9.", "NovaRouter X9 latest firmware"),
    ("What is today's exchange rate for SolCoin?", "SolCoin exchange rate today"),
    ("Look up the official specs of TensorChip Z4.", "TensorChip Z4 official specs"),
    ("Who won yesterday's Northbay charity cup?", "Northbay charity cup winner"),
]


def _prepend_tool_guide(row: dict) -> dict:
    """Attach static TOOL_GUIDE once at Turn 0 (above the per-turn `[saved: ...]` header)."""
    msgs = [dict(m) for m in row["messages"]]
    if msgs and msgs[0].get("role") == "user":
        content = msgs[0]["content"].lstrip()
        if not content.startswith(TOOL_GUIDE):
            msgs[0]["content"] = f"{TOOL_GUIDE}\n{content}"
    out = dict(row)
    out["messages"] = msgs
    return out


def _gen_switch_rows(split: str, count_map: dict[str, int], rng: random.Random) -> list[dict]:
    out: list[dict] = []
    idx = 0

    def push(cat: str, kind: str, msgs: list[dict], tools: list[str], err: bool = False):
        nonlocal idx
        idx += 1
        out.append({
            "id": f"v234_{kind}_{split}_{idx:04d}",
            "source": f"v234_switch:{kind}",
            "category": cat,
            "split": split,
            "synthetic": True,
            "requires_tool": bool(tools),
            "expect_error": err,
            "tools_used": tools,
            "messages": msgs,
        })

    for _ in range(count_map["greet_calc"]):
        cq, cc, cr, ca = _make_calc(rng)
        fq, fa = rng.choice(_CHATS)
        push("tool_calling", "greet_calc", [
            {"role": "user", "content": rng.choice(_GREETINGS)},
            {"role": "assistant", "content": rng.choice(_GREET_REPLIES)},
            {"role": "user", "content": cq},
            {"role": "assistant", "content": cc},
            {"role": "user", "content": cr},
            {"role": "assistant", "content": ca},
            {"role": "user", "content": fq},
            {"role": "assistant", "content": fa},
        ], ["calculator"])

    for i in range(count_map["calc_switch"]):
        cq, cc, cr, ca = _make_calc(rng)
        mode = i % 3
        if mode == 0:
            sq, squery, sbody, surl = rng.choice(_SEARCH_TOPICS)
            push("tool_calling", "calc_to_search", [
                {"role": "user", "content": cq},
                {"role": "assistant", "content": cc},
                {"role": "user", "content": cr},
                {"role": "assistant", "content": ca},
                {"role": "user", "content": sq},
                {"role": "assistant", "content": f"@search {squery}"},
                {"role": "user", "content": f"[ok] 1. {squery} | {surl} | {sbody}"},
                {"role": "assistant", "content": f"{sbody} ({surl})"},
            ], ["calculator", "web_search"])
        elif mode == 1:
            tq, tc, tr, ta = _make_time(rng)
            push("tool_calling", "calc_to_time", [
                {"role": "user", "content": cq},
                {"role": "assistant", "content": cc},
                {"role": "user", "content": cr},
                {"role": "assistant", "content": ca},
                {"role": "user", "content": tq},
                {"role": "assistant", "content": tc},
                {"role": "user", "content": tr},
                {"role": "assistant", "content": ta},
            ], ["calculator", "datetime"])
        else:
            fq, fa = rng.choice(_CHATS)
            push("conversation_multiturn", "calc_to_chat", [
                {"role": "user", "content": cq},
                {"role": "assistant", "content": cc},
                {"role": "user", "content": cr},
                {"role": "assistant", "content": ca},
                {"role": "user", "content": fq},
                {"role": "assistant", "content": fa},
            ], ["calculator"])

    for _ in range(count_map["search_calc"]):
        sq, squery, sbody, surl = rng.choice(_SEARCH_TOPICS)
        cq, cc, cr, ca = _make_calc(rng)
        fq, fa = rng.choice(_CHATS)
        push("tool_calling", "search_to_calc", [
            {"role": "user", "content": sq},
            {"role": "assistant", "content": f"@search {squery}"},
            {"role": "user", "content": f"[ok] 1. {squery} | {surl} | {sbody}"},
            {"role": "assistant", "content": f"{sbody} ({surl})"},
            {"role": "user", "content": cq},
            {"role": "assistant", "content": cc},
            {"role": "user", "content": cr},
            {"role": "assistant", "content": ca},
            {"role": "user", "content": fq},
            {"role": "assistant", "content": fa},
        ], ["web_search", "calculator"])

    for i in range(count_map["mem_switch"]):
        k, v, nv = rng.choice(_MEM_ITEMS)
        fq, fa = rng.choice(_CHATS)
        msgs = [
            {"role": "user", "content": f"Remember my {k} is {v}"},
            {"role": "assistant", "content": f"@mem.save {k}: {v}"},
            {"role": "user", "content": f"[ok] mem_001 {k}: {v}"},
            {"role": "assistant", "content": f"Saved {k}: {v}."},
            {"role": "user", "content": fq},
            {"role": "assistant", "content": fa},
            {"role": "user", "content": f"What is my saved {k}?"},
            {"role": "assistant", "content": f"@mem.find {k}"},
            {"role": "user", "content": f"[ok] mem_001 {k}: {v}"},
            {"role": "assistant", "content": f"Your {k} is {v}."},
        ]
        if i % 2 == 0:
            msgs += [
                {"role": "user", "content": f"Change my {k} to {nv}"},
                {"role": "assistant", "content": f"@mem.update {k}: {nv}"},
                {"role": "user", "content": f"[ok] mem_001 {k}: {nv}"},
                {"role": "assistant", "content": f"Updated {k} to {nv}."},
            ]
        else:
            msgs += [
                {"role": "user", "content": f"Forget my {k}"},
                {"role": "assistant", "content": f"@mem.del {k}"},
                {"role": "user", "content": f"[ok] deleted mem_001 {k}"},
                {"role": "assistant", "content": f"Removed {k} from memory."},
            ]
        push("memory_tasks", "mem_switch", msgs, ["personal_data"])

    for _ in range(count_map["task_switch"]):
        title, due = rng.choice(_TASK_ITEMS)
        fq, fa = rng.choice(_CHATS)
        push("memory_tasks", "task_switch", [
            {"role": "user", "content": f"Add a task to {title} due {due}"},
            {"role": "assistant", "content": f"@task.add {title} due {due}"},
            {"role": "user", "content": f'[ok] task_001 pending "{title}" due={due}'},
            {"role": "assistant", "content": f"Added: {title}, due {due}."},
            {"role": "user", "content": fq},
            {"role": "assistant", "content": fa},
            {"role": "user", "content": "Show my pending tasks"},
            {"role": "assistant", "content": "@task.list pending"},
            {"role": "user", "content": f'[ok] task_001 pending "{title}" due={due}'},
            {"role": "assistant", "content": f"1 pending task: {title}, due {due}."},
            {"role": "user", "content": f"Mark {title} complete"},
            {"role": "assistant", "content": f"@task.done {title}"},
            {"role": "user", "content": f'[ok] task_001 completed "{title}"'},
            {"role": "assistant", "content": f"Marked {title} as completed."},
        ], ["personal_data"])

    for i in range(count_map["err_recover"]):
        kind = i % 4
        if kind == 0:
            k, _, _ = rng.choice(_MEM_ITEMS)
            cq, cc, cr, ca = _make_calc(rng)
            push("memory_tasks", "err_notfound_to_calc", [
                {"role": "user", "content": f"What is my saved {k}?"},
                {"role": "assistant", "content": f"@mem.find {k}"},
                {"role": "user", "content": f"[err] NOT_FOUND: No memory found for '{k}' (no memories saved yet)"},
                {"role": "assistant", "content": f"Nothing is saved for {k} yet."},
                {"role": "user", "content": cq},
                {"role": "assistant", "content": cc},
                {"role": "user", "content": cr},
                {"role": "assistant", "content": ca},
            ], ["personal_data", "calculator"], err=True)
        elif kind == 1:
            k, _, nv = rng.choice(_MEM_ITEMS)
            push("memory_tasks", "err_update_to_save", [
                {"role": "user", "content": f"Update my {k} to {nv}"},
                {"role": "assistant", "content": f"@mem.update {k}: {nv}"},
                {"role": "user", "content": f"[err] NOT_FOUND: No memory found for '{k}' (no memories saved yet)"},
                {"role": "assistant", "content": f"No {k} is saved yet, so nothing was updated."},
                {"role": "user", "content": f"Okay, save my {k} as {nv}"},
                {"role": "assistant", "content": f"@mem.save {k}: {nv}"},
                {"role": "user", "content": f"[ok] mem_001 {k}: {nv}"},
                {"role": "assistant", "content": f"Saved {k}: {nv}."},
            ], ["personal_data"], err=True)
        elif kind == 2:
            cq, cc, cr, ca = _make_calc(rng)
            n = rng.randint(5, 99)
            push("arithmetic_reasoning", "err_divzero_recover", [
                {"role": "user", "content": f"Calculate {n} / 0"},
                {"role": "assistant", "content": f"@calc {n}/0"},
                {"role": "user", "content": "[err] DIVISION_BY_ZERO: Division by zero"},
                {"role": "assistant", "content": "Division by zero is undefined."},
                {"role": "user", "content": cq},
                {"role": "assistant", "content": cc},
                {"role": "user", "content": cr},
                {"role": "assistant", "content": ca},
            ], ["calculator"], err=True)
        else:
            title, _ = rng.choice(_TASK_ITEMS)
            fq, fa = rng.choice(_CHATS)
            push("memory_tasks", "err_taskdone_to_chat", [
                {"role": "user", "content": f"Mark {title} complete"},
                {"role": "assistant", "content": f"@task.done {title}"},
                {"role": "user", "content": f"[err] NOT_FOUND: No task matching '{title}'"},
                {"role": "assistant", "content": f"I couldn't find a task matching {title}."},
                {"role": "user", "content": fq},
                {"role": "assistant", "content": fa},
            ], ["personal_data"], err=True)

    for _ in range(count_map["chain"]):
        k, v, _ = rng.choice(_MEM_ITEMS)
        title, due = rng.choice(_TASK_ITEMS)
        cq, cc, cr, ca = _make_calc(rng)
        tq, tc, tr, ta = _make_time(rng)
        push("tool_calling", "multi_tool_chain", [
            {"role": "user", "content": f"Remember my {k} is {v}"},
            {"role": "assistant", "content": f"@mem.save {k}: {v}"},
            {"role": "user", "content": f"[ok] mem_001 {k}: {v}"},
            {"role": "assistant", "content": f"Saved {k}: {v}."},
            {"role": "user", "content": tq},
            {"role": "assistant", "content": tc},
            {"role": "user", "content": tr},
            {"role": "assistant", "content": ta},
            {"role": "user", "content": cq},
            {"role": "assistant", "content": cc},
            {"role": "user", "content": cr},
            {"role": "assistant", "content": ca},
            {"role": "user", "content": f"Add a task to {title} due {due}"},
            {"role": "assistant", "content": f"@task.add {title} due {due}"},
            {"role": "user", "content": f'[ok] task_001 pending "{title}" due={due}'},
            {"role": "assistant", "content": f"Added: {title}, due {due}."},
        ], ["personal_data", "datetime", "calculator"])

    for _ in range(count_map["negative"]):
        q1, a1 = rng.choice(_CHATS)
        q2, a2 = rng.choice(_CHATS)
        while q2 == q1:
            q2, a2 = rng.choice(_CHATS)
        push("conversation_multiturn", "negative_no_tool", [
            {"role": "user", "content": rng.choice(_GREETINGS)},
            {"role": "assistant", "content": rng.choice(_GREET_REPLIES)},
            {"role": "user", "content": q1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": q2},
            {"role": "assistant", "content": a2},
        ], [])

    # 9. Underspecified request -> ask a clarifying question (no tool guessed!)
    for _ in range(count_map.get("clarify", 0)):
        uq, ua = rng.choice(_CLARIFY_CASES)
        if rng.random() < 0.5:
            cq, cc, cr, ca = _make_calc(rng)
            push("abstention", "clarify_after_calc", [
                {"role": "user", "content": cq},
                {"role": "assistant", "content": cc},
                {"role": "user", "content": cr},
                {"role": "assistant", "content": ca},
                {"role": "user", "content": uq},
                {"role": "assistant", "content": ua},
            ], ["calculator"])
        else:
            push("abstention", "clarify_request", [
                {"role": "user", "content": uq},
                {"role": "assistant", "content": ua},
            ], [])

    # 10. Search returns no verified results -> admit couldn't verify (never hallucinate!)
    for _ in range(count_map.get("unverified_search", 0)):
        sq, squery = rng.choice(_UNVERIFIED_SEARCH_CASES)
        push("abstention", "search_no_results", [
            {"role": "user", "content": sq},
            {"role": "assistant", "content": f"@search {squery}"},
            {"role": "user", "content": "[ok] no results found"},
            {"role": "assistant", "content": "I searched but couldn't find any reliable results to verify that."},
        ], ["web_search"])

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

    final_train: list[dict] = []
    final_val: list[dict] = []
    seen_ids: set[str] = set()
    train_keys: set[str] = set()

    for split, target in (("train", final_train), ("val", final_val)):
        for r in _load_jsonl(Path(f"data/tool_sft_hand/{split}.jsonl")):
            cleaned = _clean_row_noise(r, stats)
            if cleaned is None:
                continue
            rid = str(cleaned["id"])
            k = _first_user_key(cleaned)
            dk = _dedupe_key(cleaned)
            if rid in seen_ids or k in eval_prompts:
                stats["leak_or_dup"] += 1
                continue
            if split == "val" and dk in train_keys:
                stats["val_overlap_dropped"] += 1
                continue
            seen_ids.add(rid)
            if split == "train":
                train_keys.add(dk)
            target.append(cleaned)

    val_keys = {_dedupe_key(r) for r in final_val}

    for split, target, q_idx in (("train", final_train, 0), ("val", final_val, 1)):
        by_cat: dict[str, list[dict]] = {}
        for r in _load_jsonl(Path(f"data/sft_v2_hybrid/{split}.jsonl")):
            if r.get("category") in HYBRID_QUOTAS:
                by_cat.setdefault(r["category"], []).append(r)
        for cat, qinfo in HYBRID_QUOTAS.items():
            quota, mapped_cat = qinfo[q_idx], qinfo[2]
            pool = by_cat.get(cat, [])[:]
            rng.shuffle(pool)
            kept = 0
            for r in pool:
                if kept >= quota:
                    break
                msgs = r.get("messages", [])
                if not _has_valid_alternating_msgs(msgs):
                    continue
                k = _first_user_key(r)
                dk = _dedupe_key(r)
                if not k or k in eval_prompts:
                    continue
                if (split == "train" and (dk in val_keys or dk in train_keys)) or (
                    split == "val" and (dk in train_keys or dk in val_keys)
                ):
                    continue
                asst_all = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
                if CONFLICT_RE.search(asst_all):
                    stats["hyb_tool_conflict"] += 1
                    continue
                rid = f"hyb_{cat}_{split}_{kept:05d}"
                seen_ids.add(rid)
                (train_keys if split == "train" else val_keys).add(dk)
                target.append({
                    "id": rid,
                    "source": f"sft_v2_hybrid:{r.get('source', cat)}",
                    "category": mapped_cat,
                    "split": split,
                    "synthetic": False,
                    "requires_tool": False,
                    "expect_error": False,
                    "tools_used": [],
                    "messages": [{"role": m["role"], "content": m["content"].strip()} for m in msgs],
                })
                kept += 1

    tr_counts = {
        "greet_calc": 300, "calc_switch": 400, "search_calc": 250,
        "mem_switch": 350, "task_switch": 250, "err_recover": 200,
        "chain": 300, "negative": 350, "clarify": 180, "unverified_search": 120,
    }
    va_counts = {
        "greet_calc": 20, "calc_switch": 25, "search_calc": 15,
        "mem_switch": 20, "task_switch": 15, "err_recover": 15,
        "chain": 20, "negative": 20, "clarify": 12, "unverified_search": 8,
    }
    for split, cmap, target in (("train", tr_counts, final_train), ("val", va_counts, final_val)):
        for r in _gen_switch_rows(split, cmap, rng):
            if any(re.sub(r"\s+", " ", m["content"].strip().lower()) in eval_prompts for m in r["messages"] if m["role"] == "user" and len(m["content"]) > 12):
                stats["synth_eval_leak_skipped"] += 1
                continue
            target.append(r)

    rng.shuffle(final_train)
    rng.shuffle(final_val)
    final_train = [_prepend_tool_guide(_apply_stateful_headers(r, rng)) for r in final_train]
    final_val = [_prepend_tool_guide(_apply_stateful_headers(r, rng)) for r in final_val]

    out_dir = Path("data/sft_v2.3.4")
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_path, va_path = out_dir / "train.jsonl", out_dir / "val.jsonl"
    tr_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_train) + "\n", encoding="utf-8")
    va_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_val) + "\n", encoding="utf-8")

    mt_tool = st_tool = 0
    for r in final_train:
        u_cnt = sum(1 for m in r["messages"] if m["role"] == "user" and not m["content"].lstrip().startswith(("[ok]", "[err]")))
        has_tool = any(m["role"] == "assistant" and TOOL_CMD_RE.search(m["content"]) for m in r["messages"])
        if has_tool:
            if u_cnt >= 2:
                mt_tool += 1
            else:
                st_tool += 1

    report = {
        "train_rows": len(final_train),
        "val_rows": len(final_val),
        "train_sha256": _sha256(tr_path),
        "val_sha256": _sha256(va_path),
        "train_categories": dict(sorted(Counter(r["category"] for r in final_train).items())),
        "val_categories": dict(sorted(Counter(r["category"] for r in final_val).items())),
        "train_single_turn_tool_rows": st_tool,
        "train_multi_turn_tool_rows": mt_tool,
        "multi_turn_tool_share": round(mt_tool / max(1, st_tool + mt_tool), 4),
        "cleaning_and_filters": dict(sorted(stats.items())),
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
