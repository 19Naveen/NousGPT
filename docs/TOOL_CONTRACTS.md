# NousGPT v2.3 — Frozen Tool Contracts & SFT Dataset Schema (v1.1 Compact)

**Status:** FROZEN (Single Source of Truth for Agents 1–7)  
**Model target:** NousGPT `v2.3` (`47,458,176` params, `V=8,192` HF BPE tokenizer — unchanged)  
**Special tokens:** `<|user|>`, `<|assistant|>`, `<|end|>` only (**no new special tokens**)

---

## 1. Compact Wire Format (Optimized for 47M / V=8,192)

Measured on the `v2.3` tokenizer, JSON `<tool_call>` burned **47–56 tokens/call** due to single-char splitting of `<tool_call>{"tool":"`.  
This compact line-anchored `@` format uses **8–13 tokens/call (4–6× shorter)** with zero braces/quotes to break, while the Python backend still stores full structured JSON records in `data/personal_data.json`.

```text
<|user|>
[saved: none | tasks: 0]
Remember my favourite language is Python<|end|>
<|assistant|>
@mem.save language: Python<|end|>
<|user|>
[ok] mem_001 language: Python<|end|>
<|assistant|>
Got it — I'll remember that your preferred language is Python.<|end|>
```

### Option-B Index Header (first user turn)
When `--tools` is enabled, the runtime prepends a tiny `~8–12`-token header to the **first user message** of every chat via `tools.format_index_header(path)`:
- `[saved: none | tasks: 0]` when empty
- `[saved: language, city | tasks: 2]` when populated (keys capped at `12`, then `,+N`)

This lets the `47M` model distinguish personal memory lookups (`@mem.find`) from new saves (`@mem.save`), general facts (answer directly), and live info (`@search` / `@time`).

### Wire rules
1. **Tool call:** emitted ONLY inside an `assistant` turn, on its own line, anchored at line start (`^@(...)`). At most **one** tool call per assistant turn.
   - Emails like `user@example.com` or mentions like `@alice` NEVER trigger a tool.
2. **Tool result:** injected ONLY by the runtime inside a `user` turn, starting with `[ok]` or `[err]`.
   - Because `scripts/sft.py` masks out `user` turns, the model is **never** trained to generate `[ok]`/`[err]` tool results.
3. **Final assistant reply:** plain natural language grounded in the preceding result. **Never** claim success when the result starts with `[err]`. **Never** invent URLs, timestamps, math results, or saved values.

---

## 2. The 10 Canonical Commands

| Tool | Assistant Call | Python Action | Args Mapped |
| --- | --- | --- | --- |
| `personal_data` | `@mem.save <key>: <value>` | `memory.store` | `key`, `value` |
| `personal_data` | `@mem.find` or `@mem.find <query>` | `memory.retrieve` | `{}` or `key=<query>` |
| `personal_data` | `@mem.update <key>: <value>` | `memory.update` | `key`, `value` |
| `personal_data` | `@mem.del <key>` | `memory.delete` | `key` |
| `personal_data` | `@task.add <title>` *(opt. ` due <date>`)* | `task.create` | `title`, optional `due_at` |
| `personal_data` | `@task.list` *(opt. ` pending` / ` done`)* | `task.list` | optional `status` (`done` → `completed`) |
| `personal_data` | `@task.done <id or title>` | `task.complete` | `id` (if `task_NNN`) else `title` |
| `calculator` | `@calc <expression>` | `calculate` | `expression` |
| `datetime` | `@time` *(opt. ` <IANA tz>`)* | `now` | optional `timezone` (default `Asia/Kolkata`) |
| `web_search` | `@search <query>` | `search` | `query` |

### Forgiving lookup rules (built into `tools/personal_data.py`)
- **`memory.retrieve(key)`:**
  1. Exact case-insensitive key match (`language` → `language`).
  2. Token/substring match across `key` and `value` (e.g. `favourite language` finds `language: Python`).
  3. On miss: returns `[err] NOT_FOUND: ... (saved: name, city, language)` so the model can recover in 1 turn instead of guessing.
- **`memory.store(key, value)`:** use short plain-word keys (`language`, `name`, `city`, `editor`) — avoid brittle `snake_case`. Rejects duplicate keys case-insensitively with `DUPLICATE_KEY`.
- **`task.complete(id / title)`:** matches by `id` (`task_001`), else exact case-insensitive `title`, else unique substring match among pending tasks (returns `AMBIGUOUS_MATCH` if >1 match).

### Result formatting (`[ok]` / `[err]`)
- `memory.store` / `memory.update`: `[ok] mem_001 language: Python`
- `memory.retrieve` (single): `[ok] mem_001 language: Python`
- `memory.retrieve` (list): `[ok] mem_001 language: Python; mem_002 city: Chennai` *(or `[ok] no memories saved`)*
- `memory.delete`: `[ok] deleted mem_001 language`
- `task.create`: `[ok] task_001 pending "study RoPE"` *(adds ` due=YYYY-MM-DD` if present)*
- `task.list`: `[ok] task_001 pending "study RoPE" due=2027-01-05` *(semicolon-separated; or `[ok] no tasks found`)*
- `task.complete`: `[ok] task_001 completed "study RoPE"`
- `calculator`: `[ok] 4439191728` *(non-integer results are rounded to 2 decimal places)*
- `datetime`: `[ok] 2026-12-31 16:21:07 Thursday Asia/Kolkata (+05:30)`
- `web_search`: `[ok] 1. Title | https://... | snippet` *(numbered, ` ; ` separated if multiple)*
- Any error: `[err] <CODE>: <short message>`

### Error codes
- `personal_data`: `INVALID_ARGS`, `DUPLICATE_KEY`, `NOT_FOUND`, `AMBIGUOUS_MATCH`
- `calculator`: `INVALID_ARGS`, `INVALID_EXPRESSION`, `DIVISION_BY_ZERO`, `MATH_ERROR`
- `datetime`: `INVALID_ARGS`, `INVALID_TIMEZONE`
- `web_search`: `INVALID_ARGS`, `MISSING_API_KEY`, `TIMEOUT`, `HTTP_ERROR`, `NETWORK_ERROR`, `INVALID_RESPONSE`
- Dispatcher: `UNKNOWN_TOOL`, `UNKNOWN_ACTION`, `INVALID_SYNTAX`

---

## 3. Backing Storage (Unchanged)

- `tools/personal_data.py` → single JSON file `data/personal_data.json` with `"memories"` and `"tasks"` arrays, atomic writes (`tempfile` + `os.fsync()` + `os.replace()`). No SQLite, ORM, migrations, or concurrency layer.
- `tools/calculator.py` → safe Python `ast` arithmetic evaluator (no `eval()`).
- `tools/datetime_tool.py` → stdlib `datetime` + `zoneinfo`.
- `tools/web_search.py` → Tavily REST API via stdlib `urllib.request` (`TAVILY_API_KEY` env var).

---

## 4. SFT JSONL Dataset Schema (10,000-Example Target)

| Category | Target Examples | Share |
| --- | ---: | ---: |
| `conversation_multiturn` | 3,000 | 30% |
| `memory_tasks` | 2,000 | 20% |
| `tool_calling` | 2,000 | 20% |
| `instruction_following` | 1,500 | 15% |
| `arithmetic_reasoning` | 1,000 | 10% |
| `abstention` | 500 | 5% |

```json
{
  "id": "mem_train_00001",
  "source": "agent4_memory_tasks",
  "category": "memory_tasks",
  "split": "train",
  "synthetic": true,
  "requires_tool": true,
  "expect_error": false,
  "tools_used": ["personal_data"],
  "messages": [
    {"role": "user", "content": "Remember my favourite language is Python"},
    {"role": "assistant", "content": "@mem.save language: Python"},
    {"role": "user", "content": "[ok] mem_001 language: Python"},
    {"role": "assistant", "content": "Got it — I've saved your preferred language as Python."}
  ]
}
```

### Mandatory dataset rules (for Agents 4–7)
1. **Valid `@` syntax** strictly matching Section 2 (validated by `scripts/data/validate_tool_dataset.py`).
2. **Full 4-step trace** for every tool-use example: `user → assistant (@cmd) → user ([ok]/[err] ...) → assistant (grounded reply)`.
3. **Roles:** only `"user"` and `"assistant"`, strictly alternating, starting with `"user"` and ending with `"assistant"`.
4. **Assistant must never emit `[ok]`/`[err]` tool results.**
5. **No-tool, error, ambiguous, and multi-turn coverage** required in each tool dataset (keep error/abstention shares balanced so the model doesn't over-refuse normal prompts).
6. **No eval leakage:** never copy prompts from `eval/*.jsonl`. Keep synthetic fixtures separate from real integration tests (`tests/`).
7. **Honest grounded replies:** every number, URL, timestamp, or stored value must match the preceding `[ok]` line.
8. **Deterministic conversation-level split** (`95%` train / `5%` val, zero duplicate IDs or overlap across splits).
