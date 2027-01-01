"""Lightweight, stdlib-only tools for NousGPT v2.3 (compact @ wire format v1.1).

Single source of truth: docs/TOOL_CONTRACTS.md
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from .calculator import calculate
from .datetime_tool import now as datetime_now
from .personal_data import (
    DEFAULT_DATA_PATH,
    format_index_header,
    memory_delete,
    memory_retrieve,
    memory_store,
    memory_update,
    task_complete,
    task_create,
    task_list,
)
from .web_search import search as web_search

# Compact static capability guide injected once at the start of a tool session (docs/TOOL_CONTRACTS.md).
# Kept strictly short (~186 tokens on V=8,192 BPE) and separate from the per-turn `[saved: ... | tasks: N]` header.
TOOL_GUIDE = (
    "Tools (call only when needed; answer directly otherwise):\n"
    "@mem.save k: v - store user info\n"
    "@mem.find [q] - read saved user info\n"
    "@mem.update k: v - update saved user info\n"
    "@mem.del k - delete saved user info\n"
    "@task.add title [due YYYY-MM-DD] - add task\n"
    "@task.list [pending|done] - list tasks\n"
    "@task.done id|title - complete task\n"
    "@calc expr - exact math\n"
    "@time [tz] - current date/time\n"
    "@search q - current, unknown, or external facts\n"
    "No tool for greetings, explanations, or stable facts. Ask if unclear. Never invent results."
)

# Line-anchored so emails (user@example.com) and mentions (@alice) never trigger.
TOOL_CALL_RE = re.compile(
    r"^[ \t]*@(mem\.(?:save|find|update|del)|task\.(?:add|list|done)|calc|time|search)(?:[ \t]+(.*?))?[ \t]*$",
    re.MULTILINE,
)
_TASK_ID_RE = re.compile(r"^task_\d+$", re.IGNORECASE)
_TASK_DUE_RE = re.compile(r"^(.*?)\s+due\s+(\S+)\s*$", re.IGNORECASE)

TOOL_SPECS: dict[str, dict[str, Callable[..., dict[str, Any]]]] = {
    "personal_data": {
        "memory.store": memory_store,
        "memory.retrieve": memory_retrieve,
        "memory.update": memory_update,
        "memory.delete": memory_delete,
        "task.create": task_create,
        "task.list": task_list,
        "task.complete": task_complete,
    },
    "calculator": {
        "calculate": calculate,
    },
    "datetime": {
        "now": datetime_now,
    },
    "web_search": {
        "search": web_search,
    },
}

_CMD_TO_ACTION: dict[str, tuple[str, str]] = {
    "mem.save": ("personal_data", "memory.store"),
    "mem.find": ("personal_data", "memory.retrieve"),
    "mem.update": ("personal_data", "memory.update"),
    "mem.del": ("personal_data", "memory.delete"),
    "task.add": ("personal_data", "task.create"),
    "task.list": ("personal_data", "task.list"),
    "task.done": ("personal_data", "task.complete"),
    "calc": ("calculator", "calculate"),
    "time": ("datetime", "now"),
    "search": ("web_search", "search"),
}


def ok_result(tool: str, action: str, data: Any) -> dict[str, Any]:
    return {
        "ok": True,
        "tool": tool,
        "action": action,
        "data": data,
        "error": None,
    }


def err_result(tool: str, action: str, code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": tool,
        "action": action,
        "data": None,
        "error": {"code": code, "message": message},
    }


def format_tool_call(tool: str, action: str, args: dict[str, Any] | None = None) -> str:
    """Format a canonical tool call into compact line-anchored @ syntax."""
    a = args or {}
    if tool == "personal_data":
        if action == "memory.store":
            return f"@mem.save {a['key']}: {a['value']}"
        if action == "memory.retrieve":
            return f"@mem.find {a['key']}" if a.get("key") else "@mem.find"
        if action == "memory.update":
            return f"@mem.update {a['key']}: {a['value']}"
        if action == "memory.delete":
            return f"@mem.del {a['key']}"
        if action == "task.create":
            due = a.get("due_at")
            return f"@task.add {a['title']} due {due}" if due else f"@task.add {a['title']}"
        if action == "task.list":
            st = a.get("status")
            if st == "completed":
                st = "done"
            return f"@task.list {st}" if st else "@task.list"
        if action == "task.complete":
            target = a.get("id") or a.get("title") or ""
            return f"@task.done {target}"
    elif tool == "calculator" and action == "calculate":
        return f"@calc {a['expression']}"
    elif tool == "datetime" and action == "now":
        return f"@time {a['timezone']}" if a.get("timezone") else "@time"
    elif tool == "web_search" and action == "search":
        return f"@search {a['query']}"
    raise ValueError(f"Unsupported tool/action for compact format: {tool}.{action}")


def _fmt_task(t: dict[str, Any]) -> str:
    due = f" due={t['due_at']}" if t.get("due_at") else ""
    return f'{t["id"]} {t["status"]} "{t["title"]}"{due}'


def format_tool_result(result: dict[str, Any]) -> str:
    """Format a canonical tool_result envelope into slim `[ok]` / `[err]` text."""
    if not result.get("ok"):
        err = result.get("error") or {}
        return f"[err] {err.get('code', 'ERROR')}: {err.get('message', 'Tool failed')}"
    tool = result.get("tool")
    action = result.get("action")
    data = result.get("data")
    if tool == "personal_data":
        if action in ("memory.store", "memory.update"):
            return f"[ok] {data['id']} {data['key']}: {data['value']}"
        if action == "memory.retrieve":
            if isinstance(data, dict) and "memories" in data:
                mems = data["memories"]
                if not mems:
                    return "[ok] no memories saved"
                return "[ok] " + "; ".join(f"{m['id']} {m['key']}: {m['value']}" for m in mems)
            return f"[ok] {data['id']} {data['key']}: {data['value']}"
        if action == "memory.delete":
            return f"[ok] deleted {data['id']} {data['key']}"
        if action in ("task.create", "task.complete"):
            return f"[ok] {_fmt_task(data)}"
        if action == "task.list":
            tasks = data.get("tasks", [])
            if not tasks:
                return "[ok] no tasks found"
            return "[ok] " + "; ".join(_fmt_task(t) for t in tasks)
    elif tool == "calculator":
        return f"[ok] {data['result']}"
    elif tool == "datetime":
        return f"[ok] {data['date']} {data['time']} {data['weekday']} {data['timezone']} ({data['utc_offset']})"
    elif tool == "web_search":
        items = data.get("results", [])
        if not items:
            return "[ok] no search results"
        parts = [f"{i}. {r['title']} | {r['url']} | {r['snippet']}" for i, r in enumerate(items, start=1)]
        return "[ok] " + " ; ".join(parts)
    return f"[ok] {data}"


def parse_tool_call(text: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract and validate a single line-anchored compact `@` tool call.

    Returns `(call_dict, None)` on success, `(None, None)` if no call is present,
    or `(None, error_envelope)` if a call line is present but malformed.
    """
    match = TOOL_CALL_RE.search(text)
    if not match:
        return None, None
    cmd = match.group(1)
    body = (match.group(2) or "").strip()
    tool, action = _CMD_TO_ACTION[cmd]

    if cmd in ("mem.save", "mem.update"):
        if ":" not in body:
            return None, err_result(tool, action, "INVALID_SYNTAX", f"Expected '@{cmd} key: value'")
        k, v = body.split(":", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            return None, err_result(tool, action, "INVALID_ARGS", f"Expected non-empty 'key: value' for @{cmd}")
        return {"tool": tool, "action": action, "args": {"key": k, "value": v}}, None

    if cmd == "mem.find":
        return {"tool": tool, "action": action, "args": {"key": body} if body else {}}, None

    if cmd == "mem.del":
        if not body:
            return None, err_result(tool, action, "INVALID_ARGS", "Expected '@mem.del <key>'")
        return {"tool": tool, "action": action, "args": {"key": body}}, None

    if cmd == "task.add":
        if not body:
            return None, err_result(tool, action, "INVALID_ARGS", "Expected '@task.add <title>'")
        due_match = _TASK_DUE_RE.match(body)
        if due_match and due_match.group(1).strip():
            return {
                "tool": tool,
                "action": action,
                "args": {"title": due_match.group(1).strip(), "due_at": due_match.group(2).strip()},
            }, None
        return {"tool": tool, "action": action, "args": {"title": body}}, None

    if cmd == "task.list":
        if not body:
            return {"tool": tool, "action": action, "args": {}}, None
        low = body.lower()
        if low == "done":
            low = "completed"
        if low not in ("pending", "completed"):
            return None, err_result(tool, action, "INVALID_ARGS", "Expected '@task.list [pending|done]'")
        return {"tool": tool, "action": action, "args": {"status": low}}, None

    if cmd == "task.done":
        if not body:
            return None, err_result(tool, action, "INVALID_ARGS", "Expected '@task.done <id or title>'")
        if _TASK_ID_RE.match(body):
            return {"tool": tool, "action": action, "args": {"id": body.lower()}}, None
        return {"tool": tool, "action": action, "args": {"title": body}}, None

    if cmd == "calc":
        if not body:
            return None, err_result(tool, action, "INVALID_ARGS", "Expected '@calc <expression>'")
        return {"tool": tool, "action": action, "args": {"expression": body}}, None

    if cmd == "time":
        return {"tool": tool, "action": action, "args": {"timezone": body} if body else {}}, None

    if cmd == "search":
        if not body:
            return None, err_result(tool, action, "INVALID_ARGS", "Expected '@search <query>'")
        return {"tool": tool, "action": action, "args": {"query": body}}, None

    return None, err_result(tool, action, "UNKNOWN_ACTION", f"Unknown command: @{cmd}")


def dispatch(
    tool: str,
    action: str,
    args: dict[str, Any] | None = None,
    *,
    data_path: Path | str | None = None,
    search_transport: Callable[..., dict[str, Any]] | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Dispatch a tool call and always return the canonical tool_result envelope."""
    actions = TOOL_SPECS.get(tool)
    if actions is None:
        return err_result(tool, action, "UNKNOWN_TOOL", f"Unknown tool: {tool}")
    fn = actions.get(action)
    if fn is None:
        return err_result(tool, action, "UNKNOWN_ACTION", f"Unknown action '{action}' for tool '{tool}'")
    call_args = dict(args or {})
    try:
        if tool == "personal_data":
            result = fn(path=data_path or DEFAULT_DATA_PATH, **call_args)
        elif tool == "web_search":
            kwargs = dict(call_args)
            if search_transport is not None:
                kwargs["transport"] = search_transport
            if api_key is not None:
                kwargs["api_key"] = api_key
            result = fn(**kwargs)
        else:
            result = fn(**call_args)
    except TypeError as exc:
        return err_result(tool, action, "INVALID_ARGS", str(exc))
    if isinstance(result, dict) and "ok" in result and "error" in result:
        return result
    return ok_result(tool, action, result)


def run_tool_call_text(text: str, **dispatch_kwargs: Any) -> dict[str, Any] | None:
    """Parse compact `@` call from assistant output and execute it, or return None."""
    call, parse_err = parse_tool_call(text)
    if parse_err is not None:
        return parse_err
    if call is None:
        return None
    return dispatch(call["tool"], call["action"], call["args"], **dispatch_kwargs)


__all__ = [
    "TOOL_SPECS",
    "DEFAULT_DATA_PATH",
    "dispatch",
    "err_result",
    "format_index_header",
    "format_tool_call",
    "format_tool_result",
    "ok_result",
    "parse_tool_call",
    "run_tool_call_text",
]
