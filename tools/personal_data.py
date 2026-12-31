"""JSON-backed personal memory and task tool for NousGPT v2.3.

Stores both `memories` and `tasks` in a single file (`data/personal_data.json`)
using Python's built-in `json` module with atomic writes (`tempfile` + `os.replace`).
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

DEFAULT_DATA_PATH = Path("data/personal_data.json")
DEFAULT_TZ = ZoneInfo("Asia/Kolkata")
VALID_TASK_STATUSES = ("pending", "completed")


def _now_iso() -> str:
    return datetime.now(DEFAULT_TZ).isoformat(timespec="seconds")


def _empty_store() -> dict[str, list[dict[str, Any]]]:
    return {"memories": [], "tasks": []}


def _ok(action: str, data: Any) -> dict[str, Any]:
    return {"ok": True, "tool": "personal_data", "action": action, "data": data, "error": None}


def _err(action: str, code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": "personal_data",
        "action": action,
        "data": None,
        "error": {"code": code, "message": message},
    }


def _load(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path.exists():
        return _empty_store()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a top-level JSON object")
    memories = raw.get("memories", [])
    tasks = raw.get("tasks", [])
    if not isinstance(memories, list) or not isinstance(tasks, list):
        raise ValueError(f"{path} must have list fields 'memories' and 'tasks'")
    return {"memories": memories, "tasks": tasks}


def _save_atomic(path: Path, store: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(store, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _next_id(records: list[dict[str, Any]], prefix: str) -> str:
    max_num = 0
    for rec in records:
        rid = str(rec.get("id", ""))
        if rid.startswith(f"{prefix}_"):
            suffix = rid[len(prefix) + 1 :]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
    return f"{prefix}_{max_num + 1:03d}"


def _non_empty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def format_index_header(path: Path | str = DEFAULT_DATA_PATH, max_keys: int = 12) -> str:
    """Return compact Option-B header showing saved memory keys and pending task count."""
    try:
        store = _load(Path(path))
    except (ValueError, json.JSONDecodeError, OSError):
        return "[saved: none | tasks: 0]"
    keys = [str(m.get("key", "")).strip() for m in store["memories"] if str(m.get("key", "")).strip()]
    pending = sum(1 for t in store["tasks"] if t.get("status") == "pending")
    if not keys:
        keys_str = "none"
    elif len(keys) <= max_keys:
        keys_str = ", ".join(keys)
    else:
        keys_str = ", ".join(keys[:max_keys]) + f", +{len(keys) - max_keys}"
    return f"[saved: {keys_str} | tasks: {pending}]"


def memory_store(key: str, value: str, *, path: Path | str = DEFAULT_DATA_PATH) -> dict[str, Any]:
    action = "memory.store"
    k = _non_empty_str(key)
    v = _non_empty_str(value)
    if k is None or v is None:
        return _err(action, "INVALID_ARGS", "'key' and 'value' must be non-empty strings")
    p = Path(path)
    store = _load(p)
    for rec in store["memories"]:
        if str(rec.get("key", "")).lower() == k.lower():
            return _err(action, "DUPLICATE_KEY", f"Memory '{rec['key']}' already exists; use memory.update")
    ts = _now_iso()
    record = {
        "id": _next_id(store["memories"], "mem"),
        "key": k,
        "value": v,
        "created_at": ts,
        "updated_at": ts,
    }
    store["memories"].append(record)
    _save_atomic(p, store)
    return _ok(action, record)


def _match_memories(memories: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    q = query.lower()
    exact = [m for m in memories if str(m.get("key", "")).lower() == q]
    if exact:
        return exact
    # Substring match across key or value
    sub = [
        m
        for m in memories
        if q in str(m.get("key", "")).lower() or q in str(m.get("value", "")).lower()
    ]
    if sub:
        return sub
    # Token overlap match (e.g. "favourite language" matches key "language")
    q_tokens = {tok for tok in q.replace("_", " ").split() if len(tok) >= 2}
    if not q_tokens:
        return []
    scored: list[tuple[int, dict[str, Any]]] = []
    for m in memories:
        hay = f"{m.get('key', '')} {m.get('value', '')}".lower().replace("_", " ")
        hay_tokens = set(hay.split())
        score = len(q_tokens & hay_tokens)
        if score == 0:
            score = sum(1 for qt in q_tokens if qt in hay)
        if score > 0:
            scored.append((score, m))
    if not scored:
        return []
    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_score = scored[0][0]
    return [m for s, m in scored if s == top_score]


def memory_retrieve(key: str | None = None, *, path: Path | str = DEFAULT_DATA_PATH) -> dict[str, Any]:
    action = "memory.retrieve"
    store = _load(Path(path))
    if key is None:
        return _ok(action, {"memories": store["memories"]})
    k = _non_empty_str(key)
    if k is None:
        return _err(action, "INVALID_ARGS", "'key' must be a non-empty string or null")
    matches = _match_memories(store["memories"], k)
    if len(matches) == 1:
        return _ok(action, matches[0])
    if len(matches) > 1:
        return _ok(action, {"memories": matches})
    saved_keys = [str(m.get("key", "")) for m in store["memories"] if m.get("key")]
    hint = f" (saved: {', '.join(saved_keys[:12])})" if saved_keys else " (no memories saved yet)"
    return _err(action, "NOT_FOUND", f"No memory found for '{k}'{hint}")


def memory_update(key: str, value: str, *, path: Path | str = DEFAULT_DATA_PATH) -> dict[str, Any]:
    action = "memory.update"
    k = _non_empty_str(key)
    v = _non_empty_str(value)
    if k is None or v is None:
        return _err(action, "INVALID_ARGS", "'key' and 'value' must be non-empty strings")
    p = Path(path)
    store = _load(p)
    for rec in store["memories"]:
        if str(rec.get("key", "")).lower() == k.lower():
            rec["value"] = v
            rec["updated_at"] = _now_iso()
            _save_atomic(p, store)
            return _ok(action, rec)
    return _err(action, "NOT_FOUND", f"No memory found for key '{k}'")


def memory_delete(key: str, *, path: Path | str = DEFAULT_DATA_PATH) -> dict[str, Any]:
    action = "memory.delete"
    k = _non_empty_str(key)
    if k is None:
        return _err(action, "INVALID_ARGS", "'key' must be a non-empty string")
    p = Path(path)
    store = _load(p)
    for i, rec in enumerate(store["memories"]):
        if str(rec.get("key", "")).lower() == k.lower():
            removed = store["memories"].pop(i)
            _save_atomic(p, store)
            return _ok(action, {"deleted": True, "id": removed["id"], "key": removed["key"]})
    return _err(action, "NOT_FOUND", f"No memory found for key '{k}'")


def task_create(
    title: str,
    description: str = "",
    due_at: str | None = None,
    *,
    path: Path | str = DEFAULT_DATA_PATH,
) -> dict[str, Any]:
    action = "task.create"
    t = _non_empty_str(title)
    if t is None:
        return _err(action, "INVALID_ARGS", "'title' must be a non-empty string")
    if not isinstance(description, str):
        return _err(action, "INVALID_ARGS", "'description' must be a string")
    if due_at is not None and not isinstance(due_at, str):
        return _err(action, "INVALID_ARGS", "'due_at' must be a string or null")
    p = Path(path)
    store = _load(p)
    ts = _now_iso()
    record = {
        "id": _next_id(store["tasks"], "task"),
        "title": t,
        "description": description.strip(),
        "status": "pending",
        "due_at": due_at.strip() if isinstance(due_at, str) and due_at.strip() else None,
        "created_at": ts,
        "updated_at": ts,
    }
    store["tasks"].append(record)
    _save_atomic(p, store)
    return _ok(action, record)


def task_list(status: str | None = None, *, path: Path | str = DEFAULT_DATA_PATH) -> dict[str, Any]:
    action = "task.list"
    if status is not None and status not in VALID_TASK_STATUSES:
        return _err(action, "INVALID_ARGS", f"'status' must be one of {VALID_TASK_STATUSES} or null")
    store = _load(Path(path))
    tasks = store["tasks"] if status is None else [t for t in store["tasks"] if t.get("status") == status]
    return _ok(action, {"tasks": tasks})


def task_complete(
    id: str | None = None,
    title: str | None = None,
    *,
    path: Path | str = DEFAULT_DATA_PATH,
) -> dict[str, Any]:
    action = "task.complete"
    tid = _non_empty_str(id) if id is not None else None
    tname = _non_empty_str(title) if title is not None else None
    if tid is None and tname is None:
        return _err(action, "INVALID_ARGS", "Provide either 'id' or 'title'")
    p = Path(path)
    store = _load(p)
    if tid is not None:
        matches = [t for t in store["tasks"] if str(t.get("id", "")) == tid]
        label = f"id '{tid}'"
    else:
        q = tname.lower()
        exact = [t for t in store["tasks"] if str(t.get("title", "")).lower() == q]
        if exact:
            matches = exact
        else:
            # Forgiving unique substring match among pending tasks first, then all tasks
            pending_sub = [
                t for t in store["tasks"]
                if t.get("status") == "pending" and q in str(t.get("title", "")).lower()
            ]
            matches = pending_sub or [t for t in store["tasks"] if q in str(t.get("title", "")).lower()]
        label = f"title '{tname}'"
    if not matches:
        return _err(action, "NOT_FOUND", f"No task found with {label}")
    if len(matches) > 1:
        return _err(action, "AMBIGUOUS_MATCH", f"Multiple tasks match {label}; specify 'id'")
    task = matches[0]
    task["status"] = "completed"
    task["updated_at"] = _now_iso()
    _save_atomic(p, store)
    return _ok(action, task)
