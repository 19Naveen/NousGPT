"""Tavily web search tool for NousGPT v2.3 (stdlib urllib, zero extra deps)."""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from typing import Any, Callable

TAVILY_ENDPOINT = "https://api.tavily.com/search"
VALID_DEPTHS = ("basic", "advanced")


def _err(code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": "web_search",
        "action": "search",
        "data": None,
        "error": {"code": code, "message": message},
    }


def _default_transport(payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        TAVILY_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
    *,
    api_key: str | None = None,
    timeout: float = 10.0,
    transport: Callable[[dict[str, Any], float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip():
        return _err("INVALID_ARGS", "'query' must be a non-empty string")
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not (1 <= max_results <= 10):
        return _err("INVALID_ARGS", "'max_results' must be an integer between 1 and 10")
    if search_depth not in VALID_DEPTHS:
        return _err("INVALID_ARGS", f"'search_depth' must be one of {VALID_DEPTHS}")

    key = api_key if api_key is not None else os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        return _err("MISSING_API_KEY", "TAVILY_API_KEY is not set in the environment")

    q = query.strip()
    payload = {
        "api_key": key,
        "query": q,
        "max_results": max_results,
        "search_depth": search_depth,
    }
    send = transport or _default_transport
    try:
        raw = send(payload, timeout)
    except urllib.error.HTTPError as exc:
        return _err("HTTP_ERROR", f"Tavily API returned HTTP {exc.code}")
    except (TimeoutError, socket.timeout):
        return _err("TIMEOUT", f"Tavily API request timed out after {timeout}s")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return _err("TIMEOUT", f"Tavily API request timed out after {timeout}s")
        return _err("NETWORK_ERROR", f"Network error: {exc.reason}")
    except json.JSONDecodeError as exc:
        return _err("INVALID_RESPONSE", f"Invalid JSON from Tavily API: {exc.msg}")

    if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
        return _err("INVALID_RESPONSE", "Tavily response missing 'results' list")

    results = []
    for item in raw["results"][:max_results]:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("url", "")).strip(),
                "snippet": str(item.get("content", item.get("snippet", ""))).strip(),
            }
        )
    return {
        "ok": True,
        "tool": "web_search",
        "action": "search",
        "data": {"query": q, "provider": "tavily", "results": results},
        "error": None,
    }
