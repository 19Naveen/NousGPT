"""Current date, time, and timezone tool for NousGPT v2.3."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TIMEZONE = "Asia/Kolkata"


def _err(code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": "datetime",
        "action": "now",
        "data": None,
        "error": {"code": code, "message": message},
    }


def _format_offset(dt: datetime) -> str:
    offset = dt.utcoffset()
    if offset is None:
        return "+00:00"
    total_minutes = int(offset.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    total_minutes = abs(total_minutes)
    hours, minutes = divmod(total_minutes, 60)
    return f"{sign}{hours:02d}:{minutes:02d}"


def now(timezone: str = DEFAULT_TIMEZONE) -> dict[str, Any]:
    if not isinstance(timezone, str) or not timezone.strip():
        return _err("INVALID_ARGS", "'timezone' must be a non-empty IANA timezone string")
    tz_name = timezone.strip()
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return _err("INVALID_TIMEZONE", f"Unknown timezone: '{tz_name}'")
    dt = datetime.now(tz)
    return {
        "ok": True,
        "tool": "datetime",
        "action": "now",
        "data": {
            "iso": dt.isoformat(timespec="seconds"),
            "date": dt.strftime("%Y-%m-%d"),
            "time": dt.strftime("%H:%M:%S"),
            "weekday": dt.strftime("%A"),
            "timezone": tz_name,
            "utc_offset": _format_offset(dt),
        },
        "error": None,
    }
