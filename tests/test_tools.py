"""Unit tests for NousGPT v2.3 tools and compact @ wire format (v1.1)."""

from __future__ import annotations

import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import (
    dispatch,
    format_tool_call,
    format_tool_result,
    parse_tool_call,
    run_tool_call_text,
)
from tools.calculator import calculate
from tools.datetime_tool import now as datetime_now
from tools.personal_data import (
    format_index_header,
    memory_delete,
    memory_retrieve,
    memory_store,
    memory_update,
    task_complete,
    task_create,
    task_list,
)
from tools.web_search import search as web_search


class TestPersonalDataTool(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "personal_data.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_memory_crud_forgiving_lookup_and_miss_hint(self) -> None:
        res = memory_store("language", "Python", path=self.db)
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["id"], "mem_001")
        memory_store("city", "Chennai", path=self.db)

        # Duplicate rejected case-insensitively
        dup = memory_store("Language", "Rust", path=self.db)
        self.assertFalse(dup["ok"])
        self.assertEqual(dup["error"]["code"], "DUPLICATE_KEY")

        # Forgiving keyword lookup finds "language" from "favourite language"
        got = memory_retrieve("favourite language", path=self.db)
        self.assertTrue(got["ok"])
        self.assertEqual(got["data"]["value"], "Python")

        # List all
        all_mem = memory_retrieve(path=self.db)
        self.assertTrue(all_mem["ok"])
        self.assertEqual(len(all_mem["data"]["memories"]), 2)

        # Miss returns saved-keys hint
        miss = memory_retrieve("pet", path=self.db)
        self.assertFalse(miss["ok"])
        self.assertEqual(miss["error"]["code"], "NOT_FOUND")
        self.assertIn("language", miss["error"]["message"])
        self.assertIn("city", miss["error"]["message"])

        # Update & delete
        upd = memory_update("language", "C", path=self.db)
        self.assertTrue(upd["ok"])
        self.assertEqual(upd["data"]["value"], "C")

        dele = memory_delete("language", path=self.db)
        self.assertTrue(dele["ok"])
        self.assertTrue(dele["data"]["deleted"])

    def test_task_crud_substring_and_errors(self) -> None:
        t1 = task_create("Study RoPE", "Read RotaryEmbedding", path=self.db)
        t2 = task_create("Run CPT", due_at="2027-01-05", path=self.db)
        self.assertTrue(t1["ok"] and t2["ok"])

        pending = task_list(status="pending", path=self.db)
        self.assertEqual(len(pending["data"]["tasks"]), 2)

        self.assertEqual(task_list(status="archived", path=self.db)["error"]["code"], "INVALID_ARGS")

        # Forgiving unique substring match
        done = task_complete(title="RoPE", path=self.db)
        self.assertTrue(done["ok"])
        self.assertEqual(done["data"]["status"], "completed")

        # Ambiguous match
        task_create("Dup Alpha", path=self.db)
        task_create("Dup Beta", path=self.db)
        self.assertEqual(task_complete(title="Dup", path=self.db)["error"]["code"], "AMBIGUOUS_MATCH")

        # Neither id nor title
        self.assertEqual(task_complete(path=self.db)["error"]["code"], "INVALID_ARGS")
        self.assertEqual(list(self.db.parent.glob("*.tmp")), [])

    def test_format_index_header(self) -> None:
        self.assertEqual(format_index_header(self.db), "[saved: none | tasks: 0]")
        memory_store("language", "Python", path=self.db)
        memory_store("city", "Chennai", path=self.db)
        task_create("Study RoPE", path=self.db)
        task_create("Old task", path=self.db)
        task_complete(title="Old task", path=self.db)
        self.assertEqual(format_index_header(self.db), "[saved: language, city | tasks: 1]")
        for i in range(13):
            memory_store(f"k{i}", f"v{i}", path=self.db)
        hdr = format_index_header(self.db, max_keys=12)
        self.assertTrue(hdr.endswith(", +3 | tasks: 1]"), f"Unexpected header: {hdr}")

    def test_invalid_memory_args(self) -> None:
        self.assertEqual(memory_store("", "val", path=self.db)["error"]["code"], "INVALID_ARGS")
        self.assertEqual(memory_update("k", "  ", path=self.db)["error"]["code"], "INVALID_ARGS")
        self.assertEqual(memory_delete("", path=self.db)["error"]["code"], "INVALID_ARGS")


class TestCalculatorTool(unittest.TestCase):
    def test_arithmetic_and_functions(self) -> None:
        self.assertEqual(calculate("2 + 2")["data"]["result"], 4)
        self.assertEqual(calculate("48392 * 91734")["data"]["result"], 4439191728)
        self.assertEqual(calculate("sqrt(144) + pow(2, 3)")["data"]["result"], 20.0)
        self.assertEqual(calculate("round(pi, 2)")["data"]["result"], 3.14)
        self.assertEqual(calculate("-5 + 12 // 3")["data"]["result"], -1)
        self.assertEqual(calculate("10 / 3")["data"]["result"], 3.33)

    def test_errors_and_safety(self) -> None:
        self.assertEqual(calculate("10 / 0")["error"]["code"], "DIVISION_BY_ZERO")
        self.assertEqual(calculate("2 ** 10000")["error"]["code"], "MATH_ERROR")
        self.assertEqual(calculate("sqrt(-1)")["error"]["code"], "MATH_ERROR")
        self.assertEqual(calculate("__import__('os').system('ls')")["error"]["code"], "INVALID_EXPRESSION")
        self.assertEqual(calculate("open('/etc/passwd')")["error"]["code"], "INVALID_EXPRESSION")
        self.assertEqual(calculate("   ")["error"]["code"], "INVALID_ARGS")


class TestDatetimeTool(unittest.TestCase):
    def test_valid_and_invalid_timezone(self) -> None:
        res = datetime_now("Asia/Kolkata")
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["timezone"], "Asia/Kolkata")
        self.assertEqual(res["data"]["utc_offset"], "+05:30")
        for key in ("iso", "date", "time", "weekday"):
            self.assertIn(key, res["data"])

        self.assertEqual(datetime_now("Mars/Olympus")["error"]["code"], "INVALID_TIMEZONE")


class TestWebSearchTool(unittest.TestCase):
    def test_mocked_search_and_errors(self) -> None:
        def ok_transport(payload: dict, timeout: float) -> dict:
            return {
                "results": [
                    {"title": "T1", "url": "https://example.com/1", "content": "Snippet 1"},
                    {"title": "T2", "url": "https://example.com/2", "content": "Snippet 2"},
                ]
            }

        res = web_search("NousGPT", max_results=2, api_key="test-key", transport=ok_transport)
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["provider"], "tavily")
        self.assertEqual(len(res["data"]["results"]), 2)

        self.assertEqual(web_search("NousGPT", api_key="", transport=ok_transport)["error"]["code"], "MISSING_API_KEY")
        self.assertEqual(web_search("NousGPT", max_results=99, api_key="k", transport=ok_transport)["error"]["code"], "INVALID_ARGS")

        def timeout_transport(payload: dict, timeout: float) -> dict:
            raise TimeoutError("timed out")

        self.assertEqual(web_search("NousGPT", api_key="k", transport=timeout_transport)["error"]["code"], "TIMEOUT")

        def http_err_transport(payload: dict, timeout: float) -> dict:
            raise urllib.error.HTTPError("https://api.tavily.com/search", 401, "Unauthorized", {}, None)

        self.assertEqual(web_search("NousGPT", api_key="k", transport=http_err_transport)["error"]["code"], "HTTP_ERROR")


class TestCompactWireFormatAndDispatcher(unittest.TestCase):
    def test_all_10_commands_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "personal_data.json"

            cases = [
                ("@mem.save language: Python", "[ok] mem_001 language: Python"),
                ("@mem.find favourite language", "[ok] mem_001 language: Python"),
                ("@mem.update language: C", "[ok] mem_001 language: C"),
                ("@mem.del language", "[ok] deleted mem_001 language"),
                ("@task.add study RoPE due 2027-01-05", '[ok] task_001 pending "study RoPE" due=2027-01-05'),
                ("@task.list pending", '[ok] task_001 pending "study RoPE" due=2027-01-05'),
                ("@task.done RoPE", '[ok] task_001 completed "study RoPE" due=2027-01-05'),
                ("@task.list done", '[ok] task_001 completed "study RoPE" due=2027-01-05'),
                ("@calc 6 * 7", "[ok] 42"),
            ]
            for cmd, expected in cases:
                res = run_tool_call_text(cmd, data_path=db)
                self.assertIsNotNone(res, f"Failed to parse: {cmd}")
                self.assertTrue(res["ok"], f"Failed to run {cmd}: {res}")
                self.assertEqual(format_tool_result(res), expected)

            # @time
            t_res = run_tool_call_text("@time Asia/Kolkata")
            self.assertTrue(t_res["ok"])
            self.assertTrue(format_tool_result(t_res).startswith("[ok] "))
            self.assertIn("Asia/Kolkata (+05:30)", format_tool_result(t_res))

            # @search
            s_res = run_tool_call_text(
                "@search Python 3.13",
                api_key="k",
                search_transport=lambda p, t: {"results": [{"title": "Py", "url": "https://python.org", "content": "Info"}]},
            )
            self.assertEqual(format_tool_result(s_res), "[ok] 1. Py | https://python.org | Info")

            # Format helper roundtrip
            self.assertEqual(format_tool_call("personal_data", "memory.store", {"key": "city", "value": "Chennai"}), "@mem.save city: Chennai")
            self.assertEqual(format_tool_call("calculator", "calculate", {"expression": "2+2"}), "@calc 2+2")

            # Emails & normal text never trigger
            self.assertEqual(parse_tool_call("Email me at user@example.com or @alice"), (None, None))
            self.assertEqual(parse_tool_call("Just a normal answer."), (None, None))

            # Syntax / unknown errors
            self.assertEqual(parse_tool_call("@mem.save missing_colon")[1]["error"]["code"], "INVALID_SYNTAX")
            self.assertEqual(parse_tool_call("@task.list bogus")[1]["error"]["code"], "INVALID_ARGS")
            self.assertEqual(dispatch("sql", "query", {})["error"]["code"], "UNKNOWN_TOOL")
            self.assertEqual(format_tool_result(dispatch("calculator", "calculate", {"expression": "1/0"})), "[err] DIVISION_BY_ZERO: Division by zero")


if __name__ == "__main__":
    unittest.main()
