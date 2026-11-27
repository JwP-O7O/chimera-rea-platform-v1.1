"""Comprehensive unit and integration tests for M12-A Background Scheduler Daemon."""

from __future__ import annotations

import ast
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta, timezone
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import pathlib
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional
import unittest
from unittest.mock import patch
import warnings

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chimera.agent_tools_ext import ScheduleRegistry
from chimera.cli import main as cli_main
from chimera.layer4_verification import EvidenceStore
from chimera.runtime import ChimeraHarness
from chimera.scheduler import (
    CronSchedule,
    DaemonRunner,
    _BoundedDaemonExecutor,
    cron_matches,
    evaluate_due,
    parse_cron_expression,
    utc_minute_slot,
)
from chimera.types import utc_now_iso

SCHEDULER_FILE = PROJECT_ROOT / "chimera" / "scheduler.py"
AGENT_TOOLS_EXT_FILE = PROJECT_ROOT / "chimera" / "agent_tools_ext.py"
CLI_FILE = PROJECT_ROOT / "chimera" / "cli.py"


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI /v1/chat/completions mock server supporting tool calls or text-only."""

    requests_log: list[dict[str, Any]] = []
    script_lock = threading.Lock()
    call_counter = 0
    text_only_mode = False
    delay_sec = 0.0
    in_flight = 0
    peak_in_flight = 0

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))

        with self.script_lock:
            self.__class__.requests_log.append(payload)
            idx = self.__class__.call_counter
            self.__class__.call_counter += 1
            text_only = self.__class__.text_only_mode
            delay_sec = self.__class__.delay_sec
            self.__class__.in_flight += 1
            if self.__class__.in_flight > self.__class__.peak_in_flight:
                self.__class__.peak_in_flight = self.__class__.in_flight

        try:
            if delay_sec > 0.0:
                time.sleep(delay_sec)
        finally:
            with self.script_lock:
                self.__class__.in_flight = max(0, self.__class__.in_flight - 1)

        messages = payload.get("messages", [])
        has_tool_result = any(
            isinstance(m, dict)
            and m.get("role") == "user"
            and "[TOOL RESULT:" in str(m.get("content", ""))
            for m in messages
        )

        if text_only:
            body = {
                "id": f"chatcmpl-m12-text-{idx}",
                "model": payload.get("model", "mock-m12"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Text-only scheduled response completed.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            }
        elif not has_tool_result:
            body = {
                "id": f"chatcmpl-m12-{idx}",
                "model": payload.get("model", "mock-m12"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"call_m12_{idx}",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "cron_output.txt",
                                                "content": "SCHEDULED_TASK_RAN_OK\n",
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            }
        else:
            body = {
                "id": f"chatcmpl-m12-final-{idx}",
                "model": payload.get("model", "mock-m12"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Scheduled task completed and wrote cron_output.txt.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 10, "total_tokens": 28},
            }

        encoded = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class _LocalMockLLMServer:
    def __init__(self, *, text_only: bool = False, delay_sec: float = 0.0) -> None:
        _MockOpenAIHandler.requests_log = []
        _MockOpenAIHandler.call_counter = 0
        _MockOpenAIHandler.text_only_mode = text_only
        _MockOpenAIHandler.delay_sec = delay_sec
        _MockOpenAIHandler.in_flight = 0
        _MockOpenAIHandler.peak_in_flight = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        self.port = self.server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def peak_in_flight(self) -> int:
        with _MockOpenAIHandler.script_lock:
            return _MockOpenAIHandler.peak_in_flight

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


class TestM12DaemonScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self._warn_ctx = warnings.catch_warnings()
        self._warn_ctx.__enter__()
        warnings.simplefilter("error", ResourceWarning)

        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m12a_")
        self.tmp_dir = pathlib.Path(self._tmp.name)
        self.state_dir = self.tmp_dir / "state"
        self.managed_dir = self.tmp_dir / "managed"
        self.workspace = self.tmp_dir / "workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        self._tmp.cleanup()
        gc.collect()
        self._warn_ctx.__exit__(None, None, None)

    # ------------------------------------------------------------------
    # 1. AST & Runtime Hygiene
    # ------------------------------------------------------------------

    def test_ast_hygiene_and_pure_stdlib(self) -> None:
        forbidden_sub = chr(47) + "t" + "mp"
        stdlib_mods = sys.stdlib_module_names
        for target in (SCHEDULER_FILE, AGENT_TOOLS_EXT_FILE, CLI_FILE, pathlib.Path(__file__)):
            src = target.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_sub, src, f"Hardcoded temp path in {target}")
            tree = ast.parse(src, filename=str(target))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib_mods | {"chimera"}, str(target))
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        self.assertIn(top, stdlib_mods | {"chimera"}, str(target))
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, ("eval", "exec"), str(target))
                    elif (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "os"
                    ):
                        self.assertNotIn(node.func.attr, ("system", "popen"), str(target))
                elif isinstance(node, ast.Raise) and isinstance(
                    node.exc, (ast.Call, ast.Name)
                ):
                    exc_name = (
                        node.exc.id
                        if isinstance(node.exc, ast.Name)
                        else (
                            node.exc.func.id
                            if isinstance(node.exc.func, ast.Name)
                            else ""
                        )
                    )
                    self.assertNotEqual(exc_name, "NotImplementedError", str(target))

    # ------------------------------------------------------------------
    # 2. Cron Parser & Matcher (F9)
    # ------------------------------------------------------------------

    def test_cron_parser_valid_expressions_and_matching(self) -> None:
        spec = parse_cron_expression("*/15 2,14 10-12 * 1-5")
        self.assertIsInstance(spec, CronSchedule)
        self.assertEqual(spec.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(spec.hours, frozenset({2, 14}))
        self.assertEqual(spec.doms, frozenset({10, 11, 12}))
        self.assertEqual(spec.months, frozenset(range(1, 13)))
        self.assertEqual(spec.dows, frozenset({1, 2, 3, 4, 5}))
        self.assertFalse(spec.dom_wildcard)
        self.assertFalse(spec.dow_wildcard)

        # N/step and A-B/step syntax
        step_spec = parse_cron_expression("5/20 1-5/2 * * *")
        self.assertEqual(step_spec.minutes, frozenset({5, 25, 45}))
        self.assertEqual(step_spec.hours, frozenset({1, 3, 5}))
        self.assertTrue(step_spec.dom_wildcard)
        self.assertTrue(step_spec.dow_wildcard)

        # Sunday equivalence: 0 and 7 both map to 0; 2026-11-22 is a Sunday
        sun_dt = datetime(2026, 11, 22, 9, 30, tzinfo=timezone.utc)
        self.assertTrue(cron_matches("30 9 * * 0", sun_dt))
        self.assertTrue(cron_matches("30 9 * * 7", sun_dt))
        self.assertFalse(cron_matches("30 9 * * 1", sun_dt))

        # Naive and non-UTC timezone conversion
        cet_dt = datetime(2026, 11, 22, 10, 30, tzinfo=timezone(timedelta(hours=1)))
        self.assertTrue(cron_matches("30 9 * * 0", cet_dt))

    def test_cron_vixie_dom_dow_semantics(self) -> None:
        # 2026-11-16 is Monday (day=16, dow=1). 2026-11-15 is Sunday (day=15, dow=0).
        mon_16 = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
        sun_15 = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)
        tue_17 = datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc)

        # Both DOM and DOW non-wildcard -> OR semantics
        both_spec = "0 12 15 * 1"
        self.assertTrue(cron_matches(both_spec, sun_15))
        self.assertTrue(cron_matches(both_spec, mon_16))
        self.assertFalse(cron_matches(both_spec, tue_17))

        # Only DOM non-wildcard -> AND (DOM must match)
        self.assertTrue(cron_matches("0 12 15 * *", sun_15))
        self.assertFalse(cron_matches("0 12 15 * *", mon_16))

        # Only DOW non-wildcard -> AND (DOW must match)
        self.assertTrue(cron_matches("0 12 * * 1", mon_16))
        self.assertFalse(cron_matches("0 12 * * 1", sun_15))

    def test_cron_parser_invalid_expressions_raise(self) -> None:
        invalid_exprs = [
            "",
            "   ",
            "* * * *",
            "* * * * * *",
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * 32 * *",
            "* * * 0 *",
            "* * * 13 *",
            "* * * * 8",
            "10-5 * * * *",
            "1,,2 * * * *",
            ",1 * * * *",
            "1, * * * *",
            "*/0 * * * *",
            "*/abc * * * *",
            "1-2-3 * * * *",
            "-1 * * * *",
            "foo * * * *",
        ]
        for expr in invalid_exprs:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    parse_cron_expression(expr)

    # ------------------------------------------------------------------
    # 3. ScheduleRegistry Backwards Compatibility & Atomic Execution State
    # ------------------------------------------------------------------

    def test_schedule_registry_compat_normalization_and_validation(self) -> None:
        reg = ScheduleRegistry(self.state_dir)
        created = reg.create("Check repository", cron="*/5 * * * *")
        self.assertTrue(created["ok"])
        sched = created["schedule"]
        self.assertEqual(sched["status"], "ACTIVE")
        self.assertIsNone(sched["last_run_at"])
        self.assertIsNone(sched["last_run_slot"])
        self.assertEqual(sched["run_count"], 0)
        self.assertIsNone(sched["last_status"])
        self.assertIsNone(sched["last_error"])
        self.assertIsNone(sched["last_output"])
        self.assertIsNone(sched["last_evidence_id"])

        with self.assertRaises(ValueError):
            reg.create("Invalid cron", cron="99 * * * *")
        with self.assertRaises(ValueError):
            reg.create("Invalid step", cron="*/0 * * * *")

        # Legacy schedules.json missing execution-state fields normalizes cleanly
        custom_file = self.tmp_dir / "custom_schedules.json"
        custom_file.write_text(
            json.dumps(
                {
                    "sched_legacy": {
                        "schedule_id": "sched_legacy",
                        "prompt": "Legacy job",
                        "cron": "* * * * *",
                        "delay_seconds": None,
                        "status": "ACTIVE",
                        "created_at": "2026-11-24T05:00:00Z",
                    }
                }
            ),
            encoding="utf-8",
        )
        custom_reg = ScheduleRegistry(schedules_file=custom_file)
        loaded = custom_reg.get("sched_legacy")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded["run_count"], 0)
        self.assertIsNone(loaded["last_run_slot"])

        # Concurrent record_execution updates preserve all sibling entries
        s_a = custom_reg.create("Job A", cron="* * * * *")["schedule"]["schedule_id"]
        s_b = custom_reg.create("Job B", cron="* * * * *")["schedule"]["schedule_id"]
        custom_reg.mark_running(s_a, run_slot="2026-11-24T06:00")
        custom_reg.mark_running(s_b, run_slot="2026-11-24T06:00")

        t1 = threading.Thread(
            target=custom_reg.record_execution,
            kwargs={
                "schedule_id": s_a,
                "status": "SUCCESS",
                "run_slot": "2026-11-24T06:00",
                "output": "A ok",
            },
        )
        t2 = threading.Thread(
            target=custom_reg.record_execution,
            kwargs={
                "schedule_id": s_b,
                "status": "SUCCESS",
                "run_slot": "2026-11-24T06:00",
                "output": "B ok",
            },
        )
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        item_a = custom_reg.get(s_a)
        item_b = custom_reg.get(s_b)
        self.assertIsNotNone(item_a)
        self.assertIsNotNone(item_b)
        assert item_a is not None and item_b is not None
        self.assertEqual(item_a["last_output"], "A ok")
        self.assertEqual(item_b["last_output"], "B ok")
        self.assertEqual(item_a["run_count"], 1)
        self.assertEqual(item_b["run_count"], 1)

    # ------------------------------------------------------------------
    # 4. One-Shot delay_seconds & Cron Minute-Slot Deduplication
    # ------------------------------------------------------------------

    def test_oneshot_delay_seconds_completes_and_never_reruns(self) -> None:
        schedules_path = self.tmp_dir / "oneshot.json"
        created_dt = datetime(2026, 11, 24, 6, 0, 0, tzinfo=timezone.utc)
        schedules_path.write_text(
            json.dumps(
                {
                    "sched_one": {
                        "schedule_id": "sched_one",
                        "prompt": "Run once after 10s",
                        "cron": None,
                        "delay_seconds": 10,
                        "status": "ACTIVE",
                        "created_at": created_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                }
            ),
            encoding="utf-8",
        )

        calls: list[str] = []

        def _exec(entry: dict[str, Any]) -> dict[str, Any]:
            calls.append(entry["schedule_id"])
            return {"output": "oneshot done", "evidence_ids": ["ev_" + "a" * 64]}

        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            schedules_file=schedules_path,
            task_executor=_exec,
        )

        # Before delay elapsed -> not due
        t_early = runner.run_tick(now_utc=created_dt + timedelta(seconds=5))
        self.assertEqual(t_early["dispatched"], [])
        self.assertEqual(calls, [])

        # At delay elapsed -> executes and transitions to COMPLETED
        t_due = runner.run_tick(now_utc=created_dt + timedelta(seconds=10))
        self.assertEqual(t_due["dispatched"], ["sched_one"])
        self.assertEqual(calls, ["sched_one"])

        entry = runner.registry.get("sched_one")
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry["status"], "COMPLETED")
        self.assertEqual(entry["run_count"], 1)
        self.assertEqual(entry["last_run_slot"], "oneshot")
        self.assertEqual(entry["last_status"], "SUCCESS")
        self.assertEqual(entry["last_output"], "oneshot done")
        self.assertEqual(entry["last_evidence_id"], "ev_" + "a" * 64)

        # Subsequent tick must NOT re-run
        t_again = runner.run_tick(now_utc=created_dt + timedelta(seconds=60))
        self.assertEqual(t_again["dispatched"], [])
        self.assertEqual(calls, ["sched_one"])

    def test_cron_minute_slot_dedup_and_non_due_wait(self) -> None:
        reg = ScheduleRegistry(self.state_dir)
        due_id = reg.create("Every minute task", cron="* * * * *")["schedule"]["schedule_id"]
        wait_id = reg.create("Different hour task", cron="0 23 * * *")["schedule"]["schedule_id"]

        executed: list[str] = []

        def _exec(entry: dict[str, Any]) -> dict[str, Any]:
            executed.append(entry["schedule_id"])
            return {"output": "minute ok"}

        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            task_executor=_exec,
        )

        t0 = datetime(2026, 11, 24, 6, 15, 5, tzinfo=timezone.utc)
        r1 = runner.run_tick(now_utc=t0)
        self.assertEqual(r1["dispatched"], [due_id])
        self.assertEqual(executed, [due_id])

        # Same minute (25 seconds later): deduplicated
        r2 = runner.run_tick(now_utc=t0 + timedelta(seconds=25))
        self.assertEqual(r2["dispatched"], [])
        self.assertEqual(executed, [due_id])

        # Next minute: runs again
        r3 = runner.run_tick(now_utc=t0 + timedelta(seconds=60))
        self.assertEqual(r3["dispatched"], [due_id])
        self.assertEqual(executed, [due_id, due_id])

        due_entry = reg.get(due_id)
        wait_entry = reg.get(wait_id)
        assert due_entry is not None and wait_entry is not None
        self.assertEqual(due_entry["run_count"], 2)
        self.assertEqual(due_entry["last_run_slot"], utc_minute_slot(t0 + timedelta(seconds=60)))
        self.assertEqual(wait_entry["run_count"], 0)
        self.assertIsNone(wait_entry["last_status"])

    def test_per_schedule_concurrency_lock_across_overlapping_ticks(self) -> None:
        reg = ScheduleRegistry(self.state_dir)
        sid = reg.create("Slow cron job", cron="* * * * *")["schedule"]["schedule_id"]

        started_event = threading.Event()
        concurrent_count = 0
        max_concurrent = 0
        count_lock = threading.Lock()
        invocations = 0

        def _slow_exec(_entry: dict[str, Any]) -> dict[str, Any]:
            nonlocal concurrent_count, max_concurrent, invocations
            with count_lock:
                concurrent_count += 1
                invocations += 1
                max_concurrent = max(max_concurrent, concurrent_count)
            started_event.set()
            time.sleep(0.15)
            with count_lock:
                concurrent_count -= 1
            return {"output": "slow complete"}

        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            poll_interval=0.02,
            max_workers=2,
            task_executor=_slow_exec,
        )
        summary = runner.run(max_ticks=3)
        self.assertEqual(summary["ticks"], 3)
        self.assertEqual(invocations, 1)
        self.assertEqual(max_concurrent, 1)
        entry = reg.get(sid)
        assert entry is not None
        self.assertEqual(entry["run_count"], 1)
        self.assertEqual(entry["last_status"], "SUCCESS")

    # ------------------------------------------------------------------
    # 5. Termux Caps, RSS Guard & Missing-Key Failure Recording (F8, F10)
    # ------------------------------------------------------------------

    def test_termux_caps_validation_and_live_rss_guard(self) -> None:
        with self.assertRaises(ValueError):
            DaemonRunner(self.state_dir, max_workers=5, is_termux=True)
        with self.assertRaises(ValueError):
            DaemonRunner(self.state_dir, max_workers=0, is_termux=True)
        with self.assertRaises(ValueError):
            DaemonRunner(self.state_dir, max_rss_mb=250.5, is_termux=True)
        with self.assertRaises(ValueError):
            DaemonRunner(self.state_dir, max_rss_mb=0)
        with self.assertRaises(ValueError):
            DaemonRunner(self.state_dir, poll_interval=0)
        with self.assertRaises(ValueError):
            DaemonRunner(self.state_dir, route_mode="invalid_mode")

        # Non-Termux Linux mode permits >4 workers and >250 MB RSS
        linux_runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            max_workers=8,
            max_rss_mb=512.0,
            is_termux=False,
        )
        self.assertEqual(linux_runner.max_workers, 8)
        self.assertEqual(linux_runner.max_rss_mb, 512.0)

        # CLI Termux-cap validation exits cleanly with code 2 and JSON error
        with patch.dict(os.environ, {"TERMUX_VERSION": "0.118"}):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_w = cli_main(
                    ["--json", "--state-dir", str(self.state_dir), "daemon", "--max-workers", "5", "--once"]
                )
            self.assertEqual(rc_w, 2)
            err_w = json.loads(buf.getvalue())
            self.assertEqual(err_w["exit_code"], 2)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_r = cli_main(
                    ["--json", "--state-dir", str(self.state_dir), "daemon", "--max-rss-mb", "300", "--once"]
                )
            self.assertEqual(rc_r, 2)
            err_r = json.loads(buf2.getvalue())
            self.assertEqual(err_r["exit_code"], 2)

        # Live RSS exceedance skips dispatch cleanly
        reg = ScheduleRegistry(self.state_dir)
        sid = reg.create("Should pause on high RSS", cron="* * * * *")["schedule"]["schedule_id"]
        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            max_rss_mb=100.0,
            task_executor=lambda _e: {"output": "should not run"},
        )
        with patch("chimera.scheduler.get_current_rss_mb", return_value=142.5):
            tick = runner.run_tick()
        self.assertTrue(tick["rss_exceeded"])
        self.assertEqual(tick["dispatched"], [])
        entry = reg.get(sid)
        assert entry is not None
        self.assertEqual(entry["run_count"], 0)

    def test_missing_provider_key_records_failed_without_crashing_daemon(self) -> None:
        reg = ScheduleRegistry(self.state_dir)
        sid = reg.create("Missing key check", cron="* * * * *")["schedule"]["schedule_id"]

        with tempfile.TemporaryDirectory(prefix="chimera_nokey_") as empty_home:
            runner = DaemonRunner(
                self.state_dir,
                self.managed_dir,
                provider="gemini",
                env={"HOME": empty_home, "PATH": os.environ.get("PATH", "")},
            )
            with patch.dict(
                os.environ,
                {"HOME": empty_home, "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""},
                clear=False,
            ):
                summary = runner.run(once=True)

        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["completed"], 0)

        entry = reg.get(sid)
        assert entry is not None
        self.assertEqual(entry["last_status"], "FAILED")
        self.assertEqual(entry["run_count"], 1)
        self.assertIsNotNone(entry["last_error"])
        self.assertIn("LLMProviderError", str(entry["last_error"]))

    # ------------------------------------------------------------------
    # 6. Genuine CLI Subprocess Integration + SIGTERM Shutdown
    # ------------------------------------------------------------------

    def test_cli_daemon_once_executes_due_schedule_via_mock_openai(self) -> None:
        srv = _LocalMockLLMServer()
        self.addCleanup(srv.close)

        schedules_path = self.tmp_dir / "cli_schedules.json"
        now_utc = datetime.now(timezone.utc)
        non_due_hour = (now_utc.hour + 2) % 24
        schedules_path.write_text(
            json.dumps(
                {
                    "sched_due": {
                        "schedule_id": "sched_due",
                        "prompt": "Write cron_output.txt with SCHEDULED_TASK_RAN_OK",
                        "cron": "* * * * *",
                        "delay_seconds": None,
                        "status": "ACTIVE",
                        "created_at": utc_now_iso(),
                    },
                    "sched_wait": {
                        "schedule_id": "sched_wait",
                        "prompt": "Wait for another hour",
                        "cron": f"0 {non_due_hour} * * *",
                        "delay_seconds": None,
                        "status": "ACTIVE",
                        "created_at": utc_now_iso(),
                    },
                }
            ),
            encoding="utf-8",
        )

        cmd = [
            sys.executable,
            "-m",
            "chimera",
            "--json",
            "--state-dir",
            str(self.state_dir),
            "--managed-dir",
            str(self.managed_dir),
            "daemon",
            "--schedules-file",
            str(schedules_path),
            "--workspace",
            str(self.workspace),
            "--once",
            "--max-workers",
            "2",
            "--max-rss-mb",
            "250",
            "--provider",
            "openai",
            "--model",
            "mock-m12",
            "--base-url",
            srv.base_url,
            "--route-mode",
            "heuristic",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        summary = json.loads(proc.stdout)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["ticks"], 1)
        self.assertEqual(summary["dispatched"], 1)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["failed"], 0)
        self.assertLessEqual(summary["max_workers"], 4)
        self.assertLess(summary["last_rss_mb"], 250.0)

        self.assertTrue((self.workspace / "cron_output.txt").is_file())
        self.assertIn(
            "SCHEDULED_TASK_RAN_OK",
            (self.workspace / "cron_output.txt").read_text(encoding="utf-8"),
        )

        reg = ScheduleRegistry(schedules_file=schedules_path)
        due_entry = reg.get("sched_due")
        wait_entry = reg.get("sched_wait")
        assert due_entry is not None and wait_entry is not None
        self.assertEqual(due_entry["last_status"], "SUCCESS")
        self.assertEqual(due_entry["run_count"], 1)
        self.assertIsNotNone(due_entry["last_run_at"])
        self.assertIsNotNone(due_entry["last_run_slot"])
        self.assertIn("cron_output.txt", str(due_entry["last_output"]))
        self.assertIsNotNone(due_entry["last_evidence_id"])
        self.assertTrue(str(due_entry["last_evidence_id"]).startswith("ev_"))

        self.assertEqual(wait_entry["run_count"], 0)
        self.assertIsNone(wait_entry["last_status"])

    def test_cli_daemon_clean_sigterm_shutdown(self) -> None:
        schedules_path = self.tmp_dir / "sig_schedules.json"
        schedules_path.write_text("{}", encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "chimera",
            "--state-dir",
            str(self.state_dir),
            "--managed-dir",
            str(self.managed_dir),
            "daemon",
            "--schedules-file",
            str(schedules_path),
            "--poll-interval",
            "0.2",
            "--max-workers",
            "2",
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            first_line = proc.stdout.readline()
            self.assertIn("Chimera scheduler daemon started", first_line)
            proc.send_signal(signal.SIGTERM)
            out_rest, err = proc.communicate(timeout=5.0)
        except Exception:
            proc.kill()
            proc.communicate(timeout=5.0)
            raise

        self.assertEqual(proc.returncode, 0, f"stderr={err}\nout={out_rest}")
        self.assertIn("Chimera scheduler daemon stopped", out_rest)
        self.assertEqual(err, "")

    # ------------------------------------------------------------------
    # 7. Acceptance Gap & Hardening Coverage
    # ------------------------------------------------------------------

    def test_text_only_llm_records_evidence_in_evidence_db(self) -> None:
        srv = _LocalMockLLMServer(text_only=True)
        self.addCleanup(srv.close)

        reg = ScheduleRegistry(self.state_dir)
        sid = reg.create("Summarize status with text only", cron="* * * * *")["schedule"][
            "schedule_id"
        ]

        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            workspace=self.workspace,
            provider="openai",
            model="mock-m12",
            base_url=srv.base_url,
            env={"OPENAI_API_KEY": "sk-mock-text-only", "PATH": os.environ.get("PATH", "")},
        )
        summary = runner.run(once=True)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["failed"], 0)

        entry = reg.get(sid)
        assert entry is not None
        self.assertEqual(entry["last_status"], "SUCCESS")
        self.assertEqual(entry["run_count"], 1)
        ev_id = entry["last_evidence_id"]
        self.assertIsInstance(ev_id, str)
        assert isinstance(ev_id, str)
        self.assertRegex(ev_id, re.compile(r"^ev_[a-f0-9]{64}$"))

        with EvidenceStore(self.state_dir / "evidence.db") as store:
            rec = store.get_evidence(ev_id)
            self.assertEqual(rec.evidence_id, ev_id)
            self.assertEqual(rec.operation, "daemon.schedule_run")
            self.assertEqual(rec.authority, "controlled-replay")
            self.assertEqual(rec.confidence, "observed")
            payload = json.loads(rec.payload_text)
            self.assertEqual(payload["schedule_id"], sid)
            self.assertIn("Text-only scheduled response", payload["output"])

    def test_invalid_cron_in_schedules_json_records_failed_with_zero_runs(self) -> None:
        schedules_path = self.tmp_dir / "mixed_bad_cron.json"
        now_iso = utc_now_iso()
        schedules_path.write_text(
            json.dumps(
                {
                    "sched_bad1": {
                        "schedule_id": "sched_bad1",
                        "prompt": "Bad 4-field cron",
                        "cron": "* * * *",
                        "delay_seconds": None,
                        "status": "ACTIVE",
                        "created_at": now_iso,
                    },
                    "sched_bad2": {
                        "schedule_id": "sched_bad2",
                        "prompt": "Bad out-of-range cron",
                        "cron": "75 * * * *",
                        "delay_seconds": None,
                        "status": "ACTIVE",
                        "created_at": now_iso,
                    },
                    "sched_good": {
                        "schedule_id": "sched_good",
                        "prompt": "Valid sibling cron",
                        "cron": "* * * * *",
                        "delay_seconds": None,
                        "status": "ACTIVE",
                        "created_at": now_iso,
                    },
                }
            ),
            encoding="utf-8",
        )

        ran: list[str] = []
        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            schedules_file=schedules_path,
            task_executor=lambda e: (ran.append(e["schedule_id"]), {"output": "ok"})[1],
        )
        t1 = runner.run_tick()
        self.assertEqual(t1["dispatched"], ["sched_good"])
        self.assertEqual(ran, ["sched_good"])

        reg = ScheduleRegistry(schedules_file=schedules_path)
        for bad_id in ("sched_bad1", "sched_bad2"):
            bad = reg.get(bad_id)
            assert bad is not None
            self.assertEqual(bad["run_count"], 0)
            self.assertEqual(bad["last_status"], "FAILED")
            self.assertTrue(bad["last_error"])

        good = reg.get("sched_good")
        assert good is not None
        self.assertEqual(good["run_count"], 1)
        self.assertEqual(good["last_status"], "SUCCESS")

        # Second tick in same minute does not double-count invalid cron failures
        runner.run_tick()
        self.assertEqual(runner._failed_count, 2)

    def test_startup_live_rss_ceiling_enforcement(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            DaemonRunner(self.state_dir, max_rss_mb=1.0)
        self.assertIn("rss", str(ctx.exception).lower())

        for cap in ("1", "0.5"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--json",
                        "--state-dir",
                        str(self.state_dir),
                        "daemon",
                        "--once",
                        "--max-rss-mb",
                        cap,
                    ]
                )
            self.assertEqual(rc, 2)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["exit_code"], 2)
            self.assertIn("rss", str(payload["error"]).lower())

    def test_cli_daemon_clean_sigint_shutdown(self) -> None:
        schedules_path = self.tmp_dir / "sigint_schedules.json"
        schedules_path.write_text("{}", encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "chimera",
            "--state-dir",
            str(self.state_dir),
            "--managed-dir",
            str(self.managed_dir),
            "daemon",
            "--schedules-file",
            str(schedules_path),
            "--poll-interval",
            "0.2",
            "--max-workers",
            "2",
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            first_line = proc.stdout.readline()
            self.assertIn("Chimera scheduler daemon started", first_line)
            proc.send_signal(signal.SIGINT)
            out_rest, err = proc.communicate(timeout=5.0)
        except Exception:
            proc.kill()
            proc.communicate(timeout=5.0)
            raise

        self.assertEqual(proc.returncode, 0, f"stderr={err}\nout={out_rest}")
        self.assertIn("Chimera scheduler daemon stopped", out_rest)
        self.assertEqual(err, "")

    def test_bounded_concurrency_6_due_schedules_max_workers_2(self) -> None:
        past_iso = (datetime.now(timezone.utc) - timedelta(seconds=60)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        schedules_path = self.tmp_dir / "parallel_6.json"
        schedules_path.write_text(
            json.dumps(
                {
                    f"sched_p{i}": {
                        "schedule_id": f"sched_p{i}",
                        "prompt": f"Parallel task {i}",
                        "cron": None,
                        "delay_seconds": 5,
                        "status": "ACTIVE",
                        "created_at": past_iso,
                    }
                    for i in range(6)
                }
            ),
            encoding="utf-8",
        )

        lock = threading.Lock()
        active = 0
        peak = 0

        def _exec(entry: dict[str, Any]) -> dict[str, Any]:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.08)
            with lock:
                active -= 1
            return {"output": f"done {entry['schedule_id']}"}

        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            schedules_file=schedules_path,
            max_workers=2,
            task_executor=_exec,
        )
        summary = runner.run(once=True)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["dispatched"], 6)
        self.assertEqual(summary["completed"], 6)
        self.assertLessEqual(peak, 2)

        reg = ScheduleRegistry(schedules_file=schedules_path)
        for i in range(6):
            item = reg.get(f"sched_p{i}")
            assert item is not None
            self.assertEqual(item["run_count"], 1)
            self.assertEqual(item["status"], "COMPLETED")

    def test_corrupt_list_and_null_field_schedules_handling(self) -> None:
        corrupt_path = self.tmp_dir / "corrupt.json"
        corrupt_path.write_text('{"sched_x": {"prompt": "broken"', encoding="utf-8")
        runner_c = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            schedules_file=corrupt_path,
            task_executor=lambda _e: {"output": "never"},
        )
        summary_c = runner_c.run(once=True)
        self.assertTrue(summary_c["ok"])
        self.assertEqual(summary_c["dispatched"], 0)

        # List format + explicit null field normalization
        list_path = self.tmp_dir / "list_schedules.json"
        list_path.write_text(
            json.dumps(
                [
                    {
                        "schedule_id": "sched_list_1",
                        "prompt": "Run from list",
                        "cron": "* * * * *",
                        "delay_seconds": None,
                        "status": None,
                        "created_at": None,
                    }
                ]
            ),
            encoding="utf-8",
        )
        reg_list = ScheduleRegistry(schedules_file=list_path)
        norm = reg_list.get("sched_list_1")
        assert norm is not None
        self.assertEqual(norm["schedule_id"], "sched_list_1")
        self.assertEqual(norm["status"], "ACTIVE")
        self.assertTrue(isinstance(norm["created_at"], str) and norm["created_at"])

        # Dict format with explicit null schedule_id
        null_sid_path = self.tmp_dir / "null_sid.json"
        null_sid_path.write_text(
            json.dumps(
                {
                    "sched_null": {
                        "schedule_id": None,
                        "prompt": "Null sid repaired",
                        "cron": "* * * * *",
                        "status": None,
                        "created_at": None,
                    }
                }
            ),
            encoding="utf-8",
        )
        reg_null = ScheduleRegistry(schedules_file=null_sid_path)
        repaired = reg_null.get("sched_null")
        assert repaired is not None
        self.assertEqual(repaired["schedule_id"], "sched_null")
        self.assertEqual(repaired["status"], "ACTIVE")

    def test_cancelled_completed_skipped_executor_failure_and_submit_rollback(self) -> None:
        schedules_path = self.tmp_dir / "status_cases.json"
        now_iso = utc_now_iso()
        schedules_path.write_text(
            json.dumps(
                {
                    "sched_cancelled": {
                        "schedule_id": "sched_cancelled",
                        "prompt": "Cancelled",
                        "cron": "* * * * *",
                        "status": "CANCELLED",
                        "created_at": now_iso,
                    },
                    "sched_completed": {
                        "schedule_id": "sched_completed",
                        "prompt": "Completed",
                        "cron": None,
                        "delay_seconds": 1,
                        "status": "COMPLETED",
                        "created_at": now_iso,
                        "run_count": 1,
                    },
                    "sched_fail_dict": {
                        "schedule_id": "sched_fail_dict",
                        "prompt": "Fail dict",
                        "cron": "* * * * *",
                        "status": "ACTIVE",
                        "created_at": now_iso,
                    },
                    "sched_fail_exc": {
                        "schedule_id": "sched_fail_exc",
                        "prompt": "Fail exc",
                        "cron": "* * * * *",
                        "status": "ACTIVE",
                        "created_at": now_iso,
                    },
                }
            ),
            encoding="utf-8",
        )

        def _exec(entry: dict[str, Any]) -> dict[str, Any]:
            if entry["schedule_id"] == "sched_fail_dict":
                return {"ok": False, "error": "reported error"}
            if entry["schedule_id"] == "sched_fail_exc":
                raise RuntimeError("raised boom")
            return {"output": "unexpected"}

        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            schedules_file=schedules_path,
            task_executor=_exec,
        )
        summary = runner.run(once=True)
        self.assertEqual(summary["dispatched"], 2)
        self.assertEqual(summary["failed"], 2)
        self.assertEqual(summary["completed"], 0)

        reg = ScheduleRegistry(schedules_file=schedules_path)
        self.assertEqual(reg.get("sched_cancelled")["run_count"], 0)  # type: ignore[index]
        self.assertEqual(reg.get("sched_completed")["run_count"], 1)  # type: ignore[index]
        fd = reg.get("sched_fail_dict")
        fe = reg.get("sched_fail_exc")
        assert fd is not None and fe is not None
        self.assertEqual(fd["last_status"], "FAILED")
        self.assertIn("reported error", str(fd["last_error"]))
        self.assertEqual(fe["last_status"], "FAILED")
        self.assertIn("raised boom", str(fe["last_error"]))

        # pool.submit failure rolls back RUNNING status cleanly
        rollback_path = self.tmp_dir / "rollback.json"
        reg_rb = ScheduleRegistry(schedules_file=rollback_path)
        sid_rb = reg_rb.create("Rollback test", cron="* * * * *")["schedule"]["schedule_id"]
        runner_rb = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            schedules_file=rollback_path,
            task_executor=lambda _e: {"output": "ok"},
        )

        class _FailingPool:
            def submit(self, *_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("pool shut down")

        with self.assertRaises(RuntimeError):
            runner_rb.run_tick(executor=_FailingPool())  # type: ignore[arg-type]

        rb_entry = reg_rb.get(sid_rb)
        assert rb_entry is not None
        self.assertIsNone(rb_entry["last_status"])
        self.assertIsNone(rb_entry["last_run_slot"])

    def test_cron_range_5_7_unicode_digits_dir_flag_and_concurrent_registries(self) -> None:
        # 5-7 range includes Fri(5), Sat(6), Sun(7->0)
        spec = parse_cron_expression("0 12 * * 5-7")
        self.assertEqual(spec.dows, frozenset({0, 5, 6}))
        fri = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        sat = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)
        sun = datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)
        mon = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)
        self.assertTrue(cron_matches(spec, fri))
        self.assertTrue(cron_matches(spec, sat))
        self.assertTrue(cron_matches(spec, sun))
        self.assertFalse(cron_matches(spec, mon))

        # Non-ASCII Unicode digits rejected
        for bad in ("\u00b2 * * * *", "*/\u00b2 * * * *", "1-\u00b2 * * * *"):
            with self.assertRaises(ValueError):
                parse_cron_expression(bad)

        # --schedules-file pointing to a directory returns exit 2
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--json",
                    "--state-dir",
                    str(self.state_dir),
                    "daemon",
                    "--schedules-file",
                    str(self.workspace),
                    "--once",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("directory", json.loads(buf.getvalue())["error"].lower())

        # Cross-instance concurrent ScheduleRegistry updates preserve all entries
        shared_file = self.tmp_dir / "shared_flock.json"
        r1 = ScheduleRegistry(schedules_file=shared_file)
        r2 = ScheduleRegistry(schedules_file=shared_file)
        errors: list[BaseException] = []

        def _worker(reg_inst: ScheduleRegistry, prefix: str) -> None:
            try:
                for i in range(5):
                    reg_inst.create(f"{prefix}-{i}", cron="* * * * *")
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker, args=(r1, "w1"))
        t2 = threading.Thread(target=_worker, args=(r2, "w2"))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        self.assertEqual(errors, [])
        self.assertEqual(r1.list_all()["count"], 10)

    def test_concurrent_workers_shared_fresh_state_dir_no_sqlite_lock_race(self) -> None:
        ev_re = re.compile(r"^ev_[a-f0-9]{64}$")
        for iteration in range(5):
            text_only = (iteration % 2) == 1
            srv = _LocalMockLLMServer(text_only=text_only, delay_sec=0.05)
            try:
                iter_root = self.tmp_dir / f"concurrent_iter_{iteration}"
                fresh_state = iter_root / "state"
                fresh_managed = iter_root / "managed"
                fresh_ws = iter_root / "workspace"
                fresh_ws.mkdir(parents=True, exist_ok=True)

                reg = ScheduleRegistry(fresh_state)
                past_iso = (datetime.now(timezone.utc) - timedelta(seconds=60)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                sched_file = fresh_state / "schedules.json"
                raw_entries: dict[str, Any] = {}
                for i in range(6):
                    sid = f"sched_conc_{iteration}_{i}"
                    raw_entries[sid] = {
                        "schedule_id": sid,
                        "prompt": f"Concurrent fresh-state task {iteration}-{i}",
                        "cron": "* * * * *" if i < 4 else None,
                        "delay_seconds": None if i < 4 else 5,
                        "status": "ACTIVE",
                        "created_at": past_iso,
                    }
                sched_file.write_text(json.dumps(raw_entries), encoding="utf-8")

                runner = DaemonRunner(
                    fresh_state,
                    fresh_managed,
                    workspace=fresh_ws,
                    max_workers=4,
                    provider="openai",
                    model="mock-m12",
                    base_url=srv.base_url,
                    env={"OPENAI_API_KEY": "sk-mock-conc", "PATH": os.environ.get("PATH", "")},
                )
                summary = runner.run(once=True)
                self.assertTrue(summary["ok"], f"iter={iteration} summary={summary}")
                self.assertEqual(summary["dispatched"], 6, f"iter={iteration}")
                self.assertEqual(summary["completed"], 6, f"iter={iteration}")
                self.assertEqual(summary["failed"], 0, f"iter={iteration}")
                self.assertGreaterEqual(
                    srv.peak_in_flight,
                    2,
                    f"iter={iteration}: expected parallel worker execution, peak_in_flight={srv.peak_in_flight}",
                )
                self.assertLessEqual(srv.peak_in_flight, 4)

                with EvidenceStore(fresh_state / "evidence.db") as store:
                    for sid in raw_entries:
                        entry = reg.get(sid)
                        assert entry is not None
                        self.assertEqual(
                            entry["last_status"],
                            "SUCCESS",
                            f"iter={iteration} sid={sid} err={entry.get('last_error')!r}",
                        )
                        self.assertIsNone(entry["last_error"])
                        self.assertEqual(entry["run_count"], 1)
                        ev_id = entry["last_evidence_id"]
                        self.assertIsInstance(ev_id, str)
                        assert isinstance(ev_id, str)
                        self.assertRegex(ev_id, ev_re)
                        rec = store.get_evidence(ev_id)
                        self.assertIsNotNone(rec)
                        assert rec is not None
                        self.assertEqual(rec.evidence_id, ev_id)
            finally:
                srv.close()

    def test_daemon_wraps_all_layer4_sqlite_methods_and_retries_locked_calls(self) -> None:
        state_lock = threading.RLock()
        with ChimeraHarness(
            self.state_dir / "wrap_state",
            self.managed_dir / "wrap_managed",
            max_rss_mb=250,
            max_workers=2,
        ) as harness:
            DaemonRunner._wrap_harness_sqlite(harness, state_lock)

            expected = {
                harness.evidence_store: (
                    "record_evidence",
                    "get_evidence",
                    "list_evidence",
                    "read_retained_view",
                    "search_fts",
                ),
                harness.audit_logger: (
                    "log_event",
                    "verify_chain",
                    "list_events",
                    "tail_hash",
                    "count",
                ),
                harness.fact_extractor: (
                    "ingest_fact",
                    "get_fact",
                    "list_facts",
                    "count_facts",
                ),
                harness.obligation_ledger: (
                    "build_obligation",
                    "get_obligation",
                    "list_obligations",
                    "attach_evidence",
                    "verify_reconstruction",
                    "get_unknown",
                    "list_unknowns",
                    "mark_probing",
                    "resolve_unknown",
                    "evaluate_reconstruction_coverage",
                ),
                harness.obligation_ledger.unknown_machine: (
                    "record_unknown",
                    "get_unknown",
                    "list_unknowns",
                    "mark_probing",
                    "resolve_unknown",
                ),
            }
            for store_obj, attrs in expected.items():
                for attr in attrs:
                    fn = getattr(store_obj, attr)
                    self.assertEqual(
                        getattr(fn, "__name__", None),
                        "_wrapped",
                        f"{type(store_obj).__name__}.{attr} was not wrapped",
                    )

            # Re-entrant calls under RLock succeed without deadlock
            ev = harness.evidence_store.record_evidence(
                payload={"hello": "world", "count": 1},
                authority="controlled-replay",
                confidence="observed",
                operation="test.sqlite_wrap",
            )
            fact = harness.fact_extractor.ingest_fact(
                key="test_key",
                value="wrapped",
                provenance="rea_verified",
                evidence_id=ev.evidence_id,
            )
            self.assertEqual(fact["key"], "test_key")
            self.assertEqual(harness.fact_extractor.count_facts(), 1)
            self.assertIsNotNone(harness.fact_extractor.get_fact("test_key"))

            ob = harness.obligation_ledger.build_obligation(
                boundary="b1",
                claim="wrapped_claim",
                required_authority="controlled-replay",
            )
            harness.obligation_ledger.attach_evidence(ob["obligation_id"], [ev.evidence_id])
            ob_dict, _unk, _verdict = harness.obligation_ledger.verify_reconstruction(ob["obligation_id"])
            self.assertEqual(ob_dict["obligation_id"], ob["obligation_id"])

        # Transient "database is locked" error retries transparently on newly wrapped methods
        with ChimeraHarness(
            self.state_dir / "retry_state",
            self.managed_dir / "retry_managed",
            max_rss_mb=250,
            max_workers=2,
        ) as harness2:
            ev2 = harness2.evidence_store.record_evidence(
                payload={"retry": "ok"},
                authority="controlled-replay",
                confidence="observed",
                operation="test.sqlite_retry",
            )
            ob2 = harness2.obligation_ledger.build_obligation(
                boundary="b1",
                claim="retry_claim",
                required_authority="controlled-replay",
            )
            harness2.fact_extractor.ingest_fact(
                key="retry_key",
                value="ok",
                provenance="rea_verified",
                evidence_id=ev2.evidence_id,
            )

            orig_read_view = harness2.evidence_store.read_retained_view
            orig_get_ob = harness2.obligation_ledger.get_obligation
            orig_count_facts = harness2.fact_extractor.count_facts
            calls = {"view": 0, "ob": 0, "facts": 0}

            def _flaky_view(*a: Any, **kw: Any) -> Any:
                calls["view"] += 1
                if calls["view"] == 1:
                    raise sqlite3.OperationalError("database is locked")
                return orig_read_view(*a, **kw)

            def _flaky_ob(*a: Any, **kw: Any) -> Any:
                calls["ob"] += 1
                if calls["ob"] == 1:
                    raise sqlite3.OperationalError("database is locked")
                return orig_get_ob(*a, **kw)

            def _flaky_facts(*a: Any, **kw: Any) -> Any:
                calls["facts"] += 1
                if calls["facts"] == 1:
                    raise sqlite3.OperationalError("database is locked")
                return orig_count_facts(*a, **kw)

            setattr(harness2.evidence_store, "read_retained_view", _flaky_view)
            setattr(harness2.obligation_ledger, "get_obligation", _flaky_ob)
            setattr(harness2.fact_extractor, "count_facts", _flaky_facts)

            DaemonRunner._wrap_harness_sqlite(harness2, threading.RLock())

            view_res = harness2.evidence_store.read_retained_view(ev2.to_retained_ref())
            ob_res = harness2.obligation_ledger.get_obligation(ob2["obligation_id"])
            facts_res = harness2.fact_extractor.count_facts()

            self.assertEqual(calls, {"view": 2, "ob": 2, "facts": 2})
            self.assertEqual(view_res["evidence_id"], ev2.evidence_id)
            assert ob_res is not None
            self.assertEqual(ob_res["obligation_id"], ob2["obligation_id"])
            self.assertEqual(facts_res, 1)

    # ------------------------------------------------------------------
    # 8. Tier-5 Adversarial Hardening (Signals mid-urlopen, SIGKILL recovery, Wrapper, Cron edges)
    # ------------------------------------------------------------------

    def test_daemon_sigterm_sigint_during_blocking_llm_urlopen_exits_promptly(
        self,
    ) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(sig=sig.name):
                in_flight = threading.Event()
                release = threading.Event()
                sub_root = self.tmp_dir / f"daemon_sig_block_{sig.name}"
                s_dir = sub_root / "state"
                m_dir = sub_root / "managed"
                ws_dir = sub_root / "ws"
                s_dir.mkdir(parents=True, exist_ok=True)
                m_dir.mkdir(parents=True, exist_ok=True)
                ws_dir.mkdir(parents=True, exist_ok=True)

                class _StallHandler(BaseHTTPRequestHandler):
                    def log_message(self, format: str, *args: Any) -> None:
                        return

                    def do_POST(self) -> None:
                        ln = int(self.headers.get("Content-Length", "0"))
                        _ = self.rfile.read(ln)
                        in_flight.set()
                        release.wait(timeout=10.0)
                        body = json.dumps(
                            {
                                "id": "chatcmpl-stall-d",
                                "model": "mock-stall",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": "late"},
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                        ).encode("utf-8")
                        try:
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(body)))
                            self.end_headers()
                            self.wfile.write(body)
                        except OSError:
                            pass

                class _StallSrv(ThreadingHTTPServer):
                    daemon_threads = True
                    allow_reuse_address = True

                stall_srv = _StallSrv(("127.0.0.1", 0), _StallHandler)
                stall_thread = threading.Thread(
                    target=stall_srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
                )
                stall_thread.start()

                schedules_path = sub_root / "schedules.json"
                reg = ScheduleRegistry(schedules_file=schedules_path)
                sid = reg.create("Stalled daemon task", cron="* * * * *")["schedule"][
                    "schedule_id"
                ]

                env = dict(os.environ)
                env["OPENAI_API_KEY"] = "sk-mock-stall"
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "chimera",
                        "--state-dir",
                        str(s_dir),
                        "--managed-dir",
                        str(m_dir),
                        "daemon",
                        "--schedules-file",
                        str(schedules_path),
                        "--workspace",
                        str(ws_dir),
                        "--poll-interval",
                        "0.1",
                        "--max-workers",
                        "2",
                        "--provider",
                        "openai",
                        "--model",
                        "mock-stall",
                        "--base-url",
                        f"http://127.0.0.1:{stall_srv.server_port}",
                        "--route-mode",
                        "off",
                        "--llm-timeout",
                        "10.0",
                    ],
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
                try:
                    assert proc.stdout is not None
                    first_line = proc.stdout.readline()
                    self.assertIn("Chimera scheduler daemon started", first_line)
                    self.assertTrue(
                        in_flight.wait(timeout=5.0),
                        "Mock LLM did not receive daemon request",
                    )

                    t0 = time.monotonic()
                    proc.send_signal(sig)
                    out_rest, err = proc.communicate(timeout=4.0)
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 3.0, f"{sig.name} hung {elapsed:.2f}s")
                    self.assertEqual(proc.returncode, 0, f"stderr={err}\nout={out_rest}")
                    self.assertNotIn("Traceback", first_line + out_rest + err)
                finally:
                    release.set()
                    if proc.poll() is None:
                        proc.kill()
                        proc.communicate(timeout=2.0)
                    stall_srv.shutdown()
                    stall_thread.join(timeout=2.0)
                    stall_srv.server_close()

                entry = reg.get(sid)
                self.assertIsNotNone(entry)
                assert entry is not None
                self.assertNotEqual(entry["last_status"], "RUNNING")
                self.assertEqual(entry["last_status"], "FAILED")
                self.assertEqual(entry["status"], "ACTIVE")
                self.assertIsNone(entry["last_run_slot"])

                for db_name in ("evidence.db", "audit.db", "memory.db"):
                    with closing(sqlite3.connect(s_dir / db_name)) as conn:
                        rows = conn.execute("PRAGMA integrity_check").fetchall()
                        self.assertEqual(rows, [("ok",)], f"{db_name} corrupt: {rows}")

    def test_daemon_sigkill_mid_running_recovers_and_executes_on_restart(self) -> None:
        in_flight = threading.Event()
        release = threading.Event()
        sub_root = self.tmp_dir / "daemon_sigkill"
        s_dir = sub_root / "state"
        m_dir = sub_root / "managed"
        ws_dir = sub_root / "ws"
        s_dir.mkdir(parents=True, exist_ok=True)
        m_dir.mkdir(parents=True, exist_ok=True)
        ws_dir.mkdir(parents=True, exist_ok=True)

        class _KillStallHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(ln)
                in_flight.set()
                release.wait(timeout=10.0)

        class _StallSrv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        stall_srv = _StallSrv(("127.0.0.1", 0), _KillStallHandler)
        stall_thread = threading.Thread(
            target=stall_srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        stall_thread.start()

        schedules_path = sub_root / "schedules.json"
        past_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        schedules_path.write_text(
            json.dumps(
                {
                    "sched_kill_cron": {
                        "schedule_id": "sched_kill_cron",
                        "prompt": "Recover cron after SIGKILL",
                        "cron": "* * * * *",
                        "delay_seconds": None,
                        "status": "ACTIVE",
                        "created_at": past_iso,
                    },
                    "sched_kill_one": {
                        "schedule_id": "sched_kill_one",
                        "prompt": "Recover oneshot after SIGKILL",
                        "cron": None,
                        "delay_seconds": 1,
                        "status": "ACTIVE",
                        "created_at": past_iso,
                    },
                }
            ),
            encoding="utf-8",
        )

        env = dict(os.environ)
        env["OPENAI_API_KEY"] = "sk-mock-kill"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "chimera",
                "--state-dir",
                str(s_dir),
                "--managed-dir",
                str(m_dir),
                "daemon",
                "--schedules-file",
                str(schedules_path),
                "--workspace",
                str(ws_dir),
                "--poll-interval",
                "0.1",
                "--max-workers",
                "2",
                "--provider",
                "openai",
                "--model",
                "mock-kill",
                "--base-url",
                f"http://127.0.0.1:{stall_srv.server_port}",
                "--route-mode",
                "off",
                "--llm-timeout",
                "10.0",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdout is not None
            _ = proc.stdout.readline()
            self.assertTrue(in_flight.wait(timeout=5.0))
            reg = ScheduleRegistry(schedules_file=schedules_path)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                c_entry = reg.get("sched_kill_cron")
                o_entry = reg.get("sched_kill_one")
                if (
                    c_entry
                    and o_entry
                    and c_entry.get("last_status") == "RUNNING"
                    and o_entry.get("last_status") == "RUNNING"
                ):
                    break
                time.sleep(0.02)
            proc.kill()
            proc.communicate(timeout=3.0)
        finally:
            release.set()
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=2.0)
            stall_srv.shutdown()
            stall_thread.join(timeout=2.0)
            stall_srv.server_close()

        reg_after_kill = ScheduleRegistry(schedules_file=schedules_path)
        self.assertEqual(reg_after_kill.get("sched_kill_cron")["last_status"], "RUNNING")  # type: ignore[index]
        self.assertEqual(reg_after_kill.get("sched_kill_one")["last_status"], "RUNNING")  # type: ignore[index]

        # Restart daemon --once against a responsive mock LLM; both stale RUNNING entries recover & run
        ok_srv = _LocalMockLLMServer(text_only=True)
        self.addCleanup(ok_srv.close)
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "chimera",
                "--json",
                "--state-dir",
                str(s_dir),
                "--managed-dir",
                str(m_dir),
                "daemon",
                "--schedules-file",
                str(schedules_path),
                "--workspace",
                str(ws_dir),
                "--once",
                "--max-workers",
                "2",
                "--provider",
                "openai",
                "--model",
                "mock-recover",
                "--base-url",
                ok_srv.base_url,
                "--route-mode",
                "off",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=20.0,
            env=env,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        summary = json.loads(res.stdout)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["dispatched"], 2)
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(summary["failed"], 0)

        c_done = reg_after_kill.get("sched_kill_cron")
        o_done = reg_after_kill.get("sched_kill_one")
        assert c_done is not None and o_done is not None
        self.assertEqual(c_done["last_status"], "SUCCESS")
        self.assertEqual(c_done["run_count"], 1)
        self.assertEqual(o_done["last_status"], "SUCCESS")
        self.assertEqual(o_done["status"], "COMPLETED")
        self.assertEqual(o_done["run_count"], 1)

    def test_wrapper_direct_invocation_daemon_live_rss_and_max_workers(self) -> None:
        wrapper = pathlib.Path(os.environ.get("HOME", "")) / ".local" / "bin" / "chimera-harness"
        if not wrapper.is_file():
            wrapper = pathlib.Path("/data/data/com.termux/files/home/.local/bin/chimera-harness")
        if not wrapper.is_file():
            self.skipTest("~/.local/bin/chimera-harness wrapper not present on this host")

        srv = _LocalMockLLMServer(text_only=True, delay_sec=0.3)
        self.addCleanup(srv.close)

        schedules_path = self.tmp_dir / "wrapper_schedules.json"
        past_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        schedules_path.write_text(
            json.dumps(
                {
                    f"sched_w{i}": {
                        "schedule_id": f"sched_w{i}",
                        "prompt": f"Wrapper job {i}",
                        "cron": None,
                        "delay_seconds": 1,
                        "status": "ACTIVE",
                        "created_at": past_iso,
                    }
                    for i in range(6)
                }
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["OPENAI_API_KEY"] = "sk-mock-wrapper"
        proc = subprocess.Popen(
            [
                str(wrapper),
                "--state-dir",
                str(self.state_dir),
                "--managed-dir",
                str(self.managed_dir),
                "daemon",
                "--schedules-file",
                str(schedules_path),
                "--workspace",
                str(self.workspace),
                "--poll-interval",
                "0.1",
                "--max-workers",
                "4",
                "--max-rss-mb",
                "250",
                "--provider",
                "openai",
                "--model",
                "mock-wrap",
                "--base-url",
                srv.base_url,
                "--route-mode",
                "off",
            ],
            cwd=str(self.workspace),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdout is not None
            first_line = proc.stdout.readline()
            self.assertIn("max_workers=4", first_line)

            reg = ScheduleRegistry(schedules_file=schedules_path)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                items = reg.list_all()["schedules"]
                if all(it.get("last_status") == "SUCCESS" for it in items):
                    break
                time.sleep(0.05)

            status_path = pathlib.Path(f"/proc/{proc.pid}/status")
            if status_path.is_file():
                status_txt = status_path.read_text(encoding="utf-8", errors="ignore")
                rss_match = re.search(r"VmRSS:\s+(\d+)\s+kB", status_txt)
                self.assertIsNotNone(rss_match)
                assert rss_match is not None
                self.assertLess(int(rss_match.group(1)) / 1024.0, 250.0)

            self.assertGreaterEqual(srv.peak_in_flight, 2)
            self.assertLessEqual(srv.peak_in_flight, 4)

            proc.send_signal(signal.SIGTERM)
            out_rest, err = proc.communicate(timeout=5.0)
            self.assertEqual(proc.returncode, 0, err + out_rest)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=2.0)

    def test_cron_calendar_edges_schedule_registry_validation_and_concurrent_mutations(
        self,
    ) -> None:
        # 1. Leap-day (29 2) & non-existent day (31 2)
        self.assertTrue(
            cron_matches("0 0 29 2 *", datetime(2024, 2, 29, 0, 0, tzinfo=timezone.utc))
        )
        self.assertFalse(
            cron_matches("0 0 29 2 *", datetime(2025, 2, 28, 0, 0, tzinfo=timezone.utc))
        )
        self.assertFalse(
            cron_matches("0 0 31 2 *", datetime(2026, 2, 28, 0, 0, tzinfo=timezone.utc))
        )

        # 2. 0-7 DOW range covers all 7 days {0..6}
        spec_all_dow = parse_cron_expression("0 12 * * 0-7")
        self.assertEqual(spec_all_dow.dows, frozenset({0, 1, 2, 3, 4, 5, 6}))

        # 3. */1 DOM wildcard interaction (dom_wildcard=False triggers OR with non-wildcard DOW)
        spec_step1 = parse_cron_expression("0 12 */1 * 1")
        self.assertFalse(spec_step1.dom_wildcard)
        self.assertFalse(spec_step1.dow_wildcard)
        tue = datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc)
        self.assertTrue(cron_matches(spec_step1, tue))
        self.assertFalse(cron_matches("0 12 * * 1", tue))

        # 4. evaluate_due edge inputs
        now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
        for bad_entry in (
            {"schedule_id": "s1", "status": "ACTIVE", "prompt": "   ", "cron": "* * * * *"},
            {
                "schedule_id": "s2",
                "status": "ACTIVE",
                "prompt": "ok",
                "delay_seconds": 0,
                "created_at": "2026-11-24T11:00:00Z",
            },
            {
                "schedule_id": "s3",
                "status": "ACTIVE",
                "prompt": "ok",
                "delay_seconds": -5,
                "created_at": "2026-11-24T11:00:00Z",
            },
            {
                "schedule_id": "s4",
                "status": "ACTIVE",
                "prompt": "ok",
                "delay_seconds": float("nan"),
                "created_at": "2026-11-24T11:00:00Z",
            },
            {
                "schedule_id": "s5",
                "status": "ACTIVE",
                "prompt": "ok",
                "delay_seconds": 5,
                "created_at": "not-a-timestamp",
            },
        ):
            due, slot = evaluate_due(bad_entry, now_utc=now)
            self.assertFalse(due)
            self.assertIsNone(slot)

        # 5. ScheduleRegistry.create rejects non-integer floats, bools, NaN, <=0
        reg = ScheduleRegistry(schedules_file=self.tmp_dir / "edge_scheds.json")
        for bad_delay in (1.9, 0.5, float("nan"), float("inf"), True, False, 0, -3, "5"):
            with self.assertRaises(ValueError, msg=f"delay_seconds={bad_delay!r}"):
                reg.create("Bad delay", delay_seconds=bad_delay)  # type: ignore[arg-type]

        # 6. Concurrent web ScheduleRegistry (create/cancel) + DaemonRunner mutations
        shared_path = self.tmp_dir / "concurrent_web_daemon.json"
        web_reg = ScheduleRegistry(schedules_file=shared_path)
        initial_ids = [
            web_reg.create(f"Init {i}", cron="* * * * *")["schedule"]["schedule_id"]
            for i in range(6)
        ]
        runner = DaemonRunner(
            self.state_dir,
            self.managed_dir,
            schedules_file=shared_path,
            max_workers=3,
            task_executor=lambda e: (time.sleep(0.02), {"output": e["schedule_id"]})[1],
        )
        errors: list[BaseException] = []

        def _web_mutator() -> None:
            try:
                for i in range(8):
                    web_reg.create(f"Web added {i}", cron="* * * * *")
                for sid in initial_ids[:3]:
                    web_reg.cancel(sid)
            except BaseException as exc:
                errors.append(exc)

        def _daemon_runner() -> None:
            try:
                runner.run(max_ticks=2)
            except BaseException as exc:
                errors.append(exc)

        tw = threading.Thread(target=_web_mutator)
        td = threading.Thread(target=_daemon_runner)
        tw.start()
        td.start()
        tw.join(timeout=10.0)
        td.join(timeout=10.0)
        self.assertEqual(errors, [])

        final_all = web_reg.list_all()
        self.assertEqual(final_all["count"], 14)
        cancelled = [s for s in final_all["schedules"] if s["status"] == "CANCELLED"]
        self.assertEqual(len(cancelled), 3)

    def test_bounded_daemon_executor_shutdown_interruptible_mid_wait_stop_event(
        self,
    ) -> None:
        pool = _BoundedDaemonExecutor(max_workers=2, thread_name_prefix="test-midwait")
        aborted = threading.Event()
        stop_ev = threading.Event()
        started_lock = threading.Lock()
        started_count = 0
        both_started = threading.Event()

        def _slow_task() -> str:
            nonlocal started_count
            with started_lock:
                started_count += 1
                if started_count >= 2:
                    both_started.set()
            aborted.wait(timeout=5.0)
            return "unblocked"

        fut1 = pool.submit(_slow_task)
        fut2 = pool.submit(_slow_task)
        fut3 = pool.submit(_slow_task)
        self.assertTrue(both_started.wait(timeout=3.0))

        def _trigger_stop() -> None:
            time.sleep(0.08)
            stop_ev.set()

        trig_thread = threading.Thread(target=_trigger_stop, daemon=True)
        trig_thread.start()

        t0 = time.monotonic()
        pool.shutdown_interruptible(
            stop_event=stop_ev,
            on_stop=aborted.set,
            cancel_timeout=1.5,
        )
        elapsed = time.monotonic() - t0
        trig_thread.join(timeout=2.0)

        self.assertLess(
            elapsed,
            0.5,
            f"shutdown_interruptible stalled for {elapsed:.3f}s after stop_event",
        )
        self.assertTrue(all(not t.is_alive() for t in pool._threads))
        self.assertEqual(fut1.result(timeout=1.0), "unblocked")
        self.assertEqual(fut2.result(timeout=1.0), "unblocked")
        self.assertTrue(fut3.cancelled())

    def test_in_process_daemon_runner_late_uninterruptible_executor_preserves_failed_state(
        self,
    ) -> None:
        schedules_path = self.tmp_dir / "late_zombie_schedules.json"
        past_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        sid = "sched_late_zombie"
        schedules_path.write_text(
            json.dumps(
                {
                    sid: {
                        "schedule_id": sid,
                        "prompt": "Uninterruptible slow job",
                        "cron": None,
                        "delay_seconds": 1,
                        "status": "ACTIVE",
                        "created_at": past_iso,
                    }
                }
            ),
            encoding="utf-8",
        )

        started = threading.Event()
        executor_done = threading.Event()

        def _slow_uninterruptible(_entry: dict[str, Any]) -> dict[str, Any]:
            started.set()
            time.sleep(1.8)
            executor_done.set()
            return {"output": "late-success"}

        runner = DaemonRunner(
            self.state_dir / "late_state",
            self.managed_dir / "late_managed",
            schedules_file=schedules_path,
            max_workers=1,
            task_executor=_slow_uninterruptible,
        )

        def _stopper() -> None:
            if started.wait(timeout=3.0):
                time.sleep(0.05)
                runner.request_stop()

        stop_thread = threading.Thread(target=_stopper, daemon=True)
        stop_thread.start()
        summary = runner.run(once=True)
        stop_thread.join(timeout=2.0)

        self.assertEqual(summary["dispatched"], 1)
        self.assertEqual(summary["completed"], 0)
        self.assertEqual(summary["failed"], 1)

        reg = ScheduleRegistry(schedules_file=schedules_path)
        imm_entry = reg.get(sid)
        assert imm_entry is not None
        self.assertEqual(imm_entry["last_status"], "FAILED")
        self.assertEqual(imm_entry["run_count"], 0)

        self.assertTrue(executor_done.wait(timeout=4.0))
        time.sleep(0.1)
        late_entry = reg.get(sid)
        assert late_entry is not None
        self.assertEqual(late_entry["last_status"], "FAILED")
        self.assertEqual(late_entry["run_count"], 0)
        self.assertEqual(runner._completed_count, 0)

    def test_daemon_sigterm_during_stalled_httperror_500_body_aborts_promptly(
        self,
    ) -> None:
        srv = socket.create_server(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        err_sent = threading.Event()
        release = threading.Event()
        conns: list[socket.socket] = []

        def _serve_500_stall() -> None:
            try:
                c, _ = srv.accept()
                conns.append(c)
                c.settimeout(2.0)
                try:
                    buf = b""
                    while b"\r\n\r\n" not in buf:
                        part = c.recv(4096)
                        if not part:
                            break
                        buf += part
                    if b"Content-Length:" in buf:
                        head, rest = buf.split(b"\r\n\r\n", 1)
                        for line in head.decode("ascii", errors="ignore").splitlines():
                            if line.lower().startswith("content-length:"):
                                cl = int(line.split(":", 1)[1].strip())
                                while len(rest) < cl:
                                    more = c.recv(4096)
                                    if not more:
                                        break
                                    rest += more
                                break
                except OSError:
                    pass
                c.sendall(
                    b"HTTP/1.1 500 Internal Server Error\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 500\r\n\r\n"
                    b'{"error":"hang'
                )
                err_sent.set()
                release.wait(timeout=10.0)
            except OSError:
                pass

        t_srv = threading.Thread(target=_serve_500_stall, daemon=True)
        t_srv.start()

        sub_root = self.tmp_dir / "daemon_httperror_500_sigterm"
        s_dir = sub_root / "state"
        m_dir = sub_root / "managed"
        ws_dir = sub_root / "ws"
        s_dir.mkdir(parents=True, exist_ok=True)
        m_dir.mkdir(parents=True, exist_ok=True)
        ws_dir.mkdir(parents=True, exist_ok=True)

        schedules_path = sub_root / "schedules.json"
        past_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        sid = "sched_err500_stall"
        schedules_path.write_text(
            json.dumps(
                {
                    sid: {
                        "schedule_id": sid,
                        "prompt": "Trigger stalled HTTP 500 error body",
                        "cron": None,
                        "delay_seconds": 1,
                        "status": "ACTIVE",
                        "created_at": past_iso,
                    }
                }
            ),
            encoding="utf-8",
        )

        env = dict(os.environ)
        env["OPENAI_API_KEY"] = "sk-mock-err500"
        proc = subprocess.Popen(
            [
                sys.executable,
                str(PROJECT_ROOT / "chimera_harness.py"),
                "--state-dir",
                str(s_dir),
                "--managed-dir",
                str(m_dir),
                "daemon",
                "--schedules-file",
                str(schedules_path),
                "--workspace",
                str(ws_dir),
                "--poll-interval",
                "0.1",
                "--max-workers",
                "1",
                "--provider",
                "openai",
                "--model",
                "mock-err500",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--route-mode",
                "off",
                "--llm-timeout",
                "8.0",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        reg = ScheduleRegistry(schedules_file=schedules_path)
        try:
            assert proc.stdout is not None
            first_line = proc.stdout.readline()
            self.assertIn("Chimera scheduler daemon started", first_line)
            self.assertTrue(
                err_sent.wait(timeout=5.0),
                "Mock server did not send HTTP 500 header/partial body to daemon",
            )
            time.sleep(0.05)

            t_sig = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            out_rest, err = proc.communicate(timeout=4.0)
            elapsed_sig = time.monotonic() - t_sig
            self.assertLess(
                elapsed_sig,
                1.0,
                f"daemon SIGTERM during HTTP 500 stall hung {elapsed_sig:.3f}s",
            )
            self.assertEqual(proc.returncode, 0, err + out_rest)
            self.assertNotIn("Traceback", first_line + out_rest + err)
        finally:
            release.set()
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=2.0)
            for c in conns:
                c.close()
            t_srv.join(timeout=2.0)
            srv.close()
            gc.collect()

        entry = reg.get(sid)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry["last_status"], "FAILED")
        self.assertEqual(entry["run_count"], 0)
        self.assertEqual(entry["status"], "ACTIVE")

        for db_name in ("evidence.db", "audit.db", "memory.db"):
            with closing(sqlite3.connect(s_dir / db_name)) as conn:
                rows = conn.execute("PRAGMA integrity_check").fetchall()
                self.assertEqual(rows, [("ok",)], f"{db_name} integrity failed: {rows}")


if __name__ == "__main__":
    unittest.main()
