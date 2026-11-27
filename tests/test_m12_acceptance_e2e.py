"""Opaque-box 4-tier acceptance test suite for Chimera M12 (serve + daemon + compatibility).

Derived strictly from ORIGINAL_REQUEST.md (R1-R3), PROJECT.md (F1-F11 & Interface
Contracts), and TEST_INFRA.md. Zero chimera.* imports; interacts strictly via CLI
subprocesses, HTTP/SSE endpoints, local OpenAI-compatible ThreadingHTTPServer mock,
on-disk JSON/SQLite/artifact contracts, /proc/<pid>/status, and static AST/git checks.
"""

from __future__ import annotations

import ast
from contextlib import closing
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
import urllib.error
import urllib.parse
import urllib.request
import warnings
from typing import Any, Callable, Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
CHIMERA_HARNESS_PY = REPO_ROOT / "chimera_harness.py"
WRAPPER_BIN = Path.home() / ".local" / "bin" / "chimera-harness"
SYSTEM_BZIP2 = Path(
    shutil.which("bzip2") or shutil.which("bunzip2") or "/usr/bin/bzip2"
)

READONLY_BASELINE_SHA256: dict[str, str] = {
    "ARCHITECTURE_DESIGN.md": "b239a612fc04ce9ef18d793dd5a425ba3ebfc611fb74f6a04649c9d39493e34d",
    "RESEARCH_REPORT.md": "54ff47697057939a33482e77c7dee040fe911406c8db3152d67324e30427ac0a",
    "COMPARATIVE_MATRIX.md": "2d6a718b0fb2084cccdb75a4a11da974a9ee0aede3fcfc344a45d3845796f5ad",
    "dag_workboard_engine.py": "098986c4d65a44ee03652b5722d827bf501340b3a7d0f956c37021cf882d6984",
    "sync_harness_drive.sh": "c7f3c4ac177848fcc391641dd7a3c2ee50f2381eb29a238f691bde7f7843f622",
}

M1_OWNED_CODE_AND_BASELINE_FILES: tuple[str, ...] = (
    "ARCHITECTURE_DESIGN.md",
    "RESEARCH_REPORT.md",
    "COMPARATIVE_MATRIX.md",
    "dag_workboard_engine.py",
    "sync_harness_drive.sh",
    ".gitignore",
    "pyproject.toml",
    "chimera/__init__.py",
    "chimera/types.py",
    "chimera/schemas.py",
    "chimera/gates.py",
    "tests/__init__.py",
    "tests/test_m1_foundation.py",
)

AMBIENT_LLM_ENV_KEYS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "NIM_API_KEY",
    "NVIDIA_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "VENICE_API_KEY",
    "API_SERVER_KEY",
    "HERMES_API_KEY",
    "HERMES_API_BASE_URL",
    "HERMES_API_MODEL",
    "HERMES_HOME",
    "CHIMERA_LLM_PROVIDER",
    "CHIMERA_LLM_BASE_URL",
    "CHIMERA_LLM_MODEL",
    "CHIMERA_WEB_TOKEN",
)

EVIDENCE_ID_RE = re.compile(r"^ev_[0-9a-f]{64}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
BOUND_URL_RE = re.compile(r"https?://127\.0\.0\.1:(\d+)")


def _make_chat_response(
    model: str,
    *,
    content: str = "",
    tool_calls: Optional[list[dict[str, Any]]] = None,
    req_idx: int = 1,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls:
        msg["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    return {
        "id": f"chatcmpl_mock_{req_idx}",
        "object": "chat.completion",
        "model": model or "mock-m12",
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 16, "completion_tokens": 24, "total_tokens": 40},
    }


def _native_tool_call(
    call_id: str, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


class _ScriptedOpenAIMockServer:
    """Local pure-stdlib OpenAI-compatible HTTP mock on 127.0.0.1:0."""

    def __init__(
        self,
        *,
        script: Optional[list[dict[str, Any]]] = None,
        responder: Optional[Callable[[dict[str, Any], int], dict[str, Any]]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._script: list[dict[str, Any]] = list(script or [])
        self._responder = responder
        self.requests: list[dict[str, Any]] = []
        self.in_flight: int = 0
        self.peak_in_flight: int = 0
        self._seq: int = 0

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                if self.path not in ("/v1/chat/completions", "/chat/completions"):
                    self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
                    return
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"error": {"message": "Malformed JSON"}})
                    return

                with parent._lock:
                    parent._seq += 1
                    idx = parent._seq
                    parent.in_flight += 1
                    if parent.in_flight > parent.peak_in_flight:
                        parent.peak_in_flight = parent.in_flight
                    parent.requests.append(
                        {
                            "seq": idx,
                            "path": self.path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": body,
                        }
                    )

                try:
                    spec = parent._next_spec(body, idx)
                    if spec.get("delay_sec"):
                        time.sleep(float(spec["delay_sec"]))
                    if "error_status" in spec:
                        status = int(spec["error_status"])
                        msg = str(spec.get("message") or "Simulated upstream LLM error")
                        self._send_json(status, {"error": {"message": msg}})
                        return
                    model = str(body.get("model") or "mock-m12")
                    if spec.get("kind") == "router_json":
                        router_obj = {
                            "selected_tools": spec.get("selected_tools", ["read_file", "save_artifact"]),
                            "selected_skills": spec.get("selected_skills", []),
                            "selected_mcp": spec.get("selected_mcp", []),
                            "execution_mode": spec.get("execution_mode", "solo"),
                            "rationale": spec.get("rationale", "Mock AI router choice."),
                        }
                        payload = _make_chat_response(
                            model,
                            content=json.dumps(router_obj),
                            req_idx=idx,
                        )
                    elif spec.get("kind") == "native_tool_calls":
                        payload = _make_chat_response(
                            model,
                            content=str(spec.get("content") or ""),
                            tool_calls=list(spec.get("tool_calls") or []),
                            req_idx=idx,
                        )
                    else:
                        payload = _make_chat_response(
                            model,
                            content=str(spec.get("content") or "Mock task completed cleanly."),
                            req_idx=idx,
                        )
                    self._send_json(200, payload)
                finally:
                    with parent._lock:
                        parent.in_flight -= 1

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="m12_mock_openai",
            daemon=True,
        )
        self._thread.start()

    def _next_spec(self, body: dict[str, Any], idx: int) -> dict[str, Any]:
        if self._responder is not None:
            return self._responder(body, idx)
        with self._lock:
            if self._script:
                return self._script.pop(0)
        if "tools" not in body:
            return {"kind": "router_json"}
        return {"kind": "text", "content": "Mock verification completed."}

    def set_script(self, items: list[dict[str, Any]]) -> None:
        with self._lock:
            self._script = list(items)

    def snapshot_requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.requests)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class _SSEStreamReader:
    """Non-blocking background SSE event collector over http.client.HTTPConnection."""

    def __init__(self, host: str, port: int, path: str = "/api/events") -> None:
        self.headers: dict[str, str] = {}
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._buffered: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._resp: Optional[http.client.HTTPResponse] = None
        self._conn: Optional[http.client.HTTPConnection] = None
        self._thread: Optional[threading.Thread] = None
        self._reader_exc: Optional[BaseException] = None
        try:
            self._conn = http.client.HTTPConnection(host, port, timeout=10.0)
            self._conn.request("GET", path, headers={"Accept": "text/event-stream"})
            self._resp = self._conn.getresponse()
            if self._resp.status != 200:
                body = self._resp.read().decode("utf-8", errors="replace")
                raise AssertionError(f"Expected 200 from SSE {path}, got {self._resp.status}: {body}")
            self.headers = {k.lower(): v for k, v in self._resp.getheaders()}
        except Exception:
            self.close()
            raise
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        ev_id: Optional[str] = None
        ev_name: str = "message"
        data_lines: list[str] = []
        try:
            while not self._stop.is_set():
                raw = self._resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    if data_lines or ev_id is not None:
                        raw_data = "\n".join(data_lines)
                        try:
                            parsed = json.loads(raw_data)
                        except Exception:
                            parsed = raw_data
                        self.events.put({"id": ev_id, "event": ev_name, "data": parsed})
                    ev_id = None
                    ev_name = "message"
                    data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("id:"):
                    ev_id = line[3:].strip()
                elif line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
        except Exception:
            return

    def _matches_event(self, item: dict[str, Any], event_type: str) -> bool:
        data = item.get("data")
        dtype = data.get("type") if isinstance(data, dict) else None
        return item.get("event") == event_type or dtype == event_type

    def wait_for_event(
        self, event_type: str, *, timeout: float = 10.0
    ) -> dict[str, Any]:
        for idx, item in enumerate(self._buffered):
            if self._matches_event(item, event_type):
                return self._buffered.pop(idx)

        deadline = time.monotonic() + timeout
        seen: list[dict[str, Any]] = list(self._buffered)
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            try:
                item = self.events.get(timeout=min(0.25, rem))
            except queue.Empty:
                continue
            if self._matches_event(item, event_type):
                return item
            self._buffered.append(item)
            seen.append(item)
        raise AssertionError(
            f"Timed out waiting for SSE event {event_type!r}; saw={seen!r}"
        )

    def drain_events(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = list(self._buffered)
        self._buffered.clear()
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        stop_evt = getattr(self, "_stop", None)
        if stop_evt is not None:
            stop_evt.set()
        resp = getattr(self, "_resp", None)
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        thread = getattr(self, "_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)


class _OpaqueAcceptanceBase(unittest.TestCase):
    """Shared isolated workspace, subprocess, HTTP/SSE, and ResourceWarning hygiene."""

    def setUp(self) -> None:
        self._warn_ctx = warnings.catch_warnings()
        self._warn_ctx.__enter__()
        warnings.simplefilter("error", ResourceWarning)
        self.addCleanup(self._cleanup_warnings)

        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m12_e2e_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_root = Path(self._tmp.name)
        self.state_dir = self.tmp_root / "state"
        self.managed_dir = self.tmp_root / "managed"
        self.workspace_dir = self.tmp_root / "workspace"
        self.fake_home = self.tmp_root / "home"
        for d in (self.state_dir, self.managed_dir, self.workspace_dir, self.fake_home):
            d.mkdir(parents=True, exist_ok=True)

    def _cleanup_warnings(self) -> None:
        gc.collect()
        self._warn_ctx.__exit__(None, None, None)

    def make_env(
        self,
        *,
        mock_url: Optional[str] = None,
        extra: Optional[dict[str, str]] = None,
        strip_keys: bool = True,
    ) -> dict[str, str]:
        env = os.environ.copy()
        env["HOME"] = str(self.fake_home)
        if strip_keys:
            for k in AMBIENT_LLM_ENV_KEYS:
                env.pop(k, None)
        if mock_url:
            env["CHIMERA_LLM_BASE_URL"] = mock_url
        if extra:
            env.update(extra)
        return env

    def start_mock(
        self,
        *,
        script: Optional[list[dict[str, Any]]] = None,
        responder: Optional[Callable[[dict[str, Any], int], dict[str, Any]]] = None,
    ) -> _ScriptedOpenAIMockServer:
        srv = _ScriptedOpenAIMockServer(script=script, responder=responder)
        self.addCleanup(srv.close)
        return srv

    def _reap_proc(
        self, proc: subprocess.Popen[str], *, read_pipes: bool = True
    ) -> tuple[str, str]:
        pgid: Optional[int] = None
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=3.5)
            except Exception:
                if pgid is not None:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except OSError:
                        pass
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait(timeout=2.0)
        out = ""
        err = ""
        if read_pipes:
            if proc.stdout is not None:
                try:
                    out = proc.stdout.read() or ""
                except Exception:
                    pass
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.stderr is not None:
                try:
                    err = proc.stderr.read() or ""
                except Exception:
                    pass
                try:
                    proc.stderr.close()
                except Exception:
                    pass
        return out, err

    def run_cli(
        self,
        args: list[str],
        *,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[Path] = None,
        timeout: float = 25.0,
        use_wrapper: bool = False,
    ) -> tuple[int, str, str]:
        exe = [str(WRAPPER_BIN)] if use_wrapper else [sys.executable, str(CHIMERA_HARNESS_PY)]
        cmd = exe + args
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd or self.workspace_dir),
            env=env or self.make_env(),
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
            stdout, stderr = proc.communicate(timeout=3.0)
            raise AssertionError(
                f"CLI command timed out after {timeout}s: {cmd}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
        finally:
            if proc.stdout and not proc.stdout.closed:
                proc.stdout.close()
            if proc.stderr and not proc.stderr.closed:
                proc.stderr.close()
        return proc.returncode, stdout, stderr

    def start_serve(
        self,
        serve_args: Optional[list[str]] = None,
        *,
        pre_args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
        use_wrapper: bool = False,
        timeout: float = 12.0,
    ) -> dict[str, Any]:
        exe = [str(WRAPPER_BIN)] if use_wrapper else [sys.executable, str(CHIMERA_HARNESS_PY)]
        g_args = (
            list(pre_args)
            if pre_args is not None
            else ["--state-dir", str(self.state_dir), "--managed-dir", str(self.managed_dir)]
        )
        s_args = (
            list(serve_args)
            if serve_args is not None
            else [
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--provider",
                "openai",
                "--model",
                "mock-m12",
                "--route-mode",
                "heuristic",
                "--max-workers",
                "4",
                "--max-rss-mb",
                "250",
            ]
        )
        cmd = exe + g_args + ["serve"] + s_args
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.workspace_dir),
            env=env or self.make_env(),
            start_new_session=True,
        )

        lines: list[str] = []
        stderr_lines: list[str] = []
        found_url: list[str] = []
        url_event = threading.Event()

        def _read_out() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                m = BOUND_URL_RE.search(line)
                if m and not found_url:
                    found_url.append(f"http://127.0.0.1:{m.group(1)}")
                    url_event.set()

        def _read_err() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_lines.append(line)

        t_out = threading.Thread(target=_read_out, daemon=True)
        t_err = threading.Thread(target=_read_err, daemon=True)
        t_out.start()
        t_err.start()

        state: dict[str, Any] = {
            "proc": proc,
            "stdout_lines": lines,
            "stderr_lines": stderr_lines,
            "t_out": t_out,
            "t_err": t_err,
            "cleaned": False,
        }

        def _cleanup_serve() -> None:
            if state["cleaned"]:
                return
            state["cleaned"] = True
            try:
                self._reap_proc(proc, read_pipes=False)
            finally:
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                if proc.stdout and not proc.stdout.closed:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if proc.stderr and not proc.stderr.closed:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass

        self.addCleanup(_cleanup_serve)

        if not url_event.wait(timeout=timeout):
            rc = proc.poll()
            _cleanup_serve()
            self.fail(
                f"serve failed to print bound URL within {timeout}s (rc={rc}).\n"
                f"STDOUT:\n{''.join(lines)}\nSTDERR:\n{''.join(stderr_lines)}"
            )

        base_url = found_url[0]
        port = int(base_url.rsplit(":", 1)[1])
        deadline = time.monotonic() + 8.0
        last_err = ""
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                _cleanup_serve()
                self.fail(
                    f"serve exited early with code {proc.returncode}.\n"
                    f"STDOUT:\n{''.join(lines)}\nSTDERR:\n{''.join(stderr_lines)}"
                )
            try:
                status, _, body = self.http_json(base_url, "GET", "/api/health", timeout=2.0)
                if status == 200 and body.get("ok") is True:
                    state["base_url"] = base_url
                    state["port"] = port
                    return state
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.08)

        _cleanup_serve()
        self.fail(f"serve /api/health did not become ready ({last_err}).")
        return state  # unreachable

    def stop_serve_and_verify(self, state: dict[str, Any]) -> None:
        proc: subprocess.Popen[str] = state["proc"]
        state["cleaned"] = True
        pgid: Optional[int] = None
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None
        rc: Optional[int] = None
        try:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                rc = proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                if pgid is not None:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except OSError:
                        pass
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait(timeout=2.0)
                self.fail("serve did not exit cleanly on SIGTERM within 4s")
        finally:
            state["t_out"].join(timeout=2.0)
            state["t_err"].join(timeout=2.0)
            if proc.stdout and not proc.stdout.closed:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.stderr and not proc.stderr.closed:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
        self.assertIn(rc, (0, -signal.SIGTERM), f"Unexpected serve exit code: {rc}")
        joined = "".join(state["stdout_lines"]) + "\n" + "".join(state["stderr_lines"])
        self.assertNotIn("Traceback (most recent call last):", joined)

    def http_request(
        self,
        base_url: str,
        method: str,
        path: str,
        *,
        json_body: Optional[dict[str, Any]] = None,
        raw_body: Optional[bytes] = None,
        headers: Optional[dict[str, str]] = None,
        timeout: float = 20.0,
    ) -> tuple[int, dict[str, str], bytes]:
        url = f"{base_url}{path}"
        hdrs = dict(headers or {})
        data: Optional[bytes] = raw_body
        if json_body is not None:
            data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return int(resp.status), resp_headers, resp.read()
        except urllib.error.HTTPError as exc:
            try:
                resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
                body = exc.read()
                return int(exc.code), resp_headers, body
            finally:
                exc.close()

    def http_json(
        self,
        base_url: str,
        method: str,
        path: str,
        *,
        json_body: Optional[dict[str, Any]] = None,
        raw_body: Optional[bytes] = None,
        timeout: float = 20.0,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        status, hdrs, raw = self.http_request(
            base_url,
            method,
            path,
            json_body=json_body,
            raw_body=raw_body,
            timeout=timeout,
        )
        parsed = json.loads(raw.decode("utf-8"))
        self.assertIsInstance(parsed, dict)
        return status, hdrs, parsed

    def open_sse(self, port: int, path: str = "/api/events") -> _SSEStreamReader:
        reader = _SSEStreamReader("127.0.0.1", port, path=path)
        self.addCleanup(reader.close)
        return reader

    def read_proc_status(self, pid: int) -> dict[str, float]:
        status_path = Path(f"/proc/{pid}/status")
        text = status_path.read_text(encoding="utf-8")
        vm_rss_kb = 0
        threads = 0
        for line in text.splitlines():
            if line.startswith("VmRSS:"):
                vm_rss_kb = int(line.split()[1])
            elif line.startswith("Threads:"):
                threads = int(line.split()[1])
        return {"vm_rss_mb": vm_rss_kb / 1024.0, "threads": float(threads)}

    def write_schedules_file(
        self, entries: dict[str, dict[str, Any]], *, path: Optional[Path] = None
    ) -> Path:
        target = path or (self.state_dir / "schedules.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        return target

    def read_schedules_file(self, path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
        target = path or (self.state_dir / "schedules.json")
        return json.loads(target.read_text(encoding="utf-8"))

    def wait_safe_utc_minute(self, min_remaining_sec: int = 8) -> datetime:
        now = datetime.now(timezone.utc)
        if now.second >= 60 - min_remaining_sec:
            sleep_for = (60 - now.second) + 0.25
            time.sleep(sleep_for)
            now = datetime.now(timezone.utc)
        return now

    def query_evidence_db(self, state_dir: Optional[Path] = None) -> list[dict[str, Any]]:
        db_path = (state_dir or self.state_dir) / "evidence.db"
        self.assertTrue(db_path.is_file(), f"Missing evidence.db at {db_path}")
        with closing(sqlite3.connect(str(db_path), timeout=10.0)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT evidence_id, sha256, authority, confidence, operation, subject_path, byte_length, created_at "
                "FROM evidence_bundles ORDER BY rowid ASC"
            ).fetchall()
            return [dict(r) for r in rows]


# ==============================================================================
# TIER 1 — FEATURE COVERAGE (F1-F11)
# ==============================================================================


class TestM12Tier1FeatureCoverage(_OpaqueAcceptanceBase):
    """Tier 1 isolated equivalence-class checks for every feature F1-F11."""

    def test_t1_f1_serve_startup_port0_health_caps_and_wrapper(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)

        # Launch with --state-dir before subcommand, --port 0, custom model & caps
        srv = self.start_serve(
            serve_args=[
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--provider",
                "openai",
                "--model",
                "custom-m12",
                "--route-mode",
                "heuristic",
                "--max-turns",
                "6",
                "--max-workers",
                "4",
                "--max-rss-mb",
                "250",
            ],
            env=env,
        )
        status, hdrs, health = self.http_json(srv["base_url"], "GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertIn("application/json", hdrs.get("content-type", ""))
        self.assertTrue(health.get("ok"))
        self.assertEqual(health.get("host"), "127.0.0.1")
        self.assertEqual(health.get("port"), srv["port"])
        self.assertEqual(health.get("provider"), "openai")
        self.assertEqual(health.get("model"), "custom-m12")
        self.assertEqual(health.get("route_mode"), "heuristic")
        self.assertLessEqual(health.get("max_workers", 99), 4)
        self.assertLessEqual(health.get("max_rss_mb", 999), 250)
        self.assertLess(health.get("rss_mb", 999.0), 250.0)

        proc_info = self.read_proc_status(srv["proc"].pid)
        self.assertGreater(proc_info["vm_rss_mb"], 0.0)
        self.assertLess(proc_info["vm_rss_mb"], 250.0)
        self.stop_serve_and_verify(srv)

        # Shared parent parser parity: --state-dir AFTER serve + --json flag + wrapper
        if WRAPPER_BIN.is_file():
            rc, out, err = self.run_cli(["serve", "--help"], env=env, use_wrapper=True)
            self.assertEqual(rc, 0, err)
            self.assertIn("--port", out)
            srv2 = self.start_serve(
                pre_args=["--json"],
                serve_args=[
                    "--state-dir",
                    str(self.state_dir / "after"),
                    "--managed-dir",
                    str(self.managed_dir / "after"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--provider",
                    "openai",
                ],
                env=env,
                use_wrapper=True,
            )
            json_lines = []
            for raw_line in srv2["stdout_lines"]:
                stripped = raw_line.strip()
                if stripped.startswith("{"):
                    json_lines.append(json.loads(stripped))
            self.assertTrue(
                json_lines,
                f"Expected JSON startup output with --json; stdout={''.join(srv2['stdout_lines'])!r}",
            )
            self.assertIsInstance(json_lines[0], dict)
            self.assertEqual(json_lines[0].get("port"), srv2["port"])
            self.stop_serve_and_verify(srv2)

    def test_t1_f2_mobile_spa_html_viewport_offline_and_controls(self) -> None:
        mock = self.start_mock()
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))

        status, hdrs, raw = self.http_request(srv["base_url"], "GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", hdrs.get("content-type", ""))
        html = raw.decode("utf-8")

        # Mobile viewport meta & zero external CDN dependencies
        self.assertRegex(
            html,
            re.compile(r'<meta[^>]+name=["\']viewport["\'][^>]+width=device-width', re.I),
        )
        self.assertIsNone(
            re.search(r'<(?:script|link)[^>]+(?:src|href)=["\']https?://', html, re.I),
            "Mobile SPA must be offline-capable with zero external CDN script/link tags",
        )

        # Interactive UI controls & API wiring for all 5 required panels
        for api_ref in (
            "/api/chat",
            "/api/events",
            "/api/checklist",
            "/api/artifacts",
            "/api/evidence",
            "/api/providers",
            "/api/provider",
        ):
            self.assertIn(api_ref, html, f"SPA missing interactive wiring for {api_ref}")
        self.assertRegex(html, re.compile(r"<(?:textarea|input)\b", re.I))
        self.assertRegex(html, re.compile(r"<select\b", re.I))
        self.assertRegex(html, re.compile(r"<button\b", re.I))
        self.stop_serve_and_verify(srv)

    def test_t1_f3_f4_f5_f6_live_chat_sse_checklist_artifacts_and_evidence(self) -> None:
        mock = self.start_mock(
            script=[
                # Turn 1: native OpenAI tool_calls -> update_steps
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "call_1",
                            "update_steps",
                            {
                                "steps": [
                                    {"title": "Analyze workspace", "status": "in_progress"},
                                    {"title": "Publish artifact", "status": "pending"},
                                ]
                            },
                        )
                    ],
                },
                # Turn 2: <chimera_tool> fallback -> save_artifact + update_steps done
                {
                    "kind": "text",
                    "content": (
                        "<chimera_tool>"
                        + json.dumps(
                            [
                                {
                                    "name": "save_artifact",
                                    "arguments": {
                                        "name": "m12_report.md",
                                        "content": "# M12 Acceptance\nVerified end-to-end.",
                                        "summary": "Tier 1 acceptance artifact",
                                    },
                                },
                                {
                                    "name": "update_steps",
                                    "arguments": {
                                        "steps": [
                                            {"title": "Analyze workspace", "status": "done"},
                                            {"title": "Publish artifact", "status": "done"},
                                        ]
                                    },
                                },
                            ]
                        )
                        + "</chimera_tool>"
                    ),
                },
                # Turn 3: clean final answer (no future-tense promises)
                {
                    "kind": "text",
                    "content": "M12 acceptance workflow completed and verified.",
                },
            ]
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))

        # Check ?once=1 SSE snapshot endpoint works without blocking
        once_status, once_hdrs, once_raw = self.http_request(
            srv["base_url"], "GET", "/api/events?once=1", timeout=5.0
        )
        self.assertEqual(once_status, 200)
        self.assertIn("text/event-stream", once_hdrs.get("content-type", ""))
        self.assertNotIn(b"Traceback", once_raw)

        # Open live streaming SSE reader concurrently
        sse = self.open_sse(srv["port"], "/api/events")
        self.assertIn("text/event-stream", sse.headers.get("content-type", ""))

        # F3: Submit chat turn
        chat_status, _, chat_res = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Analyze workspace and save report", "max_turns": 8},
            timeout=20.0,
        )
        self.assertEqual(chat_status, 200)
        self.assertTrue(chat_res.get("ok"))
        self.assertIn("M12 acceptance workflow completed", chat_res.get("answer", ""))
        self.assertTrue(chat_res.get("turn_id"))
        self.assertIsInstance(chat_res.get("routing"), dict)
        self.assertEqual(chat_res.get("provider"), "openai")
        self.assertEqual(chat_res.get("model"), "mock-m12")
        self.assertGreaterEqual(len(chat_res.get("tool_history", [])), 3)
        ev_ids = chat_res.get("evidence_ids", [])
        self.assertGreaterEqual(len(ev_ids), 1)
        self.assertRegex(ev_ids[0], EVIDENCE_ID_RE)

        # F3: Chat history
        h_status, _, hist = self.http_json(srv["base_url"], "GET", "/api/chat/history")
        self.assertEqual(h_status, 200)
        self.assertGreaterEqual(len(hist.get("messages", [])), 2)
        self.assertGreaterEqual(len(hist.get("turns", [])), 1)

        # F4: Real-time SSE events received on live stream + events/history
        for expected_ev in (
            "capabilities_selected",
            "turn_start",
            "tool_call",
            "steps_updated",
            "tool_result",
            "final_answer",
        ):
            frame = sse.wait_for_event(expected_ev, timeout=5.0)
            self.assertIsInstance(frame.get("data"), dict)

        eh_status, _, ev_hist = self.http_json(srv["base_url"], "GET", "/api/events/history")
        self.assertEqual(eh_status, 200)
        hist_types = {e.get("type") for e in ev_hist.get("events", []) if isinstance(e, dict)}
        self.assertTrue(
            {"capabilities_selected", "turn_start", "tool_call", "steps_updated", "tool_result", "final_answer"}.issubset(
                hist_types
            )
        )

        # F4: ?once=1 after events exist returns framed SSE data non-blockingly and closes cleanly
        post_once_status, post_once_hdrs, post_once_raw = self.http_request(
            srv["base_url"], "GET", "/api/events?once=1", timeout=5.0
        )
        self.assertEqual(post_once_status, 200)
        self.assertIn("text/event-stream", post_once_hdrs.get("content-type", ""))
        self.assertNotIn(b"Traceback", post_once_raw)
        self.assertIn(b"data:", post_once_raw)

        # F5: Checklist view
        c_status, _, chk = self.http_json(srv["base_url"], "GET", "/api/checklist")
        self.assertEqual(c_status, 200)
        steps = chk.get("steps", [])
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0]["title"], "Analyze workspace")
        self.assertEqual(steps[0]["status"], "done")
        self.assertEqual(steps[1]["status"], "done")

        # F6: Artifact list + read + SHA-256 verification
        al_status, _, art_list = self.http_json(srv["base_url"], "GET", "/api/artifacts")
        self.assertEqual(al_status, 200)
        art_names = [a.get("name") for a in art_list.get("artifacts", [])]
        self.assertIn("m12_report.md", art_names)

        ar_status, _, art_detail = self.http_json(
            srv["base_url"], "GET", "/api/artifacts/m12_report.md"
        )
        self.assertEqual(ar_status, 200)
        expected_content = "# M12 Acceptance\nVerified end-to-end."
        expected_sha = hashlib.sha256(expected_content.encode("utf-8")).hexdigest()
        self.assertEqual(art_detail.get("name"), "m12_report.md")
        self.assertEqual(art_detail.get("content"), expected_content)
        self.assertEqual(art_detail.get("sha256"), expected_sha)
        self.assertEqual(art_detail.get("bytes"), len(expected_content.encode("utf-8")))

        # F6: Evidence list + read + direct SQLite reconciliation
        el_status, _, ev_list = self.http_json(srv["base_url"], "GET", "/api/evidence")
        self.assertEqual(el_status, 200)
        listed_ids = [e.get("evidence_id") for e in ev_list.get("evidence", [])]
        self.assertIn(ev_ids[0], listed_ids)

        ed_status, _, ev_detail = self.http_json(
            srv["base_url"], "GET", f"/api/evidence/{ev_ids[0]}"
        )
        self.assertEqual(ed_status, 200)
        rec = ev_detail.get("evidence", {})
        self.assertEqual(rec.get("evidence_id"), ev_ids[0])
        self.assertRegex(rec.get("sha256", ""), SHA256_HEX_RE)
        db_rows = self.query_evidence_db()
        self.assertIn(ev_ids[0], {r["evidence_id"] for r in db_rows})

        sse.close()
        self.stop_serve_and_verify(srv)

    def test_t1_f7_provider_list_and_dynamic_switch(self) -> None:
        mock1 = self.start_mock(
            script=[{"kind": "text", "content": "Reply from mock one."}]
        )
        mock2 = self.start_mock(
            script=[
                {"kind": "router_json", "selected_tools": ["read_file"], "execution_mode": "solo"},
                {"kind": "text", "content": "Reply from switched mock two."},
            ]
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock1.base_url))

        p_status, _, provs = self.http_json(srv["base_url"], "GET", "/api/providers")
        self.assertEqual(p_status, 200)
        self.assertEqual(provs.get("active_provider"), "openai")
        self.assertEqual(provs.get("active_model"), "mock-m12")
        self.assertEqual(provs.get("route_mode"), "heuristic")
        self.assertIn("openai", provs.get("supported_providers", []))
        self.assertIsInstance(provs.get("default_models"), dict)
        self.assertIsInstance(provs.get("ready_providers"), list)
        self.assertIsInstance(provs.get("providers"), dict)

        # Switch model, base_url, and route_mode dynamically
        sw_status, _, sw = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={
                "provider": "openai",
                "model": "mock-m12-switched",
                "base_url": mock2.base_url,
                "route_mode": "ai",
            },
        )
        self.assertEqual(sw_status, 200)
        self.assertEqual(sw.get("active_model"), "mock-m12-switched")
        self.assertEqual(sw.get("route_mode"), "ai")

        # Verify health reflects updated configuration
        _, _, health = self.http_json(srv["base_url"], "GET", "/api/health")
        self.assertEqual(health.get("model"), "mock-m12-switched")
        self.assertEqual(health.get("route_mode"), "ai")

        # Verify chat now uses mock2 + AI router complete() + switched model
        c_status, _, chat_res = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Inspect project readme"},
        )
        self.assertEqual(c_status, 200)
        self.assertIn("switched mock two", chat_res.get("answer", ""))
        reqs2 = mock2.snapshot_requests()
        self.assertGreaterEqual(len(reqs2), 2)
        self.assertNotIn("tools", reqs2[0]["body"])
        self.assertIn("tools", reqs2[1]["body"])
        self.assertEqual(reqs2[1]["body"].get("model"), "mock-m12-switched")
        self.assertEqual(len(mock1.snapshot_requests()), 0)
        self.stop_serve_and_verify(srv)

    def test_t1_f8_daemon_once_max_ticks_schedules_file_wrapper_and_signals(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)

        # --once --json on empty state
        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "--managed-dir",
                str(self.managed_dir),
                "daemon",
                "--once",
                "--provider",
                "openai",
                "--model",
                "mock-m12",
            ],
            env=env,
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        self.assertNotIn("Traceback (most recent call last):", out + err)
        payload = json.loads(out)
        self.assertTrue(payload.get("ok"))

        # --max-ticks 2 --poll-interval 0.1
        rc2, out2, err2 = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "--managed-dir",
                str(self.managed_dir),
                "daemon",
                "--max-ticks",
                "2",
                "--poll-interval",
                "0.1",
                "--provider",
                "openai",
            ],
            env=env,
        )
        self.assertEqual(rc2, 0, f"stderr={err2}\nstdout={out2}")
        p2 = json.loads(out2)
        self.assertEqual(p2.get("ticks", p2.get("ticks_completed")), 2)

        # --schedules-file custom path
        custom_sched = self.tmp_root / "custom_dir" / "my_schedules.json"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.write_schedules_file(
            {
                "sched_custom000001": {
                    "schedule_id": "sched_custom000001",
                    "prompt": "Run custom schedules file task",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                }
            },
            path=custom_sched,
        )
        rc3, out3, err3 = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--schedules-file",
                str(custom_sched),
                "--once",
                "--provider",
                "openai",
            ],
            env=env,
        )
        self.assertEqual(rc3, 0, f"stderr={err3}\nstdout={out3}")
        updated_custom = self.read_schedules_file(custom_sched)
        self.assertEqual(updated_custom["sched_custom000001"]["run_count"], 1)

        # Wrapper binary + --state-dir AFTER daemon
        if WRAPPER_BIN.is_file():
            rc_w, out_w, err_w = self.run_cli(
                [
                    "daemon",
                    "--once",
                    "--json",
                    "--state-dir",
                    str(self.state_dir / "wrap"),
                    "--provider",
                    "openai",
                ],
                env=env,
                use_wrapper=True,
            )
            self.assertEqual(rc_w, 0, f"stderr={err_w}\nstdout={out_w}")

        # Long-running daemon graceful SIGINT and SIGTERM shutdown
        for sig in (signal.SIGINT, signal.SIGTERM):
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(CHIMERA_HARNESS_PY),
                    "--state-dir",
                    str(self.state_dir),
                    "daemon",
                    "--poll-interval",
                    "0.15",
                    "--provider",
                    "openai",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(self.workspace_dir),
                env=env,
                start_new_session=True,
            )
            out_lines: list[str] = []
            err_lines: list[str] = []
            started_evt = threading.Event()

            def _read_d_out() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    out_lines.append(line)
                    if "Chimera scheduler daemon started" in line:
                        started_evt.set()

            def _read_d_err() -> None:
                assert proc.stderr is not None
                for line in proc.stderr:
                    err_lines.append(line)

            t_out = threading.Thread(target=_read_d_out, daemon=True)
            t_err = threading.Thread(target=_read_d_err, daemon=True)
            t_out.start()
            t_err.start()
            try:
                self.assertTrue(
                    started_evt.wait(timeout=12.0),
                    f"Daemon did not print startup banner within 12s (rc={proc.poll()})\n"
                    f"STDOUT:\n{''.join(out_lines)}\nSTDERR:\n{''.join(err_lines)}",
                )
                time.sleep(0.05)
                self.assertIsNone(proc.poll(), "Daemon exited prematurely")
                proc.send_signal(sig)
                rc_s = proc.wait(timeout=5.0)
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                self.assertIn(rc_s, (0, -sig))
                joined = "".join(out_lines) + "\n" + "".join(err_lines)
                self.assertNotIn("Traceback (most recent call last):", joined)
            finally:
                self._reap_proc(proc, read_pipes=False)
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                if proc.stdout and not proc.stdout.closed:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if proc.stderr and not proc.stderr.closed:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass

    def test_t1_f9_cron_due_nondue_syntax_sunday_dom_dow_and_delay(self) -> None:
        now = self.wait_safe_utc_minute(min_remaining_sec=15)
        past_iso = (now - timedelta(seconds=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Standard cron DOW: 0 = Sunday, 1 = Monday, ..., 6 = Saturday
        cron_dow = (now.weekday() + 1) % 7
        non_cron_dow = (cron_dow + 1) % 7
        non_dom = (now.day % 28) + 1
        non_min = (now.minute + 30) % 60
        non_month = (now.month % 12) + 1
        min_list = f"{now.minute},{(now.minute + 1) % 60}"
        hour_range = f"{max(0, now.hour - 1)}-{min(23, now.hour + 1)}"

        mock = self.start_mock(
            responder=lambda body, idx: {
                "kind": "text",
                "content": f"Executed cron/delay task {idx}.",
            }
        )
        entries: dict[str, dict[str, Any]] = {
            "sched_due_star01": {
                "schedule_id": "sched_due_star01",
                "prompt": "Star cron due",
                "cron": "* * * * *",
                "delay_seconds": None,
                "status": "ACTIVE",
                "created_at": now_iso,
            },
            "sched_due_exact2": {
                "schedule_id": "sched_due_exact2",
                "prompt": "Exact UTC + range/list/step due",
                "cron": f"{min_list} {hour_range}/1 {now.day} {now.month} *",
                "delay_seconds": None,
                "status": "ACTIVE",
                "created_at": now_iso,
            },
            "sched_due_dom_or": {
                "schedule_id": "sched_due_dom_or",
                "prompt": "DOM matches while DOW does not (OR semantics)",
                "cron": f"*/1 * {now.day} * {non_cron_dow}",
                "delay_seconds": None,
                "status": "ACTIVE",
                "created_at": now_iso,
            },
            "sched_due_dow_or": {
                "schedule_id": "sched_due_dow_or",
                "prompt": "DOW matches while DOM does not (OR semantics)",
                "cron": f"* * {non_dom} * {7 if cron_dow == 0 else cron_dow}",
                "delay_seconds": None,
                "status": "ACTIVE",
                "created_at": now_iso,
            },
            "sched_nondue_min": {
                "schedule_id": "sched_nondue_min",
                "prompt": "Non-due minute",
                "cron": f"{non_min} * * * *",
                "delay_seconds": None,
                "status": "ACTIVE",
                "created_at": now_iso,
            },
            "sched_nondue_mon": {
                "schedule_id": "sched_nondue_mon",
                "prompt": "Non-due month",
                "cron": f"* * * {non_month} *",
                "delay_seconds": None,
                "status": "ACTIVE",
                "created_at": now_iso,
            },
            "sched_delay_due1": {
                "schedule_id": "sched_delay_due1",
                "prompt": "Due one-shot delay",
                "cron": None,
                "delay_seconds": 5,
                "status": "ACTIVE",
                "created_at": past_iso,
            },
            "sched_delay_wait": {
                "schedule_id": "sched_delay_wait",
                "prompt": "Future one-shot delay",
                "cron": None,
                "delay_seconds": 3600,
                "status": "ACTIVE",
                "created_at": now_iso,
            },
        }
        self.write_schedules_file(entries)

        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--once",
                "--max-workers",
                "4",
                "--provider",
                "openai",
            ],
            env=self.make_env(mock_url=mock.base_url),
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        res = self.read_schedules_file()

        for due_id in ("sched_due_star01", "sched_due_exact2", "sched_due_dom_or", "sched_due_dow_or"):
            self.assertEqual(res[due_id].get("run_count"), 1, f"{due_id} should run once")
            self.assertEqual(res[due_id].get("status"), "ACTIVE")
        self.assertEqual(res["sched_delay_due1"].get("run_count"), 1)
        self.assertEqual(res["sched_delay_due1"].get("status"), "COMPLETED")

        for skip_id in ("sched_nondue_min", "sched_nondue_mon", "sched_delay_wait"):
            self.assertEqual(res[skip_id].get("run_count", 0), 0, f"{skip_id} must not run")
            self.assertEqual(res[skip_id].get("status"), "ACTIVE")

    def test_t1_f10_execution_state_dedup_skip_failure_and_registry_compat(self) -> None:
        now = self.wait_safe_utc_minute(min_remaining_sec=15)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        past_iso = (now - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")

        def _responder(body: dict[str, Any], idx: int) -> dict[str, Any]:
            user_txt = str(body["messages"][-1]["content"])
            if "FORCE_UPSTREAM_FAIL" in user_txt:
                return {"error_status": 500, "message": "Simulated schedule failure"}
            if "[TOOL RESULT:" in user_txt:
                return {"kind": "text", "content": "Schedule run succeeded cleanly."}
            return {
                "kind": "native_tool_calls",
                "tool_calls": [
                    _native_tool_call(
                        f"call_f10_{idx}",
                        "save_artifact",
                        {
                            "name": "t1_f10_sched.md",
                            "content": "# F10 Dedup Run\nTool evidence recorded.",
                            "summary": "F10 execution state artifact",
                        },
                    )
                ],
            }

        mock = self.start_mock(responder=_responder)
        self.write_schedules_file(
            {
                "sched_dedup00001": {
                    "schedule_id": "sched_dedup00001",
                    "prompt": "Dedup test task",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                },
                "sched_fail000002": {
                    "schedule_id": "sched_fail000002",
                    "prompt": "FORCE_UPSTREAM_FAIL task",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                },
                "sched_done000003": {
                    "schedule_id": "sched_done000003",
                    "prompt": "Already completed oneshot",
                    "cron": None,
                    "delay_seconds": 5,
                    "status": "COMPLETED",
                    "created_at": past_iso,
                    "run_count": 1,
                },
                "sched_canc000004": {
                    "schedule_id": "sched_canc000004",
                    "prompt": "Cancelled cron",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "CANCELLED",
                    "created_at": past_iso,
                    "run_count": 0,
                },
            }
        )

        # Run 3 ticks in same UTC minute -> dedup must guarantee run_count == 1
        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--max-ticks",
                "3",
                "--poll-interval",
                "0.1",
                "--provider",
                "openai",
            ],
            env=self.make_env(mock_url=mock.base_url),
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        res = self.read_schedules_file()

        ok_entry = res["sched_dedup00001"]
        self.assertEqual(ok_entry["run_count"], 1)
        self.assertEqual(
            ok_entry["last_status"],
            "SUCCESS",
            f"last_error={ok_entry.get('last_error')!r}",
        )
        self.assertTrue(ok_entry["last_run_at"])
        self.assertEqual(ok_entry["last_run_slot"], now.strftime("%Y-%m-%dT%H:%M"))
        self.assertIsNone(ok_entry["last_error"])
        self.assertIn("Schedule run succeeded cleanly", ok_entry["last_output"])
        ok_ev_id = ok_entry.get("last_evidence_id") or ""
        self.assertRegex(ok_ev_id, EVIDENCE_ID_RE)
        db_ids = {r["evidence_id"] for r in self.query_evidence_db()}
        self.assertIn(ok_ev_id, db_ids)
        self.assertTrue((self.state_dir / "artifacts" / "t1_f10_sched.md").is_file())

        fail_entry = res["sched_fail000002"]
        self.assertEqual(fail_entry["run_count"], 1)
        self.assertEqual(fail_entry["last_status"], "FAILED")
        self.assertTrue(fail_entry.get("last_error"))

        self.assertEqual(res["sched_done000003"]["run_count"], 1)
        self.assertEqual(res["sched_canc000004"]["run_count"], 0)

        # Backwards compatibility: existing schedule_task list via CLI/chat keeps working
        # Verify original fields are preserved cleanly
        for sid, item in res.items():
            self.assertEqual(item["schedule_id"], sid)
            self.assertIn("prompt", item)
            self.assertIn("status", item)
            self.assertIn("created_at", item)

    def test_t1_f11_stdlib_ast_hygiene_and_pyproject(self) -> None:
        pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject_data["project"]["dependencies"], [])

        forbidden_tmp = chr(47) + "t" + "mp"
        stdlib_mods = sys.stdlib_module_names
        chimera_files = sorted((REPO_ROOT / "chimera").glob("*.py"))
        self.assertTrue((REPO_ROOT / "chimera" / "scheduler.py").is_file(), "Missing chimera/scheduler.py")
        self.assertTrue((REPO_ROOT / "chimera" / "web_server.py").is_file(), "Missing chimera/web_server.py")

        for py_file in chimera_files + [Path(__file__)]:
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_tmp, src, f"Hardcoded temp literal in {py_file}")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        allowed = stdlib_mods if py_file == Path(__file__) else (stdlib_mods | {"chimera"})
                        self.assertIn(top, allowed, f"Non-stdlib import {top!r} in {py_file}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        allowed = stdlib_mods if py_file == Path(__file__) else (stdlib_mods | {"chimera"})
                        self.assertIn(top, allowed, f"Non-stdlib import {top!r} in {py_file}")
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, ("eval", "exec"), str(py_file))
                    elif (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "os"
                    ):
                        self.assertNotIn(node.func.attr, ("system", "popen"), str(py_file))
                elif isinstance(node, ast.Raise) and isinstance(node.exc, (ast.Call, ast.Name)):
                    exc_name = (
                        node.exc.id
                        if isinstance(node.exc, ast.Name)
                        else (node.exc.func.id if isinstance(node.exc.func, ast.Name) else "")
                    )
                    self.assertNotEqual(exc_name, "NotImplementedError", str(py_file))

    def test_t1_f11_baseline_sha256_self_check_and_existing_cli(self) -> None:
        # Workspace must never contain .agents/teamwork/
        self.assertFalse((REPO_ROOT / ".agents" / "teamwork").exists())

        # Readonly baseline SHA-256 integrity
        for rel, expected_sha in READONLY_BASELINE_SHA256.items():
            actual_sha = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"Baseline file modified: {rel}")

        # M1 owned files clean in git status
        git_proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *M1_OWNED_CODE_AND_BASELINE_FILES],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(git_proc.returncode, 0, git_proc.stderr)
        self.assertEqual(git_proc.stdout.strip(), "", f"M1 files dirty: {git_proc.stdout}")

        # tests_e2e --self-check passes 11/11
        sc_proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tests_e2e" / "run_e2e.py"), "--self-check"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=20.0,
            check=False,
        )
        self.assertEqual(sc_proc.returncode, 0, sc_proc.stdout + sc_proc.stderr)
        self.assertIn("150 opaque-box E2E tests verified", sc_proc.stdout)

        # Existing CLI subcommands remain intact
        env = self.make_env()
        for cli_args in (
            ["--version"],
            ["--json", "--state-dir", str(self.state_dir), "capabilities"],
            ["--json", "--state-dir", str(self.state_dir), "ingress", "--prompt", "Inspect README"],
        ):
            rc, out, err = self.run_cli(cli_args, env=env)
            self.assertEqual(rc, 0, f"cmd={cli_args}\nstderr={err}\nstdout={out}")
            self.assertNotIn("Traceback (most recent call last):", out + err)


# ==============================================================================
# TIER 2 — BOUNDARY VALUE ANALYSIS & NEGATIVE TESTING
# ==============================================================================


class TestM12Tier2BoundaryAndNegative(_OpaqueAcceptanceBase):
    """Tier 2 out-of-range caps, malformed inputs, security guards, and fault tolerance."""

    def test_t2_cap_rejection_serve_and_daemon(self) -> None:
        env = self.make_env()
        env["TERMUX_VERSION"] = "0.118"
        invalid_cases: list[tuple[list[str], tuple[str, ...]]] = [
            (["--json", "daemon", "--max-workers", "5"], ("max-workers", "max_workers", "worker")),
            (["--json", "daemon", "--max-workers", "0"], ("max-workers", "max_workers", "worker")),
            (["--json", "daemon", "--max-workers", "-1"], ("max-workers", "max_workers", "worker")),
            (["--json", "daemon", "--max-rss-mb", "251"], ("max-rss", "max_rss_mb", "rss")),
            (["--json", "daemon", "--max-rss-mb", "0"], ("max-rss", "max_rss_mb", "rss")),
            (["--json", "daemon", "--max-rss-mb", "-5"], ("max-rss", "max_rss_mb", "rss")),
            (["--json", "daemon", "--poll-interval", "0"], ("poll-interval", "poll_interval", "poll")),
            (["--json", "daemon", "--poll-interval", "-1"], ("poll-interval", "poll_interval", "poll")),
            (["--json", "daemon", "--max-ticks", "0"], ("max-ticks", "max_ticks", "ticks")),
            (["--json", "serve", "--max-workers", "5"], ("max-workers", "max_workers", "worker")),
            (["--json", "serve", "--max-workers", "0"], ("max-workers", "max_workers", "worker")),
            (["--json", "serve", "--max-workers", "-1"], ("max-workers", "max_workers", "worker")),
            (["--json", "serve", "--max-rss-mb", "251"], ("max-rss", "max_rss_mb", "rss")),
            (["--json", "serve", "--max-rss-mb", "0"], ("max-rss", "max_rss_mb", "rss")),
            (["--json", "serve", "--max-rss-mb", "-5"], ("max-rss", "max_rss_mb", "rss")),
        ]
        for args, expected_tokens in invalid_cases:
            rc, out, err = self.run_cli(
                ["--state-dir", str(self.state_dir)] + args, env=env, timeout=10.0
            )
            self.assertEqual(rc, 2, f"Expected exit 2 for {args}, got {rc}\nOUT={out}\nERR={err}")
            self.assertNotIn("Traceback (most recent call last):", out + err)
            parsed = json.loads(out)
            self.assertIn("error", parsed)
            err_lower = str(parsed.get("error", "")).lower()
            self.assertNotIn(
                "invalid choice",
                err_lower,
                f"Subcommand not implemented / parser false pass for {args}: {parsed}",
            )
            self.assertTrue(
                any(tok in err_lower for tok in expected_tokens),
                f"Expected cap reference {expected_tokens} in error for {args}, got: {parsed}",
            )

    def test_t2_serve_malformed_json_empty_prompt_and_invalid_provider(self) -> None:
        mock = self.start_mock()
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))

        # Empty / missing prompt / malformed JSON -> 400
        for raw in (b"{}", b'{"prompt": "   "}', b"{not-valid-json"):
            st, _, body = self.http_json(
                srv["base_url"], "POST", "/api/chat", raw_body=raw
            )
            self.assertEqual(st, 400, f"Expected 400 for {raw!r}, got {st}: {body}")
            self.assertIn("error", body)

        # F7 boundary/negative checks (>= 5): invalid provider, route_mode, malformed JSON, empty {}, invalid base_url, non-string model
        st_p, _, body_p = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={"provider": "unknown_llm"},
        )
        self.assertEqual(st_p, 400)
        self.assertIn("error", body_p)

        st_r, _, body_r = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={"provider": "openai", "route_mode": "bogus_mode"},
        )
        self.assertEqual(st_r, 400)
        self.assertIn("error", body_r)

        st_mj, _, body_mj = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            raw_body=b"{not-valid-json",
        )
        self.assertEqual(st_mj, 400)
        self.assertIn("error", body_mj)

        st_emp, _, body_emp = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            raw_body=b"{}",
        )
        self.assertEqual(st_emp, 400)
        self.assertIn("error", body_emp)

        st_bu, _, body_bu = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={"provider": "openai", "base_url": "not-a-valid-url"},
        )
        self.assertEqual(st_bu, 400)
        self.assertIn("error", body_bu)

        st_mod, _, body_mod = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={"provider": "openai", "model": 12345},
        )
        self.assertEqual(st_mod, 400)
        self.assertIn("error", body_mod)

        # Prior provider, model, and route_mode preserved and server still healthy
        st_h, _, health = self.http_json(srv["base_url"], "GET", "/api/health")
        self.assertEqual(st_h, 200)
        self.assertEqual(health.get("provider"), "openai")
        self.assertEqual(health.get("model"), "mock-m12")
        self.assertEqual(health.get("route_mode"), "heuristic")
        self.stop_serve_and_verify(srv)

    def test_t2_f2_spa_methods_missing_assets_query_and_recovery(self) -> None:
        mock = self.start_mock()
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))

        # Unsupported HTTP methods on /
        for method in ("POST", "DELETE"):
            st_m, _, raw_m = self.http_request(srv["base_url"], method, "/", raw_body=b"")
            self.assertIn(st_m, (400, 404, 405, 501), f"{method} / returned {st_m}")
            self.assertNotIn(b"Traceback", raw_m)

        # Missing static assets -> 404
        for asset in ("/nonexistent.js", "/nonexistent.css"):
            st_a, _, raw_a = self.http_request(srv["base_url"], "GET", asset)
            self.assertEqual(st_a, 404, f"GET {asset} returned {st_a}")
            self.assertNotIn(b"Traceback", raw_a)

        # Query-string tolerance on / -> 200 HTML with viewport meta
        st_q, hdrs_q, raw_q = self.http_request(srv["base_url"], "GET", "/?v=1&mobile=1")
        self.assertEqual(st_q, 200)
        self.assertIn("text/html", hdrs_q.get("content-type", ""))
        self.assertIn("viewport", raw_q.decode("utf-8", errors="replace").lower())

        # Post-error health check remains 200 OK
        st_h, _, health = self.http_json(srv["base_url"], "GET", "/api/health")
        self.assertEqual(st_h, 200)
        self.assertTrue(health.get("ok"))
        self.stop_serve_and_verify(srv)

    def test_t2_f4_sse_error_event_history_bounds_and_once_snapshot(self) -> None:
        mock = self.start_mock(
            responder=lambda body, idx: {"error_status": 500, "message": "Simulated SSE error"}
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))
        sse = self.open_sse(srv["port"], "/api/events")

        # 1. Upstream error emits chat_error SSE event cleanly
        st_c, _, chat_err = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Trigger SSE error event"},
        )
        self.assertIn(st_c, (200, 500, 502, 503))
        self.assertFalse(chat_err.get("ok", True))
        err_frame = sse.wait_for_event("chat_error", timeout=5.0)
        self.assertIsInstance(err_frame.get("data"), dict)

        # 2. /api/events/history returns bounded list containing chat_error
        st_eh, _, ev_hist = self.http_json(srv["base_url"], "GET", "/api/events/history")
        self.assertEqual(st_eh, 200)
        events_list = ev_hist.get("events")
        self.assertIsInstance(events_list, list)
        self.assertGreaterEqual(len(events_list), 1)
        self.assertLessEqual(len(events_list), 1000)
        self.assertIn("chat_error", {e.get("type") for e in events_list if isinstance(e, dict)})

        # 3. Unsupported method POST /api/events -> clean 4xx without crash
        st_pe, _, raw_pe = self.http_request(
            srv["base_url"], "POST", "/api/events", raw_body=b"{}"
        )
        self.assertIn(st_pe, (400, 404, 405, 501))
        self.assertNotIn(b"Traceback", raw_pe)

        # 4. ?once=1 after events exist closes non-blockingly with valid SSE data framing
        st_o, hdrs_o, raw_o = self.http_request(
            srv["base_url"], "GET", "/api/events?once=1", timeout=5.0
        )
        self.assertEqual(st_o, 200)
        self.assertIn("text/event-stream", hdrs_o.get("content-type", ""))
        self.assertNotIn(b"Traceback", raw_o)
        self.assertIn(b"data:", raw_o)

        # 5. Unknown sub-path & post-error health
        st_u, _, _ = self.http_request(srv["base_url"], "GET", "/api/events/unknown")
        self.assertIn(st_u, (400, 404, 405))
        st_h, _, health = self.http_json(srv["base_url"], "GET", "/api/health")
        self.assertEqual(st_h, 200)
        self.assertTrue(health.get("ok"))
        sse.close()
        self.stop_serve_and_verify(srv)

    def test_t2_f5_checklist_empty_methods_and_boundary_statuses(self) -> None:
        mock = self.start_mock(
            script=[
                # Turn 1: all 5 boundary statuses
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "chk_1",
                            "update_steps",
                            {
                                "steps": [
                                    {"title": "Step pending", "status": "pending"},
                                    {"title": "Step running", "status": "in_progress"},
                                    {"title": "Step done", "status": "done"},
                                    {"title": "Step skipped", "status": "skipped"},
                                    {"title": "Step failed", "status": "failed"},
                                ]
                            },
                        )
                    ],
                },
                {"kind": "text", "content": "Checklist boundary statuses updated."},
                # Turn 2: empty steps list boundary (gracefully rejected by tool without crashing)
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call("chk_2", "update_steps", {"steps": []})
                    ],
                },
                {"kind": "text", "content": "Handled empty steps boundary cleanly."},
            ]
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))

        # 1. Empty checklist before any turn
        st_init, _, chk_init = self.http_json(srv["base_url"], "GET", "/api/checklist")
        self.assertEqual(st_init, 200)
        self.assertEqual(chk_init.get("steps"), [])

        # 2 & 3. Unsupported methods POST / DELETE on /api/checklist
        for method in ("POST", "DELETE"):
            st_m, _, raw_m = self.http_request(
                srv["base_url"], method, "/api/checklist", raw_body=b"{}"
            )
            self.assertIn(st_m, (400, 404, 405, 501))
            self.assertNotIn(b"Traceback", raw_m)

        # 4. All 5 boundary statuses persisted via update_steps
        st_c1, _, res1 = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Record all 5 checklist statuses"},
        )
        self.assertEqual(st_c1, 200)
        self.assertTrue(res1.get("ok"))
        st_chk1, _, chk1 = self.http_json(srv["base_url"], "GET", "/api/checklist")
        self.assertEqual(st_chk1, 200)
        self.assertEqual(
            [s.get("status") for s in chk1.get("steps", [])],
            ["pending", "in_progress", "done", "skipped", "failed"],
        )

        # 5. Empty steps list boundary does not crash or corrupt existing checklist
        st_c2, _, res2 = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Try empty steps update"},
        )
        self.assertEqual(st_c2, 200)
        self.assertTrue(res2.get("ok"))
        st_chk2, _, chk2 = self.http_json(srv["base_url"], "GET", "/api/checklist")
        self.assertEqual(st_chk2, 200)
        self.assertEqual(len(chk2.get("steps", [])), 5)

        # 6. Post-boundary health check
        st_h, _, health = self.http_json(srv["base_url"], "GET", "/api/health")
        self.assertEqual(st_h, 200)
        self.assertTrue(health.get("ok"))
        self.stop_serve_and_verify(srv)

    def test_t2_serve_path_traversal_and_missing_resources(self) -> None:
        mock = self.start_mock()
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))

        # Raw HTTPConnection so client does not normalize '../../'
        traversal_paths = (
            "/api/artifacts/../../etc/passwd",
            "/api/artifacts/%2e%2e/secret",
            "/api/artifacts/..%2f..%2fetc%2fpasswd",
        )
        for p in traversal_paths:
            conn = http.client.HTTPConnection("127.0.0.1", srv["port"], timeout=5.0)
            try:
                conn.request("GET", p)
                resp = conn.getresponse()
                body = resp.read().decode("utf-8", errors="replace")
                self.assertIn(resp.status, (400, 403, 404), f"Traversal {p} returned {resp.status}")
                self.assertNotIn("root:x:0:0", body)
            finally:
                conn.close()

        st_a404, _, _ = self.http_json(srv["base_url"], "GET", "/api/artifacts/missing.md")
        self.assertEqual(st_a404, 404)

        st_e404, _, _ = self.http_json(
            srv["base_url"], "GET", f"/api/evidence/ev_{'0' * 64}"
        )
        self.assertEqual(st_e404, 404)
        self.stop_serve_and_verify(srv)

    def test_t2_serve_no_key_and_unreachable_upstream(self) -> None:
        # Allocate a free port then immediately close it -> guaranteed ECONNREFUSED
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
        sock.close()

        srv = self.start_serve(
            env=self.make_env(mock_url=f"http://127.0.0.1:{closed_port}")
        )
        st, _, res = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Trigger connection refused"},
        )
        self.assertIn(st, (200, 400, 500, 502, 503))
        self.assertFalse(res.get("ok", True))
        self.assertTrue(res.get("error"))

        # Switch to cloud provider with zero keys configured -> graceful error, server stays up
        st_sw, _, sw = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={"provider": "gemini"},
        )
        self.assertEqual(st_sw, 200, f"Expected 200 switching provider to gemini, got {st_sw}: {sw}")
        st2, _, res2 = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Trigger missing key"},
        )
        self.assertIn(st2, (200, 400, 401, 500, 502, 503))
        self.assertFalse(res2.get("ok", True))
        self.assertTrue(res2.get("error"))

        st_h, _, health = self.http_json(srv["base_url"], "GET", "/api/health")
        self.assertEqual(st_h, 200)
        self.assertTrue(health.get("ok"))
        self.stop_serve_and_verify(srv)

    def test_t2_daemon_invalid_cron_and_corrupt_schedules_json(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)

        # Invalid cron expressions alongside one valid schedule
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        bad_crons = [
            "* * *",
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * * 13 *",
            "* * * * 8",
            "*/0 * * * *",
            "10-2 * * * *",
        ]
        entries: dict[str, dict[str, Any]] = {
            f"sched_bad_{i:06d}": {
                "schedule_id": f"sched_bad_{i:06d}",
                "prompt": f"Bad cron {i}",
                "cron": expr,
                "delay_seconds": None,
                "status": "ACTIVE",
                "created_at": now_iso,
            }
            for i, expr in enumerate(bad_crons)
        }
        entries["sched_good_00001"] = {
            "schedule_id": "sched_good_00001",
            "prompt": "Valid sibling schedule",
            "cron": "* * * * *",
            "delay_seconds": None,
            "status": "ACTIVE",
            "created_at": now_iso,
        }
        self.write_schedules_file(entries)

        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--once",
                "--provider",
                "openai",
            ],
            env=env,
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        self.assertNotIn("Traceback (most recent call last):", out + err)
        res = self.read_schedules_file()
        self.assertEqual(res["sched_good_00001"]["run_count"], 1)
        for i in range(len(bad_crons)):
            bad_entry = res[f"sched_bad_{i:06d}"]
            self.assertEqual(bad_entry.get("run_count", 0), 0)
            self.assertIn(bad_entry.get("last_status"), (None, "FAILED"))
            if bad_entry.get("last_status") == "FAILED":
                self.assertTrue(bad_entry.get("last_error"))

        # Corrupt / truncated schedules.json handled safely without unhandled traceback
        corrupt_path = self.tmp_root / "corrupt_schedules.json"
        corrupt_path.write_text('{"sched_broken": {"prompt": "oops"', encoding="utf-8")
        rc_c, out_c, err_c = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--schedules-file",
                str(corrupt_path),
                "--once",
                "--provider",
                "openai",
            ],
            env=env,
        )
        self.assertNotIn("Traceback (most recent call last):", out_c + err_c)
        self.assertIn(rc_c, (0, 2))

    def test_t2_daemon_overlapping_slow_tick_per_schedule_lock(self) -> None:
        now = self.wait_safe_utc_minute(min_remaining_sec=10)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        mock = self.start_mock(
            responder=lambda body, idx: {
                "kind": "text",
                "delay_sec": 0.65,
                "content": "Slow task finished.",
            }
        )
        self.write_schedules_file(
            {
                "sched_slow000001": {
                    "schedule_id": "sched_slow000001",
                    "prompt": "Slow overlapping cron task",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                }
            }
        )
        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--max-ticks",
                "5",
                "--poll-interval",
                "0.1",
                "--max-workers",
                "4",
                "--provider",
                "openai",
            ],
            env=self.make_env(mock_url=mock.base_url),
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        res = self.read_schedules_file()
        self.assertEqual(res["sched_slow000001"]["run_count"], 1)
        self.assertEqual(len(mock.snapshot_requests()), 1)

    def test_t2_daemon_6_due_schedules_bounded_max_workers_2(self) -> None:
        past_iso = (datetime.now(timezone.utc) - timedelta(seconds=60)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        mock = self.start_mock(
            responder=lambda body, idx: {
                "kind": "text",
                "delay_sec": 0.2,
                "content": f"Parallel task {idx} done.",
            }
        )
        entries = {
            f"sched_par_{i:06d}": {
                "schedule_id": f"sched_par_{i:06d}",
                "prompt": f"Parallel schedule {i}",
                "cron": None,
                "delay_seconds": 5,
                "status": "ACTIVE",
                "created_at": past_iso,
            }
            for i in range(6)
        }
        self.write_schedules_file(entries)

        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--once",
                "--max-workers",
                "2",
                "--provider",
                "openai",
            ],
            env=self.make_env(mock_url=mock.base_url),
            timeout=25.0,
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        self.assertLessEqual(mock.peak_in_flight, 2, "Exceeded max_workers=2 cap")
        res = self.read_schedules_file()
        for i in range(6):
            e = res[f"sched_par_{i:06d}"]
            self.assertEqual(e["run_count"], 1)
            self.assertEqual(e["status"], "COMPLETED")

    def test_t2_rss_ceiling_enforcement(self) -> None:
        env = self.make_env()
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.write_schedules_file(
            {
                "sched_rss_000001": {
                    "schedule_id": "sched_rss_000001",
                    "prompt": "Should not run under 1MB RSS ceiling",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                }
            }
        )

        # 1. daemon --once --json --max-rss-mb 1: must never execute the due schedule
        #    Either rejects at startup (rc != 0 mentioning RSS) OR gracefully skips tick
        #    (rc == 0, skipped_rss_ticks >= 1, last_rss_mb > 1.0).
        rc_d, out_d, err_d = self.run_cli(
            ["--json", "--state-dir", str(self.state_dir), "daemon", "--once", "--max-rss-mb", "1"],
            env=env,
            timeout=10.0,
        )
        combined_d = (out_d + "\n" + err_d).lower()
        self.assertNotIn("traceback (most recent call last):", combined_d)
        self.assertNotIn("invalid choice", combined_d)
        if rc_d != 0:
            self.assertIn("rss", combined_d)
        else:
            summary = json.loads(out_d)
            self.assertGreaterEqual(summary.get("skipped_rss_ticks", 0), 1)
            self.assertGreater(float(summary.get("last_rss_mb", 0.0)), 1.0)
        sched_after = self.read_schedules_file()["sched_rss_000001"]
        self.assertEqual(sched_after.get("run_count", 0), 0)

        # 2. serve --port 0 --provider openai --max-rss-mb 1:
        #    Start a real loopback mock LLM so a buggy serve that ignores --max-rss-mb 1
        #    cannot false-pass via missing-key /api/chat errors.
        mock = self.start_mock(
            responder=lambda body, idx: {
                "kind": "text",
                "content": "RSS ceiling bypassed normal completion.",
            }
        )
        serve_env = self.make_env(mock_url=mock.base_url)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(CHIMERA_HARNESS_PY),
                "--json",
                "--state-dir",
                str(self.state_dir),
                "serve",
                "--port",
                "0",
                "--provider",
                "openai",
                "--max-rss-mb",
                "1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.workspace_dir),
            env=serve_env,
            start_new_session=True,
        )
        out_lines: list[str] = []
        err_lines: list[str] = []
        found_url: list[str] = []
        url_evt = threading.Event()

        def _r_out() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                out_lines.append(line)
                m = BOUND_URL_RE.search(line)
                if m and not found_url:
                    found_url.append(f"http://127.0.0.1:{m.group(1)}")
                    url_evt.set()

        def _r_err() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                err_lines.append(line)

        t_out = threading.Thread(target=_r_out, daemon=True)
        t_err = threading.Thread(target=_r_err, daemon=True)
        t_out.start()
        t_err.start()
        try:
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                if proc.poll() is not None or url_evt.is_set():
                    break
                time.sleep(0.05)

            if proc.poll() is not None:
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                combined_s = ("".join(out_lines) + "\n" + "".join(err_lines)).lower()
                self.assertNotIn("traceback (most recent call last):", combined_s)
                self.assertNotIn(
                    "invalid choice",
                    combined_s,
                    f"serve subcommand missing (false pass prevented): {combined_s}",
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("rss", combined_s)
            elif url_evt.is_set():
                state = {
                    "proc": proc,
                    "stdout_lines": out_lines,
                    "stderr_lines": err_lines,
                    "t_out": t_out,
                    "t_err": t_err,
                    "cleaned": False,
                    "base_url": found_url[0],
                }
                try:
                    st_h, _, health = self.http_json(found_url[0], "GET", "/api/health", timeout=3.0)
                    st_c, _, chat = self.http_json(
                        found_url[0],
                        "POST",
                        "/api/chat",
                        json_body={"prompt": "RSS check"},
                        timeout=5.0,
                    )
                    health_rejected = (
                        (st_h in (400, 503) or health.get("ok") is False)
                        and "rss" in json.dumps(health).lower()
                    )
                    chat_rejected = (
                        (st_c in (400, 503) or chat.get("ok") is False)
                        and "rss" in json.dumps(chat).lower()
                    )
                    self.assertTrue(
                        health_rejected or chat_rejected,
                        f"Expected RSS exceedance rejection on serve, got health=({st_h}, {health}) chat=({st_c}, {chat})",
                    )
                    self.assertEqual(
                        mock.snapshot_requests(),
                        [],
                        "serve bypassed RSS ceiling and called upstream LLM",
                    )
                finally:
                    self.stop_serve_and_verify(state)
            else:
                self.fail("serve --max-rss-mb 1 neither exited nor bound a port within 8s")
        finally:
            self._reap_proc(proc, read_pipes=False)
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            if proc.stdout and not proc.stdout.closed:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.stderr and not proc.stderr.closed:
                try:
                    proc.stderr.close()
                except Exception:
                    pass


# ==============================================================================
# TIER 3 — CROSS-FEATURE PAIRWISE COMBINATIONS
# ==============================================================================


class TestM12Tier3CrossFeatureCombinations(_OpaqueAcceptanceBase):
    """Tier 3 pairwise interactions across Web UI, SSE, Tools, Providers, and Daemon."""

    def test_t3_01_chat_sse_checklist_artifacts_evidence_and_concurrent_health(self) -> None:
        mock = self.start_mock(
            script=[
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "call_steps",
                            "update_steps",
                            {"steps": [{"title": "Audit target", "status": "in_progress"}]},
                        )
                    ],
                },
                {
                    "kind": "text",
                    "delay_sec": 0.25,
                    "content": (
                        "<chimera_tool>"
                        + json.dumps(
                            {
                                "name": "save_artifact",
                                "arguments": {
                                    "name": "t3_pair.md",
                                    "content": "# Pairwise\nNative + fallback reconciled.",
                                    "summary": "T3 pairwise artifact",
                                },
                            }
                        )
                        + "</chimera_tool>"
                    ),
                },
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "call_done",
                            "update_steps",
                            {"steps": [{"title": "Audit target", "status": "done"}]},
                        )
                    ],
                },
                {"kind": "text", "content": "Pairwise artifact and checklist reconciled."},
            ]
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))
        sse = self.open_sse(srv["port"], "/api/events")

        chat_box: dict[str, Any] = {}

        def _run_chat() -> None:
            st, _, body = self.http_json(
                srv["base_url"],
                "POST",
                "/api/chat",
                json_body={"prompt": "Run pairwise workflow"},
                timeout=20.0,
            )
            chat_box["status"] = st
            chat_box["body"] = body

        t = threading.Thread(target=_run_chat, daemon=True)
        t.start()
        # While chat is running, /api/health must remain responsive under bounded workers
        st_h, _, h = self.http_json(srv["base_url"], "GET", "/api/health", timeout=5.0)
        self.assertEqual(st_h, 200)
        self.assertTrue(h.get("ok"))
        t.join(timeout=20.0)

        self.assertEqual(chat_box.get("status"), 200)
        ev_id = chat_box["body"]["evidence_ids"][0]
        sse.wait_for_event("steps_updated", timeout=5.0)
        sse.wait_for_event("final_answer", timeout=5.0)

        _, _, art = self.http_json(srv["base_url"], "GET", "/api/artifacts/t3_pair.md")
        _, _, ev = self.http_json(srv["base_url"], "GET", f"/api/evidence/{ev_id}")
        _, _, chk = self.http_json(srv["base_url"], "GET", "/api/checklist")

        expected_sha = hashlib.sha256(
            b"# Pairwise\nNative + fallback reconciled."
        ).hexdigest()
        self.assertEqual(art["sha256"], expected_sha)
        self.assertEqual(ev["evidence"]["evidence_id"], ev_id)
        self.assertEqual(chk["steps"][0]["status"], "done")
        sse.close()
        self.stop_serve_and_verify(srv)

    def test_t3_02_provider_switch_ai_routing_sse_and_artifact_preservation(self) -> None:
        mock_a = self.start_mock(
            script=[
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "c_a",
                            "save_artifact",
                            {"name": "art_a.md", "content": "Artifact A"},
                        )
                    ],
                },
                {"kind": "text", "content": "Saved A on provider A."},
            ]
        )
        mock_b = self.start_mock(
            script=[
                {"kind": "router_json", "selected_tools": ["save_artifact"]},
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "c_b",
                            "save_artifact",
                            {"name": "art_b.md", "content": "Artifact B"},
                        )
                    ],
                },
                {"kind": "text", "content": "Saved B on provider B."},
            ]
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock_a.base_url))
        sse = self.open_sse(srv["port"], "/api/events")

        st1, _, _ = self.http_json(
            srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Save A"}
        )
        self.assertEqual(st1, 200)

        st_sw, _, _ = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={
                "provider": "openai",
                "model": "model-b",
                "base_url": mock_b.base_url,
                "route_mode": "ai",
            },
        )
        self.assertEqual(st_sw, 200)
        sse.wait_for_event("provider_changed", timeout=5.0)

        st2, _, r2 = self.http_json(
            srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Save B"}
        )
        self.assertEqual(st2, 200)
        self.assertIn("Saved B", r2["answer"])

        # Both artifacts & full chat history remain intact
        _, _, al = self.http_json(srv["base_url"], "GET", "/api/artifacts")
        names = {a["name"] for a in al["artifacts"]}
        self.assertTrue({"art_a.md", "art_b.md"}.issubset(names))
        _, _, hist = self.http_json(srv["base_url"], "GET", "/api/chat/history")
        self.assertGreaterEqual(len(hist["turns"]), 2)
        sse.close()
        self.stop_serve_and_verify(srv)

    def test_t3_03_daemon_tool_execution_artifact_and_evidence_store(self) -> None:
        now = self.wait_safe_utc_minute(min_remaining_sec=15)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

        def _responder(body: dict[str, Any], idx: int) -> dict[str, Any]:
            last_msg = str(body["messages"][-1]["content"])
            if "[TOOL RESULT:" in last_msg:
                return {"kind": "text", "content": "Daemon saved report artifact."}
            return {
                "kind": "native_tool_calls",
                "tool_calls": [
                    _native_tool_call(
                        f"call_d_{idx}",
                        "save_artifact",
                        {
                            "name": "daemon_report.md",
                            "content": "# Daemon Report\nGenerated automatically.",
                            "summary": "Scheduled report",
                        },
                    )
                ],
            }

        mock = self.start_mock(responder=_responder)
        self.write_schedules_file(
            {
                "sched_art00001": {
                    "schedule_id": "sched_art00001",
                    "prompt": "Generate daemon report artifact",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                }
            }
        )
        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--once",
                "--provider",
                "openai",
            ],
            env=self.make_env(mock_url=mock.base_url),
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        res = self.read_schedules_file()
        ev_id = res["sched_art00001"]["last_evidence_id"]
        self.assertRegex(ev_id, EVIDENCE_ID_RE)
        art_file = self.state_dir / "artifacts" / "daemon_report.md"
        self.assertTrue(art_file.is_file())
        db_ids = {r["evidence_id"] for r in self.query_evidence_db()}
        self.assertIn(ev_id, db_ids)

    def test_t3_04_web_ui_schedule_task_to_daemon_to_web_evidence(self) -> None:
        self.wait_safe_utc_minute(min_remaining_sec=10)
        mock = self.start_mock(
            script=[
                # Web UI chat turn creates cron schedule via schedule_task
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "call_sched",
                            "schedule_task",
                            {
                                "action": "create",
                                "prompt": "Scheduled audit from Web UI",
                                "cron": "* * * * *",
                            },
                        )
                    ],
                },
                {"kind": "text", "content": "Schedule registered in schedules.json."},
                # Daemon executes that schedule and saves an artifact
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "call_d_art",
                            "save_artifact",
                            {
                                "name": "ui_to_daemon.md",
                                "content": "Created by daemon from UI schedule.",
                            },
                        )
                    ],
                },
                {"kind": "text", "content": "UI-created schedule completed by daemon."},
            ]
        )
        env = self.make_env(mock_url=mock.base_url)
        srv = self.start_serve(env=env)

        st_c, _, _ = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": "Schedule a recurring audit"},
        )
        self.assertEqual(st_c, 200)
        scheds = self.read_schedules_file()
        self.assertEqual(len(scheds), 1)
        sid = next(iter(scheds))

        # Run daemon --once against the shared state_dir
        rc, out, err = self.run_cli(
            [
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--once",
                "--provider",
                "openai",
            ],
            env=env,
        )
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        scheds_after = self.read_schedules_file()
        self.assertEqual(scheds_after[sid]["run_count"], 1)
        daemon_ev_id = scheds_after[sid]["last_evidence_id"]
        self.assertRegex(daemon_ev_id, EVIDENCE_ID_RE)

        # Web UI immediately sees daemon's artifact and evidence!
        st_ev, _, ev_resp = self.http_json(
            srv["base_url"], "GET", f"/api/evidence/{daemon_ev_id}"
        )
        self.assertEqual(st_ev, 200)
        self.assertEqual(ev_resp["evidence"]["evidence_id"], daemon_ev_id)
        st_art, _, art_resp = self.http_json(
            srv["base_url"], "GET", "/api/artifacts/ui_to_daemon.md"
        )
        self.assertEqual(st_art, 200)
        self.assertIn("Created by daemon", art_resp["content"])
        self.stop_serve_and_verify(srv)

    def test_t3_05_concurrent_serve_and_daemon_shared_state_dir(self) -> None:
        now = self.wait_safe_utc_minute(min_remaining_sec=15)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

        def _responder(body: dict[str, Any], idx: int) -> dict[str, Any]:
            txt = str(body["messages"][-1]["content"])
            if "[TOOL RESULT:" in txt:
                return {"kind": "text", "content": f"Turn {idx} finished cleanly."}
            return {
                "kind": "native_tool_calls",
                "tool_calls": [
                    _native_tool_call(
                        f"c_{idx}",
                        "save_artifact",
                        {"name": f"conc_{idx}.md", "content": f"Content {idx}"},
                    )
                ],
            }

        mock = self.start_mock(responder=_responder)
        env = self.make_env(mock_url=mock.base_url)
        self.write_schedules_file(
            {
                "sched_conc0001": {
                    "schedule_id": "sched_conc0001",
                    "prompt": "Concurrent daemon cron",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                }
            }
        )

        srv = self.start_serve(
            serve_args=[
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--provider",
                "openai",
                "--model",
                "mock-m12",
                "--max-workers",
                "2",
                "--max-rss-mb",
                "250",
            ],
            env=env,
        )

        daemon_proc = subprocess.Popen(
            [
                sys.executable,
                str(CHIMERA_HARNESS_PY),
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--max-ticks",
                "3",
                "--poll-interval",
                "0.15",
                "--max-workers",
                "2",
                "--provider",
                "openai",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.workspace_dir),
            env=env,
            start_new_session=True,
        )
        try:
            st1, _, c1 = self.http_json(
                srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Web turn 1"}
            )
            st2, _, c2 = self.http_json(
                srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Web turn 2"}
            )
            self.assertEqual(st1, 200)
            self.assertEqual(st2, 200)
            self.assertTrue(c1.get("ok"))
            self.assertTrue(c2.get("ok"))

            d_out, d_err = daemon_proc.communicate(timeout=20.0)
            self.assertEqual(daemon_proc.returncode, 0, d_err + d_out)
            self.assertNotIn("Traceback (most recent call last):", d_out + d_err)

            rss_serve = self.read_proc_status(srv["proc"].pid)["vm_rss_mb"]
            self.assertLess(rss_serve, 250.0)
        finally:
            self._reap_proc(daemon_proc)

        scheds = self.read_schedules_file()
        self.assertEqual(scheds["sched_conc0001"]["run_count"], 1)
        self.assertEqual(scheds["sched_conc0001"]["last_status"], "SUCCESS")
        self.stop_serve_and_verify(srv)


# ==============================================================================
# TIER 4 — REAL-WORLD END-TO-END WORKLOAD SCENARIOS (T4-01..T4-05)
# ==============================================================================


class TestM12Tier4RealWorldScenarios(_OpaqueAcceptanceBase):
    """Tier 4 full end-to-end scenarios exercising F1-F11 under realistic workflows."""

    def test_t4_01_mobile_web_ui_daily_engineering_session(self) -> None:
        target_file = self.workspace_dir / "sample_notes.txt"
        target_file.write_text("Chimera M12 target sample\nLine 2\n", encoding="utf-8")
        inspect_target = str(SYSTEM_BZIP2) if SYSTEM_BZIP2.is_file() else str(target_file)
        inspect_tool = "rea_inspect" if SYSTEM_BZIP2.is_file() else "read_file"
        inspect_args = (
            {"operation": "inspect-binary-hardening", "path": inspect_target}
            if inspect_tool == "rea_inspect"
            else {"path": inspect_target}
        )

        mock = self.start_mock(
            script=[
                # Turn 1: checklist init
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "t4_1",
                            "update_steps",
                            {
                                "steps": [
                                    {"title": "Inspect binary", "status": "in_progress"},
                                    {"title": "Write report", "status": "pending"},
                                ]
                            },
                        )
                    ],
                },
                # Turn 2: real inspection tool (rea_inspect on bzip2 or read_file fallback)
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call("t4_2", inspect_tool, inspect_args)
                    ],
                },
                # Turn 3: save_artifact + update_steps done
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "t4_3",
                            "save_artifact",
                            {
                                "name": "daily_audit.md",
                                "content": f"# Daily Audit\nInspected: {inspect_target}\nStatus: Verified.",
                                "summary": "T4-01 daily mobile engineering report",
                            },
                        ),
                        _native_tool_call(
                            "t4_4",
                            "update_steps",
                            {
                                "steps": [
                                    {"title": "Inspect binary", "status": "done"},
                                    {"title": "Write report", "status": "done"},
                                ]
                            },
                        ),
                    ],
                },
                {"kind": "text", "content": "Daily mobile engineering session completed."},
            ]
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock.base_url))

        # 1. Inspect mobile SPA
        st_html, _, html_raw = self.http_request(srv["base_url"], "GET", "/")
        self.assertEqual(st_html, 200)
        self.assertIn("viewport", html_raw.decode("utf-8").lower())

        # 2. Check providers & switch model
        _, _, provs = self.http_json(srv["base_url"], "GET", "/api/providers")
        self.assertIn("openai", provs["supported_providers"])
        st_sw, _, sw = self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={"provider": "openai", "model": "mock-t4-session"},
        )
        self.assertEqual(st_sw, 200, f"Expected 200 switching provider/model, got {st_sw}: {sw}")

        # 3. Open SSE & run engineering session
        sse = self.open_sse(srv["port"], "/api/events")
        st_chat, _, chat = self.http_json(
            srv["base_url"],
            "POST",
            "/api/chat",
            json_body={"prompt": f"Inspect {inspect_target} and publish daily_audit.md"},
            timeout=45.0,
        )
        self.assertEqual(st_chat, 200)
        self.assertTrue(chat["ok"])
        self.assertGreaterEqual(len(chat["evidence_ids"]), 2)
        sse.wait_for_event("final_answer", timeout=5.0)

        # 4. Inspect checklist, artifact, and evidence APIs
        _, _, chk = self.http_json(srv["base_url"], "GET", "/api/checklist")
        self.assertEqual([s["status"] for s in chk["steps"]], ["done", "done"])
        _, _, art = self.http_json(srv["base_url"], "GET", "/api/artifacts/daily_audit.md")
        self.assertIn(inspect_target, art["content"])
        for ev_id in chat["evidence_ids"]:
            st_e, _, ev_d = self.http_json(srv["base_url"], "GET", f"/api/evidence/{ev_id}")
            self.assertEqual(st_e, 200)
            self.assertEqual(ev_d["evidence"]["evidence_id"], ev_id)

        # 5. Live /proc/<pid>/status check + clean SIGTERM
        proc_stats = self.read_proc_status(srv["proc"].pid)
        self.assertLess(proc_stats["vm_rss_mb"], 250.0)
        sse.close()
        self.stop_serve_and_verify(srv)

    def test_t4_02_autonomous_cron_and_oneshot_daemon_lifecycle(self) -> None:
        now = self.wait_safe_utc_minute(min_remaining_sec=10)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        past_iso = (now - timedelta(seconds=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
        non_min = (now.minute + 30) % 60

        def _t402_responder(body: dict[str, Any], idx: int) -> dict[str, Any]:
            last_msg = str(body["messages"][-1]["content"])
            if "[TOOL RESULT:" in last_msg:
                return {"kind": "text", "content": f"Autonomous daemon run {idx} verified."}
            return {
                "kind": "native_tool_calls",
                "tool_calls": [
                    _native_tool_call(
                        f"call_t402_{idx}",
                        "save_artifact",
                        {
                            "name": f"t402_run_{idx}.md",
                            "content": f"# T4-02 Run {idx}\nTool evidence recorded.",
                            "summary": "T4-02 scheduled execution artifact",
                        },
                    )
                ],
            }

        mock = self.start_mock(responder=_t402_responder)
        self.write_schedules_file(
            {
                "sched_a_due_cron": {
                    "schedule_id": "sched_a_due_cron",
                    "prompt": "Due cron A",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                },
                "sched_b_fut_cron": {
                    "schedule_id": "sched_b_fut_cron",
                    "prompt": "Future cron B",
                    "cron": f"{non_min} * * * *",
                    "delay_seconds": None,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                },
                "sched_c_due_one": {
                    "schedule_id": "sched_c_due_one",
                    "prompt": "Due oneshot C",
                    "cron": None,
                    "delay_seconds": 10,
                    "status": "ACTIVE",
                    "created_at": past_iso,
                },
                "sched_d_fut_one": {
                    "schedule_id": "sched_d_fut_one",
                    "prompt": "Future oneshot D",
                    "cron": None,
                    "delay_seconds": 3600,
                    "status": "ACTIVE",
                    "created_at": now_iso,
                },
                "sched_e_cancel": {
                    "schedule_id": "sched_e_cancel",
                    "prompt": "Cancelled E",
                    "cron": "* * * * *",
                    "delay_seconds": None,
                    "status": "CANCELLED",
                    "created_at": past_iso,
                },
            }
        )

        proc = subprocess.Popen(
            [
                sys.executable,
                str(CHIMERA_HARNESS_PY),
                "--json",
                "--state-dir",
                str(self.state_dir),
                "daemon",
                "--max-ticks",
                "3",
                "--poll-interval",
                "0.15",
                "--provider",
                "openai",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.workspace_dir),
            env=self.make_env(mock_url=mock.base_url),
            start_new_session=True,
        )
        peak_rss = 0.0
        try:
            while proc.poll() is None:
                try:
                    peak_rss = max(peak_rss, self.read_proc_status(proc.pid)["vm_rss_mb"])
                except OSError:
                    pass
                time.sleep(0.05)
            out, err = proc.communicate(timeout=5.0)
            self.assertEqual(proc.returncode, 0, err + out)
            self.assertNotIn("Traceback (most recent call last):", out + err)
        finally:
            self._reap_proc(proc)

        self.assertLess(peak_rss, 250.0)
        res = self.read_schedules_file()
        self.assertEqual(res["sched_a_due_cron"]["run_count"], 1)
        self.assertEqual(res["sched_c_due_one"]["run_count"], 1)
        self.assertEqual(res["sched_c_due_one"]["status"], "COMPLETED")
        for skipped in ("sched_b_fut_cron", "sched_d_fut_one", "sched_e_cancel"):
            self.assertEqual(res[skipped].get("run_count", 0), 0)

        db_ids = {r["evidence_id"] for r in self.query_evidence_db()}
        ev_a = res["sched_a_due_cron"].get("last_evidence_id") or ""
        ev_c = res["sched_c_due_one"].get("last_evidence_id") or ""
        self.assertRegex(ev_a, EVIDENCE_ID_RE)
        self.assertRegex(ev_c, EVIDENCE_ID_RE)
        self.assertIn(ev_a, db_ids)
        self.assertIn(ev_c, db_ids)

    def test_t4_03_cross_channel_web_schedule_daemon_web_evidence(self) -> None:
        self.wait_safe_utc_minute(min_remaining_sec=10)
        mock = self.start_mock(
            script=[
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "t403_1",
                            "schedule_task",
                            {"action": "create", "prompt": "Nightly check", "cron": "* * * * *"},
                        )
                    ],
                },
                {"kind": "text", "content": "Nightly check scheduled."},
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _native_tool_call(
                            "t403_2",
                            "save_artifact",
                            {"name": "nightly.md", "content": "Nightly check passed."},
                        )
                    ],
                },
                {"kind": "text", "content": "Nightly check executed."},
            ]
        )
        env = self.make_env(mock_url=mock.base_url)
        srv = self.start_serve(env=env)

        st, _, _ = self.http_json(
            srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Schedule nightly check"}
        )
        self.assertEqual(st, 200)
        rc, out, err = self.run_cli(
            ["--json", "--state-dir", str(self.state_dir), "daemon", "--once", "--provider", "openai"],
            env=env,
        )
        self.assertEqual(rc, 0, err + out)
        scheds = self.read_schedules_file()
        ev_id = next(iter(scheds.values()))["last_evidence_id"]

        st_ev, _, ev = self.http_json(srv["base_url"], "GET", f"/api/evidence/{ev_id}")
        st_art, _, art = self.http_json(srv["base_url"], "GET", "/api/artifacts/nightly.md")
        self.assertEqual(st_ev, 200)
        self.assertEqual(st_art, 200)
        self.assertEqual(ev["evidence"]["evidence_id"], ev_id)
        self.assertEqual(art["content"], "Nightly check passed.")
        self.stop_serve_and_verify(srv)

    def test_t4_04_multi_provider_switching_ai_routing_and_error_recovery(self) -> None:
        mock_a = self.start_mock(
            script=[{"kind": "text", "content": "Healthy provider A response."}]
        )
        mock_bad = self.start_mock(
            responder=lambda body, idx: {"error_status": 500, "message": "Upstream outage"}
        )
        mock_c = self.start_mock(
            script=[
                {"kind": "router_json", "selected_tools": ["read_file"]},
                {"kind": "text", "content": "Recovered via provider C with AI routing."},
            ]
        )
        srv = self.start_serve(env=self.make_env(mock_url=mock_a.base_url))
        sse = self.open_sse(srv["port"], "/api/events")

        # 1. Healthy turn on A
        st1, _, r1 = self.http_json(
            srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Hello A"}
        )
        self.assertEqual(st1, 200)
        self.assertTrue(r1["ok"])

        # 2. Switch to failing B -> clean structured error + chat_error SSE, server stays healthy
        self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={"provider": "openai", "model": "mock-bad", "base_url": mock_bad.base_url},
        )
        st2, _, r2 = self.http_json(
            srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Trigger failure"}
        )
        self.assertIn(st2, (200, 500, 502, 503))
        self.assertFalse(r2.get("ok", True))
        sse.wait_for_event("chat_error", timeout=5.0)

        # 3. Switch to C with route_mode="ai" -> recovers cleanly
        self.http_json(
            srv["base_url"],
            "POST",
            "/api/provider",
            json_body={
                "provider": "openai",
                "model": "mock-c",
                "base_url": mock_c.base_url,
                "route_mode": "ai",
            },
        )
        st3, _, r3 = self.http_json(
            srv["base_url"], "POST", "/api/chat", json_body={"prompt": "Recover on C"}
        )
        self.assertEqual(st3, 200)
        self.assertTrue(r3["ok"])
        self.assertIn("Recovered via provider C", r3["answer"])

        _, _, hist = self.http_json(srv["base_url"], "GET", "/api/chat/history")
        self.assertGreaterEqual(len(hist["turns"]), 2)
        self.assertLess(self.read_proc_status(srv["proc"].pid)["vm_rss_mb"], 250.0)
        sse.close()
        self.stop_serve_and_verify(srv)

    def test_t4_05_full_compatibility_stdlib_baseline_and_caps_gate(self) -> None:
        # Delegate to deterministic compatibility assertions without duplicating logic
        sc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tests_e2e" / "run_e2e.py"), "--self-check"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=20.0,
            check=False,
        )
        self.assertEqual(sc.returncode, 0, sc.stdout + sc.stderr)
        self.assertIn("150 opaque-box E2E tests verified", sc.stdout)

        self.assertFalse((REPO_ROOT / ".agents" / "teamwork").exists())
        for rel, sha in READONLY_BASELINE_SHA256.items():
            self.assertEqual(hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest(), sha)

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["dependencies"], [])

        env = self.make_env()
        for subcmd in (
            ["--version"],
            ["--json", "--state-dir", str(self.state_dir), "capabilities"],
            ["--json", "--state-dir", str(self.state_dir), "route", "--prompt", "Inspect ELF"],
        ):
            rc, out, err = self.run_cli(subcmd, env=env)
            self.assertEqual(rc, 0, err + out)


if __name__ == "__main__":
    unittest.main()
