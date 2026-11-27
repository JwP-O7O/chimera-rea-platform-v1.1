"""Comprehensive unit & integration tests for M12-B: Mobile Web UI (`chimera-harness serve`)."""

from __future__ import annotations

import ast
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
import gc
import hashlib
from html.parser import HTMLParser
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
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import warnings
import xml.etree.ElementTree as ET

from chimera.agent_tools_ext import ArtifactStore, ScheduleRegistry
from chimera.llm_client import (
    DEFAULT_PROVIDER_BASE_URLS,
    DEFAULT_PROVIDER_MODELS,
    LLMProviderConfig,
    LLMProviderError,
    LiveLLMClient,
)
from chimera.scheduler import DaemonRunner
from chimera.web_server import (
    ChimeraWebServer,
    ChimeraWebSession,
    MOBILE_SPA_HTML,
    SSEEventHub,
    _resolve_static_asset_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CHIMERA_HARNESS_PY = REPO_ROOT / "chimera_harness.py"
BOUND_URL_RE = re.compile(r"https?://127\.0\.0\.1:(\d+)")
EVIDENCE_ID_RE = re.compile(r"^ev_[a-f0-9]{64}$")


class _MockOpenAIServer:
    """In-process OpenAI-compatible mock server for deterministic Web UI / Daemon tests."""

    def __init__(
        self,
        *,
        script: Optional[list[dict[str, Any]]] = None,
        responder: Optional[Callable[[dict[str, Any], int], dict[str, Any]]] = None,
    ) -> None:
        self._script = list(script or [])
        self._responder = responder
        self._lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                body = json.loads(raw) if raw else {}
                with parent._lock:
                    idx = len(parent.requests)
                    parent.requests.append({"path": self.path, "body": body})
                    if parent._responder is not None:
                        spec = parent._responder(body, idx)
                    elif idx < len(parent._script):
                        spec = parent._script[idx]
                    else:
                        spec = {"kind": "text", "content": f"Mock reply #{idx + 1}."}

                delay = float(spec.get("delay_sec", 0.0) or 0.0)
                if delay > 0:
                    time.sleep(delay)

                if "error_status" in spec:
                    status = int(spec["error_status"])
                    err_payload = json.dumps(
                        {"error": {"message": str(spec.get("message", "mock error"))}}
                    ).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_payload)))
                    self.end_headers()
                    self.wfile.write(err_payload)
                    return

                model = str(body.get("model") or "mock-m12b")
                kind = spec.get("kind", "text")
                msg: dict[str, Any] = {"role": "assistant"}
                if kind == "native_tool_calls":
                    msg["content"] = spec.get("content", "")
                    msg["tool_calls"] = spec["tool_calls"]
                elif kind == "router_json":
                    msg["content"] = json.dumps(
                        {
                            "selected_tools": spec.get("selected_tools", []),
                            "selected_skills": spec.get("selected_skills", []),
                            "selected_mcp": spec.get("selected_mcp", []),
                            "execution_mode": spec.get("execution_mode", "solo"),
                            "rationale": "mock router decision",
                        }
                    )
                else:
                    msg["content"] = str(spec.get("content", "Completed."))

                resp_obj = {
                    "id": f"chatcmpl-mock-{idx}",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                }
                raw_resp = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_resp)))
                self.end_headers()
                self.wfile.write(raw_resp)

        class _Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._httpd = _Srv(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        self._thread.start()

    def snapshot_requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.requests)

    def close(self) -> None:
        try:
            self._httpd.shutdown()
        except Exception:
            pass
        self._thread.join(timeout=2.0)
        self._httpd.server_close()


class _SSEClient:
    """Minimal pure-stdlib SSE stream reader for tests."""

    def __init__(self, host: str, port: int, path: str = "/api/events") -> None:
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._conn = http.client.HTTPConnection(host, port, timeout=10.0)
        self._conn.request("GET", path, headers={"Accept": "text/event-stream"})
        self._resp = self._conn.getresponse()
        self.status = self._resp.status
        self.headers = {k.lower(): v for k, v in self._resp.getheaders()}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        ev_id: Optional[str] = None
        ev_name = "message"
        data_lines: list[str] = []
        try:
            while not self._stop.is_set():
                raw = self._resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    if data_lines or ev_id is not None:
                        joined = "\n".join(data_lines)
                        try:
                            parsed = json.loads(joined)
                        except json.JSONDecodeError:
                            parsed = joined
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

    def wait_for(self, event_type: str, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        seen: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            try:
                item = self.events.get(timeout=min(0.25, rem))
            except queue.Empty:
                continue
            data = item.get("data")
            dtype = data.get("type") if isinstance(data, dict) else None
            if item.get("event") == event_type or dtype == event_type:
                return item
            seen.append(item)
        raise AssertionError(f"Timed out waiting for SSE {event_type!r}; saw={seen!r}")

    def close(self) -> None:
        self._stop.set()
        try:
            self._conn.close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _http_req(
    base_url: str,
    method: str,
    path: str,
    *,
    json_body: Optional[Any] = None,
    raw_body: Optional[bytes] = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    data: Optional[bytes] = raw_body
    headers: dict[str, str] = {}
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except HTTPError as exc:
        with closing(exc):
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    json_body: Optional[Any] = None,
    raw_body: Optional[bytes] = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    st, hdrs, raw = _http_req(
        base_url,
        method,
        path,
        json_body=json_body,
        raw_body=raw_body,
        timeout=timeout,
    )
    return st, hdrs, json.loads(raw.decode("utf-8"))


class _M12WebServeBase(unittest.TestCase):
    def setUp(self) -> None:
        warnings.simplefilter("error", ResourceWarning)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        self.state_dir = self.tmp_root / "state"
        self.managed_dir = self.tmp_root / "managed"
        self.workspace_dir = self.tmp_root / "workspace"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._mocks: list[_MockOpenAIServer] = []
        self._servers: list[ChimeraWebServer] = []

    def tearDown(self) -> None:
        for srv in reversed(self._servers):
            srv.close()
        for m in reversed(self._mocks):
            m.close()
        gc.collect()
        self._tmp.cleanup()

    def start_mock(
        self,
        *,
        script: Optional[list[dict[str, Any]]] = None,
        responder: Optional[Callable[[dict[str, Any], int], dict[str, Any]]] = None,
    ) -> _MockOpenAIServer:
        m = _MockOpenAIServer(script=script, responder=responder)
        self._mocks.append(m)
        return m

    def make_env(self, *, mock_url: Optional[str] = None) -> dict[str, str]:
        env = dict(os.environ)
        for k in (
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
        ):
            env.pop(k, None)
        env["HOME"] = str(self.tmp_root / "home")
        Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
        if mock_url:
            env["CHIMERA_LLM_PROVIDER"] = "openai"
            env["CHIMERA_LLM_BASE_URL"] = mock_url
            env["CHIMERA_LLM_MODEL"] = "mock-m12b"
        return env


class TestM12BHygieneAndUnitContracts(_M12WebServeBase):
    """AST hygiene, ArtifactStore extensions, and SSEEventHub unit tests."""

    def test_ast_hygiene_and_pure_stdlib(self) -> None:
        forbidden_tmp = chr(47) + "t" + "mp"
        allowed = sys.stdlib_module_names | {"chimera"}
        targets = (
            REPO_ROOT / "chimera" / "web_server.py",
            REPO_ROOT / "chimera" / "agent_tools_ext.py",
            REPO_ROOT / "chimera" / "cli.py",
            Path(__file__),
        )
        for py_file in targets:
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_tmp, src, f"Forbidden temp literal in {py_file}")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], allowed, str(py_file))
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        self.assertIn(node.module.split(".")[0], allowed, str(py_file))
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

    def test_artifact_store_save_read_list_and_traversal(self) -> None:
        store = ArtifactStore(self.state_dir)
        saved = store.save("report.md", "# Header\nBody text.\n", summary="Audit summary")
        self.assertTrue(saved["ok"])
        self.assertEqual(saved["name"], "report.md")
        self.assertEqual(saved["summary"], "Audit summary")

        # Persists summary/saved_at across a fresh instance and keeps count == 1 (M10 compat)
        store2 = ArtifactStore(self.state_dir)
        listed = store2.list_artifacts()
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["artifacts"][0]["name"], "report.md")
        self.assertEqual(listed["artifacts"][0]["summary"], "Audit summary")
        self.assertEqual(listed["artifacts"][0]["sha256"], saved["sha256"])

        read_back = store2.read("report.md")
        self.assertTrue(read_back["ok"])
        self.assertEqual(read_back["content"], "# Header\nBody text.\n")
        self.assertEqual(read_back["sha256"], saved["sha256"])
        self.assertEqual(read_back["summary"], "Audit summary")
        self.assertEqual(read_back["bytes"], saved["bytes"])

        # External file fallback (no sidecar)
        ext_file = store2.root / "external.txt"
        ext_file.write_text("external content", encoding="utf-8")
        ext_read = store2.read("external.txt")
        self.assertEqual(ext_read["content"], "external content")
        self.assertEqual(ext_read["summary"], "")
        self.assertEqual(store2.list_artifacts()["count"], 2)

        # Missing file raises FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            store2.read("missing.md")

        # Traversal, slash, NUL, leading dot, and symlink escape raise ValueError
        for bad_name in (
            "../secret.txt",
            "sub/file.txt",
            "sub\\file.txt",
            ".hidden",
            "bad\x00name.txt",
            "report.md\n",
            "",
        ):
            with self.assertRaises(ValueError):
                store2.read(bad_name)
            with self.assertRaises(ValueError):
                store2.save(bad_name, "x")

        outside = self.tmp_root / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        link = store2.root / "link.txt"
        link.symlink_to(outside)
        with self.assertRaises(ValueError):
            store2.read("link.txt")
        self.assertEqual(store2.list_artifacts()["count"], 2)

    def test_sse_event_hub_replay_frame_and_close(self) -> None:
        hub = SSEEventHub(maxlen=10)
        e1 = hub.publish("turn_start", {"step": 1})
        e2 = hub.publish("tool_call", {"tool": "read_file"})
        self.assertEqual(e1["id"], 1)
        self.assertEqual(e2["id"], 2)

        frame = hub.format_sse_frame(e1).decode("utf-8")
        self.assertIn("id: 1\n", frame)
        self.assertIn("event: turn_start\n", frame)
        self.assertIn('"type":"turn_start"', frame)

        self.assertEqual(len(hub.snapshot()), 2)
        self.assertEqual([e["id"] for e in hub.snapshot(since_id=1)], [2])

        sub_q, replay = hub.subscribe(since_id=1)
        self.assertEqual([e["id"] for e in replay], [2])
        hub.publish("final_answer", {"content": "done"})
        nxt = sub_q.get(timeout=1.0)
        self.assertIsNotNone(nxt)
        assert nxt is not None
        self.assertEqual(nxt["type"], "final_answer")

        hub.close()
        self.assertIsNone(sub_q.get(timeout=1.0))


class TestM12BCliServeAndCaps(_M12WebServeBase):
    """CLI `serve` validation, Termux caps, live RSS ceiling, and signal shutdown."""

    def _run_cli(self, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(CHIMERA_HARNESS_PY)] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.workspace_dir),
            env=env,
            timeout=15.0,
            check=False,
        )

    def test_cli_serve_cap_and_range_rejections(self) -> None:
        env = self.make_env()
        env["TERMUX_VERSION"] = "0.118"
        cases = (
            (["--json", "serve", "--max-workers", "5"], "worker"),
            (["--json", "serve", "--max-workers", "0"], "worker"),
            (["--json", "serve", "--max-workers", "-1"], "worker"),
            (["--json", "serve", "--max-rss-mb", "251"], "rss"),
            (["--json", "serve", "--max-rss-mb", "0"], "rss"),
            (["--json", "serve", "--max-rss-mb", "-5"], "rss"),
            (["--json", "serve", "--port", "-1"], "port"),
            (["--json", "serve", "--port", "65536"], "port"),
            (["--json", "serve", "--max-turns", "0"], "max-turns"),
            (["--json", "serve", "--max-turns", "31"], "max-turns"),
            (["--json", "serve", "--host", ""], "host"),
            (["--json", "serve", "--host", "0.0.0.0"], "token"),
        )
        for args, token in cases:
            res = self._run_cli(["--state-dir", str(self.state_dir)] + args, env)
            self.assertEqual(res.returncode, 2, f"{args} -> rc={res.returncode} out={res.stdout} err={res.stderr}")
            self.assertNotIn("Traceback", res.stdout + res.stderr)
            parsed = json.loads(res.stdout)
            self.assertIn(token, parsed["error"].lower())

    def test_live_rss_ceiling_rejection_at_runtime_and_cli(self) -> None:
        mock = self.start_mock(script=[{"kind": "text", "content": "Should not run"}])
        env = self.make_env(mock_url=mock.base_url)

        # CLI startup rejects --max-rss-mb 1 when live RSS > 1 MB
        res = self._run_cli(
            [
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
            env,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("rss", (res.stdout + res.stderr).lower())
        self.assertEqual(mock.snapshot_requests(), [])

        # Runtime RSS spike inside running ChimeraWebSession rejects /api/health & /api/chat with 503
        with patch.dict(os.environ, env, clear=True):
            with ChimeraWebServer(
                self.state_dir,
                self.managed_dir,
                host="127.0.0.1",
                port=0,
                workspace=self.workspace_dir,
                provider="openai",
                max_workers=2,
                max_rss_mb=250.0,
            ) as srv:
                with patch("chimera.web_server.get_current_rss_mb", return_value=260.0):
                    st_h, _, h = _http_json(srv.base_url, "GET", "/api/health")
                    self.assertEqual(st_h, 503)
                    self.assertFalse(h["ok"])
                    self.assertIn("rss", h["error"].lower())

                    st_c, _, c = _http_json(
                        srv.base_url, "POST", "/api/chat", json_body={"prompt": "Hello"}
                    )
                    self.assertEqual(st_c, 503)
                    self.assertFalse(c["ok"])
                    self.assertIn("rss", c["error"].lower())
                self.assertEqual(mock.snapshot_requests(), [])

    def test_cli_serve_port0_json_and_clean_signals(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)
        for sig, use_json in ((signal.SIGTERM, True), (signal.SIGINT, False)):
            cmd = [sys.executable, str(CHIMERA_HARNESS_PY)]
            if use_json:
                cmd.append("--json")
            cmd.extend(
                [
                    "serve",
                    "--state-dir",
                    str(self.state_dir),
                    "--managed-dir",
                    str(self.managed_dir),
                    "--port",
                    "0",
                    "--provider",
                    "openai",
                ]
            )
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=str(self.workspace_dir),
                env=env,
            )
            try:
                assert proc.stdout is not None
                first_line = proc.stdout.readline()
                m = BOUND_URL_RE.search(first_line)
                self.assertIsNotNone(m, f"Expected bound URL in first line, got {first_line!r}")
                assert m is not None
                base_url = f"http://127.0.0.1:{m.group(1)}"
                if use_json:
                    banner = json.loads(first_line.strip())
                    self.assertEqual(banner["port"], int(m.group(1)))

                st_h, _, health = _http_json(base_url, "GET", "/api/health")
                self.assertEqual(st_h, 200)
                self.assertTrue(health["ok"])

                proc.send_signal(sig)
                out_rest, err = proc.communicate(timeout=5.0)
                self.assertEqual(proc.returncode, 0, err + out_rest)
                self.assertNotIn("Traceback", first_line + out_rest + err)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)


class TestM12BHttpSseAndConcurrency(_M12WebServeBase):
    """HTTP/SSE API endpoints, Mobile SPA, provider switching, error rollback, and SQLite concurrency."""

    def _start_web(
        self,
        env: dict[str, str],
        *,
        max_workers: int = 4,
        route_mode: str = "heuristic",
    ) -> ChimeraWebServer:
        with patch.dict(os.environ, env, clear=True):
            srv = ChimeraWebServer(
                self.state_dir,
                self.managed_dir,
                host="127.0.0.1",
                port=0,
                workspace=self.workspace_dir,
                provider="openai",
                route_mode=route_mode,
                max_workers=max_workers,
                max_rss_mb=250.0,
            )
            srv.start()
            self._servers.append(srv)
            return srv

    def test_mobile_spa_and_http_error_contracts(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)
        srv = self._start_web(env)

        for path in ("/", "/?mobile=1&v=2"):
            st, hdrs, raw = _http_req(srv.base_url, "GET", path)
            self.assertEqual(st, 200)
            self.assertIn("text/html", hdrs.get("content-type", ""))
            html = raw.decode("utf-8")
            self.assertIn("width=device-width", html)
            self.assertIsNone(
                re.search(r'<(?:script|link)[^>]+(?:src|href)=["\']https?://', html, re.I)
            )
            for ref in (
                "/api/chat",
                "/api/events",
                "/api/checklist",
                "/api/artifacts",
                "/api/evidence",
                "/api/providers",
                "/api/provider",
            ):
                self.assertIn(ref, html)

        # Method not allowed -> 405 pure JSON; missing paths -> 404 pure JSON
        for method in ("POST", "DELETE"):
            st, hdrs, body = _http_json(srv.base_url, method, "/", raw_body=b"")
            self.assertEqual(st, 405)
            self.assertIn("application/json", hdrs.get("content-type", ""))
            self.assertFalse(body["ok"])

        st404, hdrs404, b404 = _http_json(srv.base_url, "GET", "/nonexistent.js")
        self.assertEqual(st404, 404)
        self.assertIn("application/json", hdrs404.get("content-type", ""))
        self.assertFalse(b404["ok"])

        # Raw HTTP traversal attempts on /api/artifacts/
        for bad_path in (
            "/api/artifacts/../../etc/passwd",
            "/api/artifacts/%2e%2e/secret",
            "/api/artifacts/..%2f..%2fetc%2fpasswd",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
            try:
                conn.request("GET", bad_path)
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 400)
                self.assertFalse(data["ok"])
            finally:
                conn.close()

        st_am, _, _ = _http_json(srv.base_url, "GET", "/api/artifacts/absent.md")
        self.assertEqual(st_am, 404)
        st_em, _, _ = _http_json(srv.base_url, "GET", f"/api/evidence/ev_{'a' * 64}")
        self.assertEqual(st_em, 404)

    def test_chat_sse_checklist_artifacts_evidence_and_restart_persistence(self) -> None:
        mock = self.start_mock(
            script=[
                {
                    "kind": "native_tool_calls",
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "update_steps",
                            {
                                "steps": [
                                    {"title": "Step 1", "status": "in_progress"},
                                    {"title": "Step 2", "status": "pending"},
                                ]
                            },
                        )
                    ],
                },
                {
                    "kind": "text",
                    "content": "<chimera_tool>"
                    + json.dumps(
                        [
                            {
                                "name": "save_artifact",
                                "arguments": {
                                    "name": "m12b_note.md",
                                    "content": "# Note\nVerified.",
                                    "summary": "M12B summary",
                                },
                            },
                            {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Step 1", "status": "done"},
                                        {"title": "Step 2", "status": "skipped"},
                                    ]
                                },
                            },
                        ]
                    )
                    + "</chimera_tool>",
                },
                {"kind": "text", "content": "All steps finalized."},
            ]
        )
        env = self.make_env(mock_url=mock.base_url)
        srv = self._start_web(env)

        # Empty ?once=1 closes cleanly without blocking
        st_o0, hdrs_o0, raw_o0 = _http_req(srv.base_url, "GET", "/api/events?once=1")
        self.assertEqual(st_o0, 200)
        self.assertIn("text/event-stream", hdrs_o0.get("content-type", ""))
        self.assertTrue(raw_o0.startswith(b":"))

        sse = _SSEClient("127.0.0.1", srv.port, "/api/events")
        try:
            st_c, _, chat = _http_json(
                srv.base_url,
                "POST",
                "/api/chat",
                json_body={"prompt": "Run tool workflow", "max_turns": 6},
            )
            self.assertEqual(st_c, 200)
            self.assertTrue(chat["ok"])
            self.assertIn("All steps finalized", chat["answer"])
            self.assertGreaterEqual(len(chat["evidence_ids"]), 1)
            self.assertRegex(chat["evidence_ids"][0], EVIDENCE_ID_RE)

            for ev_type in (
                "capabilities_selected",
                "turn_start",
                "tool_call",
                "steps_updated",
                "tool_result",
                "final_answer",
            ):
                frame = sse.wait_for(ev_type, timeout=5.0)
                self.assertEqual(frame["data"]["type"], ev_type)
        finally:
            sse.close()

        # ?once=1 now contains framed data
        st_o1, _, raw_o1 = _http_req(srv.base_url, "GET", "/api/events?once=1")
        self.assertEqual(st_o1, 200)
        self.assertIn(b"data:", raw_o1)

        _, _, ev_hist = _http_json(srv.base_url, "GET", "/api/events/history")
        self.assertLessEqual(len(ev_hist["events"]), 1000)

        _, _, art = _http_json(srv.base_url, "GET", "/api/artifacts/m12b_note.md")
        self.assertEqual(art["content"], "# Note\nVerified.")
        self.assertEqual(art["summary"], "M12B summary")
        self.assertEqual(
            art["sha256"],
            hashlib.sha256(b"# Note\nVerified.").hexdigest(),
        )

        _, _, ev = _http_json(
            srv.base_url, "GET", f"/api/evidence/{chat['evidence_ids'][0]}"
        )
        self.assertEqual(ev["evidence"]["evidence_id"], chat["evidence_ids"][0])

        # Checklist persists across server restart
        srv.close()
        self._servers.remove(srv)
        srv2 = self._start_web(env)
        _, _, chk = _http_json(srv2.base_url, "GET", "/api/checklist")
        self.assertEqual(
            chk["steps"],
            [
                {"title": "Step 1", "status": "done"},
                {"title": "Step 2", "status": "skipped"},
            ],
        )

    def test_provider_switching_validation_and_chat_error_rollback(self) -> None:
        mock1 = self.start_mock(
            responder=lambda body, idx: {"error_status": 500, "message": "Boom 500"}
        )
        mock2 = self.start_mock(
            script=[
                {"kind": "router_json", "selected_tools": ["read_file"]},
                {"kind": "text", "content": "Recovered cleanly on mock2."},
            ]
        )
        env = self.make_env(mock_url=mock1.base_url)
        srv = self._start_web(env)

        # Invalid POST /api/provider payloads -> 400 without mutating state
        for bad_raw in (
            b"{}",
            b"[]",
            b"{bad-json",
            json.dumps({"provider": "bogus"}).encode("utf-8"),
            json.dumps({"provider": "openai", "route_mode": "invalid"}).encode("utf-8"),
            json.dumps({"provider": "openai", "base_url": "ftp://bad"}).encode("utf-8"),
            json.dumps({"provider": "openai", "model": 42}).encode("utf-8"),
            json.dumps({"provider": "openai", "model": "   "}).encode("utf-8"),
        ):
            st, _, err_b = _http_json(
                srv.base_url, "POST", "/api/provider", raw_body=bad_raw
            )
            self.assertEqual(st, 400, f"Expected 400 for {bad_raw!r}, got {st}: {err_b}")
            self.assertFalse(err_b["ok"])

        _, _, p_before = _http_json(srv.base_url, "GET", "/api/providers")
        self.assertEqual(p_before["active_provider"], "openai")
        self.assertEqual(p_before["active_model"], "mock-m12b")

        # Failed chat turn emits chat_error SSE and rolls back loop.messages cleanly
        sse = _SSEClient("127.0.0.1", srv.port, "/api/events")
        try:
            st_err, _, err_chat = _http_json(
                srv.base_url, "POST", "/api/chat", json_body={"prompt": "Fail turn"}
            )
            self.assertEqual(st_err, 502)
            self.assertFalse(err_chat["ok"])
            sse.wait_for("chat_error", timeout=5.0)
            self.assertEqual(len(srv.session.loop.messages), 0)

            # Switch provider to mock2 + ai route_mode -> emits provider_changed & recovers
            st_sw, _, sw = _http_json(
                srv.base_url,
                "POST",
                "/api/provider",
                json_body={
                    "provider": "openai",
                    "model": "mock2-model",
                    "base_url": mock2.base_url,
                    "route_mode": "ai",
                },
            )
            self.assertEqual(st_sw, 200)
            self.assertEqual(sw["active_model"], "mock2-model")
            self.assertEqual(sw["route_mode"], "ai")
            sse.wait_for("provider_changed", timeout=5.0)
        finally:
            sse.close()

        st_ok, _, ok_chat = _http_json(
            srv.base_url, "POST", "/api/chat", json_body={"prompt": "Recover turn"}
        )
        self.assertEqual(st_ok, 200)
        self.assertTrue(ok_chat["ok"])
        self.assertIn("Recovered cleanly", ok_chat["answer"])
        self.assertEqual(len(srv.session.loop.messages), 2)

        # Switching provider alone resets model/base_url to target provider defaults
        st_gem, _, gem = _http_json(
            srv.base_url, "POST", "/api/provider", json_body={"provider": "gemini"}
        )
        self.assertEqual(st_gem, 200)
        self.assertEqual(gem["active_provider"], "gemini")
        self.assertEqual(gem["active_model"], DEFAULT_PROVIDER_MODELS["gemini"])
        self.assertEqual(gem["active_base_url"], DEFAULT_PROVIDER_BASE_URLS["gemini"])

    def test_non_blocking_health_and_concurrent_daemon_shared_state(self) -> None:
        def _responder(body: dict[str, Any], idx: int) -> dict[str, Any]:
            last_msg = str(body["messages"][-1]["content"])
            if "[TOOL RESULT:" in last_msg:
                return {"kind": "text", "content": f"Turn {idx} complete."}
            return {
                "kind": "native_tool_calls",
                "delay_sec": 0.2,
                "tool_calls": [
                    _tool_call(
                        f"tc_{idx}",
                        "save_artifact",
                        {"name": f"shared_{idx}.md", "content": f"Item {idx}"},
                    )
                ],
            }

        mock = self.start_mock(responder=_responder)
        env = self.make_env(mock_url=mock.base_url)

        reg = ScheduleRegistry(self.state_dir)
        reg.create("Scheduled shared task", cron="* * * * *")

        srv = self._start_web(env, max_workers=2)
        with patch.dict(os.environ, env, clear=True):
            daemon = DaemonRunner(
                self.state_dir,
                self.managed_dir,
                workspace=self.workspace_dir,
                poll_interval=0.1,
                max_workers=2,
                max_rss_mb=250.0,
                provider="openai",
            )
            daemon_box: dict[str, Any] = {}
            chat_box: dict[str, Any] = {}

            def _run_daemon() -> None:
                daemon_box["summary"] = daemon.run(once=True)

            def _run_chat() -> None:
                st, _, body = _http_json(
                    srv.base_url,
                    "POST",
                    "/api/chat",
                    json_body={"prompt": "Web concurrent turn"},
                    timeout=20.0,
                )
                chat_box["status"] = st
                chat_box["body"] = body

            td = threading.Thread(target=_run_daemon, daemon=True)
            tc = threading.Thread(target=_run_chat, daemon=True)
            td.start()
            tc.start()

            # Health remains immediately responsive while chat & daemon execute
            t0 = time.monotonic()
            st_h, _, h = _http_json(srv.base_url, "GET", "/api/health", timeout=5.0)
            elapsed = time.monotonic() - t0
            self.assertEqual(st_h, 200)
            self.assertTrue(h["ok"])
            self.assertLess(elapsed, 2.0)

            td.join(timeout=20.0)
            tc.join(timeout=20.0)

        self.assertEqual(chat_box.get("status"), 200)
        self.assertTrue(chat_box["body"]["ok"])
        self.assertEqual(daemon_box["summary"]["completed"], 1)
        self.assertEqual(daemon_box["summary"]["failed"], 0)

        sched = next(iter(reg.list_all()["schedules"]))
        daemon_ev_id = sched["last_evidence_id"]
        st_ev, _, ev_resp = _http_json(
            srv.base_url, "GET", f"/api/evidence/{daemon_ev_id}"
        )
        self.assertEqual(st_ev, 200)
        self.assertEqual(ev_resp["evidence"]["evidence_id"], daemon_ev_id)

    def test_head_validation_matches_get_with_empty_body(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)
        srv = self._start_web(env)

        srv.session.artifacts.save(
            "valid_head.md", "# Header\nBody text.\n", summary="Head check"
        )
        outside = self.tmp_root / "outside_head.txt"
        outside.write_text("secret", encoding="utf-8")
        escape_link = srv.session.artifacts.root / "escape.md"
        escape_link.symlink_to(outside)

        ev = srv.session.harness.evidence_store.record_evidence(
            payload={"check": "head_parity"},
            authority="controlled-replay",
            confidence="observed",
            operation="test.head",
        )

        def _req_raw(method: str, path: str) -> tuple[int, dict[str, str], bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
            try:
                conn.request(method, path)
                resp = conn.getresponse()
                body = resp.read()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                return resp.status, hdrs, body
            finally:
                conn.close()

        paths_to_compare = [
            "/",
            "/api/health",
            "/api/providers",
            "/api/artifacts",
            "/api/artifacts/valid_head.md",
            "/api/artifacts/missing.md",
            "/api/artifacts/",
            "/api/artifacts/%2e%2e",
            "/api/artifacts/..%2fsecret",
            "/api/artifacts/escape.md",
            "/api/evidence",
            f"/api/evidence/{ev.evidence_id}",
            "/api/evidence/",
            "/api/evidence/%2e%2e",
            "/api/evidence/bad_id",
            f"/api/evidence/ev_{'0' * 64}",
            "/nonexistent_route",
        ]
        with patch("chimera.web_server.get_current_rss_mb", return_value=42.5):
            for path in paths_to_compare:
                g_st, g_hdrs, g_body = _req_raw("GET", path)
                h_st, h_hdrs, h_body = _req_raw("HEAD", path)
                self.assertEqual(h_st, g_st, f"HEAD vs GET status mismatch on {path}")
                self.assertEqual(h_body, b"", f"HEAD returned non-empty body on {path}")
                self.assertEqual(
                    h_hdrs.get("content-type"),
                    g_hdrs.get("content-type"),
                    f"Content-Type mismatch on {path}",
                )
                self.assertEqual(
                    h_hdrs.get("content-length"),
                    g_hdrs.get("content-length"),
                    f"Content-Length mismatch on {path}",
                )
                self.assertEqual(int(h_hdrs["content-length"]), len(g_body))

        # /api/chat HEAD 405 preserves Allow header and empty body
        g_chat_st, g_chat_hdrs, _ = _req_raw("GET", "/api/chat")
        h_chat_st, h_chat_hdrs, h_chat_body = _req_raw("HEAD", "/api/chat")
        self.assertEqual(g_chat_st, 405)
        self.assertEqual(h_chat_st, 405)
        self.assertEqual(h_chat_body, b"")
        self.assertEqual(h_chat_hdrs.get("content-type"), g_chat_hdrs.get("content-type"))
        self.assertIn("POST", h_chat_hdrs.get("allow", ""))

        # /api/health HEAD reflects RSS 503 just like GET
        with patch("chimera.web_server.get_current_rss_mb", return_value=260.0):
            g_st, g_hdrs, g_body = _req_raw("GET", "/api/health")
            h_st, h_hdrs, h_body = _req_raw("HEAD", "/api/health")
            self.assertEqual(g_st, 503)
            self.assertEqual(h_st, 503)
            self.assertEqual(h_body, b"")
            self.assertEqual(h_hdrs.get("content-length"), str(len(g_body)))

        # HEAD /api/events returns 200 text/event-stream immediately with empty body
        ev_st, ev_hdrs, ev_body = _req_raw("HEAD", "/api/events")
        self.assertEqual(ev_st, 200)
        self.assertIn("text/event-stream", ev_hdrs.get("content-type", ""))
        self.assertEqual(ev_body, b"")

    def test_static_font_assets_headers_and_traversal_rejection(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)
        srv = self._start_web(env)

        expected_fonts = {
            "assets/fonts/xvf_regular.ttf": "0cf20089544db491fceac863f91e20590e25303602bfaf57b87d2b224eea1c0e",
            "assets/fonts/xvf_medium.ttf": "874e0787a699f7a0473e98708bdbf18f4610281e826d2a132313a36b9e9bae0d",
            "assets/fonts/xvf_semibold.ttf": "caaa045fff77c282abcb58336ae8e90bccf38729edc4ab567be3ad229e1d993a",
            "assets/fonts/xvf_bold.ttf": "be4519fdd8d9cacd4afc24343b676fbe9ac9856ce8a8a9c6a4f9817f584960ed",
            "assets/fonts/xvf_italic.ttf": "997e1f897685ef4ea03abb097fd058b867bb8ee68fa425686450c3174b181f6f",
            "assets/fonts/xvf_semibold_italic.ttf": "691f618f5bd15c8a14d31b3789110032591cabc62dbad72d41bf550c48133ee5",
            "assets/fonts/xvf_mono_regular.ttf": "e6d8a99b296c0f5175b4f0b7c7326cf012c41ff36bdafca419fdcd76ee40d49f",
            "assets/fonts/xvf_mono_semibold.ttf": "30aa845c57fa6c59f8307434f3d9e6a855616214dd729b70a068fab145dc70e0",
        }

        def _req_raw(method: str, path: str) -> tuple[int, dict[str, str], bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
            try:
                conn.request(method, path)
                resp = conn.getresponse()
                body = resp.read()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                return resp.status, hdrs, body
            finally:
                conn.close()

        # Verify X-Content-Type-Options: nosniff on / and /api/health
        for route in ("/", "/api/health"):
            st_r, hdrs_r, _ = _req_raw("GET", route)
            self.assertEqual(st_r, 200)
            self.assertEqual(hdrs_r.get("x-content-type-options", "").lower(), "nosniff")
            self.assertIn("no-store", hdrs_r.get("cache-control", ""))

        # Verify all 8 bundled fonts (GET + HEAD parity, SFNT tables, headers, SHA-256)
        for rel_path, expected_sha in expected_fonts.items():
            url_path = "/" + rel_path
            st_g, hdrs_g, body_g = _req_raw("GET", url_path)
            st_h, hdrs_h, body_h = _req_raw("HEAD", url_path)
            self.assertEqual(st_g, 200, url_path)
            self.assertEqual(st_h, 200, url_path)
            self.assertEqual(body_h, b"")
            self.assertEqual(hdrs_g.get("content-type"), "font/ttf")
            self.assertEqual(hdrs_h.get("content-type"), "font/ttf")
            self.assertEqual(int(hdrs_h.get("content-length", "0")), len(body_g))
            self.assertEqual(
                hdrs_g.get("cache-control"),
                "public, max-age=31536000, immutable",
            )
            self.assertEqual(hdrs_g.get("x-content-type-options", "").lower(), "nosniff")
            self.assertEqual(hashlib.sha256(body_g).hexdigest(), expected_sha)
            # Validate SFNT header & required TrueType tables
            self.assertGreaterEqual(len(body_g), 12)
            sfnt_ver, num_tables = struct.unpack(">IH", body_g[:6])
            self.assertIn(sfnt_ver, (0x00010000, 0x4F54544F))
            tables = {
                body_g[12 + i * 16 : 16 + i * 16].decode("ascii", errors="replace")
                for i in range(num_tables)
            }
            for tbl in ("cmap", "head", "maxp", "name"):
                self.assertIn(tbl, tables, f"Missing {tbl} in {rel_path}")

        # Verify appicon_dark.svg static serving
        st_svg, hdrs_svg, body_svg = _req_raw("GET", "/assets/appicon_dark.svg")
        self.assertEqual(st_svg, 200)
        self.assertEqual(hdrs_svg.get("content-type"), "image/svg+xml")
        self.assertEqual(hdrs_svg.get("x-content-type-options", "").lower(), "nosniff")
        self.assertEqual(
            hashlib.sha256(body_svg).hexdigest(),
            "3a7c2d0b47f01b1d5519fad62132cdec6c748f08eaee886d5f6df18787d1ea51",
        )

        # Missing assets return 404 JSON
        for missing in ("/assets/", "/assets/fonts/missing.ttf", "/assets/missing.svg"):
            st_m, hdrs_m, raw_m = _req_raw("GET", missing)
            self.assertEqual(st_m, 404, missing)
            self.assertIn("application/json", hdrs_m.get("content-type", ""))
            self.assertFalse(json.loads(raw_m.decode("utf-8"))["ok"])

        # Traversal, NUL, encoding, hidden dot, backslash, and unlisted extensions rejected
        for bad_path in (
            "/assets/../../etc/passwd",
            "/assets/%2e%2e/secret.ttf",
            "/assets/%2e%2e%2fsecret",
            "/assets/fonts/%2e%2e/xvf_regular.ttf",
            "/assets/%00",
            "/assets/.hidden.ttf",
            "/assets/fonts/.hidden",
            "/assets/fonts\\xvf_regular.ttf",
            "/assets/fonts/xvf_regular.ttf/",
            "/assets/%252e%252e/xvf_regular.ttf",
        ):
            st_b, hdrs_b, raw_b = _req_raw("GET", bad_path)
            self.assertIn(st_b, (400, 403), f"Expected 400/403 for {bad_path}, got {st_b}")
            self.assertIn("application/json", hdrs_b.get("content-type", ""))
            self.assertFalse(json.loads(raw_b.decode("utf-8"))["ok"])

        # Symlink escape inside an assets root is rejected with 403
        sym_assets_root = self.tmp_root / "mock_assets_root"
        sym_assets_root.mkdir(parents=True, exist_ok=True)
        outside_file = self.tmp_root / "outside_secret.ttf"
        outside_file.write_bytes(b"SECRET_TTF_BYTES")
        sym_target = sym_assets_root / "escape.ttf"
        sym_target.symlink_to(outside_file)
        resolved, err = _resolve_static_asset_path("escape.ttf", assets_root=sym_assets_root)
        self.assertIsNone(resolved)
        self.assertEqual(err, (403, "Symlink asset path not allowed"))

    def test_known_allowed_methods_405_and_allow_headers(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)
        srv = self._start_web(env)

        expectations = [
            ("/", ("POST", "PUT", "DELETE", "PATCH"), {"GET", "HEAD"}),
            ("/index.html", ("POST", "DELETE"), {"GET", "HEAD"}),
            ("/ui", ("POST", "PUT"), {"GET", "HEAD"}),
            ("/chat", ("POST", "DELETE"), {"GET", "HEAD"}),
            ("/favicon.ico", ("POST", "DELETE"), {"GET", "HEAD"}),
            ("/assets/fonts/xvf_regular.ttf", ("POST", "PUT", "DELETE"), {"GET", "HEAD"}),
            ("/api/health", ("POST", "PUT", "DELETE"), {"GET", "HEAD"}),
            ("/api/capabilities", ("POST", "DELETE"), {"GET", "HEAD"}),
            ("/api/chat", ("GET", "HEAD", "PUT", "DELETE"), {"POST"}),
            ("/api/provider", ("GET", "PUT", "DELETE"), {"POST"}),
            ("/api/chat/reset", ("GET", "HEAD", "PUT", "DELETE"), {"POST"}),
            ("/api/memory", ("PUT", "DELETE", "PATCH"), {"GET", "HEAD", "POST"}),
            ("/api/schedules", ("PUT", "DELETE", "PATCH"), {"GET", "HEAD", "POST"}),
            ("/api/instructions", ("PUT", "DELETE", "PATCH"), {"GET", "HEAD", "POST"}),
        ]
        for path, bad_methods, expected_allow in expectations:
            for method in bad_methods:
                conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
                try:
                    headers = {"Content-Length": "2"} if method in ("POST", "PUT", "PATCH") else {}
                    conn.request(method, path, body=b"{}" if headers else None, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    hdrs = {k.lower(): v for k, v in resp.getheaders()}
                finally:
                    conn.close()
                self.assertEqual(resp.status, 405, f"{method} {path} returned {resp.status}")
                self.assertIn("application/json", hdrs.get("content-type", ""))
                allow_tokens = {
                    tok.strip().upper()
                    for tok in hdrs.get("allow", "").split(",")
                    if tok.strip()
                }
                self.assertEqual(allow_tokens, expected_allow, f"{method} {path} Allow={hdrs.get('allow')!r}")
                if method == "HEAD":
                    self.assertEqual(raw, b"")
                else:
                    self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])

    def test_http_server_connection_cap_and_sse_non_starvation(self) -> None:
        mock = self.start_mock(script=[{"kind": "text", "content": "Chat OK under 32 SSE"}])
        env = self.make_env(mock_url=mock.base_url)

        # Part A: max_connections=4 rejects 5th simultaneous connection with 503
        with patch.dict(os.environ, env, clear=True):
            srv_cap = ChimeraWebServer(
                self.state_dir / "cap_state",
                self.managed_dir / "cap_managed",
                host="127.0.0.1",
                port=0,
                workspace=self.workspace_dir,
                provider="openai",
                max_workers=2,
                max_rss_mb=250.0,
                max_connections=4,
                request_timeout=2.0,
                sse_timeout=3.0,
            )
            srv_cap.start()
            self._servers.append(srv_cap)

        held: list[socket.socket] = []
        try:
            for _ in range(4):
                s = socket.create_connection(("127.0.0.1", srv_cap.port), timeout=2.0)
                s.sendall(b"GET /api/health HTTP/1.1\r\n")
                held.append(s)

            # Wait briefly until all 4 semaphore slots are occupied
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                with srv_cap.httpd._active_lock:
                    if len(srv_cap.httpd._active_requests) >= 4:
                        break
                time.sleep(0.02)

            conn = http.client.HTTPConnection("127.0.0.1", srv_cap.port, timeout=2.0)
            try:
                conn.request("GET", "/api/health")
                resp = conn.getresponse()
                raw = resp.read()
                self.assertEqual(resp.status, 503)
                parsed = json.loads(raw.decode("utf-8"))
                self.assertFalse(parsed["ok"])
            finally:
                conn.close()

            # Free one slot and verify health recovers to 200
            held.pop().close()
            deadline2 = time.monotonic() + 1.5
            while time.monotonic() < deadline2:
                with srv_cap.httpd._active_lock:
                    if len(srv_cap.httpd._active_requests) < 4:
                        break
                time.sleep(0.02)

            st_ok, _, body_ok = _http_json(srv_cap.base_url, "GET", "/api/health", timeout=2.0)
            self.assertEqual(st_ok, 200)
            self.assertTrue(body_ok["ok"])
        finally:
            for s in held:
                try:
                    s.close()
                except OSError:
                    pass

        # Part B: 32 concurrent SSE clients do not starve health, artifacts, or chat
        srv = self._start_web(env, max_workers=2)
        sse_clients: list[_SSEClient] = []
        try:
            for _ in range(32):
                cli = _SSEClient("127.0.0.1", srv.port, "/api/events")
                self.assertEqual(cli.status, 200)
                sse_clients.append(cli)

            st_h, _, h = _http_json(srv.base_url, "GET", "/api/health", timeout=3.0)
            self.assertEqual(st_h, 200)
            self.assertTrue(h["ok"])

            st_a, _, a = _http_json(srv.base_url, "GET", "/api/artifacts", timeout=3.0)
            self.assertEqual(st_a, 200)
            self.assertTrue(a["ok"])

            st_c, _, c = _http_json(
                srv.base_url,
                "POST",
                "/api/chat",
                json_body={"prompt": "Hello with 32 SSE subscribers"},
                timeout=5.0,
            )
            self.assertEqual(st_c, 200)
            self.assertTrue(c["ok"])
            self.assertIn("Chat OK under 32 SSE", c["answer"])
        finally:
            for cli in sse_clients:
                cli.close()

    def test_http_server_socket_timeouts_and_stalled_shutdown(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)
        with patch.dict(os.environ, env, clear=True):
            srv = ChimeraWebServer(
                self.state_dir / "timeout_state",
                self.managed_dir / "timeout_managed",
                host="127.0.0.1",
                port=0,
                workspace=self.workspace_dir,
                provider="openai",
                max_workers=2,
                max_rss_mb=250.0,
                max_connections=8,
                request_timeout=0.3,
                sse_timeout=2.0,
            )
            srv.start()
            self._servers.append(srv)

        # 1. Slowloris header timeout closes stalled socket cleanly within < 1.0s
        with socket.create_connection(("127.0.0.1", srv.port), timeout=2.0) as s1:
            t0 = time.monotonic()
            s1.sendall(b"GET /api/health HTTP/1.1\r\n")
            data = s1.recv(1024)
            elapsed = time.monotonic() - t0
            self.assertEqual(data, b"")
            self.assertLess(elapsed, 1.0)

        # 2. Stalled POST body triggers 408 (never 500) within < 1.2s
        with socket.create_connection(("127.0.0.1", srv.port), timeout=2.0) as s2:
            t0 = time.monotonic()
            s2.sendall(
                b"POST /api/chat HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 100\r\n\r\nhello"
            )
            chunks: list[bytes] = []
            while True:
                chunk = s2.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
            elapsed = time.monotonic() - t0
            raw_resp = b"".join(chunks).decode("utf-8", errors="replace")
            self.assertLess(elapsed, 1.2)
            self.assertIn("408", raw_resp.splitlines()[0])
            self.assertIn('"ok": false', raw_resp.lower())

        # 3. Long-lived SSE stream stays alive longer than request_timeout (0.3s)
        sse = _SSEClient("127.0.0.1", srv.port, "/api/events")
        try:
            time.sleep(0.5)
            srv.session.sse_hub.publish("tool_call", {"tool": "alive_check"})
            ev = sse.wait_for("tool_call", timeout=2.0)
            self.assertEqual(ev["data"]["tool"], "alive_check")
        finally:
            sse.close()

        # 4. Stalled Slowloris socket during srv.close() unblocks via SHUT_RDWR in < 1.0s
        s3 = socket.create_connection(("127.0.0.1", srv.port), timeout=2.0)
        try:
            s3.sendall(b"GET /api/health HTTP/1.1\r\n")
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with srv.httpd._active_lock:
                    if srv.httpd._active_requests:
                        break
                time.sleep(0.01)
            t_close = time.monotonic()
            srv.close()
            self._servers.remove(srv)
            self.assertLess(time.monotonic() - t_close, 1.0)
            with srv.httpd._active_lock:
                self.assertEqual(len(srv.httpd._active_requests), 0)
        finally:
            s3.close()


class TestM12BTier5Adversarial(_M12WebServeBase):
    """Tier-5 adversarial coverage for serve signal abort, SPA parity, wrapper caps, and HTTP/SSE boundaries."""

    def test_sigterm_sigint_during_blocking_llm_urlopen_exits_promptly_and_preserves_sqlite(
        self,
    ) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(sig=sig.name):
                in_flight = threading.Event()
                release = threading.Event()
                sub_root = self.tmp_root / f"sig_block_{sig.name}"
                s_dir = sub_root / "state"
                m_dir = sub_root / "managed"
                s_dir.mkdir(parents=True, exist_ok=True)
                m_dir.mkdir(parents=True, exist_ok=True)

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
                                "id": "chatcmpl-stall",
                                "object": "chat.completion",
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
                env = self.make_env(mock_url=f"http://127.0.0.1:{stall_srv.server_port}")
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(CHIMERA_HARNESS_PY),
                        "--state-dir",
                        str(s_dir),
                        "--managed-dir",
                        str(m_dir),
                        "serve",
                        "--port",
                        "0",
                        "--provider",
                        "openai",
                        "--route-mode",
                        "off",
                        "--llm-timeout",
                        "10.0",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    cwd=str(self.workspace_dir),
                    env=env,
                )
                chat_done = threading.Event()
                chat_thread: Optional[threading.Thread] = None
                try:
                    assert proc.stdout is not None
                    first_line = proc.stdout.readline()
                    m = BOUND_URL_RE.search(first_line)
                    self.assertIsNotNone(m, f"Missing bound URL: {first_line!r}")
                    assert m is not None
                    base_url = f"http://127.0.0.1:{m.group(1)}"

                    def _do_chat() -> None:
                        try:
                            _http_req(
                                base_url,
                                "POST",
                                "/api/chat",
                                json_body={"prompt": "Hold open"},
                                timeout=8.0,
                            )
                        except Exception:
                            pass
                        finally:
                            chat_done.set()

                    chat_thread = threading.Thread(target=_do_chat, daemon=True)
                    chat_thread.start()
                    self.assertTrue(
                        in_flight.wait(timeout=5.0),
                        "Mock LLM did not receive in-flight request",
                    )

                    t0 = time.monotonic()
                    proc.send_signal(sig)
                    out_rest, err = proc.communicate(timeout=4.0)
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 3.0, f"{sig.name} hung {elapsed:.2f}s")
                    self.assertEqual(proc.returncode, 0, err + out_rest)
                    self.assertNotIn("Traceback", first_line + out_rest + err)
                finally:
                    release.set()
                    if proc.poll() is None:
                        proc.kill()
                        proc.communicate(timeout=2.0)
                    if chat_thread is not None:
                        chat_thread.join(timeout=3.0)
                    stall_srv.shutdown()
                    stall_thread.join(timeout=2.0)
                    stall_srv.server_close()

                for db_name in ("evidence.db", "audit.db", "memory.db"):
                    with closing(sqlite3.connect(s_dir / db_name)) as conn:
                        rows = conn.execute("PRAGMA integrity_check").fetchall()
                        self.assertEqual(rows, [("ok",)], f"{db_name} integrity failed: {rows}")

    def test_mobile_spa_html_js_syntax_dom_ids_and_api_sse_parity(self) -> None:
        class _SpaParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.ids: set[str] = set()
                self.tabs: list[str] = []
                self.ext_links: list[str] = []
                self.scripts: list[str] = []
                self._in_script = False
                self._buf: list[str] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
                ad = dict(attrs)
                if ad.get("id"):
                    self.ids.add(ad["id"])
                if tag == "button" and ad.get("data-tab"):
                    self.tabs.append(ad["data-tab"])
                if tag in ("script", "link"):
                    ref = ad.get("src") or ad.get("href") or ""
                    if ref.startswith("http"):
                        self.ext_links.append(ref)
                if tag == "script":
                    self._in_script = True
                    self._buf = []

            def handle_endtag(self, tag: str) -> None:
                if tag == "script" and self._in_script:
                    self._in_script = False
                    self.scripts.append("".join(self._buf))

            def handle_data(self, data: str) -> None:
                if self._in_script:
                    self._buf.append(data)

        parser = _SpaParser()
        parser.feed(MOBILE_SPA_HTML)
        self.assertEqual(parser.ext_links, [])
        self.assertEqual(len(parser.scripts), 1)
        js = parser.scripts[0]

        node_bin = shutil.which("node")
        if node_bin:
            js_path = self.tmp_root / "spa_syntax_check.js"
            js_path.write_text(js, encoding="utf-8")
            res = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

        static_ids = set(re.findall(r"(?:\$|getElementById)\('([A-Za-z0-9_-]+)'\)", js)) - {
            "panel-"
        }
        missing_ids = sorted(i for i in static_ids if i not in parser.ids)
        self.assertEqual(missing_ids, [])

        self.assertEqual(
            parser.tabs, ["chat", "steps", "checklist", "artifacts", "provider"]
        )
        for tab in parser.tabs:
            self.assertIn(f"panel-{tab}", parser.ids)

        self.assertIn("id=\"tabs\"", MOBILE_SPA_HTML)
        self.assertIn('class="panel', MOBILE_SPA_HTML)
        for selector in re.findall(r"querySelector(?:All)?\('([^']+)'\)", js):
            if selector == "#tabs button":
                self.assertIn("tabs", parser.ids)
                self.assertGreaterEqual(len(parser.tabs), 1)
            elif selector == "section.panel":
                self.assertIn('<section id="panel-chat" class="panel', MOBILE_SPA_HTML)

        expected_apis = {
            "/api/artifacts",
            "/api/artifacts/",
            "/api/chat",
            "/api/chat/history",
            "/api/checklist",
            "/api/events",
            "/api/events/history",
            "/api/evidence",
            "/api/evidence/",
            "/api/health",
            "/api/provider",
            "/api/providers",
        }
        found_apis = set(re.findall(r"'(/api/[a-zA-Z0-9_/-]+)'", js))
        self.assertTrue(expected_apis.issubset(found_apis), f"Missing APIs: {expected_apis - found_apis}")

        expected_sse = {
            "capabilities_selected",
            "turn_start",
            "tool_call",
            "tool_result",
            "steps_updated",
            "capabilities_hot_mounted",
            "promise_intercepted",
            "final_answer",
            "chat_error",
            "provider_changed",
        }
        start_sse_idx = js.index("function startSSE")
        ev_block = js[start_sse_idx:]
        found_sse = set(re.findall(r"'([a-z_]+)'", ev_block))
        self.assertTrue(
            expected_sse.issubset(found_sse),
            f"Missing SSE event subscriptions: {expected_sse - found_sse}",
        )

    def test_m2_spa_font_face_sandpalette_tokens_and_svg_assets(self) -> None:
        style_match = re.search(r"<style>(.*?)</style>", MOBILE_SPA_HTML, flags=re.S)
        self.assertIsNotNone(style_match)
        assert style_match is not None
        css = style_match.group(1)

        # @font-face declarations use relative URLs without leading /
        ff_urls = re.findall(r"@font-face\{([^}]+)\}", css)
        self.assertEqual(len(ff_urls), 8)
        for block in ff_urls:
            urls = re.findall(r"url\(['\"]([^'\"]+)['\"]\)", block)
            self.assertEqual(len(urls), 1)
            self.assertFalse(urls[0].startswith("/"), urls[0])
            self.assertTrue((REPO_ROOT / "chimera" / urls[0]).is_file(), urls[0])
        self.assertIn("font-family:'XVF'", css)
        self.assertIn("font-family:'XVF Mono'", css)

        # SandPalette, SandTheme.pairs, SandType, SandRadius, SandMetrics & theme tokens
        for token in (
            "--sand-bg-editor:#141414",
            "--sand-bg-elevated:#1F1F1F",
            "--sand-bg-card-opaque:#202020",
            "--sand-chrome-rgb:30, 30, 30",
            "--sand-grouped-card-rgb:44, 44, 46",
            "--sand-glass-fill:#2C2C2E",
            "--sand-bubble-user:#5c5c5c",
            "--sand-bubble-user-blue:#006ceb",
            "--sand-scrim:#00000047",
            "--radius-xs:8px",
            "--radius-md:12px",
            "--radius-lg:16px",
            "--radius-xl:20px",
            "--radius-xxl:30px",
            "--radius-full:9999px",
            "--sand-message-col-max:640px",
            "--sand-type-large-title-size:40px",
            "--sand-type-footnote-lh:16px",
            "max-width:640px",
        ):
            self.assertIn(token, css, f"Missing CSS token: {token}")

        self.assertIn('body[data-theme="charcoal"],body[data-theme="dark"]', css)
        self.assertIn("--bg:#fcfcfc;--fg:#000000;", css)
        self.assertIn("--bg:#141414;--fg:#ffffff;", css)
        self.assertIn("--bg:#000000;--fg:#ffffff;", css)

        # Validate inline SVGs (5 tab icons + 1 mascot SVG inside #welcome)
        svgs = re.findall(r"<svg\b[^>]*>.*?</svg>", MOBILE_SPA_HTML, flags=re.S)
        self.assertGreaterEqual(len(svgs), 6)
        for svg in svgs:
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))
            paths = [el for el in root.iter() if el.tag.endswith("path") and el.attrib.get("d")]
            self.assertGreaterEqual(len(paths), 1)
        welcome_match = re.search(r'<div id="welcome"[^>]*>(.*?)<div id="chatFeed"', MOBILE_SPA_HTML, flags=re.S)
        self.assertIsNotNone(welcome_match)
        assert welcome_match is not None
        self.assertIn("<svg", welcome_match.group(1))
        self.assertIn("baby-grok-welcome", welcome_match.group(1))

    def test_m3_grokbot_ui_parity_components_icons_and_vm_behavior(self) -> None:
        style_match = re.search(r"<style>(.*?)</style>", MOBILE_SPA_HTML, flags=re.S)
        self.assertIsNotNone(style_match)
        assert style_match is not None
        css = style_match.group(1)

        # 1. Exact Grokbot component selectors, geometry & absence of @media .msg overwrite
        self.assertRegex(css, r"header\{[^}]*min-height:44px")
        self.assertNotRegex(css, r"@media[^{]*\{(?:[^{}]|\{[^{}]*\})*\.msg\s*\{[^}]*max-width:80%")
        self.assertRegex(css, r"\.msg\{[^}]*max-width:90%")
        self.assertRegex(css, r"\.msg\{[^}]*padding:9px 14px")
        self.assertRegex(css, r"\.msg\{[^}]*border-radius:20px")
        self.assertRegex(css, r"\.msg\.user\{[^}]*border-bottom-right-radius:8px")
        self.assertRegex(css, r"\.msg\.assistant\{[^}]*border-bottom-left-radius:8px")
        self.assertRegex(css, r"\.composer-shell textarea\{[^}]*max-height:240px")
        self.assertRegex(css, r"#sendBtn\{[^}]*width:40px;height:40px;min-height:40px")

        for cls_token in (
            "agent-title-pill",
            "title-presence-dot",
            "unread-jump-pill",
            "composer-shell",
            "tool-group",
            "tools-disclosure",
            "approval-card",
            "card-inset-group",
            "inset-group",
            "bottom-sheet",
            "sheet-modal",
            "theme-tiles",
            "accent-swatch",
            "tuck-first",
            "tuck-middle",
            "tuck-last",
        ):
            self.assertIn(cls_token, MOBILE_SPA_HTML, f"Missing M3 token/class: {cls_token}")

        # 2. Unique mascot <radialGradient> IDs + CursorIcons path registry inside <script>
        self.assertIn('id="baby-grok-header"', MOBILE_SPA_HTML)
        self.assertIn('id="baby-grok-welcome"', MOBILE_SPA_HTML)
        self.assertEqual(MOBILE_SPA_HTML.count('id="baby-grok-header"'), 1)
        self.assertEqual(MOBILE_SPA_HTML.count('id="baby-grok-welcome"'), 1)

        script_match = re.search(r"<script>(.*?)</script>", MOBILE_SPA_HTML, flags=re.S)
        self.assertIsNotNone(script_match)
        assert script_match is not None
        js = script_match.group(1)
        self.assertNotIn("innerHTML", MOBILE_SPA_HTML)
        for icon_name in (
            "arrow-up",
            "stop-circle-filled",
            "pencil-square",
            "arrows-ccw",
            "copy",
            "chevron-down",
            "check-circle",
            "x-circle",
            "color-mode",
            "sun",
            "moon",
            "wrench",
            "terminal",
            "globe",
            "brain",
            "sparkles",
        ):
            self.assertIn(f"'{icon_name}':", js, f"Missing CursorIcon path: {icon_name}")

        # 3. Alpha-composited WCAG 2.1 AA contrast & layout polish checks across all 4 themes & 10 BotHues
        self.assertIn("--err:var(--sand-red-text)", css)
        self.assertIn("--accent2:var(--sand-bubble-user-blue)", css)
        self.assertRegex(css, r"\bbody\{[^}]*background:var\(--bg\)")
        self.assertRegex(css, r"\.chat-col\{[^}]*min-height:100%;display:flex;flex-direction:column")
        self.assertNotRegex(css, r"\.msg \.meta\{[^}]*opacity:0\.85")

        def _parse_css_rules(src: str) -> list[tuple[str, dict[str, str]]]:
            cleaned = re.sub(r"@font-face\{[^}]*\}", "", src)
            cleaned = re.sub(r"@keyframes[^{]*\{(?:[^{}]|\{[^{}]*\})*\}", "", cleaned)
            cleaned = re.sub(r"@media[^{]*\{(?:[^{}]|\{[^{}]*\})*\}", "", cleaned)
            rules: list[tuple[str, dict[str, str]]] = []
            for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", cleaned):
                props: dict[str, str] = {}
                for decl in body.split(";"):
                    if ":" in decl:
                        k, v = decl.split(":", 1)
                        props[k.strip()] = v.strip()
                for part in sel.split(","):
                    rules.append((part.strip(), props))
            return rules

        css_rules = _parse_css_rules(css)

        def _vars_for(theme: str, hue: str = "", tint: str = "accent") -> dict[str, str]:
            out: dict[str, str] = {}
            for sel, props in css_rules:
                match = False
                if sel in (":root", 'body[data-theme="oled"]') and theme == "oled":
                    match = True
                elif sel == ":root":
                    match = True
                elif sel == f'body[data-theme="{theme}"]':
                    match = True
                elif hue and sel == f'body[data-hue="{hue}"]':
                    match = True
                elif hue and tint == "bot" and sel == f'body[data-tint="bot"][data-hue="{hue}"]':
                    match = True
                elif (
                    hue
                    and theme == "light"
                    and tint == "bot"
                    and sel == f'body[data-theme="light"][data-tint="bot"][data-hue="{hue}"]'
                ):
                    match = True
                if match:
                    for k, v in props.items():
                        if k.startswith("--"):
                            out[k] = v
            return out

        def _resolve_val(val: str, vars_map: dict[str, str], depth: int = 0) -> str:
            if depth > 8:
                return val
            cur = val.strip()
            for _ in range(16):
                idx = cur.find("var(")
                if idx == -1:
                    break
                pos = idx + 4
                pdepth = 1
                comma = -1
                while pos < len(cur) and pdepth > 0:
                    ch = cur[pos]
                    if ch == "(":
                        pdepth += 1
                    elif ch == ")":
                        pdepth -= 1
                        if pdepth == 0:
                            break
                    elif ch == "," and pdepth == 1 and comma == -1:
                        comma = pos
                    pos += 1
                if pdepth != 0:
                    break
                if comma != -1:
                    name = cur[idx + 4 : comma].strip()
                    fb = cur[comma + 1 : pos].strip()
                else:
                    name = cur[idx + 4 : pos].strip()
                    fb = ""
                rep = _resolve_val(vars_map[name], vars_map, depth + 1) if name in vars_map else _resolve_val(fb, vars_map, depth + 1)
                cur = cur[:idx] + rep + cur[pos + 1 :]
            return cur

        def _parse_rgba(s: str) -> tuple[float, float, float, float]:
            s = s.strip()
            if s.startswith("#"):
                h = s[1:]
                if len(h) == 3:
                    return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), 1.0)
                if len(h) == 6:
                    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 1.0)
                if len(h) == 8:
                    return (
                        int(h[0:2], 16),
                        int(h[2:4], 16),
                        int(h[4:6], 16),
                        int(h[6:8], 16) / 255.0,
                    )
            m_rgba = re.match(r"rgba\(\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^)]+)\)", s)
            if m_rgba:
                return (
                    float(m_rgba.group(1)),
                    float(m_rgba.group(2)),
                    float(m_rgba.group(3)),
                    float(m_rgba.group(4)),
                )
            m_rgb = re.match(r"rgb\(\s*([^,]+),\s*([^,]+),\s*([^)]+)\)", s)
            if m_rgb:
                return (float(m_rgb.group(1)), float(m_rgb.group(2)), float(m_rgb.group(3)), 1.0)
            raise AssertionError(f"Unparsed color: {s!r}")

        def _over(
            fg: tuple[float, float, float, float], bg: tuple[float, float, float, float]
        ) -> tuple[float, float, float, float]:
            a = fg[3]
            return (
                fg[0] * a + bg[0] * (1.0 - a),
                fg[1] * a + bg[1] * (1.0 - a),
                fg[2] * a + bg[2] * (1.0 - a),
                1.0,
            )

        def _rel_lum(rgba: tuple[float, float, float, float]) -> float:
            lin = [
                (v / 255.0) / 12.92
                if (v / 255.0) <= 0.03928
                else (((v / 255.0) + 0.055) / 1.055) ** 2.4
                for v in rgba[:3]
            ]
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        def _contrast(
            fg: tuple[float, float, float, float], bg: tuple[float, float, float, float]
        ) -> float:
            fg_c = _over(fg, bg) if fg[3] < 1.0 else fg
            l1, l2 = _rel_lum(fg_c), _rel_lum(bg)
            return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

        def _rule_props(target_sel: str, theme: str, vars_map: dict[str, str]) -> dict[str, str]:
            merged: dict[str, str] = {}
            for sel, props in css_rules:
                if sel == target_sel or (
                    theme == "light" and sel == f'body[data-theme="light"] {target_sel}'
                ):
                    for k, v in props.items():
                        merged[k] = _resolve_val(v, vars_map)
            return merged

        for theme in ("oled", "charcoal", "dark", "light"):
            vm_css = _vars_for(theme)
            editor_bg = _parse_rgba(_resolve_val("var(--sand-bg-editor)", vm_css))
            card_bg = _over(_parse_rgba(_resolve_val("var(--sand-bg-card)", vm_css)), editor_bg)
            grouped_bg = _parse_rgba(_resolve_val("var(--sand-grouped-card)", vm_css))
            chrome_bg = _parse_rgba(_resolve_val("var(--sand-chrome)", vm_css))

            checks: list[tuple[str, str, tuple[float, float, float, float]]] = [
                (".badge.ok", ".badge.ok", chrome_bg),
                (".badge.err", ".badge.err", chrome_bg),
                (".status-done (inset)", ".status-done", grouped_bg),
                (".status-done (card)", ".status-done", card_bg),
                (".status-failed (card)", ".status-failed", card_bg),
                (".status-pending (inset)", ".status-pending", grouped_bg),
                (".status-skipped (card)", ".status-skipped", card_bg),
                (".status-in_progress (card)", ".status-in_progress", card_bg),
                (".tag.router (inset)", ".tag.router", grouped_bg),
                (".tag.tool (inset)", ".tag.tool", grouped_bg),
                (".tag.ok (inset)", ".tag.ok", grouped_bg),
                (".tag.err (inset)", ".tag.err", grouped_bg),
                (".msg.error", ".msg.error", editor_bg),
            ]
            for label, sel, parent_bg in checks:
                rp = _rule_props(sel, theme, vm_css)
                bg_c = _over(_parse_rgba(rp["background"]), parent_bg)
                fg_c = _parse_rgba(rp["color"])
                ratio = _contrast(fg_c, bg_c)
                self.assertGreaterEqual(ratio, 4.5, f"{theme} {label} contrast {ratio:.2f} < 4.5")

            meta_base = _rule_props(".msg .meta", theme, vm_css)
            self.assertEqual(meta_base.get("opacity"), "1")
            asst_meta = _rule_props(".msg.assistant .meta", theme, vm_css)
            asst_fg = _parse_rgba(asst_meta["color"])
            self.assertGreaterEqual(_contrast(asst_fg, card_bg), 4.5, f"{theme} .msg.assistant .meta < 4.5")
            err_meta = _rule_props(".msg.error .meta", theme, vm_css)
            err_bg = _over(_parse_rgba(_rule_props(".msg.error", theme, vm_css)["background"]), editor_bg)
            self.assertGreaterEqual(_contrast(_parse_rgba(err_meta["color"]), err_bg), 4.5, f"{theme} .msg.error .meta < 4.5")

        all_hues = ("gray", "blue", "red", "orange", "yellow", "green", "cyan", "purple", "magenta", "brown")
        for hue in all_hues:
            for theme in ("oled", "light"):
                vm_hue = _vars_for(theme, hue=hue, tint="bot")
                u_props = _rule_props(".msg.user", theme, vm_hue)
                um_props = _rule_props(".msg.user .meta", theme, vm_hue)
                u_bg = _parse_rgba(u_props["background"])
                u_fg = _parse_rgba(u_props["color"])
                um_fg = _parse_rgba(um_props["color"])
                self.assertGreaterEqual(_contrast(u_fg, u_bg), 4.5, f"{theme}/{hue} user bubble < 4.5")
                self.assertGreaterEqual(_contrast(um_fg, u_bg), 4.5, f"{theme}/{hue} user .meta < 4.5")
                asst_bg = _parse_rgba(_resolve_val("var(--asst-bubble-bg)", vm_hue))
                am_fg = _parse_rgba(_rule_props(".msg.assistant .meta", theme, vm_hue)["color"])
                self.assertGreaterEqual(_contrast(am_fg, asst_bg), 4.5, f"{theme}/{hue} asst .meta < 4.5")

        self.assertGreaterEqual(_contrast((255.0, 255.0, 255.0, 1.0), (0.0, 108.0, 235.0, 1.0)), 4.5)

        # 4. Node vm interactive behavior verification
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed")

        class _VmSeedParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.elements: list[dict[str, Any]] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
                ad = dict(attrs)
                cls_str = ad.get("class") or ""
                data = {k[5:]: v or "" for k, v in attrs if k.startswith("data-")}
                if ad.get("id") or data or (tag == "meta" and ad.get("name") == "theme-color") or any(
                    c in cls_str for c in ("chip", "theme-tile", "accent-swatch", "panel")
                ):
                    self.elements.append(
                        {
                            "tag": tag,
                            "id": ad.get("id") or "",
                            "name": ad.get("name") or "",
                            "content": ad.get("content") or "",
                            "classes": cls_str.split(),
                            "data": data,
                        }
                    )

        seed_parser = _VmSeedParser()
        seed_parser.feed(MOBILE_SPA_HTML)
        seed_path = self.tmp_root / "m3_seed.json"
        js_path = self.tmp_root / "m3_spa.js"
        runner_path = self.tmp_root / "m3_runner.js"
        seed_path.write_text(json.dumps(seed_parser.elements), encoding="utf-8")
        js_path.write_text(js, encoding="utf-8")
        runner_path.write_text(
            r"""
const vm = require('vm');
const fs = require('fs');
const seed = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const src = fs.readFileSync(process.argv[3], 'utf8');
class MockClassList {
  constructor(el) { this.el = el; this._set = new Set(el._classes || []); }
  add(...xs) { xs.forEach(x => x && this._set.add(x)); }
  remove(...xs) { xs.forEach(x => this._set.delete(x)); }
  toggle(x, f) {
    if (f === undefined) { if (this._set.has(x)) { this._set.delete(x); return false; } this._set.add(x); return true; }
    if (f) { this._set.add(x); return true; }
    this._set.delete(x); return false;
  }
  contains(x) { return this._set.has(x); }
}
class MockEl {
  constructor(tag, id, classes, data, name, content) {
    this.tagName = String(tag || 'div').toUpperCase();
    this.id = id || '';
    this._classes = Array.isArray(classes) ? classes.slice() : [];
    this.classList = new MockClassList(this);
    this.dataset = Object.assign({}, data || {});
    this.attributes = {};
    if (name) this.attributes.name = name;
    if (content) this.attributes.content = content;
    this.children = [];
    this.listeners = {};
    this.style = {};
    this._text = '';
    this.value = '';
    this.disabled = false;
    this.scrollHeight = 44;
    this.scrollTop = 0;
  }
  get className() { return Array.from(this.classList._set).join(' '); }
  set className(v) { this.classList._set = new Set(String(v || '').split(/\s+/).filter(Boolean)); }
  get textContent() { return this.children.length ? this._text + this.children.map(c => c.textContent).join('') : this._text; }
  set textContent(v) { this._text = String(v === undefined ? '' : v); this.children = []; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
  appendChild(c) { this.children.push(c); return c; }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  async trigger(ev, obj) { for (const fn of (this.listeners[ev] || [])) await fn(obj || {}); }
  querySelectorAll(sel) {
    const out = [];
    const walk = (n) => {
      if (sel === 'section.panel') { if (n.tagName === 'SECTION' && n.classList.contains('panel')) out.push(n); }
      else if (sel === '#tabs button') { if (n.tagName === 'BUTTON' && Object.prototype.hasOwnProperty.call(n.dataset, 'tab')) out.push(n); }
      else if (sel === '#eventFilters button') { if (n.tagName === 'BUTTON' && Object.prototype.hasOwnProperty.call(n.dataset, 'filter')) out.push(n); }
      else if (sel === 'meta[name="theme-color"]') { if (n.tagName === 'META' && n.attributes.name === 'theme-color') out.push(n); }
      else if (sel.startsWith('.')) { if (n.classList.contains(sel.slice(1))) out.push(n); }
      else if (n.tagName.toLowerCase() === sel.toLowerCase()) { out.push(n); }
      for (const c of n.children) walk(c);
    };
    walk(this);
    return out;
  }
}
const body = new MockEl('body', '', [], {});
const byId = new Map();
for (const item of seed) {
  const el = new MockEl(item.tag, item.id, item.classes, item.data, item.name, item.content);
  if (item.id && !byId.has(item.id)) byId.set(item.id, el);
  body.children.push(el);
}
const store = new Map();
const sandbox = {
  console, Math, Date, JSON, String, Number, Boolean, Array, Object, RegExp, Promise, Error,
  encodeURIComponent, decodeURIComponent,
  setInterval: () => 1, clearInterval: () => {}, setTimeout: () => 1, clearTimeout: () => {},
  localStorage: { getItem: k => store.get(k) || null, setItem: (k, v) => store.set(k, String(v)) },
  navigator: { clipboard: { writeText: async () => {} } },
  document: {
    body,
    getElementById: id => byId.get(id) || null,
    createElement: tag => new MockEl(tag, '', [], {}),
    createTextNode: txt => { const n = new MockEl('#text', '', [], {}); n._text = String(txt || ''); return n; },
    querySelectorAll: sel => body.querySelectorAll(sel),
    querySelector: sel => body.querySelectorAll(sel)[0] || null,
    execCommand: () => true,
  },
  fetch: async (url) => {
    if (url === '/api/chat/history') {
      return {
        status: 200,
        json: async () => ({
          ok: true,
          messages: [
            { role: 'user', content: 'u1' },
            { role: 'user', content: 'u2' },
            { role: 'user', content: 'u3' },
            { role: 'assistant', content: '> quote\n---\n1. item one\n```py\nx=1\n```\n<img src=x>' },
            { role: 'user', content: 'u_before_err' },
            { role: 'error', content: 'err_mid' },
            { role: 'user', content: 'u_after_err' }
          ]
        })
      };
    }
    if (url === '/api/checklist') return { status: 200, json: async () => ({ ok: true, steps: [{ title: 'Step 1', status: 'done' }] }) };
    if (url === '/api/events/history') return { status: 200, json: async () => ({ ok: true, events: [{ id: 1, type: 'tool_call', tool: 'read_file' }] }) };
    return { status: 200, json: async () => ({ ok: true, artifacts: [], evidence: [], facts: [], schedules: [], counts: {} }) };
  },
  EventSource: function() { this.addEventListener = () => {}; },
};
sandbox.window = sandbox;
(async () => {
  vm.runInContext(src, vm.createContext(sandbox));
  await new Promise(r => setImmediate(r));
  const ta = byId.get('chatPrompt');
  ta.scrollHeight = 800;
  await ta.trigger('input');
  const feed = byId.get('chatFeed');
  const tucks = feed.children.map(c => Array.from(c.classList._set).filter(x => x.startsWith('tuck-') || x === 'turn-break'));
  await byId.get('themeQuickBtn').trigger('click');
  const themeAfterQuick = body.getAttribute('data-theme');
  const sel = byId.get('themeSelect');
  sel.value = 'dark';
  await sel.trigger('change');
  const themeAfterDark = body.getAttribute('data-theme');
  const selectAfterDark = sel.value;
  const metaAfterDark = body.querySelectorAll('meta[name="theme-color"]')[0].getAttribute('content');
  sel.value = 'bogus_theme';
  await sel.trigger('change');
  const themeAfterBogus = body.getAttribute('data-theme');
  const selectAfterBogus = sel.value;
  const metaAfterBogus = body.querySelectorAll('meta[name="theme-color"]')[0].getAttribute('content');
  const blueSwatch = body.querySelectorAll('.accent-swatch').find(b => b.dataset.hue === 'blue');
  await blueSwatch.trigger('click');
  const hueAfter = body.getAttribute('data-hue');
  await byId.get('expandVaultBtn').trigger('click');
  const sheetExpanded = byId.get('inspectorSheet').classList.contains('expanded');
  console.log(JSON.stringify({
    autogrow: ta.style.height,
    tucks,
    quotes: feed.querySelectorAll('.md-quote').length,
    hrs: feed.querySelectorAll('.md-hr').length,
    ols: feed.querySelectorAll('ol').length,
    codeblocks: feed.querySelectorAll('.codeblock').length,
    xssImgs: feed.querySelectorAll('img').length,
    themeAfterQuick,
    themeAfterDark,
    selectAfterDark,
    metaAfterDark,
    themeAfterBogus,
    selectAfterBogus,
    metaAfterBogus,
    hueAfter,
    sheetExpanded,
    checklistCards: byId.get('checklistBox').querySelectorAll('.approval-card').length,
    stepGroups: byId.get('eventsFeed').querySelectorAll('.tool-group').length,
  }));
})();
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [node_bin, str(runner_path), str(seed_path), str(js_path)],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout.strip())
        self.assertEqual(data["autogrow"], "240px")
        self.assertEqual(
            data["tucks"],
            [
                ["tuck-first"],
                ["tuck-middle"],
                ["tuck-last"],
                ["turn-break"],
                ["turn-break"],
                ["turn-break"],
                ["turn-break"],
            ],
        )
        self.assertEqual(data["quotes"], 1)
        self.assertEqual(data["hrs"], 1)
        self.assertEqual(data["ols"], 1)
        self.assertEqual(data["codeblocks"], 1)
        self.assertEqual(data["xssImgs"], 0)
        self.assertEqual(data["themeAfterQuick"], "charcoal")
        self.assertEqual(data["themeAfterDark"], "charcoal")
        self.assertEqual(data["selectAfterDark"], "charcoal")
        self.assertEqual(data["metaAfterDark"], "#141414")
        self.assertEqual(data["themeAfterBogus"], "oled")
        self.assertEqual(data["selectAfterBogus"], "oled")
        self.assertEqual(data["metaAfterBogus"], "#000000")
        self.assertEqual(data["hueAfter"], "blue")
        self.assertTrue(data["sheetExpanded"])
        self.assertGreaterEqual(data["checklistCards"], 1)
        self.assertGreaterEqual(data["stepGroups"], 1)

    def test_wrapper_direct_invocation_live_rss_and_max_workers(self) -> None:
        wrapper = Path(os.environ.get("HOME", "")) / ".local" / "bin" / "chimera-harness"
        if not wrapper.is_file():
            wrapper = Path("/data/data/com.termux/files/home/.local/bin/chimera-harness")
        if not wrapper.is_file():
            self.skipTest("~/.local/bin/chimera-harness wrapper not present on this host")

        mock = self.start_mock(script=[{"kind": "text", "content": "Wrapper chat ok"}])
        env = self.make_env(mock_url=mock.base_url)
        proc = subprocess.Popen(
            [
                str(wrapper),
                "--state-dir",
                str(self.state_dir),
                "--managed-dir",
                str(self.managed_dir),
                "serve",
                "--port",
                "0",
                "--provider",
                "openai",
                "--route-mode",
                "off",
                "--max-workers",
                "4",
                "--max-rss-mb",
                "250",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=str(self.workspace_dir),
            env=env,
        )
        try:
            assert proc.stdout is not None
            first_line = proc.stdout.readline()
            m = BOUND_URL_RE.search(first_line)
            self.assertIsNotNone(m, f"Expected bound URL, got {first_line!r}")
            assert m is not None
            base_url = f"http://127.0.0.1:{m.group(1)}"

            st_h, _, health = _http_json(base_url, "GET", "/api/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["max_workers"], 4)
            self.assertLess(health["rss_mb"], 250.0)
            self.assertFalse(health["rss_exceeded"])

            status_path = Path(f"/proc/{proc.pid}/status")
            if status_path.is_file():
                status_txt = status_path.read_text(encoding="utf-8", errors="ignore")
                rss_match = re.search(r"VmRSS:\s+(\d+)\s+kB", status_txt)
                self.assertIsNotNone(rss_match)
                assert rss_match is not None
                self.assertLess(int(rss_match.group(1)) / 1024.0, 250.0)

            st_c, _, chat = _http_json(
                base_url, "POST", "/api/chat", json_body={"prompt": "Wrapper ping"}
            )
            self.assertEqual(st_c, 200)
            self.assertTrue(chat["ok"])
            self.assertIn("Wrapper chat ok", chat["answer"])

            proc.send_signal(signal.SIGTERM)
            out_rest, err = proc.communicate(timeout=5.0)
            self.assertEqual(proc.returncode, 0, err + out_rest)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)

    def test_http_json_boundary_validation_and_artifact_evidence_edge_cases(self) -> None:
        mock = self.start_mock()
        env = self.make_env(mock_url=mock.base_url)
        with patch.dict(os.environ, env, clear=True):
            srv = ChimeraWebServer(
                self.state_dir,
                self.managed_dir,
                host="127.0.0.1",
                port=0,
                workspace=self.workspace_dir,
                provider="openai",
                max_workers=2,
                max_rss_mb=250.0,
            )
            srv.start()
            self._servers.append(srv)

        def _raw_http(payload_bytes: bytes) -> str:
            with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as s:
                s.sendall(payload_bytes)
                chunks: list[bytes] = []
                while True:
                    data = s.recv(4096)
                    if not data:
                        break
                    chunks.append(data)
                return b"".join(chunks).decode("utf-8", errors="replace")

        # Oversized Content-Length -> 413; Missing / Negative Content-Length -> 400
        resp_413 = _raw_http(
            b"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048577\r\n\r\n"
        )
        self.assertIn("413", resp_413.splitlines()[0])

        resp_missing_cl = _raw_http(
            b"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n{}"
        )
        self.assertIn("400", resp_missing_cl.splitlines()[0])

        resp_neg_cl = _raw_http(
            b"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -5\r\n\r\n"
        )
        self.assertIn("400", resp_neg_cl.splitlines()[0])

        # Invalid UTF-8, non-object JSON, non-string prompt, NaN, bool/out-of-range max_turns
        bad_bodies = (
            b"\xff\xfe\xfd",
            b"[]",
            b"123",
            json.dumps({"prompt": 123}).encode("utf-8"),
            b'{"prompt": NaN}',
            json.dumps({"prompt": "hi", "max_turns": True}).encode("utf-8"),
            json.dumps({"prompt": "hi", "max_turns": 0}).encode("utf-8"),
            json.dumps({"prompt": "hi", "max_turns": 31}).encode("utf-8"),
        )
        for bad_raw in bad_bodies:
            st, _, body = _http_json(srv.base_url, "POST", "/api/chat", raw_body=bad_raw)
            self.assertEqual(st, 400, f"Expected 400 for {bad_raw!r}, got {st}: {body}")
            self.assertFalse(body["ok"])

        # Binary artifact + null-byte / whitespace / double-encoded traversal
        bin_path = srv.session.artifacts.root / "bin.dat"
        bin_path.write_bytes(b"\x00\xff\xfe")
        st_bin, _, bin_resp = _http_json(srv.base_url, "GET", "/api/artifacts/bin.dat")
        self.assertEqual(st_bin, 200)
        self.assertEqual(bin_resp["bytes"], 3)

        for bad_art in (
            "/api/artifacts/%00bad",
            "/api/artifacts/%20%20",
            "/api/artifacts/%252e%252e",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
            try:
                conn.request("GET", bad_art)
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 400, bad_art)
                self.assertFalse(data["ok"])
            finally:
                conn.close()

        # Tampered evidence.db row returns 500 JSON on /api/evidence/<id> and /api/evidence
        rec = srv.session.harness.evidence_store.record_evidence(
            payload={"check": "tamper_test"},
            authority="controlled-replay",
            confidence="observed",
            operation="test.tamper",
        )
        with closing(sqlite3.connect(self.state_dir / "evidence.db")) as conn:
            conn.execute(
                "UPDATE evidence_bundles SET payload_text = 'tampered' WHERE evidence_id = ?",
                (rec.evidence_id,),
            )
            conn.commit()

        st_ev1, _, ev1 = _http_json(srv.base_url, "GET", f"/api/evidence/{rec.evidence_id}")
        self.assertEqual(st_ev1, 500)
        self.assertFalse(ev1["ok"])
        self.assertIn("EvidenceIntegrityError", ev1["error"])

        st_ev_all, _, ev_all = _http_json(srv.base_url, "GET", "/api/evidence")
        self.assertEqual(st_ev_all, 500)
        self.assertFalse(ev_all["ok"])
        self.assertIn("EvidenceIntegrityError", ev_all["error"])

    def test_sse_disconnect_cleanup_eviction_full_queue_and_concurrent_chat_provider(
        self,
    ) -> None:
        # 1. SSEEventHub eviction at _MAX_SSE_SUBSCRIBERS = 32 with full 256-item queues delivers None
        hub = SSEEventHub(maxlen=300)
        subs: list[queue.Queue[Optional[dict[str, Any]]]] = []
        for _ in range(32):
            sq, _ = hub.subscribe()
            subs.append(sq)
        for i in range(256):
            hub.publish("tool_call", {"i": i})
        self.assertEqual(subs[0].qsize(), 256)

        sub_33, _ = hub.subscribe()
        self.assertEqual(len(hub._subscribers), 32)
        drained: list[Optional[dict[str, Any]]] = []
        while not subs[0].empty():
            drained.append(subs[0].get_nowait())
        self.assertIn(None, drained)
        hub.close()
        self.assertIsNone(sub_33.get(timeout=1.0))

        # 2. Abrupt SSE client disconnect removes subscriber cleanly
        mock = self.start_mock(
            responder=lambda body, idx: {"kind": "text", "delay_sec": 0.12, "content": f"Reply {idx}"}
        )
        env = self.make_env(mock_url=mock.base_url)
        with patch.dict(os.environ, env, clear=True):
            srv = ChimeraWebServer(
                self.state_dir / "sse_state",
                self.managed_dir / "sse_managed",
                host="127.0.0.1",
                port=0,
                workspace=self.workspace_dir,
                provider="openai",
                route_mode="off",
                max_workers=2,
                max_rss_mb=250.0,
            )
            srv.start()
            self._servers.append(srv)

        s_sse = socket.create_connection(("127.0.0.1", srv.port), timeout=5.0)
        try:
            s_sse.sendall(b"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            _ = s_sse.recv(512)
            self.assertEqual(len(srv.session.sse_hub._subscribers), 1)
        finally:
            s_sse.close()

        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            srv.session.sse_hub.publish("tool_call", {"ping": 1})
            if len(srv.session.sse_hub._subscribers) == 0:
                break
            time.sleep(0.05)
        self.assertEqual(len(srv.session.sse_hub._subscribers), 0)

        # 3. Concurrent POST /api/chat + POST /api/provider + GET /api/chat/history
        results: dict[str, tuple[int, dict[str, Any]]] = {}
        errors: list[BaseException] = []

        def _call(name: str, method: str, path: str, body: Optional[dict[str, Any]] = None) -> None:
            try:
                st, _, data = _http_json(srv.base_url, method, path, json_body=body, timeout=10.0)
                results[name] = (st, data)
            except BaseException as exc:
                errors.append(exc)

        t_chat = threading.Thread(
            target=_call, args=("chat", "POST", "/api/chat", {"prompt": "Concurrent web"})
        )
        t_prov = threading.Thread(
            target=_call,
            args=(
                "prov",
                "POST",
                "/api/provider",
                {"provider": "openai", "model": "mock-concurrent", "base_url": mock.base_url},
            ),
        )
        t_hist = threading.Thread(target=_call, args=("hist", "GET", "/api/chat/history"))
        t_chat.start()
        time.sleep(0.02)
        t_prov.start()
        t_hist.start()
        t_chat.join(timeout=10.0)
        t_prov.join(timeout=10.0)
        t_hist.join(timeout=10.0)

        self.assertEqual(errors, [])
        self.assertEqual(results["chat"][0], 200)
        self.assertEqual(results["prov"][0], 200)
        self.assertEqual(results["hist"][0], 200)

    def test_live_llm_cancel_during_stalled_https_tls_handshake(self) -> None:
        srv = socket.create_server(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        accepted = threading.Event()
        release = threading.Event()
        accepted_conns: list[socket.socket] = []

        def _accept_and_stall() -> None:
            try:
                conn, _ = srv.accept()
                accepted_conns.append(conn)
                accepted.set()
                release.wait(timeout=12.0)
            except OSError:
                pass

        srv_thread = threading.Thread(target=_accept_and_stall, daemon=True)
        srv_thread.start()

        client = LiveLLMClient(
            LLMProviderConfig(
                provider="openai",
                model="mock-tls",
                base_url=f"https://127.0.0.1:{port}",
                timeout_sec=10.0,
                max_retries=0,
            ),
            env={"OPENAI_API_KEY": "sk-test-tls"},
        )

        def _cancel_after_accept() -> None:
            if accepted.wait(timeout=4.0):
                time.sleep(0.05)
                client.cancel()

        cancel_thread = threading.Thread(target=_cancel_after_accept, daemon=True)
        cancel_thread.start()
        t0 = time.monotonic()
        try:
            with self.assertRaises(LLMProviderError) as ctx:
                client.complete("stalled tls handshake")
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.5, f"HTTPS TLS handshake cancel hung {elapsed:.3f}s")
            self.assertIn("cancelled", str(ctx.exception).lower())
        finally:
            release.set()
            cancel_thread.join(timeout=2.0)
            for c in accepted_conns:
                c.close()
            srv_thread.join(timeout=2.0)
            srv.close()
            gc.collect()

    def test_live_llm_cancel_and_serve_sigterm_during_chunked_http_mid_body(self) -> None:
        # Part 1: Direct LiveLLMClient.cancel() mid-chunked HTTP body -> LLMProviderError (no AttributeError)
        srv1 = socket.create_server(("127.0.0.1", 0))
        port1 = srv1.getsockname()[1]
        chunk_sent1 = threading.Event()
        release1 = threading.Event()
        conns1: list[socket.socket] = []

        def _serve_chunked_stall_direct() -> None:
            try:
                c, _ = srv1.accept()
                conns1.append(c)
                c.settimeout(2.0)
                try:
                    c.recv(4096)
                except OSError:
                    pass
                c.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    b'e\r\n{"id":"chunk1"\r\n'
                )
                chunk_sent1.set()
                release1.wait(timeout=12.0)
            except OSError:
                pass

        t_srv1 = threading.Thread(target=_serve_chunked_stall_direct, daemon=True)
        t_srv1.start()

        client = LiveLLMClient(
            LLMProviderConfig(
                provider="openai",
                model="mock-chunked",
                base_url=f"http://127.0.0.1:{port1}",
                timeout_sec=10.0,
                max_retries=0,
            ),
            env={"OPENAI_API_KEY": "sk-test-chunked"},
        )

        def _cancel_direct() -> None:
            if chunk_sent1.wait(timeout=4.0):
                time.sleep(0.05)
                client.cancel()

        t_cancel1 = threading.Thread(target=_cancel_direct, daemon=True)
        t_cancel1.start()
        t0 = time.monotonic()
        try:
            with self.assertRaises(LLMProviderError) as ctx:
                client.complete("chunked mid body cancel")
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.5, f"Chunked cancel hung {elapsed:.3f}s")
            self.assertIn("cancelled", str(ctx.exception).lower())
        finally:
            release1.set()
            t_cancel1.join(timeout=2.0)
            for c in conns1:
                c.close()
            t_srv1.join(timeout=2.0)
            srv1.close()
            gc.collect()

        # Part 2: chimera-harness serve SIGTERM during chunked mid-body HTTP -> HTTP 502 (not 500)
        chunk_sent2 = threading.Event()
        release2 = threading.Event()
        srv2 = socket.create_server(("127.0.0.1", 0))
        port2 = srv2.getsockname()[1]
        conns2: list[socket.socket] = []

        def _serve_chunked_stall_subproc() -> None:
            try:
                c, _ = srv2.accept()
                conns2.append(c)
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
                except OSError:
                    pass
                c.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    b'e\r\n{"id":"chunk1"\r\n'
                )
                chunk_sent2.set()
                release2.wait(timeout=12.0)
            except OSError:
                pass

        t_srv2 = threading.Thread(target=_serve_chunked_stall_subproc, daemon=True)
        t_srv2.start()

        sub_root = self.tmp_root / "chunked_sigterm"
        s_dir = sub_root / "state"
        m_dir = sub_root / "managed"
        s_dir.mkdir(parents=True, exist_ok=True)
        m_dir.mkdir(parents=True, exist_ok=True)
        env = self.make_env(mock_url=f"http://127.0.0.1:{port2}")
        proc = subprocess.Popen(
            [
                sys.executable,
                str(CHIMERA_HARNESS_PY),
                "--state-dir",
                str(s_dir),
                "--managed-dir",
                str(m_dir),
                "serve",
                "--port",
                "0",
                "--provider",
                "openai",
                "--route-mode",
                "off",
                "--llm-timeout",
                "10.0",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=str(self.workspace_dir),
            env=env,
        )
        chat_result: dict[str, Any] = {}
        chat_thread: Optional[threading.Thread] = None
        try:
            assert proc.stdout is not None
            first_line = proc.stdout.readline()
            m = BOUND_URL_RE.search(first_line)
            self.assertIsNotNone(m, f"Missing bound URL: {first_line!r}")
            assert m is not None
            base_url = f"http://127.0.0.1:{m.group(1)}"

            def _do_chat() -> None:
                try:
                    st, _, payload = _http_json(
                        base_url,
                        "POST",
                        "/api/chat",
                        json_body={"prompt": "Hold chunked body"},
                        timeout=8.0,
                    )
                    chat_result["status"] = st
                    chat_result["body"] = payload
                except BaseException as exc:
                    chat_result["exc"] = f"{type(exc).__name__}: {exc}"

            chat_thread = threading.Thread(target=_do_chat, daemon=True)
            chat_thread.start()
            self.assertTrue(
                chunk_sent2.wait(timeout=5.0),
                "Mock server did not send first chunk to serve process",
            )
            time.sleep(0.05)

            t_sig = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            out_rest, err = proc.communicate(timeout=4.0)
            elapsed_sig = time.monotonic() - t_sig
            self.assertLess(elapsed_sig, 3.0, f"SIGTERM hung {elapsed_sig:.2f}s")
            self.assertEqual(proc.returncode, 0, err + out_rest)
            self.assertNotIn("Traceback", first_line + out_rest + err)

            chat_thread.join(timeout=4.0)
            self.assertNotIn("exc", chat_result)
            self.assertEqual(chat_result.get("status"), 502, chat_result)
            body = chat_result.get("body", {})
            self.assertFalse(body.get("ok"))
            self.assertNotIn("AttributeError", str(body.get("error", "")))
        finally:
            release2.set()
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=2.0)
            if chat_thread is not None:
                chat_thread.join(timeout=3.0)
            for c in conns2:
                c.close()
            t_srv2.join(timeout=2.0)
            srv2.close()
            gc.collect()

        for db_name in ("evidence.db", "audit.db", "memory.db"):
            with closing(sqlite3.connect(s_dir / db_name)) as conn:
                rows = conn.execute("PRAGMA integrity_check").fetchall()
                self.assertEqual(rows, [("ok",)], f"{db_name} integrity failed: {rows}")

    def test_live_llm_cancel_and_serve_sigterm_during_stalled_httperror_body(self) -> None:
        def _drain_request(sock: socket.socket) -> None:
            sock.settimeout(2.0)
            try:
                buf = b""
                while b"\r\n\r\n" not in buf:
                    part = sock.recv(4096)
                    if not part:
                        return
                    buf += part
                head, rest = buf.split(b"\r\n\r\n", 1)
                for line in head.decode("ascii", errors="ignore").splitlines():
                    if line.lower().startswith("content-length:"):
                        cl = int(line.split(":", 1)[1].strip())
                        while len(rest) < cl:
                            more = sock.recv(4096)
                            if not more:
                                break
                            rest += more
                        break
            except OSError:
                pass

        # Part 1: Direct LiveLLMClient.cancel() during stalling HTTP 500 & 429 error bodies
        for status_code in (500, 429):
            srv = socket.create_server(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            err_sent = threading.Event()
            release = threading.Event()
            conns: list[socket.socket] = []

            def _serve_error_stall(
                s: socket.socket = srv,
                code: int = status_code,
                ev: threading.Event = err_sent,
                rel: threading.Event = release,
                conn_list: list[socket.socket] = conns,
            ) -> None:
                try:
                    c, _ = s.accept()
                    conn_list.append(c)
                    _drain_request(c)
                    c.sendall(
                        f"HTTP/1.1 {code} Error\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: 500\r\n\r\n"
                        '{"error":"hang'.encode("ascii")
                    )
                    ev.set()
                    rel.wait(timeout=10.0)
                except OSError:
                    pass

            t_srv = threading.Thread(target=_serve_error_stall, daemon=True)
            t_srv.start()

            client = LiveLLMClient(
                LLMProviderConfig(
                    provider="openai",
                    model=f"mock-err-{status_code}",
                    base_url=f"http://127.0.0.1:{port}",
                    timeout_sec=6.0,
                    max_retries=1,
                ),
                env={"OPENAI_API_KEY": "sk-test-httperror"},
            )

            def _cancel_after_err(
                ev: threading.Event = err_sent,
                cl: LiveLLMClient = client,
            ) -> None:
                if ev.wait(timeout=4.0):
                    time.sleep(0.05)
                    cl.cancel()

            t_cancel = threading.Thread(target=_cancel_after_err, daemon=True)
            t_cancel.start()
            t0 = time.monotonic()
            try:
                with self.assertRaises(LLMProviderError) as ctx:
                    client.complete(f"stalled http {status_code} error body")
                elapsed = time.monotonic() - t0
                self.assertLess(
                    elapsed,
                    1.5,
                    f"HTTP {status_code} error-body cancel hung {elapsed:.3f}s",
                )
                self.assertIn("cancelled", str(ctx.exception).lower())
                self.assertFalse(ctx.exception.retryable)
                self.assertEqual(len(client._active_resps), 0)
                self.assertEqual(len(client._active_conns), 0)
            finally:
                release.set()
                t_cancel.join(timeout=2.0)
                for c in conns:
                    c.close()
                t_srv.join(timeout=2.0)
                srv.close()
                gc.collect()

        # Part 2: chimera-harness serve SIGTERM during stalling HTTP 500 error body
        srv2 = socket.create_server(("127.0.0.1", 0))
        port2 = srv2.getsockname()[1]
        err_sent2 = threading.Event()
        release2 = threading.Event()
        conns2: list[socket.socket] = []

        def _serve_500_stall_subproc() -> None:
            try:
                c, _ = srv2.accept()
                conns2.append(c)
                _drain_request(c)
                c.sendall(
                    b"HTTP/1.1 500 Internal Server Error\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 500\r\n\r\n"
                    b'{"error":"hang'
                )
                err_sent2.set()
                release2.wait(timeout=10.0)
            except OSError:
                pass

        t_srv2 = threading.Thread(target=_serve_500_stall_subproc, daemon=True)
        t_srv2.start()

        sub_root = self.tmp_root / "httperror_500_sigterm"
        s_dir = sub_root / "state"
        m_dir = sub_root / "managed"
        s_dir.mkdir(parents=True, exist_ok=True)
        m_dir.mkdir(parents=True, exist_ok=True)
        env = self.make_env(mock_url=f"http://127.0.0.1:{port2}")
        proc = subprocess.Popen(
            [
                sys.executable,
                str(CHIMERA_HARNESS_PY),
                "--state-dir",
                str(s_dir),
                "--managed-dir",
                str(m_dir),
                "serve",
                "--port",
                "0",
                "--provider",
                "openai",
                "--route-mode",
                "off",
                "--llm-timeout",
                "8.0",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=str(self.workspace_dir),
            env=env,
        )
        chat_result: dict[str, Any] = {}
        chat_thread: Optional[threading.Thread] = None
        try:
            assert proc.stdout is not None
            first_line = proc.stdout.readline()
            m = BOUND_URL_RE.search(first_line)
            self.assertIsNotNone(m, f"Missing bound URL: {first_line!r}")
            assert m is not None
            base_url = f"http://127.0.0.1:{m.group(1)}"

            def _do_chat() -> None:
                try:
                    st, _, payload = _http_json(
                        base_url,
                        "POST",
                        "/api/chat",
                        json_body={"prompt": "Hold HTTP 500 error body"},
                        timeout=8.0,
                    )
                    chat_result["status"] = st
                    chat_result["body"] = payload
                except BaseException as exc:
                    chat_result["exc"] = f"{type(exc).__name__}: {exc}"

            chat_thread = threading.Thread(target=_do_chat, daemon=True)
            chat_thread.start()
            self.assertTrue(
                err_sent2.wait(timeout=5.0),
                "Mock server did not send HTTP 500 header/partial body to serve process",
            )
            time.sleep(0.05)

            t_sig = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            out_rest, err = proc.communicate(timeout=4.0)
            elapsed_sig = time.monotonic() - t_sig
            self.assertLess(elapsed_sig, 2.0, f"SIGTERM hung {elapsed_sig:.2f}s")
            self.assertEqual(proc.returncode, 0, err + out_rest)
            self.assertNotIn("Traceback", first_line + out_rest + err)

            chat_thread.join(timeout=4.0)
            self.assertNotIn("exc", chat_result)
            self.assertEqual(chat_result.get("status"), 502, chat_result)
            body = chat_result.get("body", {})
            self.assertFalse(body.get("ok"))
        finally:
            release2.set()
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=2.0)
            if chat_thread is not None:
                chat_thread.join(timeout=3.0)
            for c in conns2:
                c.close()
            t_srv2.join(timeout=2.0)
            srv2.close()
            gc.collect()

        for db_name in ("evidence.db", "audit.db", "memory.db"):
            with closing(sqlite3.connect(s_dir / db_name)) as conn:
                rows = conn.execute("PRAGMA integrity_check").fetchall()
                self.assertEqual(rows, [("ok",)], f"{db_name} integrity failed: {rows}")


if __name__ == "__main__":
    unittest.main()
