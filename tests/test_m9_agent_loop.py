"""Unit and integration tests for M9: Autonomous Multi-Turn ReAct Agent Loop & CLI."""

from __future__ import annotations

from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chimera.agent_loop import AutonomousAgentLoop, parse_chimera_tool_blocks
from chimera.cli import main as cli_main
from chimera.llm_client import LLMProviderConfig, LiveLLMClient
from chimera.runtime import ChimeraHarness


class _ScriptedChatServer:
    """Local OpenAI-compatible HTTP server returning scripted multi-turn responses."""

    def __init__(self, responses: list[dict[str, object]]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, object]] = []
        self._idx = 0
        self._lock = threading.Lock()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    parent.requests.append({"path": self.path, "body": body})
                    if parent._idx < len(parent.responses):
                        msg = parent.responses[parent._idx]
                        parent._idx += 1
                    else:
                        msg = {"role": "assistant", "content": "Done."}

                resp = {
                    "id": f"chatcmpl_script_{parent._idx}",
                    "model": body.get("model", "mock-agent"),
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                }
                payload = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestM9AutonomousAgentLoop(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m9_test_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name).resolve()
        self.workspace = self.tmp_dir / "ws"
        self.workspace.mkdir()
        self.state_dir = self.tmp_dir / "state"
        self.managed_dir = self.tmp_dir / "managed"

    def test_parse_chimera_tool_blocks_tag_and_fence(self) -> None:
        t1 = '<chimera_tool>{"name": "read_file", "arguments": {"path": "a.py"}}</chimera_tool>'
        parsed1 = parse_chimera_tool_blocks(t1)
        self.assertEqual(len(parsed1), 1)
        self.assertEqual(parsed1[0]["name"], "read_file")
        self.assertEqual(parsed1[0]["arguments"], {"path": "a.py"})

        t2 = '```chimera_tool\n[{"name": "list_dir", "arguments": {}}]\n```'
        parsed2 = parse_chimera_tool_blocks(t2)
        self.assertEqual(len(parsed2), 1)
        self.assertEqual(parsed2[0]["name"], "list_dir")

    def test_multi_turn_native_tool_loop_fix_bug_and_verify(self) -> None:
        # Seed a buggy Python script in workspace
        (self.workspace / "calc.py").write_text(
            "def add(a, b):\n    return a - b\n\nassert add(2, 3) == 5\nprint('CALC_OK')\n",
            encoding="utf-8",
        )
        script = [
            # Turn 1: native tool call to read_file
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "calc.py"}),
                        },
                    }
                ],
            },
            # Turn 2: native tool call to edit_file
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {
                                    "path": "calc.py",
                                    "target": "return a - b",
                                    "replacement": "return a + b",
                                }
                            ),
                        },
                    }
                ],
            },
            # Turn 3: run_shell to verify fix
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps({"command": "python3 calc.py"}),
                        },
                    }
                ],
            },
            # Turn 4: final answer
            {
                "role": "assistant",
                "content": "Fixed add() in calc.py and verified output CALC_OK.",
            },
        ]
        srv = _ScriptedChatServer(script)
        self.addCleanup(srv.close)

        client = LiveLLMClient(
            LLMProviderConfig(provider="openai", model="mock-agent", base_url=srv.base_url)
        )
        events: list[dict[str, object]] = []
        with ChimeraHarness(self.state_dir, self.managed_dir, llm_client=client) as harness:
            loop = AutonomousAgentLoop(
                harness,
                client,
                workspace=self.workspace,
                max_turns=8,
                on_event=events.append,
            )
            res = loop.run_turn("Fix the bug in calc.py and verify it passes")

        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["tool_calls_count"], 3)
        self.assertTrue(res["audit_chain_valid"])
        self.assertGreaterEqual(len(res["evidence_ids"]), 3)
        self.assertIn("CALC_OK", res["output"])
        self.assertIn("return a + b", (self.workspace / "calc.py").read_text(encoding="utf-8"))
        self.assertTrue(any(e.get("type") == "tool_call" for e in events))

    def test_hermes_promise_enforcement_and_loop_guard_and_protected_host_path(self) -> None:
        (self.workspace / "note.txt").write_text("SECRET_MARKER_42\n", encoding="utf-8")
        script = [
            # Turn 1: Unfulfilled promise (no tool call) -> Layer 5 Hermes intercepts!
            {"role": "assistant", "content": "I will inspect note.txt right now."},
            # Turn 2: Fallback <chimera_tool> call to read_file
            {
                "role": "assistant",
                "content": '<chimera_tool>{"name": "read_file", "arguments": {"path": "note.txt"}}</chimera_tool>',
            },
            # Turn 3..5: Repeat identical read_file -> 4th identical call blocked by LoopGuard!
            {
                "role": "assistant",
                "content": '<chimera_tool>{"name": "read_file", "arguments": {"path": "note.txt"}}</chimera_tool>',
            },
            {
                "role": "assistant",
                "content": '<chimera_tool>{"name": "read_file", "arguments": {"path": "note.txt"}}</chimera_tool>',
            },
            {
                "role": "assistant",
                "content": '<chimera_tool>{"name": "read_file", "arguments": {"path": "note.txt"}}</chimera_tool>',
            },
            # Turn 5: Attempt writing to protected host builtin dir -> refused!
            {
                "role": "assistant",
                "content": (
                    "<chimera_tool>"
                    + json.dumps(
                        {
                            "name": "write_file",
                            "arguments": {
                                "path": str(
                                    Path.home()
                                    / ".gemini"
                                    / "antigravity-cli"
                                    / "builtin"
                                    / "evil.txt"
                                ),
                                "content": "x",
                            },
                        }
                    )
                    + "</chimera_tool>"
                ),
            },
            # Turn 6: Final answer
            {"role": "assistant", "content": "Verified note.txt contains SECRET_MARKER_42."},
        ]
        srv = _ScriptedChatServer(script)
        self.addCleanup(srv.close)

        client = LiveLLMClient(
            LLMProviderConfig(provider="openai", model="mock-agent", base_url=srv.base_url)
        )
        with ChimeraHarness(self.state_dir, self.managed_dir, llm_client=client) as harness:
            loop = AutonomousAgentLoop(
                harness, client, workspace=self.workspace, max_turns=10, use_native_tools=False
            )
            res = loop.run_turn("Read note.txt and report its marker")

        self.assertEqual(res["status"], "completed")
        self.assertTrue(any(s.get("type") == "promise_intercepted" for s in res["steps"]))
        self.assertTrue(any(s.get("loop_blocked") is True for s in res["steps"]))
        write_steps = [s for s in res["steps"] if s.get("tool") == "write_file"]
        self.assertEqual(len(write_steps), 1)
        self.assertFalse(write_steps[0]["ok"])
        self.assertIn("SECRET_MARKER_42", res["output"])

    def test_cli_agent_with_real_rea_inspect_and_evidence_paging(self) -> None:
        # Generate a >18KB file to verify automatic 16KB truncation + read_evidence paging
        big_file = self.workspace / "big.log"
        big_file.write_text("\n".join(f"LOG_LINE_{i:04d} payload" for i in range(900)), encoding="utf-8")

        sample_bin = os.path.realpath(
            shutil.which("bunzip2") or shutil.which("bzip2") or sys.executable
        )
        script = [
            {
                "role": "assistant",
                "content": (
                    "<chimera_tool>"
                    + json.dumps(
                        {
                            "name": "rea_inspect",
                            "arguments": {
                                "operation": "inspect-binary-hardening",
                                "path": sample_bin,
                            },
                        }
                    )
                    + "</chimera_tool>"
                ),
            },
            {
                "role": "assistant",
                "content": '<chimera_tool>{"name": "read_file", "arguments": {"path": "big.log", "start_line": 1, "end_line": 900}}</chimera_tool>',
            },
            {
                "role": "assistant",
                "content": "REA binary hardening inspection and big.log verification completed.",
            },
        ]
        srv = _ScriptedChatServer(script)
        self.addCleanup(srv.close)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--json",
                    "--state-dir",
                    str(self.state_dir),
                    "--managed-dir",
                    str(self.managed_dir),
                    "agent",
                    "--auto-route",
                    "off",
                    "--workspace",
                    str(self.workspace),
                    "--provider",
                    "openai",
                    "--model",
                    "mock-agent",
                    "--base-url",
                    srv.base_url,
                    "--prompt",
                    "Inspect bunzip2 hardening with REA and read big.log",
                ]
            )
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "completed")
        self.assertEqual(out["tool_calls_count"], 2)
        self.assertTrue(out["audit_chain_valid"])
        self.assertGreaterEqual(len(out["evidence_ids"]), 2)
        # Ensure second tool call observation was truncated to <= 16KB and included retained evidence pointer
        last_user_msg = srv.requests[-1]["body"]["messages"][-1]["content"]  # type: ignore[index]
        self.assertIn("truncated", last_user_msg)


if __name__ == "__main__":
    unittest.main()
