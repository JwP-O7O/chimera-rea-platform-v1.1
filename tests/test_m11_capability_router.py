"""Unit and integration tests for M11: Autonomous Dynamic Capability Router & Mid-Task Hot-Mount."""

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

from chimera.agent_loop import AGENT_TOOL_SCHEMAS, AutonomousAgentLoop
from chimera.capability_router import CapabilityRouter
from chimera.cli import main as cli_main
from chimera.llm_client import LLMProviderConfig, LiveLLMClient
from chimera.runtime import ChimeraHarness


class _ScriptedRouterServer:
    """Loopback OpenAI-compatible server scripting router JSON + multi-turn tool calls."""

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
                    "id": f"chatcmpl_m11_{parent._idx}",
                    "model": body.get("model", "mock-router"),
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 25},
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


class TestM11CapabilityRouter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m11_test_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name).resolve()
        self.ws = self.tmp_dir / "ws"
        self.ws.mkdir()
        self.state_dir = self.tmp_dir / "state"
        self.managed_dir = self.tmp_dir / "managed"

    def test_heuristic_router_distinguishes_re_coding_web_and_swarm_tasks(self) -> None:
        with ChimeraHarness(self.state_dir, self.managed_dir) as harness:
            router = CapabilityRouter(harness, AGENT_TOOL_SCHEMAS)
            counts = router.index.counts()
            self.assertGreaterEqual(counts["tools"], 23)
            self.assertGreaterEqual(counts["skills"], 24)
            self.assertEqual(counts["mcp"], 255)

            re_dec = router.decide(
                "Inspect ELF binary hardening and symbols on /usr/bin/bc with REA",
                mode="heuristic",
            )
            self.assertEqual(re_dec.mode, "heuristic")
            self.assertIn("rea_inspect", re_dec.selected_tools)
            self.assertIn("mcp_call", re_dec.selected_tools)
            self.assertIn("request_capabilities", re_dec.selected_tools)
            self.assertIn("reverse-engineer-anything", re_dec.selected_skills)
            self.assertTrue(any("hardening" in m or "elf" in m for m in re_dec.selected_mcp))

            web_dec = router.decide(
                "Zoek op internet naar documentatie en fetch de website url",
                mode="heuristic",
            )
            self.assertIn("web_search", web_dec.selected_tools)
            self.assertIn("fetch_url", web_dec.selected_tools)

            swarm_dec = router.decide(
                "Run parallel subagents across a multi-agent DAG workboard",
                mode="heuristic",
            )
            self.assertEqual(swarm_dec.execution_mode, "subagents")
            self.assertIn("run_parallel_subagents", swarm_dec.selected_tools)
            self.assertIn("dag-workboard", swarm_dec.selected_skills)

    def test_ai_router_filters_hallucinations_and_hot_mounts_mid_task_plus_mcp_call(self) -> None:
        script = [
            # Request 1: Router AI decision (includes hallucinated tool/mcp names that MUST be stripped!)
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "selected_tools": ["mcp_call", "hallucinated_tool_xyz"],
                        "selected_skills": ["reverse-engineer-anything", "fake_skill_99"],
                        "selected_mcp": ["inspect_binary_hardening", "nonexistent_mcp_tool"],
                        "execution_mode": "solo",
                        "rationale": "Need REA binary hardening MCP tool.",
                    }
                ),
            },
            # Request 2 (Agent Turn 1): calls mcp_call on real bunzip2 + hot-mounts save_artifact mid-task!
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_mcp",
                        "type": "function",
                        "function": {
                            "name": "mcp_call",
                            "arguments": json.dumps(
                                {
                                    "tool_name": "inspect_binary_hardening",
                                    "arguments": {
                                        "path": os.path.realpath(
                                            shutil.which("bunzip2")
                                            or shutil.which("bzip2")
                                            or sys.executable
                                        )
                                    },
                                    "transport": "cli",
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_req",
                        "type": "function",
                        "function": {
                            "name": "request_capabilities",
                            "arguments": json.dumps(
                                {
                                    "query": "save artifact report",
                                    "add_tools": ["save_artifact"],
                                    "add_mcp": ["inspect_elf_notes"],
                                }
                            ),
                        },
                    },
                ],
            },
            # Request 3 (Agent Turn 2): now save_artifact IS mounted in tools payload -> call it!
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_art",
                        "type": "function",
                        "function": {
                            "name": "save_artifact",
                            "arguments": json.dumps(
                                {
                                    "name": "routed_audit.md",
                                    "content": "# Routed REA Audit\nVerified bunzip2.\n",
                                }
                            ),
                        },
                    }
                ],
            },
            # Request 4 (Agent Turn 3): final answer
            {"role": "assistant", "content": "Dynamically routed MCP hardening check + saved routed_audit.md."},
        ]

        srv = _ScriptedRouterServer(script)
        self.addCleanup(srv.close)
        client = LiveLLMClient(
            LLMProviderConfig(provider="openai", model="mock-router", base_url=srv.base_url)
        )
        events: list[dict[str, object]] = []
        with ChimeraHarness(self.state_dir, self.managed_dir, llm_client=client) as harness:
            with AutonomousAgentLoop(
                harness,
                client,
                workspace=self.ws,
                max_turns=6,
                auto_route="ai",
                on_event=events.append,
            ) as loop:
                res = loop.run_turn("Audit binary hardening of bunzip2 and save report")

        self.assertEqual(res["status"], "completed")
        self.assertTrue(res["audit_chain_valid"])
        routing = res["routing"]
        self.assertEqual(routing["mode"], "ai")
        # Hallucinated entries must be filtered out
        self.assertNotIn("hallucinated_tool_xyz", routing["selected_tools"])
        self.assertNotIn("fake_skill_99", routing["selected_skills"])
        self.assertNotIn("nonexistent_mcp_tool", routing["selected_mcp"])
        self.assertIn("inspect_binary_hardening", routing["selected_mcp"])
        self.assertIn("reverse-engineer-anything", routing["selected_skills"])

        # Turn 1 (srv.requests[1]) must only mount the minimal AI-selected tools (NOT all 23!)
        turn1_tool_names = {
            t["function"]["name"] for t in srv.requests[1]["body"]["tools"]  # type: ignore[index]
        }
        self.assertEqual(turn1_tool_names, {"mcp_call", "request_capabilities"})
        # Turn 2 (srv.requests[2]) must NOW contain hot-mounted save_artifact!
        turn2_tool_names = {
            t["function"]["name"] for t in srv.requests[2]["body"]["tools"]  # type: ignore[index]
        }
        self.assertIn("save_artifact", turn2_tool_names)
        self.assertIn("inspect_elf_notes", res["mounted_capabilities"]["mcp"])
        self.assertTrue((self.state_dir / "artifacts" / "routed_audit.md").is_file())
        self.assertTrue(any(e.get("type") == "capabilities_selected" for e in events))
        self.assertTrue(any(e.get("type") == "capabilities_hot_mounted" for e in events))

    def test_ai_router_graceful_fallback_on_bad_json_and_cli_route_command(self) -> None:
        srv = _ScriptedRouterServer([{"role": "assistant", "content": "not valid json at all"}])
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
                    "route",
                    "--mode",
                    "ai",
                    "--provider",
                    "openai",
                    "--model",
                    "mock-bad-json",
                    "--base-url",
                    srv.base_url,
                    "--prompt",
                    "Inspect APK signature and ELF hardening",
                ]
            )
        self.assertEqual(rc, 0)
        dec = json.loads(buf.getvalue())
        self.assertEqual(dec["mode"], "ai_fallback_heuristic")
        self.assertIn("rea_inspect", dec["selected_tools"])
        self.assertIn("reverse-engineer-anything", dec["selected_skills"])


if __name__ == "__main__":
    unittest.main()
