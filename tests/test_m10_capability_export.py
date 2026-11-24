"""Unit and integration tests for M10: Full Chimera Capability Export (21 Agent Tools)."""

from __future__ import annotations

from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chimera.agent_loop import AGENT_TOOL_SCHEMAS, AutonomousAgentLoop
from chimera.agent_tools_ext import (
    ArtifactStore,
    BackgroundTaskManager,
    ScheduleRegistry,
    WebResearchTools,
)
from chimera.cli import main as cli_main
from chimera.llm_client import LLMProviderConfig, LiveLLMClient
from chimera.persona import load_exported_soul
from chimera.runtime import ChimeraHarness


class _LocalTestServer:
    """Combined loopback HTTP server serving both OpenAI chat mocks and web fetch/DDG HTML."""

    def __init__(self, chat_responses: list[dict[str, object]]) -> None:
        self.chat_responses = list(chat_responses)
        self._idx = 0
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/lite/"):
                    html = (
                        '<html><body><table>'
                        '<tr><td><a class="result-link" href="https://example.org/chimera">Chimera Docs</a></td></tr>'
                        '<tr><td class="result-snippet">Autonomous 7-layer AI harness.</td></tr>'
                        '</table></body></html>'
                    ).encode("utf-8")
                else:
                    html = (
                        "<html><head><style>body{color:red}</style><script>evil()</script></head>"
                        "<body><h1>Chimera Spec</h1><p>Verified pure-stdlib fetch content.</p></body></html>"
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    if parent._idx < len(parent.chat_responses):
                        msg = parent.chat_responses[parent._idx]
                        parent._idx += 1
                    else:
                        msg = {"role": "assistant", "content": "Subtask verified."}
                resp = {
                    "id": f"chatcmpl_m10_{parent._idx}",
                    "model": body.get("model", "mock-m10"),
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


class TestM10CapabilityExport(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m10_test_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name).resolve()
        self.ws = self.tmp_dir / "ws"
        self.ws.mkdir()
        self.state_dir = self.tmp_dir / "state"
        self.managed_dir = self.tmp_dir / "managed"

    def test_soul_loading_and_capabilities_cli_manifest_export(self) -> None:
        soul = load_exported_soul()
        self.assertTrue(soul["agents_md_loaded"])
        self.assertTrue(soul["chimera_skill_loaded"])
        self.assertEqual(len(soul["soul_sha256"]), 64)
        self.assertGreaterEqual(len(AGENT_TOOL_SCHEMAS), 21)

        export_path = self.tmp_dir / "manifest.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--json",
                    "--state-dir",
                    str(self.state_dir),
                    "--managed-dir",
                    str(self.managed_dir),
                    "capabilities",
                    "--export",
                    str(export_path),
                ]
            )
        self.assertEqual(rc, 0)
        manifest = json.loads(buf.getvalue())
        self.assertGreaterEqual(manifest["agent_tools_count"], 21)
        self.assertEqual(manifest["rea_mcp_tools_count"], 255)
        self.assertGreaterEqual(manifest["skills"]["total_unique"], 24)
        self.assertTrue(all(manifest["capabilities_matrix"].values()))
        self.assertTrue(export_path.is_file())
        self.assertEqual(len(manifest["manifest_sha256"]), 64)

    def test_web_fetch_ddg_background_tasks_schedules_and_artifacts(self) -> None:
        srv = _LocalTestServer([])
        self.addCleanup(srv.close)

        fetched = WebResearchTools.fetch_url(f"{srv.base_url}/doc")
        self.assertTrue(fetched["ok"])
        self.assertEqual(fetched["provenance"], "untrusted_tainted")
        self.assertIn("Chimera Spec", fetched["text"])
        self.assertNotIn("evil()", fetched["text"])

        searched = WebResearchTools.web_search(
            "chimera", endpoint=f"{srv.base_url}/lite/", max_results=3
        )
        self.assertTrue(searched["ok"])
        self.assertEqual(searched["count"], 1)
        self.assertEqual(searched["results"][0]["url"], "https://example.org/chimera")

        bg = BackgroundTaskManager(self.tmp_dir / "bg")
        self.addCleanup(bg.close)
        started = bg.start("echo BG_HELLO && sleep 5", cwd=self.ws)
        self.assertTrue(started["ok"])
        tid = started["task_id"]
        time.sleep(0.2)
        st = bg.status(tid)
        self.assertEqual(st["status"], "running")
        self.assertIn("BG_HELLO", st["log_tail"])
        listed = bg.list_tasks()
        self.assertEqual(listed["count"], 1)
        killed = bg.kill(tid)
        self.assertTrue(killed["killed"])

        sched = ScheduleRegistry(self.state_dir)
        s1 = sched.create("Run nightly REA audit", cron="0 3 * * *")
        self.assertTrue(s1["ok"])
        sid = s1["schedule"]["schedule_id"]
        self.assertEqual(sched.list_all()["count"], 1)
        self.assertEqual(sched.cancel(sid)["schedule"]["status"], "CANCELLED")

        arts = ArtifactStore(self.state_dir)
        a1 = arts.save("audit_report.md", "# Audit\nAll clear.\n", summary="Audit ok")
        self.assertTrue(a1["ok"])
        self.assertEqual(len(a1["sha256"]), 64)
        self.assertEqual(arts.list_artifacts()["count"], 1)

    def test_agent_loop_all_exported_capabilities_subagents_memory_self_extend(self) -> None:
        (self.ws / "alpha.txt").write_text("ALPHA_DATA_77\n", encoding="utf-8")
        (self.ws / "beta.txt").write_text("BETA_DATA_88\n", encoding="utf-8")

        # Scripted turns: parent calls update_steps -> run_parallel_subagents (2 children)
        # -> memory_store (tainted blocked + direct stored + search) -> self_extend create_tool -> managed_tool
        # -> save_artifact -> final answer
        script = [
            # Parent turn 1: update_steps + memory_store + self_extend list_rea_tools
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "update_steps",
                            "arguments": json.dumps(
                                {
                                    "steps": [
                                        {"title": "Delegate parallel research", "status": "in_progress"},
                                        {"title": "Create tool & save artifact", "status": "pending"},
                                    ]
                                }
                            ),
                        },
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "memory_store",
                            "arguments": json.dumps(
                                {
                                    "action": "save",
                                    "key": "tainted_fact",
                                    "value": "poison",
                                    "provenance": "untrusted_tainted",
                                }
                            ),
                        },
                    },
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "memory_store",
                            "arguments": json.dumps(
                                {
                                    "action": "save",
                                    "key": "project_owner",
                                    "value": "Chimera",
                                    "provenance": "user_direct",
                                }
                            ),
                        },
                    },
                    {
                        "id": "c4",
                        "type": "function",
                        "function": {
                            "name": "self_extend",
                            "arguments": json.dumps({"action": "list_rea_tools", "query": "hardening"}),
                        },
                    },
                ],
            },
            # Parent turn 2: spawn_subagent (read-only research)
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c5",
                        "type": "function",
                        "function": {
                            "name": "spawn_subagent",
                            "arguments": json.dumps(
                                {
                                    "role": "Codebase Researcher",
                                    "mode": "research",
                                    "prompt": "Read alpha.txt and try writing",
                                }
                            ),
                        },
                    }
                ],
            },
            # Child subagent turn 1: tries write_file (must be blocked in read-only!) + read_file
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "sub1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "hack.txt", "content": "no"}),
                        },
                    },
                    {
                        "id": "sub2",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "alpha.txt"}),
                        },
                    },
                ],
            },
            # Child subagent turn 2: final child answer
            {"role": "assistant", "content": "Found ALPHA_DATA_77 in alpha.txt."},
            # Parent turn 3: self_extend create_tool + save_artifact
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c6",
                        "type": "function",
                        "function": {
                            "name": "self_extend",
                            "arguments": json.dumps(
                                {
                                    "action": "create_tool",
                                    "name": "double_num",
                                    "description": "Doubles integer n",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"n": {"type": "integer"}},
                                        "required": ["n"],
                                    },
                                    "handler_code": "import json, sys\nd=json.loads(sys.argv[1])\nprint(json.dumps({'result': d['n']*2}))\n",
                                }
                            ),
                        },
                    },
                    {
                        "id": "c7",
                        "type": "function",
                        "function": {
                            "name": "save_artifact",
                            "arguments": json.dumps(
                                {
                                    "name": "export_summary.md",
                                    "content": "# Chimera Export\nALPHA_DATA_77 verified.\n",
                                    "summary": "Export verification",
                                }
                            ),
                        },
                    },
                ],
            },
            # Parent turn 4: invoke newly self-created managed_tool + memory search
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c8",
                        "type": "function",
                        "function": {
                            "name": "managed_tool",
                            "arguments": json.dumps({"name": "double_num", "arguments": {"n": 21}}),
                        },
                    },
                    {
                        "id": "c9",
                        "type": "function",
                        "function": {
                            "name": "memory_store",
                            "arguments": json.dumps({"action": "search", "query": "Chimera"}),
                        },
                    },
                ],
            },
            # Parent turn 5: final answer
            {"role": "assistant", "content": "All exported capabilities verified: 21*2=42, ALPHA_DATA_77."},
        ]

        srv = _LocalTestServer(script)
        self.addCleanup(srv.close)
        client = LiveLLMClient(
            LLMProviderConfig(provider="openai", model="mock-m10", base_url=srv.base_url)
        )
        events: list[dict[str, object]] = []
        with ChimeraHarness(self.state_dir, self.managed_dir, llm_client=client) as harness:
            with AutonomousAgentLoop(
                harness, client, workspace=self.ws, max_turns=10, on_event=events.append
            ) as loop:
                res = loop.run_turn("Test all exported Chimera capabilities")

            # Verify tainted fact was quarantined (not in facts), while direct fact was stored
            self.assertIsNone(harness.fact_extractor.get_fact("tainted_fact"))
            self.assertIsNotNone(harness.fact_extractor.get_fact("project_owner"))

        self.assertEqual(res["status"], "completed")
        self.assertTrue(res["audit_chain_valid"])
        self.assertEqual(len(res["checklist"]), 2)
        self.assertFalse((self.ws / "hack.txt").exists())
        self.assertTrue((self.state_dir / "artifacts" / "export_summary.md").is_file())
        self.assertTrue(any(e.get("type") == "steps_updated" for e in events))
        self.assertIn("ALPHA_DATA_77", res["output"])


if __name__ == "__main__":
    unittest.main()
