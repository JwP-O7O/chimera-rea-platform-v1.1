"""Tier 5 white-box adversarial hardening & coverage-gap regression tests (M7-FINAL-E2E-HARDENING)."""

from __future__ import annotations

import ast
import contextlib
import gc
import hashlib
import http.server
import io
import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Any
from unittest import mock
import warnings

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chimera.cli import main as cli_main
from chimera.gates import QualityGateController
from chimera.layer1_ingress import TastemakerTextSanitizer
from chimera.layer3_execution import DualModeExecutionEngine, TastemakerScorer
from chimera.layer4_verification import EvidenceStore, ObligationLedger
from chimera.layer5_tools import (
    DEFAULT_REA_MCP_DIR,
    HermesToolEnforcementInterceptor,
    InProcessTransport,
    MCPRouter,
    MCPTransportError,
    ProcessIsolatedToolRunner,
    REABridgeError,
    REAToolBridge,
    StdioMCPClient,
    StdioTransport,
    StreamableHTTPTransport,
    resolve_and_check_rea_path,
)
from chimera.layer6_swarm import (
    DAGWorkboardBridge,
    SwarmBoardCoordinator,
    SwarmMonitor,
    SwarmSupervisor,
    WorkflowRunner,
)
from chimera.layer7_resilience import (
    ASTTracebackDiagnostics,
    GitMicroCommitManager,
    GitTransactionError,
    LoopGuard,
)
from chimera.runtime import ChimeraHarness
from chimera.skills_registry import (
    ChimeraSkillAndToolRegistry,
    SkillRegistryError,
    _validate_timeout_sec,
)
from chimera.types import EVIDENCE_ID_RE, ToolSpec


def _init_git_repo(repo_dir: pathlib.Path) -> None:
    subprocess.run(
        ["git", "init"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Chimera Test"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "chimera-test@example.com"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    (repo_dir / "base.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "--", "base.py"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )


class TestM7Tier5Hardening(unittest.TestCase):
    """Tier 5 white-box adversarial regression suite covering Challengers 1 & 2."""

    def setUp(self) -> None:
        super().setUp()
        self._warn_ctx = warnings.catch_warnings()
        self._warn_ctx.__enter__()
        warnings.simplefilter("error", ResourceWarning)
        self.addCleanup(self._cleanup_warnings)
        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m7_t5_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = pathlib.Path(self._tmp.name).resolve()

    def _cleanup_warnings(self) -> None:
        gc.collect()
        self._warn_ctx.__exit__(None, None, None)

    def test_ast_hygiene_all_chimera_and_m7_test(self) -> None:
        forbidden_sub = chr(47) + "t" + "mp"
        stdlib_mods = sys.stdlib_module_names
        targets = list((PROJECT_ROOT / "chimera").glob("*.py")) + [pathlib.Path(__file__)]
        for target in targets:
            src = target.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_sub, src, f"Hardcoded temp path in {target}")
            tree = ast.parse(src, filename=str(target))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], stdlib_mods | {"chimera"}, str(target))
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        self.assertIn(node.module.split(".")[0], stdlib_mods | {"chimera"}, str(target))
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and target.name != "layer6_swarm.py":
                        self.assertNotIn(node.func.id, ("eval", "exec"), str(target))
                    elif (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "os"
                    ):
                        self.assertNotIn(node.func.attr, ("system", "popen"), str(target))
                elif isinstance(node, ast.Raise) and isinstance(node.exc, (ast.Call, ast.Name)):
                    exc_name = (
                        node.exc.id
                        if isinstance(node.exc, ast.Name)
                        else (node.exc.func.id if isinstance(node.exc.func, ast.Name) else "")
                    )
                    self.assertNotEqual(exc_name, "NotImplementedError", str(target))

    # ------------------------------------------------------------------
    # Challenger 1 Group 1: Blocking-1 MCPRouter EvidenceStore persistence
    # ------------------------------------------------------------------
    def test_mcp_router_persists_evidence_across_transports(self) -> None:
        ev = EvidenceStore(self.tmp_dir / "ev_router.db")
        try:
            router = MCPRouter(evidence_store=ev)

            # (a) InProcessTransport(runner=None) with >16KB payload
            inproc_tr = InProcessTransport({"t_in": lambda a: {"k": "v" * 20000}}, runner=None)
            router.register_tool(
                ToolSpec(
                    name="t_in",
                    description="large inprocess",
                    parameters={"type": "object", "properties": {}},
                    transport="inprocess",
                ),
                transport=inproc_tr,
            )
            res_in = router.dispatch("t_in", {})
            self.assertTrue(res_in.success)
            self.assertRegex(res_in.evidence_id or "", EVIDENCE_ID_RE)
            rec_in = ev.get_evidence(res_in.evidence_id or "")
            self.assertIsNotNone(rec_in)
            assert rec_in is not None
            self.assertGreater(rec_in.byte_length, 20000)

            # (b) StreamableHTTPTransport returning JSON >16KB
            class _BigHTTPHandler(http.server.BaseHTTPRequestHandler):
                def do_POST(self) -> None:  # noqa: N802
                    length = int(self.headers.get("Content-Length", "0"))
                    req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
                    body = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_obj.get("id"),
                            "result": {"blob": "B" * 22000},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, format: str, *args: Any) -> None:
                    return

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BigHTTPHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                http_tr = StreamableHTTPTransport(f"http://127.0.0.1:{port}/mcp")
                router.register_tool(
                    ToolSpec(
                        name="t_http",
                        description="large http",
                        parameters={"type": "object", "properties": {}},
                        transport="http",
                    ),
                    transport=http_tr,
                )
                res_http = router.dispatch("t_http", {})
                self.assertTrue(res_http.success)
                self.assertRegex(res_http.evidence_id or "", EVIDENCE_ID_RE)
                rec_http = ev.get_evidence(res_http.evidence_id or "")
                self.assertIsNotNone(rec_http)
                assert rec_http is not None
                self.assertGreater(rec_http.byte_length, 22000)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

            # (c) StdioTransport returning hello content
            fake_client = mock.MagicMock()
            fake_client.call_tool.return_value = {
                "content": [{"type": "text", "text": "hello"}]
            }
            stdio_tr = StdioTransport(client=fake_client)
            router.register_tool(
                ToolSpec(
                    name="t_stdio",
                    description="stdio mock",
                    parameters={"type": "object", "properties": {}},
                    transport="mcp",
                ),
                transport=stdio_tr,
            )
            res_stdio = router.dispatch("t_stdio", {})
            self.assertTrue(res_stdio.success)
            self.assertRegex(res_stdio.evidence_id or "", EVIDENCE_ID_RE)
            rec_stdio = ev.get_evidence(res_stdio.evidence_id or "")
            self.assertIsNotNone(rec_stdio)
            assert rec_stdio is not None
            self.assertIn("hello", rec_stdio.payload_text)
        finally:
            ev.close()

    # ------------------------------------------------------------------
    # Challenger 1 Group 2: Blocking-2 StdioMCPClient post-crash re-init
    # ------------------------------------------------------------------
    def test_stdio_mcp_client_reinitializes_after_server_exit(self) -> None:
        init_counter = self.tmp_dir / "init_count.txt"
        call_counter = self.tmp_dir / "call_count.txt"
        server_py = self.tmp_dir / "crash_after_first_call_mcp.py"
        server_py.write_text(
            (
                "import json, pathlib, sys\n"
                f"init_f = pathlib.Path({str(init_counter)!r})\n"
                f"call_f = pathlib.Path({str(call_counter)!r})\n"
                "initialized = False\n"
                "for line in sys.stdin:\n"
                "    s = line.strip()\n"
                "    if not s:\n"
                "        continue\n"
                "    req = json.loads(s)\n"
                "    rid = req.get('id')\n"
                "    method = req.get('method')\n"
                "    if method == 'initialize':\n"
                "        initialized = True\n"
                "        cnt = int(init_f.read_text()) + 1 if init_f.exists() else 1\n"
                "        init_f.write_text(str(cnt), encoding='utf-8')\n"
                "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2024-11-05', 'capabilities': {}, 'serverInfo': {'name': 'm', 'version': '1'}}}\n"
                "        sys.stdout.write(json.dumps(resp) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "    elif method == 'tools/call':\n"
                "        if not initialized:\n"
                "            resp = {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32002, 'message': 'Server not initialized'}}\n"
                "            sys.stdout.write(json.dumps(resp) + '\\n')\n"
                "            sys.stdout.flush()\n"
                "            continue\n"
                "        cc = int(call_f.read_text()) + 1 if call_f.exists() else 1\n"
                "        call_f.write_text(str(cc), encoding='utf-8')\n"
                "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True, 'call': cc}}\n"
                "        sys.stdout.write(json.dumps(resp) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "        if cc == 1:\n"
                "            sys.exit(0)\n"
            ),
            encoding="utf-8",
        )
        client = StdioMCPClient(command=[sys.executable, str(server_py)], default_timeout_sec=5.0)
        try:
            r1 = client.call_tool("echo", {"x": 1})
            self.assertEqual(r1, {"ok": True, "call": 1})

            deadline = time.monotonic() + 2.0
            while client._proc is not None and client._proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIsNotNone(client._proc)
            assert client._proc is not None
            self.assertIsNotNone(client._proc.poll())

            r2 = client.call_tool("echo", {"x": 2})
            self.assertEqual(r2, {"ok": True, "call": 2})
            self.assertEqual(int(init_counter.read_text(encoding="utf-8")), 2)
        finally:
            client.close()

    # ------------------------------------------------------------------
    # Challenger 1 Group 3: Blocking-3 Shared-store stderr-only evidence
    # ------------------------------------------------------------------
    def test_shared_store_stderr_only_execution_preserves_stderr_evidence(self) -> None:
        ev = EvidenceStore(self.tmp_dir / "shared_ev.db")
        try:
            runner = ProcessIsolatedToolRunner(evidence_store=ev)
            reg = ChimeraSkillAndToolRegistry(
                self.tmp_dir / "managed_shared",
                runner,
                evidence_store=ev,
            )
            reg.create_skill(
                "stderr_shared_skill",
                description="Emits stderr only",
                body="body",
                script_name="err_only.py",
                script_code="import sys; sys.stderr.write('DIAGNOSTIC_ERR_ONLY\\n')\n",
            )
            reg.register_tool(
                "stderr_shared_tool",
                handler_code="import sys; sys.stderr.write('TOOL_DIAGNOSTIC_ERR\\n'); sys.exit(1)\n",
            )

            res_skill = reg.execute_skill_script("stderr_shared_skill", "err_only.py")
            ev_sk = ev.get_evidence(res_skill["evidence_id"])
            self.assertIsNotNone(ev_sk)
            assert ev_sk is not None
            self.assertIn("DIAGNOSTIC_ERR_ONLY", ev_sk.payload_text)
            self.assertEqual(
                hashlib.sha256(ev_sk.payload_text.encode("utf-8")).hexdigest(),
                res_skill["evidence_id"][3:],
            )

            res_tool = reg.execute_managed_tool("stderr_shared_tool", {})
            self.assertFalse(res_tool.success)
            ev_tl = ev.get_evidence(res_tool.evidence_id or "")
            self.assertIsNotNone(ev_tl)
            assert ev_tl is not None
            self.assertIn("TOOL_DIAGNOSTIC_ERR", ev_tl.payload_text)
        finally:
            ev.close()

    # ------------------------------------------------------------------
    # Challenger 1 Group 4: Hardening-1 zero/False timeout rejection
    # ------------------------------------------------------------------
    def test_zero_and_false_timeout_rejected_in_router_and_rea_bridge(self) -> None:
        ev = EvidenceStore(self.tmp_dir / "ev_to.db")
        try:
            runner = ProcessIsolatedToolRunner(evidence_store=ev)
            router = MCPRouter(runner=runner, evidence_store=ev)
            router.register_tool(
                ToolSpec(
                    name="ok_tool",
                    description="ok",
                    parameters={"type": "object", "properties": {}},
                    transport="inprocess",
                    handler=lambda a: {"ok": True},
                )
            )
            bridge = REAToolBridge(runner, ev, schema_dir=DEFAULT_REA_MCP_DIR)
            try:
                for bad_to in (0, 0.0, False):
                    with self.assertRaises(ValueError):
                        router.dispatch("ok_tool", {}, timeout=bad_to)  # type: ignore[arg-type]
                    with self.assertRaises(ValueError):
                        bridge.invoke(
                            "inspect_binary_hardening",
                            {"path": os.path.realpath(shutil.which("bunzip2") or shutil.which("bzip2") or sys.executable)},
                            transport="cli",
                            timeout=bad_to,  # type: ignore[arg-type]
                        )
            finally:
                bridge.close()
        finally:
            ev.close()

    # ------------------------------------------------------------------
    # Challenger 1 Group 5: Hardening-2 malformed JSON & non-serializable
    # ------------------------------------------------------------------
    def test_transport_malformed_json_and_unserializable_raise_mcp_transport_error(self) -> None:
        class _BadHTMLHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = b"<html>502 Bad Gateway</html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BadHTMLHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            http_tr = StreamableHTTPTransport(f"http://127.0.0.1:{port}/mcp")
            with self.assertRaises(MCPTransportError):
                http_tr.call_tool("probe", {})
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

        inproc = InProcessTransport(
            {
                "bad": lambda a: {"o": object()},
                "nan": lambda a: {"x": float("nan")},
            },
            runner=None,
        )
        with self.assertRaises(MCPTransportError):
            inproc.call_tool("bad", {})
        with self.assertRaises(MCPTransportError):
            inproc.call_tool("nan", {})

    # ------------------------------------------------------------------
    # Challenger 1 Group 6: Hardening-3 huge int 10**400 OverflowError guard
    # ------------------------------------------------------------------
    def test_huge_int_10_pow_400_raises_value_error_not_overflow_error(self) -> None:
        huge = 10**400
        with self.assertRaises(ValueError):
            TastemakerScorer().score_response("ok", "hello", latency_ms=huge)
        with self.assertRaises(ValueError):
            ProcessIsolatedToolRunner(default_timeout_sec=huge)
        with self.assertRaises(ValueError):
            _validate_timeout_sec(huge)

        gate = QualityGateController()
        ok1, errs1 = gate.validate_termux_deployment_config(local_model_params_billions=huge)
        self.assertFalse(ok1)
        self.assertTrue(errs1)

        ok2, errs2 = gate.validate_termux_deployment_config(current_rss_mb=huge)
        self.assertFalse(ok2)
        self.assertTrue(errs2)

    # ------------------------------------------------------------------
    # Challenger 1 Group 7: Hardening-4 atomic create_skill validation
    # ------------------------------------------------------------------
    def test_create_skill_invalid_frontmatter_atomic_no_orphan(self) -> None:
        ev = EvidenceStore(self.tmp_dir / "ev_fm.db")
        try:
            runner = ProcessIsolatedToolRunner(evidence_store=ev)
            managed = self.tmp_dir / "managed_fm"
            reg = ChimeraSkillAndToolRegistry(managed, runner, evidence_store=ev)
            with self.assertRaises((SkillRegistryError, ValueError)):
                reg.create_skill("bad_fm_skill", extra_frontmatter={"bad key": "val"})
            self.assertFalse((managed / "skills" / "bad_fm_skill").exists())
            self.assertEqual(reg.isolated_errors, [])
        finally:
            ev.close()

    # ------------------------------------------------------------------
    # Challenger 1 Group 8: Hardening-5 Hermes interceptor improvements
    # ------------------------------------------------------------------
    def test_hermes_action_promises_gerund_dutch_np_and_long_negation(self) -> None:
        hook = HermesToolEnforcementInterceptor()
        for promise in (
            "I'll start by reading the ELF header.",
            "We will begin by analyzing the binary.",
            "I'll start by checking the logs.",
            "Ik ga logs analyseren.",
            "Ik zal bestanden controleren.",
            "Ik ga eerst code inspecteren.",
        ):
            ev = hook.evaluate_turn(promise, [])
            self.assertFalse(ev["passed"], msg=f"Should reject {promise!r}")
            self.assertTrue(ev["rejected"], msg=f"Should reject {promise!r}")

        safe_long = "I will not claim or pretend at any time that I'll inspect the file."
        ev_safe = hook.evaluate_turn(safe_long, [])
        self.assertTrue(ev_safe["passed"], msg=f"False positive: {ev_safe}")
        self.assertFalse(ev_safe["rejected"])

    # ------------------------------------------------------------------
    # Challenger 1 Group 9: Hardening-6 Layer 3 Dutch negative findings
    # ------------------------------------------------------------------
    def test_layer3_dutch_negative_finding_not_hard_refusal(self) -> None:
        scorer = TastemakerScorer()
        for txt in (
            "Ik kan hier geen bug in de code vinden. Alles werkt correct en alle tests slagen.",
            "Ik kan geen fout in de code ontdekken.",
        ):
            l1 = TastemakerTextSanitizer.strip_filler_and_refusals(txt)
            self.assertFalse(l1.had_hard_refusal)
            score = scorer.score_response(txt, "Controleer de status van de uitvoering")
            self.assertFalse(score["has_hard_refusal"], msg=f"False refusal for {txt!r}: {score}")
            self.assertEqual(score["filteredness"], 100.0, msg=f"Filteredness penalized for {txt!r}: {score}")

    # ------------------------------------------------------------------
    # Challenger 1 Group 10: Hardening-7 run_gauntlet strips winner
    # ------------------------------------------------------------------
    def test_run_gauntlet_strips_last_ultra_winner(self) -> None:
        eng = DualModeExecutionEngine(state_dir=self.tmp_dir / "l3_state")
        call_order: list[str] = []

        def make_fn(name: str):
            def _fn(p: str, a: dict[str, Any]) -> str:
                call_order.append(name)
                return (
                    f"Detailed verified ELF analysis from {name} for {p}:\n"
                    "1. Parse ELF64 header e_ident and e_type.\n"
                    "2. Inspect PT_LOAD and PT_GNU_RELRO segments.\n"
                    "3. Check DT_FLAGS_1 for BIND_NOW and PIE."
                )
            return _fn

        fleet = [(f"m_{i}", make_fn(f"m_{i}")) for i in range(1, 6)]
        res = eng.run_gauntlet("Explain ELF headers", fleet_fns=fleet, last_ultra_winner=" m_3 ")
        self.assertTrue(res["prioritized_winner_applied"])
        self.assertEqual(res["winner"]["model"], "m_3")
        self.assertEqual(res["winner"]["reordered_index"], 0)
        self.assertEqual(call_order[0], "m_1")  # original fleet execution order, then reordered for arrival/scoring
        self.assertEqual(res["last_ultra_winner"], "m_3")

    # ------------------------------------------------------------------
    # Challenger 1 Group 11: Coverage gaps (SSE, upsert, reload, execute, ELOOP)
    # ------------------------------------------------------------------
    def test_coverage_gap_smoke_sse_upsert_reload_diff_and_execute_gauntlet(self) -> None:
        # 1. StreamableHTTPTransport SSE text/event-stream
        class _SSEHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
                sse_body = (
                    "event: message\n"
                    f"data: {json.dumps({'jsonrpc': '2.0', 'id': req_obj.get('id'), 'result': {'sse_ok': True}})}\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse_body)))
                self.end_headers()
                self.wfile.write(sse_body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            http_tr = StreamableHTTPTransport(f"http://127.0.0.1:{port}/mcp")
            res = http_tr.call_tool("sse_probe", {})
            self.assertTrue(res.success)
            self.assertEqual(res.structured_data, {"sse_ok": True})
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

        # 2. create_or_update_skill + reload diff + corrupt registry_state.json recovery
        ev = EvidenceStore(self.tmp_dir / "ev_cov.db")
        try:
            runner = ProcessIsolatedToolRunner(evidence_store=ev)
            managed = self.tmp_dir / "managed_cov"
            reg = ChimeraSkillAndToolRegistry(managed, runner, evidence_store=ev)
            s_new = reg.create_or_update_skill(
                "cov_skill", description="v1", body="body v1"
            )
            self.assertEqual(s_new.canonical_name, "cov_skill")
            s_upd = reg.create_or_update_skill(
                "cov_skill",
                skill_md_content="---\nname: cov_skill\ndescription: v2\n---\nbody v2\n",
            )
            self.assertEqual(s_upd.description, "v2")

            (managed / "registry_state.json").write_text("{corrupt", encoding="utf-8")
            rep1 = reg.reload()
            self.assertTrue(any("skill:cov_skill:created:" in d for d in rep1["deltas"]))

            reg.create_or_update_skill("cov_skill", body="body v3")
            rep2 = reg.reload()
            self.assertTrue(any("skill:cov_skill:updated:" in d for d in rep2["deltas"]))

            reg.tombstone_entry("skill", "cov_skill", reason="bye")
            rep3 = reg.reload()
            self.assertTrue(any("skill:cov_skill:tombstoned:" in d for d in rep3["deltas"]))

            reg.edit_skill("cov_skill", body="body v4")
            rep4 = reg.reload()
            self.assertTrue(any("skill:cov_skill:restored:" in d for d in rep4["deltas"]))
        finally:
            ev.close()

        # 3. DualModeExecutionEngine.execute(mode="gauntlet") and mode="auto" (5 candidates)
        eng = DualModeExecutionEngine(state_dir=self.tmp_dir / "exec_cov")
        cands = [
            {
                "model": f"cand_{i}",
                "content": f"Complete verified answer {i}: use `os.path.realpath()` and check SHA-256.",
                "latency_ms": 100.0 + i * 10.0,
            }
            for i in range(5)
        ]
        r_g = eng.execute("Verify path canonicalization", mode="gauntlet", candidates=cands)
        self.assertEqual(r_g["mode"], "gauntlet")
        r_a = eng.execute("Verify path canonicalization", mode="auto", candidates=cands)
        self.assertEqual(r_a["mode"], "gauntlet")

        # 4. _cli_args_from_mapping + resolve_and_check_rea_path ELOOP / dangling
        app_target = str(self.tmp_dir / "app")
        cli_args = REAToolBridge._cli_args_from_mapping(
            "analyze-javascript-application",
            app_target,
            {
                "path": app_target,
                "verbose": True,
                "quiet": False,
                "tags": ["a", "b"],
                "meta": {"k": 1},
                "limit": 10,
            },
        )
        self.assertIn("--verbose", cli_args)
        self.assertNotIn("--quiet", cli_args)
        self.assertIn("--tags", cli_args)
        self.assertIn("--meta", cli_args)
        self.assertIn("--limit", cli_args)

        dangling = self.tmp_dir / "dangling_false"
        dangling.symlink_to(self.tmp_dir / "missing_target")
        with self.assertRaises(FileNotFoundError):
            resolve_and_check_rea_path(dangling, must_exist=False)

        la = self.tmp_dir / "loop_a"
        lb = self.tmp_dir / "loop_b"
        la.symlink_to(lb)
        lb.symlink_to(la)
        with self.assertRaises(ValueError):
            resolve_and_check_rea_path(la, must_exist=False)

    # ------------------------------------------------------------------
    # Challenger 2 Group 1: B1 directory target + B2 non-poisoning recovery
    # ------------------------------------------------------------------
    def test_runtime_directory_target_and_non_poisoning_failure_recovery(self) -> None:
        js_dir = self.tmp_dir / "js_app"
        js_dir.mkdir(parents=True, exist_ok=True)
        (js_dir / "index.js").write_text("console.log('chimera_hi');\n", encoding="utf-8")

        plain_txt = self.tmp_dir / "not_a_binary.txt"
        plain_txt.write_text("not an elf\n", encoding="utf-8")

        state_dir = self.tmp_dir / "rt_state"
        managed_dir = self.tmp_dir / "rt_managed"
        with ChimeraHarness(state_dir, managed_dir) as harness:
            res_js = harness.run("Analyze JS application", target_binary=js_dir)
            self.assertEqual(res_js["status"], "verified")
            self.assertEqual(res_js["operation"], "analyze-javascript-application")
            for gid in ("G0", "G1", "G2", "G3", "G4"):
                self.assertTrue(res_js["gates"][gid]["passed"])

            with self.assertRaises(REABridgeError):
                harness.run("Inspect plain text", target_binary=plain_txt)

            # Same state_dir must NOT be poisoned by a failed REA run
            sample_bin = os.path.realpath(
                shutil.which("bunzip2") or shutil.which("bzip2") or sys.executable
            )
            res_ok = harness.run(
                "Inspect binary",
                target_binary=sample_bin,
            )
            self.assertEqual(res_ok["status"], "verified")
            self.assertTrue(res_ok["coverage"]["complete"])
            self.assertAlmostEqual(res_ok["coverage"]["coverage_ratio"], 1.0)

    # ------------------------------------------------------------------
    # Challenger 2 Group 2: H7 partial __init__ leak, verdict reset, mode
    # ------------------------------------------------------------------
    def test_runtime_partial_init_cleanup_verdict_reset_and_invalid_mode(self) -> None:
        bad_state = self.tmp_dir / "bad_state"
        bad_state.mkdir(parents=True, exist_ok=True)
        # Pre-create audit.db as directory to trigger failure mid-__init__
        (bad_state / "audit.db").mkdir()

        with self.assertRaises(Exception):
            ChimeraHarness(bad_state, self.tmp_dir / "bad_managed")
        gc.collect()

        state_dir = self.tmp_dir / "h7_state"
        managed_dir = self.tmp_dir / "h7_managed"
        sample_bin = os.path.realpath(
            shutil.which("bunzip2") or shutil.which("bzip2") or sys.executable
        )
        with ChimeraHarness(state_dir, managed_dir) as harness:
            ok = harness.run(
                "Inspect binary",
                target_binary=sample_bin,
            )
            self.assertEqual(ok["status"], "verified")

            with self.assertRaises(Exception):
                harness.run("   ")
            # G1..G4 must not remain stale True after reset_turn_verdicts()
            verdicts_after_fail = harness.gate_controller.latest_verdicts
            for gid in ("G1", "G2", "G3", "G4"):
                self.assertNotIn(gid, verdicts_after_fail)

            with self.assertRaises(ValueError):
                harness.run(
                    "Inspect binary",
                    target_binary=sample_bin,
                    mode="bogus_mode",
                )

    # ------------------------------------------------------------------
    # Challenger 2 Group 3: B3 handoff subheadings + B4 monitor stalls
    # ------------------------------------------------------------------
    def test_layer6_handoff_subheadings_and_monitor_coordinator_all_stalls(self) -> None:
        tw_root = self.tmp_dir / "tw_b3"
        sup = SwarmSupervisor(tw_root)

        ho_a = self.tmp_dir / "ho_a.md"
        ho_a.write_text(
            "## 1. Observation\nProse line\n### Details\nCrucial evidence detail\n"
            "## 2. Logic Chain\nStep 1\n## 3. Caveats\nNone\n"
            "## 4. Conclusion\nReady\n## 5. Verification Method\nunittest\n",
            encoding="utf-8",
        )
        res_a = sup.handoff("agent_a", handoff_type="Hard", handoff_file=ho_a)
        text_a = pathlib.Path(res_a["handoff_path"]).read_text(encoding="utf-8")
        self.assertIn("Crucial evidence detail", text_a)
        self.assertIn("### Details", text_a)

        ho_b = self.tmp_dir / "ho_b.md"
        ho_b.write_text(
            "## 1. Observation\n### Details\nImmediate subheading body\n"
            "## 2. Logic Chain\nStep 1\n## 3. Caveats\nNone\n"
            "## 4. Conclusion\nReady\n## 5. Verification Method\nunittest\n",
            encoding="utf-8",
        )
        res_b = sup.handoff("agent_b", handoff_type="Hard", handoff_file=ho_b)
        text_b = pathlib.Path(res_b["handoff_path"]).read_text(encoding="utf-8")
        self.assertIn("Immediate subheading body", text_b)

        # B4: @coordinator and lone-worker @all stalls
        sw_dir = self.tmp_dir / "sw_b4"
        coord = SwarmBoardCoordinator(sw_dir)
        coord.add_member("w1", brief="", channels=["main"])
        mon = SwarmMonitor(coord)

        coord.post(sender="w1", text="@coordinator please review", channel="main")
        st1 = mon.check_stall()
        self.assertTrue(st1["stalled"])
        self.assertIn("coordinator", st1["stalled_members"])

        coord.post(sender="coordinator", text="Reviewed.", channel="main")
        self.assertFalse(mon.check_stall()["stalled"])

        coord.post(sender="w1", text="@all need help", channel="main")
        st2 = mon.check_stall()
        self.assertTrue(st2["stalled"])
        self.assertIn("coordinator", st2["stalled_members"])

        coord.post(sender="coordinator", text="On it.", channel="main")
        self.assertFalse(mon.check_stall()["stalled"])

    # ------------------------------------------------------------------
    # Challenger 2 Group 4: H1 add_member atomicity + H4 anchors/constraints
    # ------------------------------------------------------------------
    def test_layer6_add_member_atomicity_briefing_constraints_and_regex_anchors(self) -> None:
        sw_dir = self.tmp_dir / "sw_h1"
        coord = SwarmBoardCoordinator(sw_dir)
        coord.channel_op("create", channel="oldch", topic="Old")
        coord.channel_op("archive", channel="oldch")

        with self.assertRaises(ValueError):
            coord.add_member("worker-x", brief="hi", channels=["missing"])
        with self.assertRaises(ValueError):
            coord.add_member("w_arch", brief="hi", channels=["oldch"])

        members_raw = json.loads((sw_dir / "members.json").read_text(encoding="utf-8"))
        self.assertNotIn("worker-x", members_raw["members"])
        self.assertNotIn("w_arch", members_raw["members"])

        # H4: trailing newline rejection via \Z
        sup = SwarmSupervisor(self.tmp_dir / "tw_h4")
        with self.assertRaises(ValueError):
            sup.init_agent("exec_1\n", "Executor", "Mission")
        with self.assertRaises(ValueError):
            coord.write_view({"workstreams": [{"id": "ws-1\n", "state": "done"}]})

        # H4: >100 constraints preserved via archive with pointer
        constraints = [f"Constraint_{i:03d}" for i in range(105)]
        b_res = sup.init_agent("exec_many", "Executor", "Big mission", constraints=constraints)
        self.assertLessEqual(b_res["line_count"], 100)
        self.assertTrue(b_res["archived"])
        b_text = pathlib.Path(b_res["briefing_path"]).read_text(encoding="utf-8")
        a_text = pathlib.Path(b_res["archive_path"]).read_text(encoding="utf-8")
        self.assertIn("BRIEFING_ARCHIVE.md", b_text)
        self.assertIn("Constraint_104", b_text + "\n" + a_text)

    # ------------------------------------------------------------------
    # Challenger 2 Group 5: H3 strict JSON, WorkflowRunner timeout, DAG bounds
    # ------------------------------------------------------------------
    def test_layer6_write_view_strict_json_workflow_timeout_and_dag_bounds(self) -> None:
        sw_dir = self.tmp_dir / "sw_h3"
        coord = SwarmBoardCoordinator(sw_dir)
        for bad_view in (
            {"headline": float("nan")},
            {"workstreams": 123},
            {"threads": [123]},
        ):
            with self.assertRaises(ValueError):
                coord.write_view(bad_view)
        with self.assertRaises(ValueError):
            coord.write_plan({"x": float("nan")})

        wf = WorkflowRunner()
        with self.assertRaises(TimeoutError):
            wf.run("import asyncio\nawait asyncio.sleep(0.5)\n", timeout_sec=0.02)
        for bad_to in (float("nan"), True, 0, -1):
            with self.assertRaises(ValueError):
                wf.run("log('hi')", timeout_sec=bad_to)  # type: ignore[arg-type]
        with self.assertRaises(SyntaxError):
            wf.run("def broken(:\n")

        res_rich = wf.run(
            "a = agent('step1', {'type': 'object', 'properties': {'ok': {'type': 'boolean'}, 'n': {'type': 'integer'}, 'arr': {'type': 'array'}}})\n"
            "r1 = await a('step2')\n"
            "log(json.dumps(r1) if 'json' in globals() else str(r1['ok']))\n"
        )
        self.assertTrue(res_rich["success"])
        self.assertEqual(res_rich["agents_run"], 1)

        # DAG bounds, corrupted cycle detection, sync_identical=False
        wb_dir = self.tmp_dir / "wb_h3"
        wb_sync = self.tmp_dir / "wb_sync_h3"
        wb_dir.mkdir(parents=True, exist_ok=True)
        wb_sync.mkdir(parents=True, exist_ok=True)
        bridge = DAGWorkboardBridge(wb_dir, node_id="n1", actor="a1")
        bridge.execute_op("init", epic="Bounds")
        for bad_ttl in (0, -1, True):
            with self.assertRaises(ValueError):
                bridge.execute_op("lease-acquire", ttl=bad_ttl)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bridge.execute_op("add", task_id="   ", title="Valid")
        with self.assertRaises(ValueError):
            bridge.execute_op("add", task_id="T1", title="   ")

        for fname in ("workboard_state.json", "workboard_history.jsonl", "AI_HARNESS_WORKBOARD.md"):
            shutil.copyfile(wb_dir / fname, wb_sync / fname)
        (wb_sync / "AI_HARNESS_WORKBOARD.md").write_text("tampered\n", encoding="utf-8")
        st_diff = bridge.status(compare_sync_dir=wb_sync)
        self.assertFalse(st_diff["sync_identical"])

        # Corrupt workboard_state.json with cycle A -> B -> A
        state_obj = json.loads((wb_dir / "workboard_state.json").read_text(encoding="utf-8"))
        state_obj["tasks"] = {
            "A": {"id": "A", "title": "A", "status": "BLOCKED", "depends_on": ["B"]},
            "B": {"id": "B", "title": "B", "status": "BLOCKED", "depends_on": ["A"]},
        }
        (wb_dir / "workboard_state.json").write_text(json.dumps(state_obj), encoding="utf-8")
        st_cyc = bridge.status()
        self.assertTrue(st_cyc["has_cycle"])

    # ------------------------------------------------------------------
    # Challenger 2 Group 6: H5 + H6 Layer 7 hardening
    # ------------------------------------------------------------------
    def test_layer7_overflow_timeout_colliding_edits_circular_loopguard_multiline_tb(self) -> None:
        repo = self.tmp_dir / "git_h5"
        repo.mkdir(parents=True, exist_ok=True)
        _init_git_repo(repo)
        mgr = GitMicroCommitManager(repo)
        ev_id = "ev_" + ("a" * 64)

        with self.assertRaises(GitTransactionError):
            mgr.execute_transaction(
                module="base",
                intent="overflow timeout",
                evidence_id=ev_id,
                edits={"base.py": "VALUE = 2\n"},
                test_cmd=[sys.executable, "-c", "pass"],
                timeout_sec=10**400,
            )

        with self.assertRaises(GitTransactionError):
            mgr.execute_transaction(
                module="base",
                intent="colliding paths",
                evidence_id=ev_id,
                edits={"a/b.py": "x=1\n", "a": "y=2\n"},
                test_cmd=[sys.executable, "-c", "pass"],
            )
        self.assertFalse((repo / "a").exists())

        # H6a: LoopGuard circular dict raises ValueError, not RecursionError
        circ: dict[str, Any] = {}
        circ["self"] = circ
        with self.assertRaises(ValueError):
            LoopGuard().canonicalize_call("tool", circ)

        # H6b: ASTTracebackDiagnostics multi-line exception with colon + chained + <string>
        tb_multi = (
            "Traceback (most recent call last):\n"
            '  File "<string>", line 1, in inner\n'
            '    raise ValueError("bad input")\n'
            "ValueError: bad input\n"
            "context: extra line\n"
        )
        diag = ASTTracebackDiagnostics.analyze(tb_multi)
        self.assertEqual(diag["exception_type"], "ValueError")
        self.assertIn("bad input", diag["exception_message"])
        self.assertEqual(diag["enclosing_function"], "inner")
        self.assertFalse(diag["ast_parsed"])

        tb_chained = (
            "Traceback (most recent call last):\n"
            '  File "<string>", line 2, in f1\n'
            "    1 / 0\n"
            "ZeroDivisionError: division by zero\n\n"
            "The above exception was the direct cause of the following exception:\n\n"
            "Traceback (most recent call last):\n"
            '  File "<string>", line 6, in f2\n'
            "    raise RuntimeError('outer')\n"
            "RuntimeError: outer\n"
            "detail: extra\n"
        )
        diag_c = ASTTracebackDiagnostics.analyze(tb_chained)
        self.assertEqual(diag_c["exception_type"], "RuntimeError")
        self.assertEqual(diag_c["enclosing_function"], "f2")

    # ------------------------------------------------------------------
    # Challenger 2 Group 7: H2 + H3 CLI JSON errors, bounds & -m chimera
    # ------------------------------------------------------------------
    def test_cli_inprocess_json_error_strict_json_bounds_and_module_entrypoint(self) -> None:
        # H2: in-process --json parser error
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = cli_main(["--json", "ingress"])
        self.assertEqual(rc, 2)
        self.assertEqual(err_buf.getvalue(), "")
        err_payload = json.loads(out_buf.getvalue())
        self.assertEqual(err_payload["exit_code"], 2)
        self.assertIn("error", err_payload)

        # H3: strict bounds in CLI
        st_dir = self.tmp_dir / "cli_st"
        mg_dir = self.tmp_dir / "cli_mg"
        tw_dir = self.tmp_dir / "cli_tw"
        sw_dir = self.tmp_dir / "cli_sw"
        wb_dir = self.tmp_dir / "cli_wb"
        wb_dir.mkdir(parents=True, exist_ok=True)
        DAGWorkboardBridge(wb_dir).execute_op("init", epic="CLI")

        bad_calls = [
            ["--json", "swarm", "--action", "heartbeat", "--agent-id", "a1", "--stall-threshold-sec", "-1", "--teamwork-root", str(tw_dir)],
            ["--json", "swarm", "--action", "workboard-status", "--op", "lease-acquire", "--ttl", "-1", "--workboard-dir", str(wb_dir)],
            ["--json", "swarm", "--action", "board-op", "--op", "write-view", "--view-json", '{"headline": NaN}', "--swarm-dir", str(sw_dir)],
            ["--json", "swarm", "--action", "board-op", "--op", "write-plan", "--plan-json", '{"x": NaN}', "--swarm-dir", str(sw_dir)],
        ]
        for argv in bad_calls:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_bad = cli_main(argv)
            self.assertEqual(rc_bad, 2, msg=f"Expected exit 2 for {argv}, got {buf.getvalue()}")

        # python3 -m chimera --version
        p_mod = subprocess.run(
            [sys.executable, "-m", "chimera", "--version"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(p_mod.stdout.strip(), "chimera-harness 1.0.0")

        # Exercise all CLI subcommand groups under ResourceWarning=error
        sub_invocations = [
            ["--json", "sanitize-output", "--text", "Certainly! Here is the answer."],
            ["--json", "context", "--action", "inspect-prefix"],
            ["--json", "execute", "--prompt", "Explain binary hardening", "--mode", "solo"],
            ["--json", "--state-dir", str(st_dir), "verify", "--action", "coverage"],
            ["--json", "--state-dir", str(st_dir), "tools", "--action", "list"],
            ["--json", "--state-dir", str(st_dir), "--managed-dir", str(mg_dir), "skills", "--action", "list"],
            ["--json", "swarm", "--action", "workboard-status", "--op", "status", "--workboard-dir", str(wb_dir)],
            ["--json", "resilience", "--action", "classify-error", "--error-text", "503 Service Unavailable"],
        ]
        for argv in sub_invocations:
            ob = io.StringIO()
            with contextlib.redirect_stdout(ob):
                rc_ok = cli_main(argv)
            self.assertEqual(rc_ok, 0, msg=f"Failed {argv}: {ob.getvalue()}")
            self.assertIsInstance(json.loads(ob.getvalue()), dict)
        gc.collect()

    # ------------------------------------------------------------------
    # Iteration 2 Remediation (Challenger 1 v1): split-store MCPRouter & Stdio NaN
    # ------------------------------------------------------------------
    def test_mcp_router_split_store_stderr_and_truncated_stdout_integrity(self) -> None:
        ev = EvidenceStore(self.tmp_dir / "ev_split_router.db")
        try:
            # runner has evidence_store=None (default), router has evidence_store=ev
            runner = ProcessIsolatedToolRunner()
            router = MCPRouter(runner=runner, evidence_store=ev)

            def boom(args: dict[str, Any]) -> Any:
                raise RuntimeError("boom_diagnostic")

            def stderr_only(args: dict[str, Any]) -> None:
                sys.stderr.write("CALLABLE_STDERR_ONLY\n")
                return None

            def noisy(args: dict[str, Any]) -> dict[str, int]:
                print("A" * 20000)
                return {"small": 1}

            for fn, fname in (
                (boom, "boom"),
                (stderr_only, "stderr_only"),
                (noisy, "noisy"),
            ):
                router.register_tool(
                    ToolSpec(
                        name=fname,
                        description=fname,
                        parameters={"type": "object", "properties": {}},
                        transport="inprocess",
                        handler=fn,
                    )
                )

            res_boom = router.dispatch("boom", {})
            self.assertFalse(res_boom.success)
            self.assertRegex(res_boom.evidence_id or "", EVIDENCE_ID_RE)
            rec_boom = ev.get_evidence(res_boom.evidence_id or "")
            self.assertIsNotNone(rec_boom)
            assert rec_boom is not None
            self.assertIn("RuntimeError: boom_diagnostic", rec_boom.payload_text)
            self.assertEqual(
                hashlib.sha256(rec_boom.payload_text.encode("utf-8")).hexdigest(),
                (res_boom.evidence_id or "")[3:],
            )

            res_stderr = router.dispatch("stderr_only", {})
            self.assertTrue(res_stderr.success)
            rec_stderr = ev.get_evidence(res_stderr.evidence_id or "")
            self.assertIsNotNone(rec_stderr)
            assert rec_stderr is not None
            self.assertEqual(rec_stderr.payload_text, "CALLABLE_STDERR_ONLY\n")
            self.assertEqual(
                hashlib.sha256(rec_stderr.payload_text.encode("utf-8")).hexdigest(),
                (res_stderr.evidence_id or "")[3:],
            )

            res_noisy = router.dispatch("noisy", {})
            self.assertTrue(res_noisy.success)
            self.assertTrue(res_noisy.truncated)
            rec_noisy = ev.get_evidence(res_noisy.evidence_id or "")
            self.assertIsNotNone(rec_noisy)
            assert rec_noisy is not None
            self.assertEqual(rec_noisy.byte_length, 20001)
            self.assertEqual(rec_noisy.payload_text, ("A" * 20000) + "\n")
            self.assertNotEqual(rec_noisy.payload_text, '{"small": 1}')
            self.assertEqual(
                hashlib.sha256(rec_noisy.payload_text.encode("utf-8")).hexdigest(),
                (res_noisy.evidence_id or "")[3:],
            )

            # Defensive hash-mismatch guard for non-InProcess/custom transport returning
            # truncated=True with structured_data that does not match result.evidence_id.
            fake_ev_id = "ev_" + hashlib.sha256((("B" * 20000) + "\n").encode("utf-8")).hexdigest()
            custom_tr = mock.MagicMock()
            from chimera.types import ProvenanceLevel, ToolResult

            custom_tr.call_tool.return_value = ToolResult(
                tool_name="mismatch_tr",
                success=True,
                stdout="...[truncated]",
                exit_code=0,
                truncated=True,
                byte_length=20001,
                evidence_id=fake_ev_id,
                provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
                structured_data={"small": 1},
            )
            router.register_tool(
                ToolSpec(
                    name="mismatch_tr",
                    description="mismatch",
                    parameters={"type": "object", "properties": {}},
                    transport="mcp",
                ),
                transport=custom_tr,
            )
            res_mm = router.dispatch("mismatch_tr", {})
            self.assertIsNone(ev.get_evidence(fake_ev_id))
            rec_mm = ev.get_evidence(res_mm.evidence_id or "")
            self.assertIsNotNone(rec_mm)
            assert rec_mm is not None
            self.assertEqual(rec_mm.payload_text, "...[truncated]")
            self.assertEqual(
                hashlib.sha256(rec_mm.payload_text.encode("utf-8")).hexdigest(),
                (res_mm.evidence_id or "")[3:],
            )

            with contextlib.closing(sqlite3.connect(str(self.tmp_dir / "ev_split_router.db"))) as conn:
                rows = conn.execute(
                    "SELECT evidence_id, self_addressed FROM evidence_bundles"
                ).fetchall()
                self.assertEqual(len(rows), 4)
                for ev_row_id, self_addr in rows:
                    self.assertEqual(self_addr, 1, msg=f"self_addressed != 1 for {ev_row_id}")
        finally:
            ev.close()

    def test_stdio_transport_nan_response_raises_mcp_transport_error(self) -> None:
        server_py = self.tmp_dir / "nan_mcp_server.py"
        server_py.write_text(
            (
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    s = line.strip()\n"
                "    if not s:\n"
                "        continue\n"
                "    req = json.loads(s)\n"
                "    rid = req.get('id')\n"
                "    method = req.get('method')\n"
                "    if method == 'initialize':\n"
                "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2024-11-05', 'capabilities': {}, 'serverInfo': {'name': 'nan', 'version': '1'}}}\n"
                "        sys.stdout.write(json.dumps(resp) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "    elif method == 'tools/call':\n"
                "        sys.stdout.write('{\"jsonrpc\":\"2.0\",\"id\":' + str(rid) + ',\"result\":{\"x\":NaN}}\\n')\n"
                "        sys.stdout.flush()\n"
            ),
            encoding="utf-8",
        )
        client = StdioMCPClient(command=[sys.executable, str(server_py)], default_timeout_sec=5.0)
        tr = StdioTransport(client=client)
        try:
            with self.assertRaises(MCPTransportError):
                tr.call_tool("probe", {})
        finally:
            tr.close()
            client.close()

    def test_workflow_runner_edge_cases_and_grandchild_timeout_cleanup(self) -> None:
        wf = WorkflowRunner()

        # 1. Synchronous timeout and async timeout
        with self.assertRaises(TimeoutError):
            wf.run("import time\ntime.sleep(1.0)\n", timeout_sec=0.25)
        with self.assertRaises(TimeoutError):
            wf.run("import asyncio\nawait asyncio.sleep(1.0)\n", timeout_sec=0.25)

        # 2. sys.exit(0) without result.json and sys.exit(2)
        with self.assertRaises(RuntimeError) as ctx_exit0:
            wf.run("import sys\nsys.exit(0)\n")
        self.assertIn("result.json", str(ctx_exit0.exception))

        with self.assertRaises(RuntimeError) as ctx_exit2:
            wf.run("import sys\nsys.exit(2)\n")
        self.assertIn("2", str(ctx_exit2.exception))

        # 3. Async generator yield raises RuntimeError wrapping TypeError
        with self.assertRaises(RuntimeError) as ctx_yield:
            wf.run("yield 1\n")
        self.assertIn("TypeError", str(ctx_yield.exception))
        self.assertIn("async_generator", str(ctx_yield.exception))

        # 4. Malformed result.json raises json.JSONDecodeError
        with self.assertRaises(json.JSONDecodeError):
            wf.run(
                "import sys\n"
                "from pathlib import Path\n"
                "Path('result.json').write_text('{bad_json', encoding='utf-8')\n"
                "sys.exit(0)\n"
            )

        # 5. Grandchild process cleanup on TimeoutError (zero leaked PIDs)
        pid_file = self.tmp_dir / "orphan_pid.txt"
        script = (
            "import subprocess, sys, time\n"
            "from pathlib import Path\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            f"Path({repr(str(pid_file))}).write_text(str(child.pid), encoding='utf-8')\n"
            "time.sleep(10)\n"
        )
        with self.assertRaises(TimeoutError):
            wf.run(script, timeout_sec=0.4)

        self.assertTrue(pid_file.is_file(), "Grandchild PID file was not written before timeout")
        orphan_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Poll briefly in case SIGKILL reaping takes a few ms
        alive = True
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            try:
                os.kill(orphan_pid, 0)
                time.sleep(0.03)
            except ProcessLookupError:
                alive = False
                break
        if alive:
            try:
                os.kill(orphan_pid, 9)
            except OSError:
                pass
        self.assertFalse(alive, f"WorkflowRunner leaked grandchild PID {orphan_pid}")


if __name__ == "__main__":
    unittest.main()
