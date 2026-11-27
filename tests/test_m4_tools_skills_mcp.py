"""Comprehensive M4 & M4B unit & integration test suite (Layer 5, REA Bridge, Skills & CoW Registry)."""

from __future__ import annotations

import ast
import gc
import hashlib
import http.server
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import warnings
import zipfile
from typing import Any

from chimera.gates import QualityGateController
from chimera.layer2_context import DEFAULT_REA_MCP_DIR, FrozenPrefixBuilder
from chimera.layer4_verification import EvidenceStore, ObligationLedger
from chimera.layer5_tools import (
    GateRejectedError,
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
    canonicalize_rea_arguments,
    load_rea_mcp_schemas,
    resolve_and_check_rea_path,
)
from chimera.skills_registry import (
    DEFAULT_BUILTIN_SKILL_ROOT,
    ChimeraSkillAndToolRegistry,
    HostRootMutationError,
    PathJailViolationError,
    RollbackUnavailableError,
    SkillNotFoundError,
    SkillRegistryError,
    TombstonedEntryError,
    ToolNotFoundError,
)
from chimera.types import EVIDENCE_ID_RE, MAX_TOOL_RESULT_BYTES, ProvenanceLevel, ToolSpec

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
LAYER5_FILE = PROJECT_ROOT / "chimera" / "layer5_tools.py"
SKILLS_REG_FILE = PROJECT_ROOT / "chimera" / "skills_registry.py"
BUILTIN_CHECKSUM_FILE = (
    pathlib.Path.home() / ".gemini" / "antigravity-cli" / "builtin" / ".checksum"
)
BUILTIN_CHECKSUM_EXPECTED = (
    "builtin:fdc5021b67e8f54752e4f3ca4e9eaa628f5089a1f7621d466b7612b808766d1e"
)


def _has_255_rea_schemas() -> bool:
    return DEFAULT_REA_MCP_DIR.is_dir() and len(list(DEFAULT_REA_MCP_DIR.glob("*.json"))) == 255


def _has_host_skills() -> bool:
    home = pathlib.Path.home()
    return (
        (home / ".agents" / "skills" / "reverse-engineer-anything" / "SKILL.md").is_file()
        and (home / ".agents" / "skills" / "dag-workboard" / "SKILL.md").is_file()
    )


def _assert_pid_reaped(testcase: unittest.TestCase, pid: int) -> None:
    """Poll briefly and assert PID is neither alive nor an unreaped zombie."""
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        stat_path = pathlib.Path(f"/proc/{pid}/stat")
        if stat_path.exists():
            try:
                content = stat_path.read_text(encoding="utf-8", errors="replace")
                if ") Z " in content:
                    time.sleep(0.05)
                    continue
            except OSError:
                pass
        try:
            os.kill(pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            return
        except PermissionError:
            return
    stat_path = pathlib.Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        content = stat_path.read_text(encoding="utf-8", errors="replace")
        testcase.assertNotIn(") Z ", content, f"PID {pid} left as zombie: {content}")
    with testcase.assertRaises(ProcessLookupError):
        os.kill(pid, 0)


class TestM4Layer5AndSkillsRegistry(unittest.TestCase):
    """Comprehensive verification of M4 (`layer5_tools.py`) and M4B (`skills_registry.py`)."""

    def setUp(self) -> None:
        self._warn_ctx = warnings.catch_warnings()
        self._warn_ctx.__enter__()
        warnings.simplefilter("error", ResourceWarning)
        self.addCleanup(self._cleanup_warnings)

    def _cleanup_warnings(self) -> None:
        gc.collect()
        self._warn_ctx.__exit__(None, None, None)

    # ------------------------------------------------------------------
    # 1. Module Hygiene & Static Invariants
    # ------------------------------------------------------------------

    def test_ast_hygiene_no_tmp_hardcode_no_forbidden_calls(self) -> None:
        forbidden_sub = chr(47) + "t" + "mp"
        stdlib_mods = sys.stdlib_module_names
        for target in (LAYER5_FILE, SKILLS_REG_FILE, pathlib.Path(__file__)):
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
    # 2. Hermes Tool Enforcement Interceptor (F16, Gate G2)
    # ------------------------------------------------------------------

    def test_hermes_interceptor_en_and_nl_promises_and_code_masking(self) -> None:
        gate = QualityGateController()
        hook = HermesToolEnforcementInterceptor(gate_controller=gate)

        for promise_text in (
            "I will now inspect the ELF binary.",
            "Going to examine main.c right now.",
            "Let me read the configuration file first.",
            "Ik ga nu het bestand bekijken.",
            "Laten we even de binary analyseren.",
            "Ik controleer nu de permissies.",
        ):
            passed, reason = hook.check_turn(promise_text, [])
            self.assertFalse(passed, msg=f"Expected rejection for: {promise_text}")
            self.assertIsNotNone(reason)
            ev = hook.evaluate_turn(promise_text, [])
            self.assertTrue(ev["rejected"])
            self.assertFalse(ev["gate_g2"]["passed"])

            # Same text with an accompanying tool call must pass
            passed_tc, reason_tc = hook.check_turn(
                promise_text, [{"name": "inspect_binary_hardening", "arguments": {}}]
            )
            self.assertTrue(passed_tc)
            self.assertIsNone(reason_tc)

        # Masked code blocks, negations, and past-tense reports must pass
        for safe_text in (
            "```python\n# I will now inspect foo.py\n```\nDone.",
            "Do not write `Ik ga nu het bestand bekijken` without a tool.",
            "I will not run any destructive command.",
            "Ik ga niet naar het bestand kijken.",
            "I inspected the binary and found 4 exported symbols.",
        ):
            passed, reason = hook.check_turn(safe_text, [])
            self.assertTrue(passed, msg=f"Unexpected rejection for: {safe_text}: {reason}")

    # ------------------------------------------------------------------
    # 3. ProcessIsolatedToolRunner (F17): Validation, PGID SIGKILL, Backpressure, 16KB Truncation
    # ------------------------------------------------------------------

    def test_runner_input_validation_and_backpressure(self) -> None:
        with self.assertRaises(ValueError):
            ProcessIsolatedToolRunner(max_workers=0)
        with self.assertRaises(ValueError):
            ProcessIsolatedToolRunner(max_workers=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ProcessIsolatedToolRunner(max_pending=-1)
        with self.assertRaises(ValueError):
            ProcessIsolatedToolRunner(default_timeout_sec=0.0)

        gate = QualityGateController()
        runner = ProcessIsolatedToolRunner(
            max_workers=1, max_pending=0, default_timeout_sec=5.0, gate_controller=gate
        )
        with self.assertRaises(ValueError):
            runner.execute_command("")
        with self.assertRaises(ValueError):
            runner.execute_command([sys.executable, "-c", "print(1)"], timeout=0)
        with self.assertRaises(ValueError):
            runner.execute_command(
                [sys.executable, "-c", "print(1)"],
                cwd=str(PROJECT_ROOT / "nonexistent_dir_xyz_404"),
            )

        started = threading.Event()
        release_cmd = [
            sys.executable,
            "-c",
            "import time, sys; print('READY', flush=True); time.sleep(0.4)",
        ]
        holder: list[Any] = []

        def run_first() -> None:
            started.set()
            holder.append(runner.execute_command(release_cmd, tool_name="slow_first"))

        t = threading.Thread(target=run_first)
        t.start()
        started.wait(timeout=2.0)
        # Wait briefly until worker slot is active
        deadline = time.monotonic() + 2.0
        while runner.active_workers == 0 and time.monotonic() < deadline:
            time.sleep(0.01)

        denied = runner.execute_command(
            [sys.executable, "-c", "print('x')"], tool_name="second_blocked"
        )
        t.join(timeout=5.0)
        self.assertFalse(denied.success)
        self.assertTrue(denied.retryable)
        self.assertEqual(denied.exit_code, -1)
        self.assertFalse(gate.latest_verdicts["G2"].passed)
        self.assertTrue(holder[0].success)

    def test_runner_pgid_sigkill_ignores_sig_ign_grandchildren_and_recycles_pool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            ev_store = EvidenceStore(tdp / "ev.db")
            try:
                runner = ProcessIsolatedToolRunner(
                    max_workers=2, max_pending=4, default_timeout_sec=5.0, evidence_store=ev_store
                )
                pid_file = tdp / "pids.txt"
                grandchild_script = (
                    "import os, signal, subprocess, sys, time, pathlib\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                    "child = subprocess.Popen([sys.executable, '-c', "
                    "\"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)\"])\n"
                    f"pathlib.Path({str(pid_file)!r}).write_text(f'{{os.getpid()}},{{child.pid}}', encoding='utf-8')\n"
                    "time.sleep(30)\n"
                )
                res = runner.execute_command(
                    [sys.executable, "-c", grandchild_script],
                    timeout=0.35,
                    tool_name="sig_ign_tree",
                )
                self.assertFalse(res.success)
                self.assertTrue(res.timed_out)
                self.assertTrue(res.retryable)
                self.assertIsNotNone(res.killed_pgid)
                self.assertEqual(res.provenance, ProvenanceLevel.UNTRUSTED_TAINTED)
                self.assertRegex(res.evidence_id or "", EVIDENCE_ID_RE)

                parent_pid_s, child_pid_s = pid_file.read_text(encoding="utf-8").split(",")
                _assert_pid_reaped(self, int(parent_pid_s))
                _assert_pid_reaped(self, int(child_pid_s))

                # 5 sequential timeouts followed by healthy command (pool recycling)
                for idx in range(5):
                    t_res = runner.execute_command(
                        [sys.executable, "-c", "import time; time.sleep(5)"],
                        timeout=0.15,
                        tool_name=f"timeout_seq_{idx}",
                    )
                    self.assertTrue(t_res.timed_out)

                healthy = runner.execute_command(
                    [sys.executable, "-c", "print('POOL_HEALTHY')"],
                    timeout=2.0,
                    tool_name="pool_probe",
                )
                self.assertTrue(healthy.success)
                self.assertEqual(healthy.exit_code, 0)
                self.assertIn("POOL_HEALTHY", healthy.stdout)
                self.assertEqual(runner.active_workers, 0)
            finally:
                ev_store.close()

    def test_runner_16kb_truncation_evidence_store_and_callable_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            ev_store = EvidenceStore(tdp / "ev.db")
            try:
                runner = ProcessIsolatedToolRunner(evidence_store=ev_store)
                big_res = runner.execute_command(
                    [
                        sys.executable,
                        "-c",
                        "for i in range(600): print(f'ROW_{i:04d}_' + 'A'*36)",
                    ],
                    tool_name="big_output",
                )
                self.assertTrue(big_res.success)
                self.assertTrue(big_res.truncated)
                self.assertGreater(big_res.byte_length, 24000)
                self.assertLessEqual(
                    len(big_res.stdout.encode("utf-8")), MAX_TOOL_RESULT_BYTES + 256
                )
                self.assertIn(
                    f"[OUTPUT TRUNCATED: Exceeded 16KB limit; see {big_res.evidence_id}]",
                    big_res.stdout,
                )
                stored = ev_store.get_evidence(big_res.evidence_id or "")
                self.assertIsNotNone(stored)
                assert stored is not None
                self.assertIn("ROW_0549_", stored.payload_text)

                # Callable execution: normal, exception, and timeout PGID kill
                def ok_fn(x: int, y: int) -> dict[str, int]:
                    return {"sum": x + y}

                c_ok = runner.execute_callable(ok_fn, 7, 35, timeout=3.0)
                self.assertTrue(c_ok.success)
                self.assertEqual(c_ok.structured_data, {"sum": 42})
                self.assertEqual(c_ok.provenance, ProvenanceLevel.UNTRUSTED_TAINTED)

                def sleep_fn() -> None:
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    time.sleep(20)

                c_to = runner.execute_callable(sleep_fn, timeout=0.25)
                self.assertFalse(c_to.success)
                self.assertTrue(c_to.timed_out)
                self.assertIsNotNone(c_to.killed_pgid)
                _assert_pid_reaped(self, int(c_to.killed_pgid or 0))
            finally:
                ev_store.close()

    # ------------------------------------------------------------------
    # 4. Allowlist realpath, 255 REA Schemas, MCPRouter & Live REAToolBridge (F18)
    # ------------------------------------------------------------------

    @unittest.skipUnless(_has_255_rea_schemas(), "Requires 255 host REA MCP schemas")
    def test_allowlist_canonicalize_and_255_rea_schemas(self) -> None:
        specs = load_rea_mcp_schemas(DEFAULT_REA_MCP_DIR)
        self.assertEqual(len(specs), 255)
        self.assertIn("inspect_binary_hardening", specs)
        self.assertIn("act_on_build_computer", specs)
        self.assertEqual(
            sorted(specs["act_on_build_computer"].parameters.get("required", [])),
            ["action", "computer_id"],
        )

        # Host string path is canonicalized (symlink -> realpath)
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            real_py = os.path.realpath(sys.executable)
            sym_py = tdp / "python3_link"
            sym_py.symlink_to(real_py)
            canon_bin, rmap_bin = canonicalize_rea_arguments(
                "inspect_binary_hardening",
                {"path": str(sym_py)},
            )
            self.assertEqual(canon_bin["path"], real_py)
            self.assertEqual(rmap_bin["path"], real_py)

        # Array / non-host fields are strictly preserved
        canon_abc, rmap_abc = canonicalize_rea_arguments(
            "act_on_build_computer",
            {
                "computer_id": "11111111-1111-1111-1111-111111111111",
                "action": "drag",
                "path": [[10, 20], [30, 40]],
            },
        )
        self.assertEqual(canon_abc["path"], [[10, 20], [30, 40]])
        self.assertEqual(rmap_abc, {})

        bin_dir = str(pathlib.Path(sys.executable).parent)
        canon_nonhost, rmap_nonhost = canonicalize_rea_arguments(
            "analyze_javascript_application",
            {
                "input_path": bin_dir,
                "source_paths": ["app.js", "vendor/lib.js"],
            },
        )
        self.assertEqual(canon_nonhost["source_paths"], ["app.js", "vendor/lib.js"])
        self.assertEqual(list(rmap_nonhost.keys()), ["input_path"])

        for op, fld in (
            ("pull_adb_file", "device_path"),
            ("decompile_jeb_item", "unit_path"),
            ("list_jeb_units", "parent_unit_path"),
            ("inspect_keyed_archive", "root"),
        ):
            out, rmap = canonicalize_rea_arguments(op, {fld: "relative/or/virtual"})
            self.assertEqual(out[fld], "relative/or/virtual")
            self.assertEqual(rmap, {})

        # Dangling & circular symlink detection
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            dangling = tdp / "dangling_link"
            dangling.symlink_to(tdp / "missing_target")
            with self.assertRaises(FileNotFoundError):
                resolve_and_check_rea_path(dangling, must_exist=True)

            loop_a = tdp / "loop_a"
            loop_b = tdp / "loop_b"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            with self.assertRaises(ValueError):
                resolve_and_check_rea_path(loop_a, must_exist=False)

    def test_mcp_router_inprocess_and_streamable_http_transports(self) -> None:
        gate = QualityGateController()
        runner = ProcessIsolatedToolRunner(gate_controller=gate)
        router = MCPRouter(runner=runner, gate_controller=gate)

        # InProcessTransport
        spec = ToolSpec(
            name="echo_tool",
            description="Echoes message",
            parameters={
                "type": "object",
                "properties": {"msg": {"type": "string", "minLength": 1}},
                "required": ["msg"],
                "additionalProperties": False,
            },
            transport="inprocess",
            handler=lambda args: {"echoed": args["msg"]},
        )
        router.register_tool(spec)
        res = router.dispatch("echo_tool", {"msg": "hello"})
        self.assertTrue(res.success)
        self.assertEqual(res.structured_data, {"echoed": "hello"})

        with self.assertRaises(GateRejectedError):
            router.dispatch("echo_tool", {"msg": ""})

        # StreamableHTTPTransport against live local HTTP server
        class _MCPHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
                resp_obj = {
                    "jsonrpc": "2.0",
                    "id": req_obj.get("id"),
                    "result": {"ok": True, "echo": req_obj["params"]["arguments"]},
                }
                body = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "sess-chimera-1")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MCPHandler)
        port = srv.server_address[1]
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            http_tr = StreamableHTTPTransport(f"http://127.0.0.1:{port}/mcp")
            http_spec = ToolSpec(
                name="http_probe",
                description="HTTP test",
                parameters={"type": "object", "properties": {"k": {"type": "string"}}},
                transport="http",
            )
            router.register_tool(http_spec, transport=http_tr)
            http_res = router.dispatch("http_probe", {"k": "v"})
            self.assertTrue(http_res.success)
            self.assertEqual(http_res.structured_data["echo"], {"k": "v"})
            self.assertEqual(http_tr._session_id, "sess-chimera-1")
        finally:
            srv.shutdown()
            srv.server_close()
            srv_thread.join(timeout=2.0)

    @unittest.skipUnless(
        _has_255_rea_schemas() and bool(shutil.which("rea")),
        "Requires 255 host REA MCP schemas and live rea CLI",
    )
    def test_live_rea_tool_bridge_cli_mcp_auto_and_obligation_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            ev_store = EvidenceStore(tdp / "ev.db")
            ledger = ObligationLedger(ev_store, tdp / "obl.db")
            runner = ProcessIsolatedToolRunner(evidence_store=ev_store)
            try:
                with REAToolBridge(
                    runner, ev_store, obligation_ledger=ledger
                ) as bridge:
                    # 1. Symlink vs realpath parity + Obligation verification
                    real_py = os.path.realpath(sys.executable)
                    sym_py = tdp / "py_sym"
                    sym_py.symlink_to(real_py)
                    obl = ledger.build_obligation(
                        boundary="elf_entropy",
                        claim="Python binary entropy measured",
                        required_authority="shipped-artifact",
                        artifact_path=real_py,
                    )
                    r_sym = bridge.invoke(
                        "inspect-byte-entropy",
                        {"path": str(sym_py)},
                        transport="cli",
                        obligation_id=obl["obligation_id"],
                    )
                    r_real = bridge.invoke(
                        "inspect-byte-entropy",
                        {"path": real_py},
                        transport="cli",
                    )
                    self.assertTrue(r_sym.structured_data["was_symlink"])
                    self.assertFalse(r_real.structured_data["was_symlink"])
                    self.assertEqual(r_sym.evidence_id, r_real.evidence_id)
                    self.assertEqual(
                        r_sym.structured_data["obligation_status"], "VERIFIED"
                    )
                    self.assertTrue(r_sym.structured_data["gate_g3"]["passed"])

                    # 2. Large JS bundle (>16KB stdout + stderr progress lines) via auto -> cli
                    js_dir = tdp / "js_app"
                    js_dir.mkdir()
                    (js_dir / "index.js").write_text(
                        "const fs = require('fs');\nconsole.log('chimera_js');\n",
                        encoding="utf-8",
                    )
                    js_link = tdp / "js_link"
                    js_link.symlink_to(js_dir)
                    r_js = bridge.invoke(
                        "analyze-javascript-application",
                        {"path": str(js_link)},
                        transport="auto",
                    )
                    self.assertEqual(r_js.structured_data["transport_used"], "cli")
                    self.assertTrue(r_js.structured_data["was_symlink"])
                    self.assertRegex(r_js.evidence_id or "", EVIDENCE_ID_RE)

                    # 3. Live StdioMCPClient on symlinked sh + inspect_artifact on zip
                    sh_real = os.path.realpath(shutil.which("sh") or "/bin/sh")
                    sh_sym = tdp / "sh_sym"
                    sh_sym.symlink_to(sh_real)
                    r_mcp = bridge.invoke(
                        "inspect-elf-notes",
                        {"path": str(sh_sym)},
                        transport="mcp",
                    )
                    self.assertEqual(r_mcp.structured_data["transport_used"], "mcp")
                    self.assertTrue(r_mcp.structured_data["was_symlink"])

                    zp = tdp / "bundle.zip"
                    with zipfile.ZipFile(zp, "w") as zf:
                        zf.writestr("hello.txt", "world")
                    r_art = bridge.invoke(
                        "inspect-artifact", {"path": str(zp)}, transport="mcp"
                    )
                    self.assertEqual(r_art.structured_data["transport_used"], "mcp")
                    self.assertRegex(r_art.evidence_id or "", EVIDENCE_ID_RE)

                    # 4. Negative / boundary checks
                    non_elf = tdp / "plain.txt"
                    non_elf.write_text("PLAIN_TEXT_NOT_ELF_HEADER\n", encoding="utf-8")
                    with self.assertRaises(REABridgeError):
                        bridge.invoke(
                            "inspect-elf-notes",
                            {"path": str(non_elf)},
                            transport="cli",
                        )
                    with self.assertRaises(REABridgeError):
                        bridge.invoke("decompile-quantum-flux", {"path": str(zp)})
                    with self.assertRaises(REABridgeError):
                        bridge.invoke(
                            "inspect-binary-hardening",
                            {"path": str(zp)},
                            transport="websocket",  # type: ignore[arg-type]
                        )
                    with self.assertRaises(REABridgeError):
                        bridge.invoke(
                            "inspect-binary-hardening",
                            {"path": str(zp)},
                            obligation_id="BAD_OBL_FORMAT",
                        )
                    with self.assertRaises(REABridgeError):
                        bridge.invoke(
                            "inspect-binary-hardening",
                            {"path": str(zp)},
                            obligation_id="obl_deadbeef1234",
                        )
                    with self.assertRaises(GateRejectedError):
                        bridge.invoke(
                            "inspect-binary-hardening",
                            {"path": str(zp), "unknown_extra_flag": 1},
                        )
            finally:
                ledger.close()
                ev_store.close()

    # ------------------------------------------------------------------
    # 5. 4-Tier 24-Skill Discovery, Isolation, Jail & Hermes CoW Lifecycle (F19, F20)
    # ------------------------------------------------------------------

    @unittest.skipUnless(_has_host_skills(), "Requires host custom and builtin skills on disk")
    def test_4_tier_24_skill_discovery_aliases_jail_and_corrupt_extra_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            corrupt_root = tdp / "corrupt_extra"
            bad_skill = corrupt_root / "broken_skill"
            bad_skill.mkdir(parents=True)
            (bad_skill / "SKILL.md").write_bytes(
                b"---\nname: [unclosed_frontmatter\n\xff\xfe\x00"
            )
            ev_store = EvidenceStore(tdp / "ev.db")
            runner = ProcessIsolatedToolRunner(evidence_store=ev_store)
            try:
                reg = ChimeraSkillAndToolRegistry(
                    tdp / "managed",
                    runner,
                    ev_store,
                    extra_skill_roots=[corrupt_root],
                )
                summary = reg.get_catalog_summary()
                self.assertGreaterEqual(summary["total_unique"], 24)
                self.assertGreaterEqual(summary["custom_rea_count"], 9)
                self.assertGreaterEqual(summary["builtin_count"], 15)
                self.assertTrue(summary["swarm_skills_present"])
                self.assertEqual(len(summary["isolated_errors"]), 1)

                # Alias pairs & sha256 parity
                for a, b in (
                    ("chimera", "chimera-core"),
                    ("native_swarm", "swarm"),
                    ("antigravity_guide", "antigravity-guide"),
                ):
                    sa = reg.get_skill(a)
                    sb = reg.get_skill(b)
                    self.assertEqual(sa.canonical_name, sb.canonical_name)
                    self.assertEqual(sa.sha256_digest, sb.sha256_digest)

                # Underscore & disable-slash-command flags
                self.assertFalse(reg.get_skill("swarm_monitor").slash_enabled)
                self.assertFalse(reg.get_skill("swarm_narrator").slash_enabled)
                self.assertFalse(reg.get_skill("swarm_pane").slash_enabled)
                self.assertTrue(reg.get_skill("generative_ui").slash_enabled)

                with self.assertRaises(SkillNotFoundError):
                    reg.get_skill("definitely_missing_skill_xyz")

                # Progressive disclosure & path jail
                loaded = reg.load_skill_markdown(
                    "reverse-engineer-anything",
                    reference="references/android-applications.md",
                )
                self.assertGreater(len(loaded["markdown_body"]), 1000)
                self.assertGreater(len(loaded["reference_content"]), 200)

                with self.assertRaises(PathJailViolationError):
                    reg.load_skill_markdown(
                        "reverse-engineer-anything", reference="../../AGENTS.md"
                    )
                with self.assertRaises(PathJailViolationError):
                    reg.load_skill_markdown(
                        "reverse-engineer-anything",
                        reference=str(pathlib.Path.home() / "AGENTS.md"),
                    )

                # Script execution & scriptless/traversal rejection
                with self.assertRaises(SkillRegistryError):
                    reg.execute_skill_script("chimera-core")
                with self.assertRaises(PathJailViolationError):
                    reg.execute_skill_script("dag-workboard", "../../AGENTS.md")

                exec_res = reg.execute_skill_script(
                    "dag-workboard",
                    script_name="dag_workboard_engine.py",
                    script_args=["--help"],
                )
                self.assertEqual(exec_res["exit_code"], 0)
                self.assertRegex(exec_res["evidence_id"] or "", EVIDENCE_ID_RE)
            finally:
                ev_store.close()

    def test_hermes_cow_skill_and_tool_lifecycle_and_frozen_prefix_invariance(self) -> None:
        has_checksum = BUILTIN_CHECKSUM_FILE.is_file()
        checksum_before = (
            BUILTIN_CHECKSUM_FILE.read_text(encoding="utf-8").strip()
            if has_checksum
            else ""
        )
        if has_checksum:
            self.assertRegex(checksum_before, r"^builtin:[a-f0-9]{64}$")
        prefix_before = FrozenPrefixBuilder()
        sha_before = prefix_before.sha256

        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            ev_store = EvidenceStore(tdp / "ev.db")
            runner = ProcessIsolatedToolRunner(evidence_store=ev_store)
            try:
                # Host-root mutation protection
                bad_reg = ChimeraSkillAndToolRegistry(
                    DEFAULT_BUILTIN_SKILL_ROOT.parent, runner, ev_store
                )
                with self.assertRaises(HostRootMutationError):
                    bad_reg.create_skill("evil_probe", body="should fail")
                with self.assertRaises(HostRootMutationError):
                    bad_reg.register_tool("evil_tool", handler_code="print(1)")

                reg = ChimeraSkillAndToolRegistry(tdp / "managed", runner, ev_store)

                # Slug & AST guards
                with self.assertRaises(SkillRegistryError):
                    reg.create_skill("../escape_slug", body="nope")
                with self.assertRaises(SkillRegistryError):
                    reg.create_skill(
                        "bad_ast_skill",
                        body="desc",
                        script_name="broken.py",
                        script_code="def oops(:\n",
                    )

                # CoW clone + edit of builtin via dir_name alias, preserving canonical_name
                edited_swarm = reg.edit_skill(
                    "native_swarm",
                    body="# Custom CoW Swarm Override\nUse local swarm protocol.",
                )
                self.assertEqual(edited_swarm.canonical_name, "swarm")
                self.assertEqual(edited_swarm.source_tier, "managed")
                self.assertEqual(edited_swarm.origin_tier, "builtin")
                self.assertTrue(edited_swarm.cow_cloned)

                reload_rep = reg.reload(frozen_prefix=prefix_before)
                self.assertTrue(reload_rep["prefix_invariant"])
                self.assertEqual(reload_rep["prefix_sha256"], sha_before)
                self.assertIn("swarm", reload_rep["dynamic_suffix"])

                reloaded_swarm = reg.load_skill_markdown("swarm")
                self.assertIn("Custom CoW Swarm Override", reloaded_swarm["markdown_body"])
                self.assertGreaterEqual(reg.get_catalog_summary()["builtin_count"], 15)

                # Skill create -> rollback unavailable on v1 -> edit v2 -> exec -> rollback -> tombstone
                reg.create_skill(
                    "s_only_v1",
                    description="Initial skill",
                    body="v1 body",
                    script_name="helper.py",
                    script_code="print('HELPER_REV_1')\n",
                )
                with self.assertRaises(RollbackUnavailableError):
                    reg.rollback_entry("skill", "s_only_v1")
                with self.assertRaises(RollbackUnavailableError):
                    reg.rollback_entry("skill", "permissioned-github")

                # Syntax error on edit must NOT corrupt v1
                with self.assertRaises(SkillRegistryError):
                    reg.edit_skill(
                        "s_only_v1",
                        script_name="helper.py",
                        script_code="def broken(:\n",
                    )
                r1 = reg.execute_skill_script("s_only_v1", "helper.py")
                self.assertIn("HELPER_REV_1", r1["stdout"])

                reg.edit_skill(
                    "s_only_v1",
                    script_name="helper.py",
                    script_code="print('HELPER_REV_2')\n",
                )
                r2 = reg.execute_skill_script("s_only_v1", "helper.py")
                self.assertIn("HELPER_REV_2", r2["stdout"])
                self.assertNotEqual(r1["evidence_id"], r2["evidence_id"])
                self.assertIn("HELPER_REV_2", ev_store.get_evidence(r2["evidence_id"]).payload_text)

                rb = reg.rollback_entry("skill", "s_only_v1")
                self.assertTrue(rb["rolled_back"])
                r_back = reg.execute_skill_script("s_only_v1", "helper.py")
                self.assertIn("HELPER_REV_1", r_back["stdout"])

                tb = reg.tombstone_entry("skill", "s_only_v1", reason="deprecated")
                self.assertTrue(tb["tombstoned"])
                with self.assertRaises(TombstonedEntryError):
                    reg.execute_skill_script("s_only_v1", "helper.py")

                # Dynamic Managed Tools: register (with AST guard), simultaneous stdin/argv/env args, edit, rollback, tombstone
                with self.assertRaises(SkillRegistryError):
                    reg.register_tool("bad_tool", handler_code="def broken(:\n")

                handler_v1 = (
                    "import json, os, sys\n"
                    "argv_arg = json.loads(sys.argv[1])\n"
                    "env_arg = json.loads(os.environ['CHIMERA_TOOL_ARGS'])\n"
                    "stdin_arg = json.loads(sys.stdin.read())\n"
                    "assert argv_arg == env_arg == stdin_arg\n"
                    "print(json.dumps({'v': 1, 'x': argv_arg['x']}))\n"
                )
                t_v1 = reg.register_tool(
                    "triple_channel_tool",
                    description="Verifies 3-channel JSON arg delivery",
                    parameters={
                        "type": "object",
                        "properties": {"x": {"type": "integer", "minimum": 1}},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                    handler_code=handler_v1,
                )
                self.assertEqual(t_v1.status, "ACTIVE")
                tr1 = reg.execute_managed_tool("triple_channel_tool", {"x": 42})
                self.assertTrue(tr1.success)
                self.assertEqual(json.loads(tr1.stdout), {"v": 1, "x": 42})
                self.assertEqual(tr1.provenance, ProvenanceLevel.UNTRUSTED_TAINTED)
                self.assertRegex(tr1.evidence_id or "", EVIDENCE_ID_RE)

                with self.assertRaises(GateRejectedError):
                    reg.execute_managed_tool("triple_channel_tool", {"x": 0})

                reg.edit_tool(
                    "triple_channel_tool",
                    handler_code="import json, sys; print(json.dumps({'v': 2, 'x': json.loads(sys.argv[1])['x']}))\n",
                )
                tr2 = reg.execute_managed_tool("triple_channel_tool", {"x": 99})
                self.assertEqual(json.loads(tr2.stdout), {"v": 2, "x": 99})

                reg.rollback_entry("tool", "triple_channel_tool")
                tr_back = reg.execute_managed_tool("triple_channel_tool", {"x": 7})
                self.assertEqual(json.loads(tr_back.stdout), {"v": 1, "x": 7})

                reg.tombstone_entry("tool", "triple_channel_tool", reason="retired")
                with self.assertRaises(TombstonedEntryError):
                    reg.execute_managed_tool("triple_channel_tool", {"x": 7})

                with self.assertRaises(ToolNotFoundError):
                    reg.get_managed_tool("nonexistent_tool_xyz")

                # Verify frozen prefix & builtin checksum never drifted
                self.assertEqual(FrozenPrefixBuilder().sha256, sha_before)
                if has_checksum:
                    self.assertEqual(
                        BUILTIN_CHECKSUM_FILE.read_text(encoding="utf-8").strip(),
                        checksum_before,
                    )
            finally:
                ev_store.close()

    @unittest.skipUnless(
        _has_255_rea_schemas() and bool(shutil.which("rea")),
        "Requires 255 host REA MCP schemas and live rea CLI",
    )
    def test_adversarial_edge_cases_stdio_list_tools_schema_bounds_and_symlink_jail(self) -> None:
        # 1. Draft 2020-12 schema enforcement via MCPRouter on act_on_build_computer
        gate = QualityGateController()
        runner = ProcessIsolatedToolRunner(gate_controller=gate)
        router = MCPRouter(runner=runner, gate_controller=gate)
        count = router.register_rea_schemas(DEFAULT_REA_MCP_DIR)
        self.assertEqual(count, 255)

        for bad_args in (
            {
                "computer_id": "11111111-1111-1111-1111-111111111111",
                "action": "scroll",
                "amount": 0,
            },
            {
                "computer_id": "11111111-1111-1111-1111-111111111111",
                "action": "press_keys",
                "keys": [],
            },
            {
                "computer_id": "11111111-1111-1111-1111-111111111111",
                "action": "scroll",
                "direction": "diagonal",
            },
        ):
            with self.assertRaises(GateRejectedError):
                router.dispatch("act_on_build_computer", bad_args)

        # 2. Live StdioMCPClient list_tools() returns 255 tools & StdioTransport close hygiene
        with StdioMCPClient() as client:
            live_tools = client.list_tools(timeout=30.0)
            self.assertEqual(len(live_tools), 255)
            tr = StdioTransport(client=client)
            res = tr.call_tool(
                "inspect_binary_hardening",
                {"path": os.path.realpath(sys.executable)},
            )
            self.assertTrue(res.success)
            self.assertEqual(res.provenance, ProvenanceLevel.UNTRUSTED_TAINTED)
            tr.close()

        # 3. Symlink escape inside a skill's references/ and tombstone + reload persistence
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            outside = tdp / "secret.txt"
            outside.write_text("SECRET_OUTSIDE", encoding="utf-8")

            ev_store = EvidenceStore(tdp / "ev.db")
            runner2 = ProcessIsolatedToolRunner(evidence_store=ev_store)
            try:
                reg = ChimeraSkillAndToolRegistry(tdp / "managed", runner2, ev_store)
                rec = reg.create_skill(
                    "jailed_skill",
                    description="Skill with symlink escape probe",
                    body="body",
                    script_name="run.py",
                    script_code="print('OK_RUN')\n",
                )
                refs_dir = rec.skill_dir / "references"
                refs_dir.mkdir(parents=True, exist_ok=True)
                (refs_dir / "escape.md").symlink_to(outside)

                with self.assertRaises(PathJailViolationError):
                    reg.load_skill_markdown("jailed_skill", reference="references/escape.md")

                reg.tombstone_entry("skill", "jailed_skill", reason="archived")
                reg.reload()
                with self.assertRaises(TombstonedEntryError):
                    reg.execute_skill_script("jailed_skill", "run.py")
            finally:
                ev_store.close()

    # ------------------------------------------------------------------
    # 6. Iteration 2 Remediation Regression Tests (Fixes 1-8)
    # ------------------------------------------------------------------

    def test_hermes_interceptor_contractions_adverbs_nl_noun_phrases_and_negations(self) -> None:
        hook = HermesToolEnforcementInterceptor()

        must_reject = (
            "I'll analyze the binary right away.",
            "I'll quickly inspect the binary.",
            "We'll inspect the ELF headers.",
            "We will inspect the ELF headers.",
            "Let's inspect the binary now.",
            "I am currently inspecting the binary.",
            "I'm currently inspecting the binary.",
            "We are inspecting the binary.",
            "Ik ga eerst de binaire code bekijken.",
            "Ik ga het bestand nu bekijken.",
            "Ik zal de code meteen analyseren.",
            "I will not inspect foo. I will inspect bar.",
        )
        for text in must_reject:
            ev = hook.evaluate_turn(text, [])
            self.assertTrue(ev["rejected"], msg=f"Expected rejection for: {text!r}")
            self.assertFalse(ev["passed"], msg=f"Expected passed=False for: {text!r}")

        must_allow = (
            "I'm not even going to inspect the file.",
            "Do not say I will inspect the file.",
            "I won't inspect the file.",
            "Ik ga het bestand niet inspecteren.",
            "Ik zal nooit het bestand analyseren.",
        )
        for text in must_allow:
            ev = hook.evaluate_turn(text, [])
            self.assertFalse(
                ev["rejected"],
                msg=f"Unexpected rejection for {text!r}: {ev['matched_phrases']}",
            )
            self.assertTrue(ev["passed"], msg=f"Expected passed=True for: {text!r}")

    def test_stdio_mcp_client_timeout_reaps_zombie_and_supports_post_timeout_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            pid_log = tdp / "pids.log"
            mode_flag = tdp / "hang_init.flag"
            mode_flag.write_text("1", encoding="utf-8")

            mock_server = tdp / "mock_mcp_server.py"
            mock_server.write_text(
                (
                    "import json, os, pathlib, sys, time\n"
                    f"pid_log = pathlib.Path({str(pid_log)!r})\n"
                    "with pid_log.open('a', encoding='utf-8') as fh:\n"
                    "    fh.write(f'{os.getpid()}\\n')\n"
                    f"hang_flag = pathlib.Path({str(mode_flag)!r})\n"
                    "for line in sys.stdin:\n"
                    "    line = line.strip()\n"
                    "    if not line:\n"
                    "        continue\n"
                    "    req = json.loads(line)\n"
                    "    rid = req.get('id')\n"
                    "    method = req.get('method')\n"
                    "    if method == 'initialize':\n"
                    "        if hang_flag.exists():\n"
                    "            hang_flag.unlink()\n"
                    "            time.sleep(30)\n"
                    "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'mock', 'version': '1.0'}}}\n"
                    "        sys.stdout.write(json.dumps(resp) + '\\n')\n"
                    "        sys.stdout.flush()\n"
                    "    elif method == 'tools/call':\n"
                    "        arg_mode = (req.get('params') or {}).get('arguments', {}).get('mode')\n"
                    "        if arg_mode == 'sleep':\n"
                    "            time.sleep(30)\n"
                    "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True, 'mode': arg_mode}}\n"
                    "        sys.stdout.write(json.dumps(resp) + '\\n')\n"
                    "        sys.stdout.flush()\n"
                ),
                encoding="utf-8",
            )

            client = StdioMCPClient(command=[sys.executable, str(mock_server)], default_timeout_sec=2.0)
            try:
                # 1. Timeout during initialize() -> kills & reaps child, resets state
                with self.assertRaises(MCPTransportError):
                    client.call_tool("probe", {"mode": "fast"}, timeout=0.25)

                pids_after_init_to = [
                    int(p) for p in pid_log.read_text(encoding="utf-8").splitlines() if p.strip()
                ]
                self.assertEqual(len(pids_after_init_to), 1)
                _assert_pid_reaped(self, pids_after_init_to[0])
                self.assertIsNone(client._proc)
                self.assertFalse(client._initialized)

                # 2. Reuse same client -> fresh spawn succeeds
                ok_res = client.call_tool("probe", {"mode": "fast"}, timeout=2.0)
                self.assertEqual(ok_res, {"ok": True, "mode": "fast"})

                # 3. Timeout during tools/call -> kills & reaps child, resets state
                with self.assertRaises(MCPTransportError):
                    client.call_tool("probe", {"mode": "sleep"}, timeout=0.25)

                pids_after_call_to = [
                    int(p) for p in pid_log.read_text(encoding="utf-8").splitlines() if p.strip()
                ]
                self.assertEqual(len(pids_after_call_to), 2)
                _assert_pid_reaped(self, pids_after_call_to[1])

                # 4. Reuse same client a third time -> succeeds cleanly
                ok_res_2 = client.call_tool("probe", {"mode": "recovered"}, timeout=2.0)
                self.assertEqual(ok_res_2, {"ok": True, "mode": "recovered"})
            finally:
                client.close()

    def test_execute_command_raw_handles_secondary_wait_timeout_expired(self) -> None:
        runner = ProcessIsolatedToolRunner(max_workers=1, max_pending=0)
        real_popen = subprocess.Popen

        class _WaitTimeoutPopenProxy:
            def __init__(self, proc: subprocess.Popen[bytes]) -> None:
                self._proc = proc
                self._wait_calls = 0

            def __getattr__(self, name: str) -> Any:
                return getattr(self._proc, name)

            def communicate(self, *args: Any, **kwargs: Any) -> tuple[bytes, bytes]:
                return self._proc.communicate(*args, **kwargs)

            def wait(self, timeout: float | None = None) -> int:
                self._wait_calls += 1
                if self._wait_calls == 1:
                    raise subprocess.TimeoutExpired(self._proc.args, timeout or 2.0)
                return self._proc.wait(timeout=timeout)

        def _wrapped_popen(*args: Any, **kwargs: Any) -> Any:
            return _WaitTimeoutPopenProxy(real_popen(*args, **kwargs))

        with mock.patch("chimera.layer5_tools.subprocess.Popen", side_effect=_wrapped_popen):
            res = runner.execute_command(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                timeout=0.15,
                tool_name="secondary_wait_timeout",
            )
        self.assertFalse(res.success)
        self.assertTrue(res.timed_out)
        self.assertIsNotNone(res.killed_pgid)

    def test_skills_registry_remediation_split_store_reload_guard_tombstone_timeout_jail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            ev_store = EvidenceStore(tdp / "ev.db")
            runner_no_store = ProcessIsolatedToolRunner(evidence_store=None)
            try:
                # Fix 1: reload() refuses protected host/builtin roots without writing registry_state.json
                prot_root = tdp / "protected_builtin"
                (prot_root / "sample_skill").mkdir(parents=True)
                (prot_root / "sample_skill" / "SKILL.md").write_text(
                    "---\nname: prot_sample\ndescription: protected\n---\nbody\n",
                    encoding="utf-8",
                )
                bad_reg = ChimeraSkillAndToolRegistry(
                    prot_root, runner_no_store, ev_store, builtin_skill_root=prot_root
                )
                with self.assertRaises(HostRootMutationError):
                    bad_reg.reload()
                self.assertFalse((prot_root / "registry_state.json").exists())

                bad_live_reg = ChimeraSkillAndToolRegistry(
                    DEFAULT_BUILTIN_SKILL_ROOT.parent, runner_no_store, ev_store
                )
                with self.assertRaises(HostRootMutationError):
                    bad_live_reg.reload()
                self.assertFalse(
                    (DEFAULT_BUILTIN_SKILL_ROOT.parent / "registry_state.json").exists()
                )

                # Fix 2: Split EvidenceStore (runner.evidence_store is None) with empty, stderr-only, and >16KB stdout
                reg = ChimeraSkillAndToolRegistry(tdp / "managed", runner_no_store, ev_store)
                reg.create_skill(
                    "empty_skill",
                    description="empty",
                    body="body",
                    script_name="empty.py",
                    script_code="pass\n",
                )
                reg.create_skill(
                    "stderr_skill",
                    description="stderr",
                    body="body",
                    script_name="err.py",
                    script_code="import sys; sys.stderr.write('SKILL_STDERR_ONLY\\n')\n",
                )
                reg.create_skill(
                    "big_skill",
                    description="big",
                    body="body",
                    script_name="big.py",
                    script_code="import sys; sys.stdout.write('X' * 25001)\n",
                )
                reg.register_tool(
                    "empty_tool",
                    handler_code="pass\n",
                )
                reg.register_tool(
                    "stderr_tool",
                    handler_code="import sys; sys.stderr.write('TOOL_STDERR_ONLY\\n')\n",
                )
                reg.register_tool(
                    "big_tool",
                    handler_code="import sys; sys.stdout.write('Y' * 25001)\n",
                )

                # Empty skill followed by empty tool must NOT raise ValueError on ev_e3b0c442...
                r_es = reg.execute_skill_script("empty_skill", "empty.py")
                r_et = reg.execute_managed_tool("empty_tool", {})
                self.assertEqual(r_es["evidence_id"], r_et.evidence_id)

                # Stderr-only skill & tool must mint hash of stderr, not ev_e3b0c442...
                r_ss = reg.execute_skill_script("stderr_skill", "err.py")
                ev_ss = ev_store.get_evidence(r_ss["evidence_id"])
                self.assertIsNotNone(ev_ss)
                assert ev_ss is not None
                self.assertEqual(ev_ss.payload_text, "SKILL_STDERR_ONLY\n")
                self.assertEqual(
                    hashlib.sha256(ev_ss.payload_text.encode("utf-8")).hexdigest(),
                    r_ss["evidence_id"][3:],
                )

                r_st = reg.execute_managed_tool("stderr_tool", {})
                ev_st = ev_store.get_evidence(r_st.evidence_id or "")
                self.assertIsNotNone(ev_st)
                assert ev_st is not None
                self.assertEqual(ev_st.payload_text, "TOOL_STDERR_ONLY\n")
                self.assertEqual(
                    hashlib.sha256(ev_st.payload_text.encode("utf-8")).hexdigest(),
                    (r_st.evidence_id or "")[3:],
                )

                # >16KB stdout must store FULL 25001 bytes in EvidenceStore
                r_bs = reg.execute_skill_script("big_skill", "big.py")
                self.assertTrue(r_bs["truncated"])
                ev_bs = ev_store.get_evidence(r_bs["evidence_id"])
                self.assertIsNotNone(ev_bs)
                assert ev_bs is not None
                self.assertEqual(ev_bs.byte_length, 25001)
                self.assertEqual(
                    hashlib.sha256(ev_bs.payload_text.encode("utf-8")).hexdigest(),
                    r_bs["evidence_id"][3:],
                )

                r_bt = reg.execute_managed_tool("big_tool", {})
                self.assertTrue(r_bt.truncated)
                ev_bt = ev_store.get_evidence(r_bt.evidence_id or "")
                self.assertIsNotNone(ev_bt)
                assert ev_bt is not None
                self.assertEqual(ev_bt.byte_length, 25001)
                self.assertEqual(
                    hashlib.sha256(ev_bt.payload_text.encode("utf-8")).hexdigest(),
                    (r_bt.evidence_id or "")[3:],
                )

                # Fix 3: edit_skill() revives tombstoned skill (parity with edit_tool())
                reg.tombstone_entry("skill", "empty_skill", reason="temp_off")
                with self.assertRaises(TombstonedEntryError):
                    reg.execute_skill_script("empty_skill", "empty.py")
                revived = reg.edit_skill(
                    "empty_skill",
                    script_name="empty.py",
                    script_code="print('REVIVED_SKILL')\n",
                )
                self.assertEqual(revived.status, "ACTIVE")
                rev_res = reg.execute_skill_script("empty_skill", "empty.py")
                self.assertIn("REVIVED_SKILL", rev_res["stdout"])

                # Fix 4: timeout_sec validation rejects bool, nan, inf, -inf, <= 0 in register_tool & edit_tool
                for bad_timeout in (
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                    0.0,
                    -5.0,
                    True,
                    False,
                ):
                    with self.assertRaises(SkillRegistryError):
                        reg.register_tool(
                            "bad_timeout_tool",
                            handler_code="print(1)\n",
                            timeout_sec=bad_timeout,  # type: ignore[arg-type]
                        )
                    with self.assertRaises(SkillRegistryError):
                        reg.edit_tool(
                            "empty_tool",
                            timeout_sec=bad_timeout,  # type: ignore[arg-type]
                        )

                # Fix 5: register_or_update_tool strips name & _discover_all jails tampered tool.json handler_rel
                reg.register_or_update_tool(
                    " empty_tool ",
                    handler_code="print('STRIPPED_UPDATE')\n",
                )
                self.assertIn(
                    "STRIPPED_UPDATE",
                    reg.execute_managed_tool("empty_tool", {}).stdout,
                )

                evil_outside = tdp / "outside_handler.py"
                evil_outside.write_text("print('ESCAPED')\n", encoding="utf-8")
                tampered_dir = tdp / "managed" / "tools" / "tampered_tool"
                tampered_dir.mkdir(parents=True)
                (tampered_dir / "tool.json").write_text(
                    json.dumps(
                        {
                            "name": "tampered_tool",
                            "handler": "../../outside_handler.py",
                            "interpreter": "python3",
                        }
                    ),
                    encoding="utf-8",
                )
                reg.reload()
                with self.assertRaises(ToolNotFoundError):
                    reg.get_managed_tool("tampered_tool")
                self.assertTrue(
                    any("tampered_tool" in err.get("path", "") for err in reg.isolated_errors)
                )
            finally:
                ev_store.close()


if __name__ == "__main__":
    unittest.main()
