"""Unit and integration tests for Milestone M1: Cross-Platform Portability, Auth & Providers."""

from __future__ import annotations

from contextlib import redirect_stdout
import http.client
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chimera.agent_loop import _is_protected_host_path
from chimera.cli import main as cli_main
from chimera.layer2_context import (
    FrozenPrefixBuilder,
    resolve_default_rea_mcp_dir,
    resolve_default_skill_roots,
    resolve_default_soul_path,
)
from chimera.layer4_verification import EvidenceStore
from chimera.layer5_tools import (
    MCPRouter,
    ProcessIsolatedToolRunner,
    REABridgeError,
    REAToolBridge,
    load_rea_mcp_schemas,
    resolve_rea_bin,
    resolve_rea_mcp_command,
)
from chimera.persona import load_exported_soul
from chimera.runtime import ChimeraHarness
from chimera.scheduler import DaemonRunner
from chimera.skills_registry import (
    ChimeraSkillAndToolRegistry,
    HostRootMutationError,
    resolve_protected_host_roots,
)
from chimera.web_server import (
    ChimeraWebServer,
    ChimeraWebSession,
    _is_loopback_bind_host,
)


def _http_req(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, object] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        hdrs = dict(headers or {})
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
            hdrs["Content-Length"] = str(len(raw_body))
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, data
    finally:
        conn.close()


class TestM1CrossPlatformPortability(unittest.TestCase):
    """Verify dynamic env/HOME resolution, asset packaging, and non-Termux caps."""

    def test_soul_skill_rea_resolvers_honor_env_cwd_and_home(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td).resolve()
            fake_home = tdp / "home"
            fake_cwd = tdp / "work"
            fake_home.mkdir()
            fake_cwd.mkdir()

            # 1. ~/.hermes/SOUL.md fallback when AGENTS.md absent
            hermes_soul = fake_home / ".hermes" / "SOUL.md"
            hermes_soul.parent.mkdir(parents=True)
            hermes_soul.write_text("# Hermes Soul\nBe precise.\n", encoding="utf-8")

            with patch.dict(os.environ, {"HOME": str(fake_home)}, clear=False):
                os.environ.pop("CHIMERA_SOUL_PATH", None)
                orig_cwd = Path.cwd()
                try:
                    os.chdir(fake_cwd)
                    self.assertEqual(resolve_default_soul_path(), hermes_soul)

                    # 2. ~/AGENTS.md overrides ~/.hermes/SOUL.md
                    home_agents = fake_home / "AGENTS.md"
                    home_agents.write_text("# Home Agents\n", encoding="utf-8")
                    self.assertEqual(resolve_default_soul_path(), home_agents)

                    # 3. <cwd>/AGENTS.md overrides ~/AGENTS.md
                    cwd_agents = fake_cwd / "AGENTS.md"
                    cwd_agents.write_text("# CWD Agents\n", encoding="utf-8")
                    self.assertEqual(resolve_default_soul_path(), cwd_agents)

                    # 4. CHIMERA_SOUL_PATH overrides everything
                    custom_soul = tdp / "custom_soul.md"
                    custom_soul.write_text("# Custom Soul\nOverride text.\n", encoding="utf-8")
                    with patch.dict(os.environ, {"CHIMERA_SOUL_PATH": str(custom_soul)}):
                        self.assertEqual(resolve_default_soul_path(), custom_soul)
                        prefix = FrozenPrefixBuilder()
                        self.assertIn("Override text.", prefix.content)
                        exported = load_exported_soul()
                        self.assertTrue(exported["agents_md_loaded"])
                        self.assertIn("Override text.", exported["agents_md_text"])

                    # Explicit soul_path=None still disables reading soul file
                    prefix_none = FrozenPrefixBuilder(soul_path=None, rea_mcp_dir=None, skill_roots=[])
                    self.assertNotIn("Override text.", prefix_none.content)
                finally:
                    os.chdir(orig_cwd)

            # 5. CHIMERA_SKILL_ROOTS & CHIMERA_REA_MCP_DIR & CHIMERA_REA_BIN
            s1 = tdp / "skills_a"
            s2 = tdp / "skills_b"
            s1.mkdir()
            s2.mkdir()
            rea_dir = tdp / "rea_mcp"
            with patch.dict(
                os.environ,
                {
                    "HOME": str(fake_home),
                    "CHIMERA_SKILL_ROOTS": f"{s1}{os.pathsep}{s2}",
                    "CHIMERA_REA_MCP_DIR": str(rea_dir),
                    "CHIMERA_REA_BIN": "/opt/custom/bin/rea",
                },
            ):
                self.assertEqual(resolve_default_skill_roots(), (s1, s2))
                self.assertEqual(resolve_default_rea_mcp_dir(), rea_dir)
                self.assertEqual(resolve_rea_bin(), "/opt/custom/bin/rea")
                self.assertIn("/opt/custom/bin/rea", resolve_rea_mcp_command())
                self.assertIn(fake_home / ".hermes" / "skills", resolve_protected_host_roots())
                self.assertTrue(
                    _is_protected_host_path(fake_home / ".agents" / "skills" / "evil.txt")
                )
                self.assertTrue(
                    _is_protected_host_path(fake_home / ".hermes" / "skills" / "evil.txt")
                )

    def test_graceful_rea_bridge_fallback_when_schemas_absent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td).resolve()
            missing_dir = tdp / "no_rea_mcp_dir"
            self.assertEqual(load_rea_mcp_schemas(missing_dir), {})
            with self.assertRaises(FileNotFoundError):
                load_rea_mcp_schemas(missing_dir, strict=True)

            ev_store = EvidenceStore(tdp / "ev.db")
            runner = ProcessIsolatedToolRunner(evidence_store=ev_store)
            try:
                router = MCPRouter(runner=runner, evidence_store=ev_store)
                self.assertEqual(router.register_rea_schemas(missing_dir), 0)

                # Fake standalone rea CLI script to verify invocation without MCP schema files
                fake_rea = tdp / "fake_rea"
                target_bin = tdp / "sample.elf"
                target_bin.write_bytes(b"\x7fELF" + b"\x00" * 60)
                fake_rea.write_text(
                    f"#!{sys.executable}\n"
                    "import json, sys\n"
                    "op = sys.argv[1]\n"
                    "path = sys.argv[2]\n"
                    "print(json.dumps({\n"
                    "  'evidence_id': 'ev_' + 'a' * 64,\n"
                    "  'subject': {'name': 'sample.elf', 'digest': {'sha256': 'b' * 64}, 'local_path': path, 'format': 'elf', 'architecture': 'x86_64'},\n"
                    "  'provider': {'id': 'rea-cli', 'name': 'REA CLI', 'version': '6.10.1'},\n"
                    "  'analysis_profile': None,\n"
                    "  'predicate_type': 'rea.analysis',\n"
                    "  'operation': op.replace('-', '_'),\n"
                    "  'parameters': {'path': path},\n"
                    "  'raw_result': None,\n"
                    "  'normalized_result': {'pie': True, 'nx': True},\n"
                    "  'confidence': 'observed',\n"
                    "  'authority': 'shipped-artifact',\n"
                    "  'environment': None,\n"
                    "  'limitations': [],\n"
                    "  'relationship_coverage': None,\n"
                    "  'locations': [],\n"
                    "  'evidence_links': [],\n"
                    "  'caller_input_path': path,\n"
                    "}))\n",
                    encoding="utf-8",
                )
                fake_rea.chmod(fake_rea.stat().st_mode | stat.S_IXUSR)

                with patch.dict(
                    os.environ,
                    {
                        "CHIMERA_REA_MCP_DIR": str(missing_dir),
                        "CHIMERA_REA_BIN": str(fake_rea),
                    },
                ):
                    with REAToolBridge(runner, ev_store) as bridge:
                        self.assertFalse(bridge.schemas_available)
                        self.assertEqual(bridge.list_tools(), [])
                        res = bridge.invoke(
                            "inspect-binary-hardening",
                            {"path": str(target_bin)},
                        )
                        self.assertTrue(res.success)
                        self.assertEqual(res.structured_data["transport_used"], "cli")
                        with self.assertRaises(REABridgeError):
                            bridge.invoke("nonexistent_operation", {"path": str(target_bin)})

                    # Full ChimeraHarness works on Linux without ~/.gemini/antigravity-cli/mcp/rea
                    with ChimeraHarness(tdp / "state", tdp / "managed") as harness:
                        self.assertFalse(harness.rea_bridge.schemas_available)
                        h_res = harness.run(
                            "Audit binary hardening",
                            target_binary=str(target_bin),
                            mode="solo",
                        )
                        self.assertEqual(h_res["status"], "verified")
            finally:
                ev_store.close()

    def test_cross_platform_caps_in_web_session_daemon_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td).resolve()
            # Termux mode enforces 1..4 workers and <=250 MB RSS
            with self.assertRaises(ValueError):
                ChimeraWebSession(tdp / "s1", max_workers=5, is_termux=True)
            with self.assertRaises(ValueError):
                ChimeraWebSession(tdp / "s2", max_rss_mb=251.0, is_termux=True)

            # Non-Termux Linux mode permits higher caps cleanly
            with patch("chimera.web_server.is_termux_environment", return_value=False):
                srv = ChimeraWebServer(
                    tdp / "s_linux",
                    host="127.0.0.1",
                    port=0,
                    max_workers=8,
                    max_rss_mb=512.0,
                )
                try:
                    srv.start()
                    st, _, raw = _http_req("127.0.0.1", srv.port, "GET", "/api/health")
                    self.assertEqual(st, 200)
                    health = json.loads(raw.decode("utf-8"))
                    self.assertEqual(health["max_workers"], 8)
                    self.assertEqual(health["max_rss_mb"], 512.0)
                finally:
                    srv.close()

            with patch("chimera.scheduler.is_termux_environment", return_value=False):
                dr = DaemonRunner(
                    tdp / "d_linux",
                    max_workers=8,
                    max_rss_mb=512.0,
                )
                self.assertFalse(dr.is_termux)
                self.assertEqual(dr.max_workers, 8)
                self.assertEqual(dr.max_rss_mb, 512.0)

    def test_pyproject_package_data_includes_grokbot_assets(self) -> None:
        data = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        pkg_data = data.get("tool", {}).get("setuptools", {}).get("package-data", {})
        self.assertIn("chimera", pkg_data)
        self.assertIn("assets/*", pkg_data["chimera"])
        self.assertIn("assets/fonts/*", pkg_data["chimera"])
        self.assertTrue((PROJECT_ROOT / "chimera" / "assets" / "appicon_dark.svg").is_file())
        self.assertGreaterEqual(
            len(list((PROJECT_ROOT / "chimera" / "assets" / "fonts").glob("xvf_*.ttf"))),
            8,
        )


class TestM1WebAuthAndProviders(unittest.TestCase):
    """Verify CHIMERA_WEB_TOKEN auth, non-loopback bind guard, and venice/hermes web switching."""

    def test_loopback_host_classifier(self) -> None:
        for ok_host in ("127.0.0.1", "127.0.1.1", "::1", "[::1]", "localhost", "ip6-localhost"):
            self.assertTrue(_is_loopback_bind_host(ok_host), ok_host)
        for bad_host in ("0.0.0.0", "::", "[::]", "10.0.0.5", "192.168.1.10", "example.com", ""):
            self.assertFalse(_is_loopback_bind_host(bad_host), bad_host)

    def test_non_loopback_bind_guard_requires_token(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td).resolve()
            with patch.dict(os.environ, {"CHIMERA_WEB_TOKEN": "   "}, clear=False):
                with self.assertRaises(ValueError):
                    ChimeraWebServer(tdp / "st", host="0.0.0.0", port=0)

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(
                        ["--json", "--state-dir", str(tdp / "st_cli"), "serve", "--host", "0.0.0.0", "--port", "0"]
                    )
                self.assertEqual(rc, 2)
                err = json.loads(buf.getvalue())
                self.assertEqual(err["exit_code"], 2)
                self.assertIn("token", err["error"].lower())

            # Non-loopback host succeeds when CHIMERA_WEB_TOKEN is configured (tested via mocked HTTP bind if sandbox restricts 0.0.0.0)
            with patch.dict(os.environ, {"CHIMERA_WEB_TOKEN": "prod-secret-token-42"}):
                try:
                    srv = ChimeraWebServer(tdp / "st_ok", host="0.0.0.0", port=0)
                    srv.close()
                except PermissionError:
                    # Some restricted sandboxes forbid INADDR_ANY bind; verify constructor guard passed up to socket bind
                    pass

    def test_web_token_auth_all_routes_sse_and_health_secret_free(self) -> None:
        secret = "chimera-super-secret-token-9876"
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td).resolve()
            srv = ChimeraWebServer(
                tdp / "st_auth",
                host="127.0.0.1",
                port=0,
                auth_token=f"  {secret}  ",
            )
            try:
                srv.start()
                # Public routes return 200 without token and NEVER leak secret
                for pub_path in ("/", "/assets/appicon_dark.svg", "/api/health"):
                    st, hdrs, body = _http_req("127.0.0.1", srv.port, "GET", pub_path)
                    self.assertEqual(st, 200, pub_path)
                    self.assertNotIn(secret.encode("utf-8"), body)
                    self.assertNotIn(secret, json.dumps(hdrs))
                    if pub_path == "/api/health":
                        h = json.loads(body.decode("utf-8"))
                        self.assertTrue(h["auth_required"])

                # All protected GET/HEAD/POST routes reject missing, wrong, or query-only token (except /api/events)
                protected_gets = (
                    "/api/providers",
                    "/api/chat/history",
                    "/api/events",
                    "/api/events/history",
                    "/api/checklist",
                    "/api/artifacts",
                    "/api/evidence",
                    "/api/capabilities",
                    "/api/memory",
                    "/api/schedules",
                    "/api/instructions",
                    "/api/does-not-exist",
                )
                for p in protected_gets:
                    st_m, hdrs_m, body_m = _http_req("127.0.0.1", srv.port, "GET", p)
                    self.assertEqual(st_m, 401, p)
                    self.assertIn("bearer", hdrs_m.get("www-authenticate", "").lower())
                    self.assertNotIn(secret.encode("utf-8"), body_m)

                    st_w, _, _ = _http_req(
                        "127.0.0.1",
                        srv.port,
                        "GET",
                        p,
                        headers={"Authorization": "Bearer wrong-token"},
                    )
                    self.assertEqual(st_w, 401, p)

                    st_hd, _, body_hd = _http_req("127.0.0.1", srv.port, "HEAD", p)
                    self.assertEqual(st_hd, 401, p)
                    self.assertEqual(body_hd, b"")

                # ?token= must NOT work on non-SSE routes
                st_qt, _, _ = _http_req(
                    "127.0.0.1", srv.port, "GET", f"/api/providers?token={secret}"
                )
                self.assertEqual(st_qt, 401)

                for post_p, payload in (
                    ("/api/provider", {"provider": "venice"}),
                    ("/api/chat", {"prompt": "hi"}),
                    ("/api/chat/reset", {}),
                    ("/api/memory", {"key": "k", "value": "v"}),
                    ("/api/schedules", {"action": "create", "cron": "0 9 * * *", "prompt": "p"}),
                    ("/api/instructions", {"instructions": "x"}),
                    ("/api/unknown", {}),
                ):
                    st_p, _, _ = _http_req("127.0.0.1", srv.port, "POST", post_p, body=payload)
                    self.assertEqual(st_p, 401, post_p)

                # Valid Authorization: bearer (case-insensitive) & X-Chimera-Token succeed
                st_b, _, raw_p = _http_req(
                    "127.0.0.1",
                    srv.port,
                    "GET",
                    "/api/providers",
                    headers={"Authorization": f"bearer {secret}"},
                )
                self.assertEqual(st_b, 200)
                prov_data = json.loads(raw_p.decode("utf-8"))
                self.assertIn("venice", prov_data["supported_providers"])
                self.assertIn("hermes", prov_data["supported_providers"])

                st_x, _, _ = _http_req(
                    "127.0.0.1",
                    srv.port,
                    "GET",
                    "/api/memory",
                    headers={"X-Chimera-Token": secret},
                )
                self.assertEqual(st_x, 200)

                # ?token= succeeds ONLY on /api/events SSE
                st_sse, hdrs_sse, _ = _http_req(
                    "127.0.0.1",
                    srv.port,
                    "GET",
                    f"/api/events?once=1&token={secret}",
                )
                self.assertEqual(st_sse, 200)
                self.assertIn("text/event-stream", hdrs_sse.get("content-type", ""))

                # Switch provider to venice & hermes via authenticated POST /api/provider
                st_v, _, raw_v = _http_req(
                    "127.0.0.1",
                    srv.port,
                    "POST",
                    "/api/provider",
                    headers={"Authorization": f"Bearer {secret}"},
                    body={"provider": "venice"},
                )
                self.assertEqual(st_v, 200)
                vd = json.loads(raw_v.decode("utf-8"))
                self.assertEqual(vd["active_provider"], "venice")
                self.assertEqual(vd["active_model"], "glm-5-3-flash-uncensored")
                self.assertEqual(vd["active_base_url"], "https://api.venice.ai/api/v1")

                st_hm, _, raw_hm = _http_req(
                    "127.0.0.1",
                    srv.port,
                    "POST",
                    "/api/provider",
                    headers={"X-Chimera-Token": secret},
                    body={"provider": "hermes"},
                )
                self.assertEqual(st_hm, 200)
                hd = json.loads(raw_hm.decode("utf-8"))
                self.assertEqual(hd["active_provider"], "hermes")
                self.assertEqual(hd["active_model"], "hermes-agent")
                self.assertEqual(hd["active_base_url"], "http://127.0.0.1:8642/v1")
            finally:
                srv.close()


if __name__ == "__main__":
    unittest.main()
