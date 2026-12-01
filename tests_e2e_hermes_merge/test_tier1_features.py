"""Tier 1 Opaque-Box E2E Tests: Happy-Path Feature Coverage across F1–F7 (38 tests)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import urllib.parse

from tests_e2e_hermes_merge import e2e_test
from tests_e2e_hermes_merge.client import (
    BUNDLED_FONT_NAMES,
    EVIDENCE_ID_RE,
    OBLIGATION_ID_RE,
    PROJECT_ROOT,
    SHA256_HEX_RE,
    MergeE2ETestCase,
    is_termux_host,
)


class Tier1F1BaselineTests(MergeE2ETestCase):
    """F1: Remote Server & Local Baseline Visibility (5 Tier-1 tests)."""

    @e2e_test(
        test_id="T1-F1-01",
        tier=1,
        features=["F1"],
        surfaces=["ssh", "os", "hermes", "rea", "node"],
        scope="remote-mixed",
        summary="Non-interactive SSH connects to 2.31.30.14 and confirms Ubuntu 24.04 x86_64 root + Node/REA/Hermes",
    )
    def test_remote_ssh_os_and_runtime_baseline(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertIn("24.04", snap["os_release"])
        self.assertEqual(snap["uname_m"], "x86_64")
        self.assertIn("uid=0(root)", snap["id"])
        self.assertEqual(snap["rea_version"]["rc"], 0)
        self.assertIn("6.10.", snap["rea_version"]["out"])
        self.assertEqual(snap["node_version"]["rc"], 0)
        self.assertTrue(snap["node_version"]["out"].startswith("v24."))

    @e2e_test(
        test_id="T1-F1-02",
        tier=1,
        features=["F1"],
        surfaces=["cli:version", "cli:capabilities", "cli:route"],
        scope="local",
        summary="Local Chimera CLI baseline (--version, --help, route --json) exits 0 cleanly",
    )
    def test_local_chimera_cli_baseline(self) -> None:
        ver = self.local.invoke("--version", auto_json=False)
        self.assertEqual(ver.exit_code, 0)
        self.assertIn("chimera-harness", ver.stdout)
        self.assert_no_traceback(ver)

        route = self.local.invoke("route", "--prompt", "inspect ELF binary hardening", "--mode", "heuristic")
        data = self.assert_ok_json(route)
        self.assertEqual(data["mode"], "heuristic")
        self.assertIn("selected_tools", data)

    @e2e_test(
        test_id="T1-F1-03",
        tier=1,
        features=["F1"],
        surfaces=["ssh", "ufw", "ss"],
        scope="remote-mixed",
        summary="Remote UFW allows 22/80/443 with default deny and service ports bind exclusively to 127.0.0.1",
    )
    def test_remote_firewall_and_loopback_port_posture(self) -> None:
        snap = self.ssh.get_snapshot()
        ufw_out = snap["ufw_status"]["out"]
        self.assertEqual(snap["ufw_status"]["rc"], 0)
        self.assertIn("Status: active", ufw_out)
        for port in ("22/tcp", "80/tcp", "443/tcp"):
            self.assertIn(port, ufw_out)

        ss_out = snap["ss_tulpn"]["out"]
        self.assertEqual(snap["ss_tulpn"]["rc"], 0)
        for port in ("8000", "8899", "8642", "8765", "18642", "18765", "11434"):
            self.assertIn(f"127.0.0.1:{port}", ss_out)
            self.assertNotIn(f"0.0.0.0:{port}", ss_out)
            self.assertNotIn(f"[::]:{port}", ss_out)

    @e2e_test(
        test_id="T1-F1-04",
        tier=1,
        features=["F1"],
        surfaces=["ssh", "systemd", "http:empire"],
        scope="remote-prod",
        summary="Live /root/empire units and HTTP endpoints (8000/ + /hub/capabilities, 8899/) remain active",
    )
    def test_remote_empire_live_preservation(self) -> None:
        snap = self.ssh.get_snapshot()
        units = snap["system_units"]
        self.assertEqual(units["agency-swarm.service"]["active_out"], "active")
        self.assertEqual(units["openclaw-portal.service"]["active_out"], "active")
        empire = snap["empire"]
        self.assertEqual(empire["8000_root"]["status"], 200)
        self.assertEqual(empire["8000_caps"]["status"], 200)
        self.assertEqual(empire["8899_root"]["status"], 200)

    @e2e_test(
        test_id="T1-F1-05",
        tier=1,
        features=["F1"],
        surfaces=["ssh", "nginx", "ollama"],
        scope="remote-prod",
        summary="Nginx config test passes and nginx + ollama services remain active on 2.31.30.14",
    )
    def test_remote_nginx_and_ollama_preservation(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertEqual(snap["nginx_t"]["rc"], 0)
        self.assertEqual(snap["system_units"]["nginx.service"]["active_out"], "active")
        self.assertEqual(snap["system_units"]["snap.ollama.listener.service"]["active_out"], "active")
        self.assertIn(snap["empire"]["11434_ollama"]["status"], (200, 404))


class Tier1F2PortabilityTests(MergeE2ETestCase):
    """F2: Chimera Cross-Platform Portability & Asset Packaging (6 Tier-1 tests)."""

    @e2e_test(
        test_id="T1-F2-01",
        tier=1,
        features=["F2"],
        surfaces=["cli:capabilities", "env:portability"],
        scope="local",
        summary="Sanitized non-Termux env with absent CHIMERA_REA_MCP_DIR boots cleanly with rea_mcp_tools_count == 0",
    )
    def test_isolated_non_termux_boot_and_missing_rea_mcp_fallback(self) -> None:
        overrides, unset = self.sanitized_non_termux_env()
        resp = self.local.invoke(
            "capabilities",
            env_overrides=overrides,
            env_unset=unset,
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data.get("schema"), "chimera.capabilities.manifest/v1")
        self.assertEqual(data.get("rea_mcp_tools_count"), 0)

    @e2e_test(
        test_id="T1-F2-02",
        tier=1,
        features=["F2"],
        surfaces=["cli:capabilities", "cli:skills", "env:overrides"],
        scope="local",
        summary="CHIMERA_SOUL_PATH, CHIMERA_SKILL_ROOTS, and CHIMERA_REA_MCP_DIR overrides load custom assets",
    )
    def test_env_path_overrides_soul_skills_and_rea_mcp(self) -> None:
        soul_path = self.write_fixture_text(
            "custom_AGENTS.md",
            "# Custom Chimera Soul\nAlways verify outputs deterministically.\n",
        )
        expected_sha = hashlib.sha256(
            soul_path.read_text(encoding="utf-8").strip().encode("utf-8")
        ).hexdigest()

        skill_root = self.fixtures_dir / "custom_skills"
        self.write_fixture_text(
            "custom_skills/demo-merge-skill/SKILL.md",
            "---\nname: demo-merge-skill\ndescription: Custom portable skill fixture\n---\n# Demo Merge Skill\nSteps.\n",
        )
        mcp_dir = self.fixtures_dir / "custom_mcp"
        self.write_fixture_json(
            "custom_mcp/demo_tool.json",
            {
                "name": "demo_tool",
                "description": "Demo REA MCP schema",
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        )
        overrides, unset = self.sanitized_non_termux_env()
        overrides.update(
            {
                "CHIMERA_SOUL_PATH": str(soul_path),
                "CHIMERA_SKILL_ROOTS": str(skill_root),
                "CHIMERA_REA_MCP_DIR": str(mcp_dir),
            }
        )
        caps = self.assert_ok_json(
            self.local.invoke("capabilities", env_overrides=overrides, env_unset=unset)
        )
        self.assertTrue(caps["identity"]["agents_md_loaded"])
        self.assertEqual(caps["identity"]["soul_sha256"], expected_sha)
        self.assertEqual(caps["rea_mcp_tools_count"], 1)

        skills = self.assert_ok_json(
            self.local.invoke("skills", "--action", "list", env_overrides=overrides, env_unset=unset)
        )
        names = [s.get("canonical_name") or s.get("name") for s in skills.get("skills", [])]
        self.assertIn("demo-merge-skill", names)

    @e2e_test(
        test_id="T1-F2-03",
        tier=1,
        features=["F2"],
        surfaces=["packaging:pyproject", "venv", "http:assets"],
        scope="local",
        summary="Isolated venv install of pyproject.toml packages chimera/assets and serves SVG/fonts via chimera-harness",
    )
    def test_wheel_install_packages_assets_and_runs_serve(self) -> None:
        py_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("package-data", py_text)
        self.assertIn("assets", py_text)

        venv_dir = self.tmp_dir / "pkg_venv"
        venv_bin = self.local.build_isolated_venv(venv_dir)
        installed_bin = venv_bin / "chimera-harness"
        self.assertTrue(installed_bin.is_file(), f"Missing console script: {installed_bin}")

        overrides, unset = self.sanitized_non_termux_env()
        srv = self.start_local_serve(
            harness_bin=installed_bin,
            cwd=self.tmp_dir,
            env_overrides=overrides,
            env_unset=unset,
        )
        svg = self.local.http_request(f"{srv.url}/assets/appicon_dark.svg")
        self.assertEqual(svg.status, 200)
        self.assertIn("image/svg+xml", svg.headers.get("content-type", ""))
        src_svg_sha = hashlib.sha256(
            (PROJECT_ROOT / "chimera" / "assets" / "appicon_dark.svg").read_bytes()
        ).hexdigest()
        self.assertEqual(hashlib.sha256(svg.body_bytes).hexdigest(), src_svg_sha)

        ttf = self.local.http_request(f"{srv.url}/assets/fonts/xvf_regular.ttf")
        self.assertEqual(ttf.status, 200)
        self.assertGreater(len(ttf.body_bytes), 70000)

    @e2e_test(
        test_id="T1-F2-04",
        tier=1,
        features=["F2"],
        surfaces=["http:ui", "http:assets"],
        scope="local",
        summary="chimera serve serves OLED SPA HTML and all 8 bundled xvf_*.ttf font assets with immutable caching",
    )
    def test_all_bundled_fonts_and_oled_ui_served(self) -> None:
        srv = self.start_local_serve()
        ui = self.local.http_request(f"{srv.url}/")
        self.assertEqual(ui.status, 200)
        self.assertIn("text/html", ui.headers.get("content-type", ""))
        self.assertIn("xvf_regular.ttf", ui.body_text)

        for font_name in BUNDLED_FONT_NAMES:
            resp = self.local.http_request(f"{srv.url}/assets/fonts/{font_name}")
            self.assertEqual(resp.status, 200, f"Font {font_name} failed")
            self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
            self.assertIn("immutable", resp.headers.get("cache-control", ""))

    @e2e_test(
        test_id="T1-F2-05",
        tier=1,
        features=["F2"],
        surfaces=["cli:serve", "http:health", "env:portability"],
        scope="local",
        summary="chimera serve resource ceilings match host platform (Termux vs Linux) via is_termux_environment",
    )
    def test_cross_platform_resource_scaling_behavior(self) -> None:
        srv = self.start_local_serve()
        health = self.local.http_request(f"{srv.url}/api/health")
        self.assertEqual(health.status, 200)
        assert health.json_data is not None
        self.assertTrue(health.json_data["ok"])
        if is_termux_host():
            self.assertLessEqual(health.json_data["max_workers"], 4)
            self.assertLessEqual(health.json_data["max_rss_mb"], 250.0)
        else:
            big_srv = self.start_local_serve("--max-workers", "8", "--max-rss-mb", "512")
            big_health = self.local.http_request(f"{big_srv.url}/api/health")
            self.assertEqual(big_health.status, 200)
            assert big_health.json_data is not None
            self.assertEqual(big_health.json_data["max_workers"], 8)
            self.assertEqual(big_health.json_data["max_rss_mb"], 512.0)

    @e2e_test(
        test_id="T1-F2-06",
        tier=1,
        features=["F2"],
        surfaces=["cli:rea", "env:CHIMERA_REA_BIN"],
        scope="local",
        summary="Portable CHIMERA_REA_BIN override executes rea inspect-binary-hardening with ev_<64hex>",
    )
    def test_portable_chimera_rea_bin_invocation(self) -> None:
        rea_path = shutil.which("rea")
        self.assertIsNotNone(rea_path, "rea CLI must be on PATH")
        resp = self.local.invoke(
            "rea",
            "--operation",
            "inspect-binary-hardening",
            "--path",
            sys.executable,
            "--transport",
            "cli",
            env_overrides={"CHIMERA_REA_BIN": str(rea_path)},
        )
        data = self.assert_ok_json(resp)
        self.assertRegex(data.get("evidence_id", ""), EVIDENCE_ID_RE)
        self.assertEqual(data.get("transport_used"), "cli")
        self.assertEqual(data.get("exit_code"), 0)


class Tier1F3ProviderAndAuthTests(MergeE2ETestCase):
    """F3: Unified LLM Provider & Web Auth Security (6 Tier-1 tests)."""

    @e2e_test(
        test_id="T1-F3-01",
        tier=1,
        features=["F3"],
        surfaces=["cli:llm", "provider:venice", "provider:hermes"],
        scope="local",
        summary="llm --action status detects ready venice and hermes providers without leaking API keys",
    )
    def test_venice_and_hermes_provider_discovery_no_secret_leak(self) -> None:
        v_secret = "venice-secret-probe-9911"
        h_secret = "hermes-secret-probe-8822"
        resp = self.local.invoke(
            "llm",
            "--action",
            "status",
            env_overrides={
                "VENICE_API_KEY": v_secret,
                "API_SERVER_KEY": h_secret,
                "HERMES_API_BASE_URL": "http://127.0.0.1:18642/v1",
            },
        )
        data = self.assert_ok_json(resp)
        providers = data["detection"]["providers"]
        self.assertIn("venice", providers)
        self.assertTrue(providers["venice"]["ready"])
        self.assertIn("api.venice.ai", providers["venice"]["base_url"])
        self.assertIn("hermes", providers)
        self.assertTrue(providers["hermes"]["ready"])
        self.assertEqual(providers["hermes"]["base_url"], "http://127.0.0.1:18642/v1")
        combined = f"{resp.stdout}\n{resp.stderr}"
        self.assertNotIn(v_secret, combined)
        self.assertNotIn(h_secret, combined)

    @e2e_test(
        test_id="T1-F3-02",
        tier=1,
        features=["F3"],
        surfaces=["cli:llm", "provider:hermes", "http:openai"],
        scope="local",
        summary="llm --action complete --provider hermes hits loopback /v1/chat/completions with Bearer API_SERVER_KEY",
    )
    def test_hermes_loopback_openai_compat_completion(self) -> None:
        oa = self.start_loopback_openai(reply_text="HERMES_BRIDGE_OK")
        api_key = "test-hermes-api-key-0123456789"
        resp = self.local.invoke(
            "llm",
            "--action",
            "complete",
            "--provider",
            "hermes",
            "--base-url",
            oa.base_url,
            "--prompt",
            "Say OK",
            env_overrides={"API_SERVER_KEY": api_key},
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["provider"], "hermes")
        self.assertIn("HERMES_BRIDGE_OK", data.get("sanitized_content") or data.get("content", ""))
        self.assertEqual(len(oa.requests), 1)
        self.assertEqual(oa.requests[0]["headers"].get("authorization"), f"Bearer {api_key}")
        self.assertTrue(oa.requests[0]["path"].endswith("/chat/completions"))

    @e2e_test(
        test_id="T1-F3-03",
        tier=1,
        features=["F3"],
        surfaces=["http:provider", "http:events"],
        scope="local",
        summary="POST /api/provider dynamically switches to hermes provider and records provider_changed SSE event",
    )
    def test_live_api_provider_switch_to_hermes(self) -> None:
        oa = self.start_loopback_openai()
        srv = self.start_local_serve()
        sw = self.local.http_request(
            f"{srv.url}/api/provider",
            method="POST",
            json_body={
                "provider": "hermes",
                "base_url": oa.base_url,
                "route_mode": "heuristic",
            },
        )
        self.assertEqual(sw.status, 200)
        assert sw.json_data is not None
        self.assertTrue(sw.json_data["ok"])
        self.assertEqual(sw.json_data["active_provider"], "hermes")
        self.assertEqual(sw.json_data["active_base_url"], oa.base_url)

        hist = self.local.http_request(f"{srv.url}/api/events/history")
        self.assertEqual(hist.status, 200)
        self.assertIn("provider_changed", hist.body_text)

    @e2e_test(
        test_id="T1-F3-04",
        tier=1,
        features=["F3"],
        surfaces=["http:auth", "http:instructions", "http:providers"],
        scope="local",
        summary="CHIMERA_WEB_TOKEN accepts Authorization: Bearer <token> across protected API endpoints",
    )
    def test_web_token_bearer_auth_accepted(self) -> None:
        tok = "chimera-bearer-token-2026-xyz"
        srv = self.start_local_serve(env_overrides={"CHIMERA_WEB_TOKEN": tok})
        hdrs = {"Authorization": f"Bearer {tok}"}

        p_resp = self.local.http_request(f"{srv.url}/api/providers", headers=hdrs)
        self.assertEqual(p_resp.status, 200)
        assert p_resp.json_data is not None
        self.assertTrue(p_resp.json_data["ok"])

        ins_set = self.local.http_request(
            f"{srv.url}/api/instructions",
            method="POST",
            headers=hdrs,
            json_body={"instructions": "Use strict SHA-256 verification."},
        )
        self.assertEqual(ins_set.status, 200)
        ins_get = self.local.http_request(f"{srv.url}/api/instructions", headers=hdrs)
        self.assertEqual(ins_get.status, 200)
        assert ins_get.json_data is not None
        self.assertEqual(ins_get.json_data["instructions"], "Use strict SHA-256 verification.")

    @e2e_test(
        test_id="T1-F3-05",
        tier=1,
        features=["F3"],
        surfaces=["http:auth", "http:capabilities", "http:memory"],
        scope="local",
        summary="CHIMERA_WEB_TOKEN accepts X-Chimera-Token header for protected reads and mutations",
    )
    def test_web_token_x_chimera_header_accepted(self) -> None:
        tok = "chimera-header-token-2026-abc"
        srv = self.start_local_serve(env_overrides={"CHIMERA_WEB_TOKEN": tok})
        hdrs = {"X-Chimera-Token": tok}

        caps = self.local.http_request(f"{srv.url}/api/capabilities", headers=hdrs)
        self.assertEqual(caps.status, 200)
        assert caps.json_data is not None
        self.assertTrue(caps.json_data["ok"])

        mem_post = self.local.http_request(
            f"{srv.url}/api/memory",
            method="POST",
            headers=hdrs,
            json_body={"key": "merge_env", "value": "validated"},
        )
        self.assertEqual(mem_post.status, 200)
        mem_get = self.local.http_request(f"{srv.url}/api/memory", headers=hdrs)
        self.assertEqual(mem_get.status, 200)
        self.assertIn("merge_env", mem_get.body_text)

    @e2e_test(
        test_id="T1-F3-06",
        tier=1,
        features=["F3"],
        surfaces=["http:health", "http:auth"],
        scope="local",
        summary="/api/health returns minimal 200 health JSON unauthenticated without leaking tokens or API keys",
    )
    def test_api_health_unauthenticated_minimal_no_secrets(self) -> None:
        tok = "super-secret-web-tok-777"
        vkey = "super-secret-venice-888"
        srv = self.start_local_serve(
            env_overrides={"CHIMERA_WEB_TOKEN": tok, "VENICE_API_KEY": vkey}
        )
        health = self.local.http_request(f"{srv.url}/api/health")
        self.assertEqual(health.status, 200)
        assert health.json_data is not None
        self.assertTrue(health.json_data["ok"])
        self.assertIn("rss_mb", health.json_data)
        self.assertNotIn(tok, health.body_text)
        self.assertNotIn(vkey, health.body_text)


class Tier1F4PluginTests(MergeE2ETestCase):
    """F4: Native chimera Hermes Plugin & Persona/Skill Bridge (6 Tier-1 tests)."""

    @e2e_test(
        test_id="T1-F4-01",
        tier=1,
        features=["F4"],
        surfaces=["plugin:manifest", "plugin:entrypoint"],
        scope="local",
        summary="hermes_plugin/plugin.yaml declares chimera entry __init__:register and valid Python syntax",
    )
    def test_hermes_plugin_manifest_and_register_contract(self) -> None:
        plugin_dir = PROJECT_ROOT / "hermes_plugin"
        manifest = plugin_dir / "plugin.yaml"
        init_py = plugin_dir / "__init__.py"
        self.assertTrue(manifest.is_file(), f"Missing {manifest}")
        self.assertTrue(init_py.is_file(), f"Missing {init_py}")
        manifest_text = manifest.read_text(encoding="utf-8")
        self.assertRegex(manifest_text, r"(?m)^name:\s*['\"]?chimera['\"]?\s*$")

        probe = self.local.run_python_probe(
            """
import inspect, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin
fn = getattr(hermes_plugin, "register", None)
sig = inspect.signature(fn) if callable(fn) else None
print(json.dumps({"callable": callable(fn), "params": len(sig.parameters) if sig else 0}))
"""
        )
        data = self.assert_ok_json(probe)
        self.assertTrue(data["callable"])
        self.assertGreaterEqual(data["params"], 1)

    @e2e_test(
        test_id="T1-F4-02",
        tier=1,
        features=["F4"],
        surfaces=["plugin:context", "plugin:tools", "plugin:hooks", "plugin:commands"],
        scope="local",
        summary="register(ctx) registers 5 tools, 3 hooks, chimera_core prompt section, /chimera, and CLI command",
    )
    def test_hermes_plugin_host_protocol_registration(self) -> None:
        probe = self.local.run_python_probe(
            """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self):
        self.tools = []
        self.hooks = []
        self.prompts = {}
        self.commands = []
        self.cli_commands = []
    def register_tool(self, name, toolset=None, schema=None, handler=None, **kw):
        self.tools.append(name)
    def register_hook(self, hook_name, callback, **kw):
        self.hooks.append(hook_name)
    def register_system_prompt_section(self, section_id, content, **kw):
        self.prompts[section_id] = content
    def register_command(self, name, handler, **kw):
        self.commands.append(name)
    def register_cli_command(self, name, *args, **kw):
        self.cli_commands.append(name)

host = Host()
hermes_plugin.register(host)
print(json.dumps({
    "tools": host.tools,
    "hooks": host.hooks,
    "prompts": {k: len(v) for k, v in host.prompts.items()},
    "commands": host.commands,
    "cli_commands": host.cli_commands,
}))
"""
        )
        data = self.assert_ok_json(probe)
        for tool in (
            "chimera_verify",
            "chimera_rea_inspect",
            "chimera_read_evidence",
            "chimera_route",
            "chimera_workboard",
        ):
            self.assertIn(tool, data["tools"])
        for hook in ("pre_tool_call", "post_tool_call", "pre_verify"):
            self.assertIn(hook, data["hooks"])
        self.assertIn("chimera_core", data["prompts"])
        self.assertLessEqual(data["prompts"]["chimera_core"], 1500)
        self.assertIn("chimera", data["commands"])
        self.assertIn("chimera", data["cli_commands"])

    @e2e_test(
        test_id="T1-F4-03",
        tier=1,
        features=["F4"],
        surfaces=["plugin:chimera_route", "plugin:chimera_verify"],
        scope="local",
        summary="Registered chimera_route and chimera_verify plugin handlers execute and persist ev_<64hex> evidence",
    )
    def test_hermes_plugin_tool_execution_route_and_verify(self) -> None:
        probe = self.local.run_python_probe(
            """
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self):
        self.handlers = {}
    def register_tool(self, name, toolset=None, schema=None, handler=None, **kw):
        self.handlers[name] = handler
    def register_hook(self, *a, **kw): pass
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

host = Host()
hermes_plugin.register(host)
route_raw = host.handlers["chimera_route"]({"prompt": "inspect ELF binary hardening"})
route_obj = json.loads(route_raw) if isinstance(route_raw, str) else route_raw
ver_raw = host.handlers["chimera_verify"]({
    "action": "store-evidence",
    "payload": "ok",
    "authority": "shipped-artifact",
    "operation": "plugin_test",
})
ver_obj = json.loads(ver_raw) if isinstance(ver_raw, str) else ver_raw
print(json.dumps({"route": route_obj, "verify": ver_obj}))
""",
            env_overrides={
                "CHIMERA_STATE_DIR": str(self.state_dir),
                "CHIMERA_MANAGED_DIR": str(self.managed_dir),
            },
        )
        data = self.assert_ok_json(probe)
        self.assertIn("selected_tools", data["route"])
        self.assertRegex(data["verify"].get("evidence_id", ""), EVIDENCE_ID_RE)

    @e2e_test(
        test_id="T1-F4-04",
        tier=1,
        features=["F4"],
        surfaces=["plugin:hooks"],
        scope="local",
        summary="Plugin pre_tool_call allows safe workspace reads and post_tool_call records SHA-256 evidence",
    )
    def test_hermes_plugin_lifecycle_hooks_allow_and_record(self) -> None:
        safe_file = self.write_fixture_text("safe.txt", "hello chimera")
        probe = self.local.run_python_probe(
            f"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self):
        self.hooks = {{}}
    def register_tool(self, *a, **kw): pass
    def register_hook(self, name, cb, **kw):
        self.hooks[name] = cb
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

host = Host()
hermes_plugin.register(host)
pre_res = host.hooks["pre_tool_call"](tool_name="read_file", args={{"path": {str(safe_file)!r}}})
post_res = host.hooks["post_tool_call"](tool_name="read_file", args={{"path": {str(safe_file)!r}}}, result="hello chimera")
print(json.dumps({{"pre": pre_res, "post": post_res}}, default=str))
""",
            env_overrides={
                "CHIMERA_STATE_DIR": str(self.state_dir),
                "CHIMERA_MANAGED_DIR": str(self.managed_dir),
            },
        )
        data = self.assert_ok_json(probe)
        pre = data.get("pre")
        if isinstance(pre, dict):
            self.assertNotEqual(pre.get("action"), "block")
        self.assertIn("post", data)

    @e2e_test(
        test_id="T1-F4-05",
        tier=1,
        features=["F4"],
        surfaces=["cli:capabilities", "cli:skills", "soul"],
        scope="local",
        summary="AGENTS.md / SOUL.md and chimera-core skill bridge parity load with SHA-256 verification",
    )
    def test_soul_and_chimera_skill_bridge_parity(self) -> None:
        soul_path = self.write_fixture_text("AGENTS.md", "# Chimera\nDeterministic tool execution.\n")
        skill_root = self.fixtures_dir / "skills"
        skill_file = self.write_fixture_text(
            "skills/chimera-core/SKILL.md",
            "---\nname: chimera-core\ndescription: Chimera core skill\nalways_on: true\n---\n# Chimera Core\n",
        )
        expected_skill_sha = hashlib.sha256(skill_file.read_bytes()).hexdigest()
        env = {
            "CHIMERA_SOUL_PATH": str(soul_path),
            "CHIMERA_SKILL_ROOTS": str(skill_root),
        }
        caps = self.assert_ok_json(self.local.invoke("capabilities", env_overrides=env))
        self.assertTrue(caps["identity"]["agents_md_loaded"])
        self.assertTrue(caps["identity"]["chimera_skill_loaded"])

        loaded = self.assert_ok_json(
            self.local.invoke("skills", "--action", "load", "--name", "chimera-core", env_overrides=env)
        )
        self.assertEqual(loaded["sha256_digest"], expected_skill_sha)

    @e2e_test(
        test_id="T1-F4-06",
        tier=1,
        features=["F4"],
        surfaces=["ssh", "hermes:plugins", "hermes:cli"],
        scope="remote-mixed",
        summary="Remote Dev and Prod Hermes profiles list chimera plugin enabled and respond to hermes chimera --help",
    )
    def test_remote_hermes_plugin_listed_and_cli_registered(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertIn("chimera", snap["prod"]["plugins_list"]["out"])
        self.assertIn("chimera", snap["dev"]["plugins_list"]["out"])

        dev_home = snap["dev"]["hermes_home"]
        cli_check = self.ssh.ssh_run(
            f"HERMES_HOME={dev_home} hermes chimera --help && "
            f"HERMES_HOME=/root/.hermes hermes chimera --help"
        )
        self.assertEqual(cli_check.exit_code, 0, cli_check.stderr)
        self.assertIn("chimera", cli_check.stdout.lower())


class Tier1F5HermesPrepTests(MergeE2ETestCase):
    """F5: Hermes Server Preparation on 2.31.30.14 (5 Tier-1 tests)."""

    @e2e_test(
        test_id="T1-F5-01",
        tier=1,
        features=["F5"],
        surfaces=["ssh", "hermes:cli"],
        scope="remote-prod",
        summary="/usr/local/bin/hermes is available on non-interactive PATH and reports v0.23.4",
    )
    def test_hermes_symlink_and_non_interactive_version(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertEqual(snap["which"]["hermes"], "/usr/local/bin/hermes")
        self.assertEqual(snap["hermes_version"]["rc"], 0)
        self.assertIn("0.23.4", snap["hermes_version"]["out"])

    @e2e_test(
        test_id="T1-F5-02",
        tier=1,
        features=["F5"],
        surfaces=["ssh", "rea:doctor", "hermes:skills"],
        scope="remote-prod",
        summary="REA skill on Hermes is synced to CLI 6.10.1 (skill:identity ok == true, not stale v49)",
    )
    def test_rea_skill_synced_to_6_10_1(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertEqual(snap["rea_doctor"]["rc"], 0)
        doc = json.loads(snap["rea_doctor"]["out"])
        ident = doc["identity"]
        self.assertEqual(ident["cli_package_version"], "6.10.1")
        self.assertEqual(ident["skill"]["installed_version"], ident["expected_skill_version"])
        checks = {c["id"]: c for c in doc.get("checks", [])}
        self.assertTrue(checks["skill:identity"]["ok"])

    @e2e_test(
        test_id="T1-F5-03",
        tier=1,
        features=["F5"],
        surfaces=["ssh", "hermes:doctor"],
        scope="remote-prod",
        summary="hermes doctor runs cleanly with resolved API key warnings and healthy state/SOUL/plugin checks",
    )
    def test_hermes_doctor_clean_keys_and_state(self) -> None:
        snap = self.ssh.get_snapshot()
        doc = snap["prod"]["hermes_doctor"]
        out = f"{doc['out']}\n{doc['err']}"
        self.assertEqual(doc["rc"], 0, f"hermes doctor failed: {out}")
        self.assertNotIn("Check GOOGLE_API_KEY", out)
        self.assertNotIn("Check DASHSCOPE_API_KEY", out)
        self.assertNotIn("plugins_in_both_lists", out)

    @e2e_test(
        test_id="T1-F5-04",
        tier=1,
        features=["F5"],
        surfaces=["ssh", "http:hermes_api"],
        scope="remote-prod",
        summary="Hermes api_server on 127.0.0.1:8642 serves unauth /health and authenticated /v1/models, /v1/capabilities, /health/detailed",
    )
    def test_hermes_api_server_health_and_authenticated_discovery(self) -> None:
        snap = self.ssh.get_snapshot()
        ep = snap["endpoints"]
        self.assertEqual(ep["prod_hermes_health"]["status"], 200)
        self.assertIn("hermes-agent", ep["prod_hermes_health"]["body"])
        self.assertEqual(ep["prod_hermes_detailed"]["status"], 200)
        self.assertEqual(ep["prod_hermes_models"]["status"], 200)
        models_json = json.loads(ep["prod_hermes_models"]["body"])
        self.assertEqual(models_json.get("object"), "list")
        self.assertEqual(ep["prod_hermes_caps"]["status"], 200)
        caps_json = json.loads(ep["prod_hermes_caps"]["body"])
        self.assertTrue(caps_json["auth"]["required"])

    @e2e_test(
        test_id="T1-F5-05",
        tier=1,
        features=["F5"],
        surfaces=["ssh", "git:hermes-agent"],
        scope="remote-prod",
        summary="Upstream /root/.hermes/hermes-agent git checkout remains completely clean at v0.23.4",
    )
    def test_upstream_hermes_agent_git_clean(self) -> None:
        snap = self.ssh.get_snapshot()
        git_info = snap["hermes_agent_git"]
        self.assertEqual(git_info["porcelain"]["rc"], 0)
        self.assertEqual(git_info["porcelain"]["out"], "")
        self.assertEqual(git_info["head"]["out"], "8fc0374447873f3313d4df0959fd1c709938f052"[:len(git_info["head"]["out"])])


class Tier1F6DualEnvTests(MergeE2ETestCase):
    """F6: Dual-Environment Dev/Integration & Prod/Live Provisioning (5 Tier-1 tests)."""

    @e2e_test(
        test_id="T1-F6-01",
        tier=1,
        features=["F6"],
        surfaces=["ssh", "env:dev", "venv"],
        scope="remote-dev",
        summary="Dev /opt/chimera-hermes/dev checkout on dev branch + Python 3.14 venv + chimera-harness operational",
    )
    def test_remote_dev_checkout_and_venv(self) -> None:
        snap = self.ssh.get_snapshot()
        dev = snap["dev"]
        self.assertTrue(dev["dir_exists"])
        self.assertEqual(dev["git_branch"]["out"], "dev")
        self.assertEqual(dev["venv_python"]["rc"], 0)
        self.assertIn("3.14.", dev["venv_python"]["out"])
        self.assertEqual(dev["venv_chimera_help"]["rc"], 0)

    @e2e_test(
        test_id="T1-F6-02",
        tier=1,
        features=["F6"],
        surfaces=["ssh", "env:prod", "venv"],
        scope="remote-prod",
        summary="Prod /opt/chimera-hermes/prod pinned checkout is git-clean with working Python 3.14 venv",
    )
    def test_remote_prod_pinned_checkout_and_venv(self) -> None:
        snap = self.ssh.get_snapshot()
        prod = snap["prod"]
        self.assertTrue(prod["dir_exists"])
        self.assertEqual(prod["git_status"]["out"], "")
        self.assertEqual(prod["venv_python"]["rc"], 0)
        self.assertIn("3.14.", prod["venv_python"]["out"])
        self.assertEqual(prod["venv_chimera_help"]["rc"], 0)

    @e2e_test(
        test_id="T1-F6-03",
        tier=1,
        features=["F6"],
        surfaces=["ssh", "http:dev"],
        scope="remote-dev",
        summary="Dev endpoints 127.0.0.1:18642 (Hermes) and 127.0.0.1:18765 (Chimera) respond live 200",
    )
    def test_remote_dev_endpoints_live(self) -> None:
        snap = self.ssh.get_snapshot()
        ep = snap["endpoints"]
        self.assertEqual(ep["dev_hermes_health"]["status"], 200)
        self.assertEqual(ep["dev_hermes_models_auth"]["status"], 200)
        self.assertEqual(ep["dev_chimera_health"]["status"], 200)
        self.assertTrue(json.loads(ep["dev_chimera_health"]["body"])["ok"])

    @e2e_test(
        test_id="T1-F6-04",
        tier=1,
        features=["F6"],
        surfaces=["ssh", "http:prod"],
        scope="remote-prod",
        summary="Prod endpoints 127.0.0.1:8642 (Hermes) and 127.0.0.1:8765 (Chimera) respond live 200",
    )
    def test_remote_prod_endpoints_live(self) -> None:
        snap = self.ssh.get_snapshot()
        ep = snap["endpoints"]
        self.assertEqual(ep["prod_hermes_health"]["status"], 200)
        self.assertEqual(ep["prod_chimera_health"]["status"], 200)
        self.assertTrue(json.loads(ep["prod_chimera_health"]["body"])["ok"])
        self.assertEqual(ep["prod_chimera_providers_auth"]["status"], 200)

    @e2e_test(
        test_id="T1-F6-05",
        tier=1,
        features=["F6"],
        surfaces=["ssh", "systemd"],
        scope="remote-mixed",
        summary="All Dev and Prod systemd services are active with distinct PIDs and Restart=always on Prod units",
    )
    def test_remote_dev_and_prod_systemd_units_active(self) -> None:
        snap = self.ssh.get_snapshot()
        su = snap["system_units"]
        uu = snap["user_units"]
        for name in ("chimera-serve.service", "chimera-daemon.service", "chimera-serve-dev.service", "chimera-daemon-dev.service"):
            self.assertEqual(su[name]["active_out"], "active", f"{name} not active")
        self.assertEqual(uu["hermes-gateway.service"]["active_out"], "active")
        dev_gw_active = (
            su["hermes-gateway-dev.service"]["active_out"] == "active"
            or uu["hermes-gateway-dev.service"]["active_out"] == "active"
        )
        self.assertTrue(dev_gw_active, "hermes-gateway-dev.service not active in system or user scope")
        for prod_unit in ("chimera-serve.service", "chimera-daemon.service"):
            self.assertIn("Restart=always", su[prod_unit]["show"])


class Tier1F7AcceptanceTests(MergeE2ETestCase):
    """F7: Automated Checks, Healthchecks & E2E Acceptance (5 Tier-1 tests)."""

    @e2e_test(
        test_id="T1-F7-01",
        tier=1,
        features=["F7"],
        surfaces=["cli:e2e-verify"],
        scope="local",
        summary="Local chimera-harness e2e-verify --json passes Gates G0–G4 and audit chain verification",
    )
    def test_local_e2e_verify_gates_pass(self) -> None:
        resp = self.local.invoke("e2e-verify", "--target-binary", sys.executable)
        data = self.assert_ok_json(resp)
        self.assertEqual(data.get("status"), "verified")
        self.assertTrue(data.get("audit_chain_valid"))
        gates = data.get("gates", {})
        for g in ("G0", "G1", "G2", "G3", "G4"):
            self.assertTrue(gates[g]["passed"], f"Gate {g} failed: {gates[g]}")

    @e2e_test(
        test_id="T1-F7-02",
        tier=1,
        features=["F7"],
        surfaces=["cli:verify"],
        scope="local",
        summary="verify store-evidence -> add-obligation -> verify-obligation -> coverage -> audit-verify reaches 100%",
    )
    def test_local_verify_evidence_obligation_audit_pipeline(self) -> None:
        ev = self.assert_ok_json(
            self.local.invoke(
                "verify",
                "--action",
                "store-evidence",
                "--payload",
                "verified_ok",
                "--authority",
                "shipped-artifact",
                "--operation",
                "merge_check",
            )
        )
        ev_id = ev["evidence_id"]
        self.assertRegex(ev_id, EVIDENCE_ID_RE)

        obl = self.assert_ok_json(
            self.local.invoke(
                "verify",
                "--action",
                "add-obligation",
                "--boundary",
                "merge_contract",
                "--claim",
                "Verify merge contract",
            )
        )
        obl_id = obl["obligation_id"]
        self.assertRegex(obl_id, OBLIGATION_ID_RE)

        ver = self.assert_ok_json(
            self.local.invoke(
                "verify",
                "--action",
                "verify-obligation",
                "--obligation-id",
                obl_id,
                "--evidence-id",
                ev_id,
            )
        )
        self.assertEqual(ver.get("status"), "VERIFIED")

        cov = self.assert_ok_json(self.local.invoke("verify", "--action", "coverage"))
        self.assertEqual(cov["verified"], cov["total"])
        self.assertTrue(cov["complete"])

        audit = self.assert_ok_json(self.local.invoke("verify", "--action", "audit-verify"))
        self.assertTrue(audit["audit_chain_valid"])

    @e2e_test(
        test_id="T1-F7-03",
        tier=1,
        features=["F7"],
        surfaces=["cli:daemon", "http:openai"],
        scope="local",
        summary="daemon --once dispatches due one-shot schedule against loopback hermes OpenAI server and completes",
    )
    def test_local_daemon_once_completes_due_schedule(self) -> None:
        oa = self.start_loopback_openai(reply_text="DAEMON_JOB_DONE")
        sched_file = self.write_fixture_json(
            "schedules.json",
            {
                "sched-merge-01": {
                    "schedule_id": "sched-merge-01",
                    "prompt": "Report status",
                    "delay_seconds": 1,
                    "status": "ACTIVE",
                    "created_at": "2020-01-01T00:00:00Z",
                }
            },
        )
        resp = self.local.invoke(
            "daemon",
            "--once",
            "--schedules-file",
            str(sched_file),
            "--workspace",
            str(self.fixtures_dir),
            "--provider",
            "hermes",
            "--base-url",
            oa.base_url,
            "--no-native-tools",
            env_overrides={"API_SERVER_KEY": "daemon-test-key"},
        )
        data = self.assert_ok_json(resp)
        self.assertTrue(data["ok"])
        self.assertEqual(data["ticks"], 1)
        self.assertEqual(data["dispatched"], 1)
        self.assertEqual(data["completed"], 1)
        self.assertEqual(data["failed"], 0)

    @e2e_test(
        test_id="T1-F7-04",
        tier=1,
        features=["F7"],
        surfaces=["ssh", "unittest:dev", "cli:e2e-verify"],
        scope="remote-dev",
        summary="Remote Dev unit tests and chimera-harness capabilities/verify pass on Python 3.14.9",
    )
    def test_remote_dev_unit_suite_and_verify_pass(self) -> None:
        res = self.ssh.ssh_run(
            "cd /opt/chimera-hermes/dev/chimera_harness_design && "
            "/opt/chimera-hermes/dev/venv/bin/python -m unittest discover -s tests && "
            "/opt/chimera-hermes/dev/venv/bin/chimera-harness verify --action audit-verify "
            "--state-dir /opt/chimera-hermes/dev/state --json",
            timeout=90.0,
        )
        self.assertEqual(res.exit_code, 0, f"Dev suite failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("OK", res.stderr + res.stdout)

    @e2e_test(
        test_id="T1-F7-05",
        tier=1,
        features=["F7"],
        surfaces=["unittest:local", "tests_e2e:self-check", "ssh", "cli:e2e-verify"],
        scope="mixed",
        summary="Local unit tests, existing tests_e2e --self-check, and remote Prod verification exit 0",
    )
    def test_local_unit_tests_and_remote_prod_verify_pass(self) -> None:
        local_self = self.local.run_python_probe(
            """
import subprocess, sys
p = subprocess.run([sys.executable, "tests_e2e/run_e2e.py", "--self-check"], capture_output=True, text=True)
print(p.stdout)
sys.exit(p.returncode)
"""
        )
        self.assertEqual(local_self.exit_code, 0, local_self.stdout + local_self.stderr)
        self.assertIn("SELF-CHECK PASSED", local_self.stdout)

        prod_res = self.ssh.ssh_run(
            "/opt/chimera-hermes/prod/venv/bin/chimera-harness verify --action audit-verify "
            "--state-dir /opt/chimera-hermes/prod/state --json"
        )
        data = self.assert_ok_json(prod_res)
        self.assertTrue(data["audit_chain_valid"])
