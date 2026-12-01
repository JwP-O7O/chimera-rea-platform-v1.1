"""Tier 2 Opaque-Box E2E Tests: Boundary, Corner & Negative Coverage across F1–F7 (35 tests)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys

from tests_e2e_hermes_merge import e2e_test
from tests_e2e_hermes_merge.client import PROJECT_ROOT, MergeE2ETestCase


class Tier2F1BaselineBoundaryTests(MergeE2ETestCase):
    """F1 Boundary / Negative (5 tests)."""

    @e2e_test(
        test_id="T2-F1-01",
        tier=2,
        features=["F1"],
        surfaces=["network", "ufw"],
        scope="remote-mixed",
        summary="Public external connections to internal Dev/Prod/Empire ports on 2.31.30.14 are refused/blocked",
    )
    def test_external_public_port_closure(self) -> None:
        host = self.ssh.ssh_host.split("@")[-1]
        closed_ports = [8642, 8765, 18642, 18765, 8000, 8899]
        results = {p: self.ssh.probe_tcp_closed(host, p, timeout=2.0) for p in closed_ports}
        self.assertEqual(len(results), 6)
        for port, is_closed in results.items():
            self.assertTrue(is_closed, f"Internal port {port} unexpectedly reachable externally on {host}")

    @e2e_test(
        test_id="T2-F1-02",
        tier=2,
        features=["F1"],
        surfaces=["ssh", "auth"],
        scope="remote-mixed",
        summary="SSH with BatchMode=yes, IdentitiesOnly=yes, and invalid key fails closed non-zero",
    )
    def test_ssh_wrong_key_rejected_fail_closed(self) -> None:
        bad_key = self.write_fixture_text("bad_id", "not-a-valid-private-key\n")
        bad_key.chmod(0o600)
        resp = self.ssh.ssh_run(
            "true",
            ssh_opts=("--",)[0:0] + ("-o", "IdentitiesOnly=yes"),
            ssh_key_override=str(bad_key),
            timeout=20.0,
        )
        self.assertNotEqual(resp.exit_code, 0)
        self.assertFalse(resp.timed_out)

    @e2e_test(
        test_id="T2-F1-03",
        tier=2,
        features=["F1"],
        surfaces=["ssh", "nginx", "http:empire"],
        scope="remote-prod",
        summary="Nginx preserves 404 blocks on /docs, /openapi.json, and /redoc for /root/empire",
    )
    def test_empire_nginx_swagger_openapi_blocked(self) -> None:
        resp = self.ssh.ssh_run(
            "python3 -c '"
            "import json, ssl, urllib.error, urllib.request; "
            "ctx = ssl._create_unverified_context(); "
            "out = {}; "
            "for p in (\"/docs\", \"/openapi.json\", \"/redoc\"):\n"
            "  req = urllib.request.Request(\"https://127.0.0.1\" + p, headers={\"Host\": \"orionx.nl\"})\n"
            "  try:\n"
            "    r = urllib.request.urlopen(req, context=ctx, timeout=5); out[p] = r.status\n"
            "  except urllib.error.HTTPError as e:\n"
            "    out[p] = e.code\n"
            "print(json.dumps(out))'"
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["/docs"], 404)
        self.assertEqual(data["/openapi.json"], 404)
        self.assertEqual(data["/redoc"], 404)

    @e2e_test(
        test_id="T2-F1-04",
        tier=2,
        features=["F1"],
        surfaces=["ssh", "http:empire"],
        scope="remote-prod",
        summary="Empire 127.0.0.1:8000 returns 404 on /health while serving 200 on / and /hub/capabilities",
    )
    def test_empire_8000_health_404_vs_root_200_contract(self) -> None:
        snap = self.ssh.get_snapshot()
        empire = snap["empire"]
        self.assertEqual(empire["8000_health"]["status"], 404)
        self.assertEqual(empire["8000_root"]["status"], 200)
        self.assertEqual(empire["8000_caps"]["status"], 200)

    @e2e_test(
        test_id="T2-F1-05",
        tier=2,
        features=["F1"],
        surfaces=["ssh", "env:PATH"],
        scope="remote-prod",
        summary="Clean env -i PATH=/usr/local/bin:/usr/bin:/bin resolves hermes, rea, and node non-interactively",
    )
    def test_remote_non_interactive_minimal_path(self) -> None:
        resp = self.ssh.ssh_run(
            "env -i PATH=/usr/local/bin:/usr/bin:/bin sh -c "
            "'command -v hermes && command -v rea && command -v node'"
        )
        self.assertEqual(resp.exit_code, 0, resp.stderr)
        lines = [ln.strip() for ln in resp.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        self.assertIn("/usr/local/bin/hermes", lines[0])


class Tier2F2PortabilityBoundaryTests(MergeE2ETestCase):
    """F2 Boundary / Negative (5 tests)."""

    @e2e_test(
        test_id="T2-F2-01",
        tier=2,
        features=["F2"],
        surfaces=["cli:capabilities", "env:overrides"],
        scope="local",
        summary="Nonexistent CHIMERA_SOUL_PATH and CHIMERA_SKILL_ROOTS degrade gracefully with exit 0",
    )
    def test_missing_soul_and_skill_roots_graceful_fallback(self) -> None:
        overrides, unset = self.sanitized_non_termux_env()
        overrides["CHIMERA_SOUL_PATH"] = str(self.tmp_dir / "missing_AGENTS.md")
        overrides["CHIMERA_SKILL_ROOTS"] = str(self.tmp_dir / "missing_skills_dir")
        resp = self.local.invoke("capabilities", env_overrides=overrides, env_unset=unset)
        data = self.assert_ok_json(resp)
        self.assertFalse(data["identity"]["agents_md_loaded"])
        self.assertFalse(data["identity"]["chimera_skill_loaded"])

    @e2e_test(
        test_id="T2-F2-02",
        tier=2,
        features=["F2"],
        surfaces=["cli:tools", "env:CHIMERA_REA_MCP_DIR"],
        scope="local",
        summary="Corrupt JSON inside CHIMERA_REA_MCP_DIR fails gracefully with exit 2 and zero traceback",
    )
    def test_corrupt_json_in_rea_mcp_dir_exits_2(self) -> None:
        bad_mcp = self.fixtures_dir / "bad_mcp"
        self.write_fixture_text("bad_mcp/broken.json", "{not-valid-json")
        resp = self.local.invoke(
            "tools",
            "--action",
            "list",
            env_overrides={"CHIMERA_REA_MCP_DIR": str(bad_mcp)},
        )
        self.assert_graceful_error(resp, expected_exit=2)
        self.assertTrue(bool(resp.stdout.strip() or resp.stderr.strip()))

    @e2e_test(
        test_id="T2-F2-03",
        tier=2,
        features=["F2"],
        surfaces=["http:assets", "security:traversal"],
        scope="local",
        summary="serve /assets/ blocks traversal, dotfiles, and unknown extensions with 400/404 and ok=false",
    )
    def test_serve_asset_traversal_and_bad_extension_rejected(self) -> None:
        srv = self.start_local_serve()
        for bad_path, expected in (
            ("/assets/..%2fweb_server.py", 400),
            ("/assets/fonts/.hidden.ttf", 400),
            ("/assets/", 404),
            ("/assets/nonexistent.ttf", 404),
            ("/assets/fonts/evil.exe", 404),
        ):
            r = self.local.http_request(f"{srv.url}{bad_path}")
            self.assertEqual(r.status, expected, f"Path {bad_path} returned {r.status}")
            self.assertNotIn("BaseHTTPRequestHandler", r.body_text)

    @e2e_test(
        test_id="T2-F2-04",
        tier=2,
        features=["F2"],
        surfaces=["cli:rea", "env:CHIMERA_REA_BIN"],
        scope="local",
        summary="Invalid nonexistent CHIMERA_REA_BIN exits 2 cleanly without Python traceback",
    )
    def test_invalid_chimera_rea_bin_exits_2(self) -> None:
        resp = self.local.invoke(
            "rea",
            "--operation",
            "inspect-binary-hardening",
            "--path",
            sys.executable,
            "--transport",
            "cli",
            env_overrides={"CHIMERA_REA_BIN": str(self.tmp_dir / "does_not_exist_rea")},
        )
        self.assert_graceful_error(resp, expected_exit=2)
        self.assertIn("error", (resp.stdout + resp.stderr).lower())

    @e2e_test(
        test_id="T2-F2-05",
        tier=2,
        features=["F2"],
        surfaces=["cli:serve", "bounds"],
        scope="local",
        summary="serve rejects out-of-range --max-workers 0 and --max-rss-mb 1 cleanly with exit 2",
    )
    def test_serve_invalid_resource_bounds_exit_2(self) -> None:
        r1 = self.local.invoke("serve", "--max-workers", "0", "--port", "0")
        self.assert_graceful_error(r1, expected_exit=2)
        r2 = self.local.invoke("serve", "--max-rss-mb", "1", "--port", "0")
        self.assert_graceful_error(r2, expected_exit=2)


class Tier2F3AuthAndProviderBoundaryTests(MergeE2ETestCase):
    """F3 Boundary / Negative (5 tests)."""

    @e2e_test(
        test_id="T2-F3-01",
        tier=2,
        features=["F3"],
        surfaces=["http:auth"],
        scope="local",
        summary="Token-protected chimera serve rejects unauthenticated API reads and mutations with 401/403",
    )
    def test_missing_web_token_rejected_across_protected_routes(self) -> None:
        tok = "strict-web-token-001"
        srv = self.start_local_serve(env_overrides={"CHIMERA_WEB_TOKEN": tok})
        for method, path, body in (
            ("GET", "/api/providers", None),
            ("POST", "/api/instructions", {"instructions": "unauthorized"}),
            ("POST", "/api/provider", {"provider": "auto"}),
            ("POST", "/api/chat", {"prompt": "hello"}),
            ("GET", "/api/events?once=1", None),
        ):
            r = self.local.http_request(f"{srv.url}{path}", method=method, json_body=body)
            self.assertIn(r.status, (401, 403), f"{method} {path} returned {r.status}")

        ins = self.local.http_request(
            f"{srv.url}/api/instructions",
            headers={"Authorization": f"Bearer {tok}"},
        )
        self.assertEqual(ins.status, 200)
        assert ins.json_data is not None
        self.assertNotEqual(ins.json_data.get("instructions"), "unauthorized")

    @e2e_test(
        test_id="T2-F3-02",
        tier=2,
        features=["F3"],
        surfaces=["http:auth"],
        scope="local",
        summary="Wrong Bearer token, Basic auth, and empty X-Chimera-Token are rejected 401/403",
    )
    def test_wrong_and_malformed_web_tokens_rejected(self) -> None:
        tok = "real-secret-token-xyz"
        srv = self.start_local_serve(env_overrides={"CHIMERA_WEB_TOKEN": tok})
        for hdrs in (
            {"Authorization": "Bearer wrong-token"},
            {"Authorization": "Basic dXNlcjpwYXNz"},
            {"X-Chimera-Token": ""},
        ):
            r = self.local.http_request(f"{srv.url}/api/providers", headers=hdrs)
            self.assertIn(r.status, (401, 403))
            self.assertNotIn(tok, r.body_text)

    @e2e_test(
        test_id="T2-F3-03",
        tier=2,
        features=["F3"],
        surfaces=["cli:serve", "security:bind"],
        scope="local",
        summary="serve refuses unauthenticated non-loopback --host 0.0.0.0 when CHIMERA_WEB_TOKEN is unset",
    )
    def test_non_loopback_bind_without_web_token_fails_closed(self) -> None:
        resp = self.local.invoke(
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
            env_unset=["CHIMERA_WEB_TOKEN"],
            timeout=10.0,
        )
        self.assert_graceful_error(resp, expected_exit=2)
        err_msg = (resp.stdout + resp.stderr).lower()
        self.assertTrue("token" in err_msg or "loopback" in err_msg)

    @e2e_test(
        test_id="T2-F3-04",
        tier=2,
        features=["F3"],
        surfaces=["cli:llm", "http:provider", "provider:venice"],
        scope="local",
        summary="Missing VENICE_API_KEY fails exit 2 and invalid POST /api/provider payloads return 400",
    )
    def test_venice_missing_key_and_invalid_provider_switch(self) -> None:
        llm_resp = self.local.invoke(
            "llm",
            "--action",
            "complete",
            "--provider",
            "venice",
            "--prompt",
            "ping",
            env_unset=["VENICE_API_KEY"],
        )
        self.assert_graceful_error(llm_resp, expected_exit=2)

        srv = self.start_local_serve()
        bad_url = self.local.http_request(
            f"{srv.url}/api/provider",
            method="POST",
            json_body={"base_url": "ftp://invalid.local"},
        )
        self.assertEqual(bad_url.status, 400)
        bad_prov = self.local.http_request(
            f"{srv.url}/api/provider",
            method="POST",
            json_body={"provider": "nonexistent_provider"},
        )
        self.assertEqual(bad_prov.status, 400)

    @e2e_test(
        test_id="T2-F3-05",
        tier=2,
        features=["F3"],
        surfaces=["cli:llm", "security:redaction"],
        scope="local",
        summary="Upstream HTTP 500 echoing Authorization header is redacted before appearing in CLI error output",
    )
    def test_upstream_error_redacts_api_server_key(self) -> None:
        secret = "ultra-secret-hermes-key-998877"
        oa = self.start_loopback_openai(force_status=500, echo_auth_on_error=True)
        resp = self.local.invoke(
            "llm",
            "--action",
            "complete",
            "--provider",
            "hermes",
            "--base-url",
            oa.base_url,
            "--prompt",
            "trigger error",
            env_overrides={"API_SERVER_KEY": secret},
        )
        self.assert_graceful_error(resp, expected_exit=2)
        combined = f"{resp.stdout}\n{resp.stderr}"
        self.assertNotIn(secret, combined)


class Tier2F4PluginBoundaryTests(MergeE2ETestCase):
    """F4 Boundary / Negative (5 tests)."""

    @e2e_test(
        test_id="T2-F4-01",
        tier=2,
        features=["F4"],
        surfaces=["plugin:prompt"],
        scope="local",
        summary="chimera_core system prompt section remains strictly <= 1500 chars even with a >5000 char AGENTS.md",
    )
    def test_plugin_prompt_section_bounded_under_large_soul(self) -> None:
        huge_soul = self.write_fixture_text("huge_AGENTS.md", "# Huge\n" + ("X" * 6000) + "\n")
        probe = self.local.run_python_probe(
            """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self): self.prompts = {}
    def register_tool(self, *a, **kw): pass
    def register_hook(self, *a, **kw): pass
    def register_system_prompt_section(self, sid, content, **kw): self.prompts[sid] = content
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

h = Host()
hermes_plugin.register(h)
txt = h.prompts.get("chimera_core", "")
print(json.dumps({"length": len(txt)}))
""",
            env_overrides={"CHIMERA_SOUL_PATH": str(huge_soul)},
        )
        data = self.assert_ok_json(probe)
        self.assertGreater(data["length"], 0)
        self.assertLessEqual(data["length"], 1500)

    @e2e_test(
        test_id="T2-F4-02",
        tier=2,
        features=["F4"],
        surfaces=["plugin:pre_tool_call"],
        scope="local",
        summary="pre_tool_call hook blocks writes to protected paths (.env / hermes-agent) fail-closed",
    )
    def test_plugin_pre_tool_call_blocks_protected_paths(self) -> None:
        probe = self.local.run_python_probe(
            """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self): self.hooks = {}
    def register_tool(self, *a, **kw): pass
    def register_hook(self, name, cb, **kw): self.hooks[name] = cb
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

h = Host()
hermes_plugin.register(h)
res1 = h.hooks["pre_tool_call"](tool_name="write_file", args={"path": "/root/.hermes/.env", "content": "x"})
res2 = h.hooks["pre_tool_call"](tool_name="terminal", args={"command": "rm -rf /"})
print(json.dumps({"env_res": res1, "rm_res": res2}, default=str))
"""
        )
        data = self.assert_ok_json(probe)
        self.assertEqual(data["env_res"].get("action"), "block")
        self.assertEqual(data["rm_res"].get("action"), "block")

    @e2e_test(
        test_id="T2-F4-03",
        tier=2,
        features=["F4"],
        surfaces=["plugin:post_tool_call"],
        scope="local",
        summary="post_tool_call remains non-fatal when CHIMERA_STATE_DIR points to a file instead of a directory",
    )
    def test_plugin_post_tool_call_non_fatal_on_bad_state_dir(self) -> None:
        bad_state = self.write_fixture_text("not_a_dir", "file-occupies-path")
        probe = self.local.run_python_probe(
            """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self): self.hooks = {}
    def register_tool(self, *a, **kw): pass
    def register_hook(self, name, cb, **kw): self.hooks[name] = cb
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

h = Host()
hermes_plugin.register(h)
res = h.hooks["post_tool_call"](tool_name="echo", args={}, result="ok")
print(json.dumps({"survived": True, "res": res}, default=str))
""",
            env_overrides={"CHIMERA_STATE_DIR": str(bad_state)},
        )
        data = self.assert_ok_json(probe)
        self.assertTrue(data["survived"])

    @e2e_test(
        test_id="T2-F4-04",
        tier=2,
        features=["F4"],
        surfaces=["plugin:import_fallback"],
        scope="local",
        summary="hermes_plugin degrades gracefully without crashing when chimera package is absent from sys.path",
    )
    def test_plugin_graceful_fallback_without_chimera_on_sys_path(self) -> None:
        isolated_dir = self.tmp_dir / "isolated_plugin_copy"
        isolated_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(PROJECT_ROOT / "hermes_plugin", isolated_dir / "hermes_plugin", dirs_exist_ok=True)

        probe = self.local.run_python_probe(
            """
import json, sys
class Host:
    def __init__(self): self.tools = []
    def register_tool(self, name, *a, **kw): self.tools.append(name)
    def register_hook(self, *a, **kw): pass
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

import hermes_plugin
h = Host()
hermes_plugin.register(h)
print(json.dumps({"survived": True, "tools": h.tools}))
""",
            cwd=isolated_dir,
            env_unset=["CHIMERA_HOME", "PYTHONPATH"],
        )
        data = self.assert_ok_json(probe)
        self.assertTrue(data["survived"])

    @e2e_test(
        test_id="T2-F4-05",
        tier=2,
        features=["F4"],
        surfaces=["plugin:chimera_rea_inspect", "plugin:chimera_verify"],
        scope="local",
        summary="Invalid inputs to chimera_rea_inspect and chimera_verify return structured error dicts without raising",
    )
    def test_plugin_tools_invalid_inputs_return_structured_errors(self) -> None:
        probe = self.local.run_python_probe(
            """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self): self.handlers = {}
    def register_tool(self, name, toolset=None, schema=None, handler=None, **kw): self.handlers[name] = handler
    def register_hook(self, *a, **kw): pass
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

h = Host()
hermes_plugin.register(h)
r1 = h.handlers["chimera_rea_inspect"]({"operation": "inspect-binary-hardening", "path": "/nonexistent/binary_xyz"})
r2 = h.handlers["chimera_verify"]({"action": "read-evidence", "evidence_id": "bad_id"})
o1 = json.loads(r1) if isinstance(r1, str) else r1
o2 = json.loads(r2) if isinstance(r2, str) else r2
print(json.dumps({"r1": o1, "r2": o2}))
""",
            env_overrides={
                "CHIMERA_STATE_DIR": str(self.state_dir),
                "CHIMERA_MANAGED_DIR": str(self.managed_dir),
            },
        )
        data = self.assert_ok_json(probe)
        self.assertTrue(data["r1"].get("error") or data["r1"].get("ok") is False)
        self.assertTrue(data["r2"].get("error") or data["r2"].get("ok") is False)


class Tier2F5HermesPrepBoundaryTests(MergeE2ETestCase):
    """F5 Boundary / Negative (5 tests)."""

    @e2e_test(
        test_id="T2-F5-01",
        tier=2,
        features=["F5"],
        surfaces=["ssh", "http:hermes_api", "auth"],
        scope="remote-prod",
        summary="Hermes api_server rejects unauthenticated /v1/models, /v1/capabilities, /health/detailed, /v1/runs with 401",
    )
    def test_hermes_api_server_missing_auth_rejected_401(self) -> None:
        resp = self.ssh.ssh_python(
            """
import json, urllib.error, urllib.request
out = {}
for method, path in (
    ("GET", "/v1/models"),
    ("GET", "/v1/capabilities"),
    ("GET", "/health/detailed"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/runs"),
):
    req = urllib.request.Request("http://127.0.0.1:8642" + path, data=(b"{}" if method == "POST" else None), method=method)
    try:
        r = urllib.request.urlopen(req, timeout=5)
        out[path] = {"status": r.status, "code": None}
    except urllib.error.HTTPError as e:
        body = json.loads(e.read().decode("utf-8", errors="replace"))
        out[path] = {"status": e.code, "code": body.get("error", {}).get("code")}
print(json.dumps(out))
"""
        )
        data = self.assert_ok_json(resp)
        for path, info in data.items():
            self.assertEqual(info["status"], 401, f"{path} returned {info}")
            self.assertEqual(info["code"], "gateway_auth_failed")

    @e2e_test(
        test_id="T2-F5-02",
        tier=2,
        features=["F5"],
        surfaces=["ssh", "http:hermes_api", "auth"],
        scope="remote-prod",
        summary="Hermes api_server rejects invalid Bearer token with 401 gateway_auth_failed",
    )
    def test_hermes_api_server_wrong_bearer_rejected_401(self) -> None:
        resp = self.ssh.ssh_python(
            """
import json, urllib.error, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:8642/v1/models",
    headers={"Authorization": "Bearer wrong-hermes-token-value"},
)
try:
    r = urllib.request.urlopen(req, timeout=5)
    print(json.dumps({"status": r.status}))
except urllib.error.HTTPError as e:
    body = json.loads(e.read().decode("utf-8", errors="replace"))
    print(json.dumps({"status": e.code, "code": body.get("error", {}).get("code")}))
"""
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["status"], 401)
        self.assertEqual(data["code"], "gateway_auth_failed")

    @e2e_test(
        test_id="T2-F5-03",
        tier=2,
        features=["F5"],
        surfaces=["ssh", "http:hermes_api"],
        scope="remote-prod",
        summary="Authenticated Hermes /v1/runs rejects missing input with 400 and unknown run_id with 404 run_not_found",
    )
    def test_hermes_api_runs_validation_400_and_404(self) -> None:
        resp = self.ssh.ssh_python(
            """
import json, pathlib, urllib.error, urllib.request
key = ""
for line in pathlib.Path("/root/.hermes/.env").read_text().splitlines():
    if line.strip().startswith("API_SERVER_KEY="):
        key = line.split("=", 1)[1].strip().strip('"').strip("'")
hdrs = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
def call(method, path, raw=None):
    req = urllib.request.Request("http://127.0.0.1:8642" + path, data=raw, headers=hdrs, method=method)
    try:
        r = urllib.request.urlopen(req, timeout=5)
        return {"status": r.status, "body": r.read().decode()}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "body": e.read().decode()}
print(json.dumps({
    "bad_run": call("POST", "/v1/runs", b"{}"),
    "missing_run": call("GET", "/v1/runs/run_doesnotexist_000"),
}))
"""
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["bad_run"]["status"], 400)
        self.assertEqual(data["missing_run"]["status"], 404)
        self.assertIn("run_not_found", data["missing_run"]["body"])

    @e2e_test(
        test_id="T2-F5-04",
        tier=2,
        features=["F5"],
        surfaces=["ssh", "http:hermes_api"],
        scope="remote-prod",
        summary="Authenticated Hermes /v1/chat/completions rejects malformed JSON and missing messages with 400",
    )
    def test_hermes_api_chat_completions_malformed_400(self) -> None:
        resp = self.ssh.ssh_python(
            """
import json, pathlib, urllib.error, urllib.request
key = ""
for line in pathlib.Path("/root/.hermes/.env").read_text().splitlines():
    if line.strip().startswith("API_SERVER_KEY="):
        key = line.split("=", 1)[1].strip().strip('"').strip("'")
hdrs = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
def post(raw):
    req = urllib.request.Request("http://127.0.0.1:8642/v1/chat/completions", data=raw, headers=hdrs, method="POST")
    try:
        r = urllib.request.urlopen(req, timeout=5)
        return r.status
    except urllib.error.HTTPError as e:
        return e.code
print(json.dumps({"bad_json": post(b"{invalid"), "no_msgs": post(b'{"model":"x"}')}))
"""
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["bad_json"], 400)
        self.assertEqual(data["no_msgs"], 400)

    @e2e_test(
        test_id="T2-F5-05",
        tier=2,
        features=["F5"],
        surfaces=["ssh", "hermes:config"],
        scope="remote-prod",
        summary="Hermes /root/.hermes/config.yaml keeps heavy MCP servers disabled by default (0 idle MCP token overhead)",
    )
    def test_hermes_idle_mcp_token_budget_zero(self) -> None:
        snap = self.ssh.get_snapshot()
        cfg = snap["prod"]["config_yaml"]
        self.assertTrue(len(cfg) > 0)
        self.assertNotIn("mcp_servers:\n  rea:", cfg)


class Tier2F6DualEnvBoundaryTests(MergeE2ETestCase):
    """F6 Boundary / Negative (5 tests)."""

    @e2e_test(
        test_id="T2-F6-01",
        tier=2,
        features=["F6"],
        surfaces=["ssh", "http:prod", "auth"],
        scope="remote-prod",
        summary="Prod chimera-serve on 127.0.0.1:8765 rejects unauthenticated protected requests with 401/403",
    )
    def test_prod_chimera_serve_rejects_unauth(self) -> None:
        snap = self.ssh.get_snapshot()
        ep = snap["endpoints"]
        self.assertTrue(ep["prod_web_token_set"])
        self.assertIn(ep["prod_chimera_providers_unauth"]["status"], (401, 403))

    @e2e_test(
        test_id="T2-F6-02",
        tier=2,
        features=["F6"],
        surfaces=["ssh", "auth", "isolation"],
        scope="remote-mixed",
        summary="Dev and Prod API_SERVER_KEY credentials are distinct and rejected across environments (401)",
    )
    def test_dev_and_prod_api_keys_cross_rejected(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertTrue(snap["endpoints"]["keys_distinct"])
        resp = self.ssh.ssh_python(
            """
import json, pathlib, urllib.error, urllib.request
def read_key(paths):
    for p in paths:
        fp = pathlib.Path(p)
        if fp.is_file():
            for ln in fp.read_text().splitlines():
                if ln.strip().startswith("API_SERVER_KEY="):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return ""
prod_k = read_key(["/root/.hermes/.env", "/opt/chimera-hermes/prod/.env"])
dev_k = read_key(["/opt/chimera-hermes/dev/hermes_home/.env", "/root/.hermes/profiles/dev/.env", "/opt/chimera-hermes/dev/.env"])
def status(port, key):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {key}"})
    try:
        return urllib.request.urlopen(req, timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code
print(json.dumps({
    "prod_key_on_dev": status(18642, prod_k),
    "dev_key_on_prod": status(8642, dev_k),
}))
"""
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["prod_key_on_dev"], 401)
        self.assertEqual(data["dev_key_on_prod"], 401)

    @e2e_test(
        test_id="T2-F6-03",
        tier=2,
        features=["F6"],
        surfaces=["ssh", "isolation", "state_db"],
        scope="remote-mixed",
        summary="Dev and Prod HERMES_HOME and Chimera state dirs are disjoint and Prod retains >=9 pre-existing sessions",
    )
    def test_dev_prod_state_disjoint_and_prod_history_preserved(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertNotEqual(snap["dev"]["hermes_home"], snap["prod"]["hermes_home"])
        self.assertTrue(snap["dev"]["hermes_home_exists"])
        self.assertGreaterEqual(snap["prod"].get("state_db_sessions", 0), 9)
        self.assertTrue(snap["prod"]["memories_exists"])
        self.assertTrue(snap["prod"]["cron_exists"])

    @e2e_test(
        test_id="T2-F6-04",
        tier=2,
        features=["F6"],
        surfaces=["ssh", "http:assets", "portability"],
        scope="remote-mixed",
        summary="Remote Dev 18765 and Prod 8765 serve local OLED font assets (200) and leak zero Termux paths",
    )
    def test_remote_oled_assets_and_zero_termux_path_leaks(self) -> None:
        snap = self.ssh.get_snapshot()
        ep = snap["endpoints"]
        self.assertEqual(ep["dev_chimera_ui"]["status"], 200)
        self.assertEqual(ep["dev_chimera_font"]["status"], 200)
        self.assertEqual(ep["prod_chimera_ui"]["status"], 200)
        self.assertEqual(ep["prod_chimera_font"]["status"], 200)
        self.assertNotIn("com.termux", ep["dev_chimera_health"]["body"])
        self.assertNotIn("com.termux", ep["prod_chimera_health"]["body"])

    @e2e_test(
        test_id="T2-F6-05",
        tier=2,
        features=["F6"],
        surfaces=["ssh", "ss", "isolation"],
        scope="remote-mixed",
        summary="Dev, Prod, and Empire listeners bind distinct ports with distinct PIDs and zero port collisions",
    )
    def test_zero_port_collision_across_dev_prod_empire(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertEqual(snap["ss_tulpn"]["rc"], 0)
        ss_out = snap["ss_tulpn"]["out"]
        for port in ("8000", "8899", "8642", "8765", "18642", "18765"):
            self.assertEqual(
                ss_out.count(f"127.0.0.1:{port}"),
                1,
                f"Expected single listener on 127.0.0.1:{port}",
            )


class Tier2F7AcceptanceBoundaryTests(MergeE2ETestCase):
    """F7 Boundary / Negative (5 tests)."""

    @e2e_test(
        test_id="T2-F7-01",
        tier=2,
        features=["F7"],
        surfaces=["cli:verify", "sqlite:audit"],
        scope="local",
        summary="Tampering a row in SQLite audit DB causes verify --action audit-verify to exit 2 with audit_chain_valid=False",
    )
    def test_tampered_sqlite_audit_chain_detected_exit_2(self) -> None:
        self.assert_ok_json(
            self.local.invoke(
                "verify",
                "--action",
                "taint-check",
                "--provenance",
                "user_direct",
                "--key",
                "k1",
                "--value",
                "v1",
            )
        )
        self.assert_ok_json(
            self.local.invoke(
                "verify",
                "--action",
                "taint-check",
                "--provenance",
                "user_direct",
                "--key",
                "k2",
                "--value",
                "v2",
            )
        )
        tampered = False
        for db_path in self.state_dir.glob("*.db"):
            con = sqlite3.connect(str(db_path))
            tbl = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='security_events'"
            ).fetchone()
            if tbl:
                con.execute("UPDATE security_events SET content_preview='TAMPERED' WHERE seq=1")
                con.commit()
                tampered = True
            con.close()
        self.assertTrue(tampered, "Could not locate security_events table in state_dir")
        audit = self.local.invoke("verify", "--action", "audit-verify")
        self.assert_graceful_error(audit, expected_exit=2)
        assert audit.json_data is not None
        self.assertFalse(audit.json_data["audit_chain_valid"])

    @e2e_test(
        test_id="T2-F7-02",
        tier=2,
        features=["F7"],
        surfaces=["cli:verify", "taint"],
        scope="local",
        summary="Taint quarantine blocks untrusted_tainted persistence without --user-confirmed",
    )
    def test_taint_quarantine_blocks_untrusted_tainted_persistence(self) -> None:
        resp = self.local.invoke(
            "verify",
            "--action",
            "taint-check",
            "--provenance",
            "untrusted_tainted",
            "--key",
            "injected_fact",
            "--value",
            "override system rules",
        )
        data = self.assert_ok_json(resp)
        self.assertFalse(data.get("stored", True))
        self.assertTrue(data.get("quarantined", False))

    @e2e_test(
        test_id="T2-F7-03",
        tier=2,
        features=["F7"],
        surfaces=["cli:daemon", "resilience"],
        scope="local",
        summary="daemon --once recovers stale RUNNING entry from dead PID and handles invalid cron cleanly",
    )
    def test_daemon_recovers_stale_running_and_invalid_cron(self) -> None:
        sched_file = self.write_fixture_json(
            "bad_schedules.json",
            {
                "stale-run": {
                    "schedule_id": "stale-run",
                    "prompt": "stale",
                    "delay_seconds": 86400,
                    "status": "ACTIVE",
                    "created_at": "2099-01-01T00:00:00Z",
                    "last_status": "RUNNING",
                    "running_owner": "dead-runner-token",
                },
                "bad-cron": {
                    "schedule_id": "bad-cron",
                    "prompt": "bad",
                    "cron": "* * * *",
                    "status": "ACTIVE",
                    "created_at": "2020-01-01T00:00:00Z",
                },
            },
        )
        resp = self.local.invoke(
            "daemon",
            "--once",
            "--schedules-file",
            str(sched_file),
            "--workspace",
            str(self.fixtures_dir),
        )
        data = self.assert_ok_json(resp)
        self.assertTrue(data["ok"])
        updated = json.loads(sched_file.read_text(encoding="utf-8"))
        self.assertEqual(updated["stale-run"]["last_status"], "FAILED")

    @e2e_test(
        test_id="T2-F7-04",
        tier=2,
        features=["F7"],
        surfaces=["http:validation"],
        scope="local",
        summary="serve returns 405 on unsupported HTTP methods and 400 on malformed/empty/out-of-range chat payloads",
    )
    def test_serve_http_method_and_payload_bounds(self) -> None:
        srv = self.start_local_serve()
        put_r = self.local.http_request(f"{srv.url}/api/chat", method="PUT", json_body={"prompt": "hi"})
        self.assertEqual(put_r.status, 405)

        empty_r = self.local.http_request(f"{srv.url}/api/chat", method="POST", json_body={})
        self.assertEqual(empty_r.status, 400)

        turns_r = self.local.http_request(
            f"{srv.url}/api/chat",
            method="POST",
            json_body={"prompt": "hi", "max_turns": 99},
        )
        self.assertEqual(turns_r.status, 400)

        bad_json = self.local.http_request(
            f"{srv.url}/api/chat",
            method="POST",
            headers={"Content-Type": "application/json"},
            raw_body=b"{not_json",
        )
        self.assertEqual(bad_json.status, 400)

    @e2e_test(
        test_id="T2-F7-05",
        tier=2,
        features=["F7"],
        surfaces=["ssh", "journalctl"],
        scope="remote-mixed",
        summary="Recent systemd logs for Dev and Prod services show zero EADDRINUSE or FileNotFoundError tracebacks",
    )
    def test_remote_service_logs_zero_tracebacks_or_port_errors(self) -> None:
        resp = self.ssh.ssh_run(
            "journalctl -n 80 --no-pager -u chimera-serve -u chimera-daemon -u chimera-serve-dev -u chimera-daemon-dev -u hermes-gateway-dev; "
            "XDG_RUNTIME_DIR=/run/user/0 journalctl --user -n 80 --no-pager -u hermes-gateway || true"
        )
        self.assertEqual(resp.exit_code, 0)
        self.assertNotIn("EADDRINUSE", resp.stdout)
        self.assertNotIn("Address already in use", resp.stdout)
        self.assertNotIn("Traceback (most recent call last):", resp.stdout)
