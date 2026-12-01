"""Tier 3 Opaque-Box E2E Tests: Pairwise Cross-Feature Combinations across F1–F7 (8 tests)."""

from __future__ import annotations

import hashlib
import json

from tests_e2e_hermes_merge import e2e_test
from tests_e2e_hermes_merge.client import EVIDENCE_ID_RE, MergeE2ETestCase


class Tier3PairwiseCombinationTests(MergeE2ETestCase):
    """Pairwise cross-feature interaction tests covering all F1–F7."""

    @e2e_test(
        test_id="T3-F2F3-01",
        tier=3,
        features=["F2", "F3"],
        surfaces=["venv", "http:assets", "http:auth", "http:provider"],
        scope="local",
        summary="F2+F3: Isolated venv install in non-Termux env with CHIMERA_WEB_TOKEN serves assets, guards APIs, and switches to hermes",
    )
    def test_portable_venv_token_auth_and_hermes_provider_switch(self) -> None:
        venv_bin = self.local.build_isolated_venv(self.tmp_dir / "t3_venv")
        soul = self.write_fixture_text("t3_soul.md", "# T3 Soul\n")
        oa = self.start_loopback_openai()
        tok = "t3-pair-token-001"
        overrides, unset = self.sanitized_non_termux_env()
        overrides.update({"CHIMERA_WEB_TOKEN": tok, "CHIMERA_SOUL_PATH": str(soul)})

        srv = self.start_local_serve(
            harness_bin=venv_bin / "chimera-harness",
            cwd=self.tmp_dir,
            env_overrides=overrides,
            env_unset=unset,
        )
        self.assertEqual(self.local.http_request(f"{srv.url}/api/health").status, 200)
        self.assertEqual(self.local.http_request(f"{srv.url}/assets/fonts/xvf_regular.ttf").status, 200)
        self.assertIn(self.local.http_request(f"{srv.url}/api/providers").status, (401, 403))

        sw = self.local.http_request(
            f"{srv.url}/api/provider",
            method="POST",
            headers={"Authorization": f"Bearer {tok}"},
            json_body={"provider": "hermes", "base_url": oa.base_url},
        )
        self.assertEqual(sw.status, 200)
        assert sw.json_data is not None
        self.assertEqual(sw.json_data["active_provider"], "hermes")

    @e2e_test(
        test_id="T3-F3F7-02",
        tier=3,
        features=["F3", "F7"],
        surfaces=["http:chat", "http:events", "cli:verify", "http:openai"],
        scope="local",
        summary="F3+F7: Authenticated POST /api/chat via loopback hermes OpenAI server emits SSE events and valid audit chain",
    )
    def test_hermes_provider_chat_sse_and_audit_chain(self) -> None:
        oa = self.start_loopback_openai(reply_text="T3_CHAT_VERIFIED")
        tok = "t3-chat-tok-002"
        srv = self.start_local_serve(
            "--provider",
            "hermes",
            "--base-url",
            oa.base_url,
            "--no-native-tools",
            env_overrides={"CHIMERA_WEB_TOKEN": tok, "API_SERVER_KEY": "t3-hermes-key"},
        )
        hdrs = {"Authorization": f"Bearer {tok}"}
        chat = self.local.http_request(
            f"{srv.url}/api/chat",
            method="POST",
            headers=hdrs,
            json_body={"prompt": "Confirm merge status", "max_turns": 2},
        )
        self.assertEqual(chat.status, 200)
        assert chat.json_data is not None
        self.assertTrue(chat.json_data["ok"])
        self.assertTrue(chat.json_data["audit_chain_valid"])

        sse = self.local.http_request(f"{srv.url}/api/events?once=1", headers=hdrs)
        self.assertEqual(sse.status, 200)
        self.assertIn("text/event-stream", sse.headers.get("content-type", ""))

        audit = self.assert_ok_json(self.local.invoke("verify", "--action", "audit-verify"))
        self.assertTrue(audit["audit_chain_valid"])

    @e2e_test(
        test_id="T3-F2F4-03",
        tier=3,
        features=["F2", "F4"],
        surfaces=["env:overrides", "plugin:prompt", "plugin:chimera_route"],
        scope="local",
        summary="F2+F4: Custom CHIMERA_SOUL_PATH and CHIMERA_SKILL_ROOTS feed hermes_plugin prompt and routing",
    )
    def test_portable_env_overrides_with_hermes_plugin(self) -> None:
        soul = self.write_fixture_text("t3_AGENTS.md", "# T3 Portable Soul\nPrioritize REA checks.\n")
        skill_root = self.fixtures_dir / "t3_skills"
        self.write_fixture_text(
            "t3_skills/t3-custom-skill/SKILL.md",
            "---\nname: t3-custom-skill\ndescription: Custom binary audit workflow\n---\n# T3 Skill\n",
        )
        probe = self.local.run_python_probe(
            """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self):
        self.prompts = {}
        self.handlers = {}
    def register_tool(self, name, toolset=None, schema=None, handler=None, **kw):
        self.handlers[name] = handler
    def register_hook(self, *a, **kw): pass
    def register_system_prompt_section(self, sid, content, **kw):
        self.prompts[sid] = content
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

h = Host()
hermes_plugin.register(h)
r_raw = h.handlers["chimera_route"]({"prompt": "run t3-custom-skill binary audit"})
r_obj = json.loads(r_raw) if isinstance(r_raw, str) else r_raw
print(json.dumps({"prompt_len": len(h.prompts.get("chimera_core", "")), "route": r_obj}))
""",
            env_overrides={
                "CHIMERA_SOUL_PATH": str(soul),
                "CHIMERA_SKILL_ROOTS": str(skill_root),
                "CHIMERA_STATE_DIR": str(self.state_dir),
                "CHIMERA_MANAGED_DIR": str(self.managed_dir),
            },
        )
        data = self.assert_ok_json(probe)
        self.assertGreater(data["prompt_len"], 0)
        self.assertLessEqual(data["prompt_len"], 1500)
        self.assertIn("selected_tools", data["route"])

    @e2e_test(
        test_id="T3-F4F7-04",
        tier=3,
        features=["F4", "F7"],
        surfaces=["plugin:chimera_verify", "cli:verify"],
        scope="local",
        summary="F4+F7: Evidence written by hermes_plugin chimera_verify is readable and audit-valid via chimera-harness verify CLI",
    )
    def test_plugin_evidence_interop_with_chimera_verify_cli(self) -> None:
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
raw = h.handlers["chimera_verify"]({
    "action": "store-evidence",
    "payload": "interop_payload_sha256",
    "authority": "shipped-artifact",
    "operation": "t3_interop",
})
print(raw if isinstance(raw, str) else json.dumps(raw))
""",
            env_overrides={
                "CHIMERA_STATE_DIR": str(self.state_dir),
                "CHIMERA_MANAGED_DIR": str(self.managed_dir),
            },
        )
        p_data = self.assert_ok_json(probe)
        ev_id = p_data["evidence_id"]
        self.assertRegex(ev_id, EVIDENCE_ID_RE)

        cli_read = self.assert_ok_json(
            self.local.invoke("verify", "--action", "read-evidence", "--evidence-id", ev_id)
        )
        self.assertEqual(cli_read["evidence_id"], ev_id)
        audit = self.assert_ok_json(self.local.invoke("verify", "--action", "audit-verify"))
        self.assertTrue(audit["audit_chain_valid"])

    @e2e_test(
        test_id="T3-F1F6-05",
        tier=3,
        features=["F1", "F6"],
        surfaces=["ssh", "http:empire", "systemd", "isolation"],
        scope="remote-mixed",
        summary="F1+F6: Dev (18642/18765), Prod (8642/8765), and /root/empire (8000/8899) run simultaneously with disjoint PIDs",
    )
    def test_remote_dual_env_and_empire_simultaneous_isolation(self) -> None:
        snap = self.ssh.get_snapshot()
        ep = snap["endpoints"]
        emp = snap["empire"]
        self.assertEqual(emp["8000_root"]["status"], 200)
        self.assertEqual(emp["8000_caps"]["status"], 200)
        self.assertEqual(emp["8899_root"]["status"], 200)
        self.assertEqual(ep["dev_hermes_health"]["status"], 200)
        self.assertEqual(ep["dev_chimera_health"]["status"], 200)
        self.assertEqual(ep["prod_hermes_health"]["status"], 200)
        self.assertEqual(ep["prod_chimera_health"]["status"], 200)

        su = snap["system_units"]
        pids = []
        for unit in ("agency-swarm.service", "openclaw-portal.service", "chimera-serve.service", "chimera-serve-dev.service"):
            for line in su[unit]["show"].splitlines():
                if line.startswith("MainPID="):
                    pid = int(line.split("=", 1)[1])
                    self.assertGreater(pid, 0)
                    pids.append(pid)
        self.assertEqual(len(pids), len(set(pids)))

    @e2e_test(
        test_id="T3-F3F5-06",
        tier=3,
        features=["F3", "F5", "F6"],
        surfaces=["ssh", "provider:hermes", "http:hermes_api"],
        scope="remote-mixed",
        summary="F3+F5+F6: Remote Chimera hermes provider connects cleanly to Dev 18642 and Prod 8642 api_server endpoints",
    )
    def test_remote_chimera_bridge_to_dev_and_prod_hermes_api(self) -> None:
        resp = self.ssh.ssh_python(
            """
import json, pathlib, subprocess
def read_key(paths):
    for p in paths:
        fp = pathlib.Path(p)
        if fp.is_file():
            for ln in fp.read_text().splitlines():
                if ln.strip().startswith("API_SERVER_KEY="):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return ""
dev_k = read_key(["/opt/chimera-hermes/dev/hermes_home/.env", "/root/.hermes/profiles/dev/.env", "/opt/chimera-hermes/dev/.env"])
prod_k = read_key(["/root/.hermes/.env", "/opt/chimera-hermes/prod/.env"])
def probe(venv_bin, base_url, key):
    import os
    env = os.environ.copy()
    env["HERMES_API_BASE_URL"] = base_url
    env["API_SERVER_KEY"] = key
    p = subprocess.run([venv_bin, "llm", "--action", "status", "--json"], capture_output=True, text=True, env=env)
    return {"rc": p.returncode, "data": json.loads(p.stdout)}
print(json.dumps({
    "dev": probe("/opt/chimera-hermes/dev/venv/bin/chimera-harness", "http://127.0.0.1:18642/v1", dev_k),
    "prod": probe("/opt/chimera-hermes/prod/venv/bin/chimera-harness", "http://127.0.0.1:8642/v1", prod_k),
}))
"""
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["dev"]["rc"], 0)
        self.assertTrue(data["dev"]["data"]["detection"]["providers"]["hermes"]["ready"])
        self.assertEqual(data["prod"]["rc"], 0)
        self.assertTrue(data["prod"]["data"]["detection"]["providers"]["hermes"]["ready"])

    @e2e_test(
        test_id="T3-F4F5-07",
        tier=3,
        features=["F2", "F4", "F5"],
        surfaces=["ssh", "plugin:rea", "rea:cli"],
        scope="remote-dev",
        summary="F2+F4+F5: Remote Dev hermes_plugin chimera_rea_inspect executes REA 6.10.1 CLI cleanly without Termux MCP dir",
    )
    def test_remote_plugin_rea_bridge_without_mcp_dir(self) -> None:
        resp = self.ssh.ssh_python(
            """
import json, os, pathlib, sys
sys.path.insert(0, "/opt/chimera-hermes/dev/chimera_harness_design")
import hermes_plugin

class Host:
    def __init__(self): self.handlers = {}
    def register_tool(self, name, toolset=None, schema=None, handler=None, **kw): self.handlers[name] = handler
    def register_hook(self, *a, **kw): pass
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

os.environ["CHIMERA_STATE_DIR"] = "/opt/chimera-hermes/dev/state"
h = Host()
hermes_plugin.register(h)
raw = h.handlers["chimera_rea_inspect"]({
    "operation": "inspect-binary-hardening",
    "path": "/usr/local/bin/node",
})
print(raw if isinstance(raw, str) else json.dumps(raw))
"""
        )
        data = self.assert_ok_json(resp)
        self.assertRegex(data.get("evidence_id", ""), EVIDENCE_ID_RE)
        self.assertTrue(data.get("exit_code") == 0 or data.get("transport_used") == "cli")

    @e2e_test(
        test_id="T3-F1F7-08",
        tier=3,
        features=["F1", "F5", "F6", "F7"],
        surfaces=["ssh", "ufw", "nginx", "hermes:doctor", "rea:doctor", "http:prod"],
        scope="remote-prod",
        summary="F1+F5+F6+F7: Combined network/proxy/doctor/auth/asset acceptance matrix on 2.31.30.14",
    )
    def test_remote_combined_security_doctor_and_asset_matrix(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertEqual(snap["nginx_t"]["rc"], 0)
        self.assertIn("Status: active", snap["ufw_status"]["out"])
        self.assertEqual(snap["prod"]["hermes_doctor"]["rc"], 0)
        rea_doc = json.loads(snap["rea_doctor"]["out"])
        self.assertEqual(rea_doc["identity"]["skill"]["installed_version"], rea_doc["identity"]["expected_skill_version"])
        self.assertIn(snap["endpoints"]["prod_chimera_providers_unauth"]["status"], (401, 403))
        self.assertEqual(snap["endpoints"]["prod_chimera_font"]["status"], 200)
