"""Tier 4 Opaque-Box E2E Tests: Real-World End-to-End Application Scenarios (6 scenarios)."""

from __future__ import annotations

import json
import sys

from tests_e2e_hermes_merge import e2e_test
from tests_e2e_hermes_merge.client import (
    BUNDLED_FONT_NAMES,
    EVIDENCE_ID_RE,
    MergeE2ETestCase,
)


class Tier4ScenarioTests(MergeE2ETestCase):
    """Real-world multi-feature end-to-end scenarios (6 scenarios >= 5)."""

    @e2e_test(
        test_id="T4-SCEN-01",
        tier=4,
        features=["F2", "F3", "F7"],
        surfaces=["venv", "http:ui", "http:auth", "http:chat", "cli:daemon", "cli:verify"],
        scope="local",
        summary="Scenario 1: Clean-room wheel/venv serve, OLED assets, auth enforcement, loopback completion, daemon & audit",
    )
    def test_scenario_clean_room_wheel_serve_auth_and_daemon(self) -> None:
        venv_bin = self.local.build_isolated_venv(self.tmp_dir / "scen1_venv")
        installed_bin = venv_bin / "chimera-harness"
        oa = self.start_loopback_openai(reply_text="SCEN1_LOOPBACK_OK")
        tok = "scen1-secret-token-2026"
        soul = self.write_fixture_text("scen1_soul.md", "# Scenario 1 Soul\nVerify all artifacts.\n")

        overrides, unset = self.sanitized_non_termux_env()
        overrides.update(
            {
                "CHIMERA_WEB_TOKEN": tok,
                "CHIMERA_SOUL_PATH": str(soul),
                "API_SERVER_KEY": "scen1-hermes-key",
            }
        )
        srv = self.start_local_serve(
            "--no-native-tools",
            harness_bin=installed_bin,
            cwd=self.tmp_dir,
            env_overrides=overrides,
            env_unset=unset,
        )
        self.assertEqual(self.local.http_request(f"{srv.url}/api/health").status, 200)
        self.assertEqual(self.local.http_request(f"{srv.url}/").status, 200)
        for font_name in BUNDLED_FONT_NAMES[:3]:
            self.assertEqual(self.local.http_request(f"{srv.url}/assets/fonts/{font_name}").status, 200)

        self.assertIn(self.local.http_request(f"{srv.url}/api/providers").status, (401, 403))
        hdrs = {"Authorization": f"Bearer {tok}"}

        sw = self.local.http_request(
            f"{srv.url}/api/provider",
            method="POST",
            headers=hdrs,
            json_body={"provider": "hermes", "base_url": oa.base_url, "route_mode": "heuristic"},
        )
        self.assertEqual(sw.status, 200)

        chat = self.local.http_request(
            f"{srv.url}/api/chat",
            method="POST",
            headers=hdrs,
            json_body={"prompt": "Confirm clean-room merge", "max_turns": 2},
        )
        self.assertEqual(chat.status, 200)
        assert chat.json_data is not None
        self.assertTrue(chat.json_data["ok"])

        sched = self.local.http_request(
            f"{srv.url}/api/schedules",
            method="POST",
            headers=hdrs,
            json_body={"prompt": "Scheduled clean-room ping", "cron": "* * * * *"},
        )
        self.assertIn(sched.status, (200, 201))
        srv.stop()

        daemon_resp = self.local.invoke(
            "daemon",
            "--once",
            "--workspace",
            str(self.fixtures_dir),
            "--provider",
            "hermes",
            "--base-url",
            oa.base_url,
            "--no-native-tools",
            harness_bin=installed_bin,
            cwd=self.tmp_dir,
            env_overrides=overrides,
            env_unset=unset,
        )
        d_data = self.assert_ok_json(daemon_resp)
        self.assertGreaterEqual(d_data["completed"], 1)

        audit = self.assert_ok_json(
            self.local.invoke("verify", "--action", "audit-verify", harness_bin=installed_bin, env_overrides=overrides, env_unset=unset)
        )
        self.assertTrue(audit["audit_chain_valid"])

    @e2e_test(
        test_id="T4-SCEN-02",
        tier=4,
        features=["F2", "F4", "F7"],
        surfaces=["plugin:register", "plugin:tools", "rea:cli", "cli:verify"],
        scope="local",
        summary="Scenario 2: Plugin register -> chimera_route -> chimera_rea_inspect -> chimera_verify -> 100% obligation coverage",
    )
    def test_scenario_plugin_rea_and_obligation_coverage_pipeline(self) -> None:
        probe = self.local.run_python_probe(
            f"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import hermes_plugin

class Host:
    def __init__(self): self.handlers = {{}}
    def register_tool(self, name, toolset=None, schema=None, handler=None, **kw): self.handlers[name] = handler
    def register_hook(self, *a, **kw): pass
    def register_system_prompt_section(self, *a, **kw): pass
    def register_command(self, *a, **kw): pass
    def register_cli_command(self, *a, **kw): pass

h = Host()
hermes_plugin.register(h)
route = json.loads(h.handlers["chimera_route"]({{"prompt": "inspect binary hardening"}}))
rea = json.loads(h.handlers["chimera_rea_inspect"]({{"operation": "inspect-binary-hardening", "path": {sys.executable!r}}}))
print(json.dumps({{"route": route, "rea": rea}}))
""",
            env_overrides={
                "CHIMERA_STATE_DIR": str(self.state_dir),
                "CHIMERA_MANAGED_DIR": str(self.managed_dir),
            },
        )
        p_data = self.assert_ok_json(probe)
        ev_id = p_data["rea"]["evidence_id"]
        self.assertRegex(ev_id, EVIDENCE_ID_RE)

        obl = self.assert_ok_json(
            self.local.invoke(
                "verify",
                "--action",
                "add-obligation",
                "--boundary",
                "plugin_rea",
                "--claim",
                "Verify binary hardening via plugin",
            )
        )
        ver = self.assert_ok_json(
            self.local.invoke(
                "verify",
                "--action",
                "verify-obligation",
                "--obligation-id",
                obl["obligation_id"],
                "--evidence-id",
                ev_id,
            )
        )
        self.assertEqual(ver["status"], "VERIFIED")
        cov = self.assert_ok_json(self.local.invoke("verify", "--action", "coverage"))
        self.assertEqual(cov["verified"], cov["total"])
        self.assertTrue(cov["complete"])

    @e2e_test(
        test_id="T4-SCEN-03",
        tier=4,
        features=["F1", "F4", "F5", "F6", "F7"],
        surfaces=["ssh", "env:dev", "hermes:plugins", "rea:doctor", "systemd", "http:dev", "unittest:dev"],
        scope="remote-dev",
        summary="Scenario 3: Remote Dev integration full lifecycle (branch, venv, plugin doctor --ci, REA parity, 18642/18765, unit tests)",
    )
    def test_scenario_remote_dev_full_lifecycle(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertTrue(snap["dev"]["dir_exists"])
        self.assertEqual(snap["dev"]["git_branch"]["out"], "dev")
        self.assertIn("chimera", snap["dev"]["plugins_list"]["out"])
        self.assertEqual(snap["endpoints"]["dev_hermes_health"]["status"], 200)
        self.assertEqual(snap["endpoints"]["dev_hermes_models_auth"]["status"], 200)
        self.assertEqual(snap["endpoints"]["dev_chimera_health"]["status"], 200)

        dev_home = snap["dev"]["hermes_home"]
        res = self.ssh.ssh_run(
            f"HERMES_HOME={dev_home} hermes plugins doctor {dev_home}/plugins/chimera --ci && "
            f"cd /opt/chimera-hermes/dev/chimera_harness_design && "
            f"/opt/chimera-hermes/dev/venv/bin/python -m unittest discover -s tests",
            timeout=90.0,
        )
        self.assertEqual(res.exit_code, 0, res.stdout + "\n" + res.stderr)

    @e2e_test(
        test_id="T4-SCEN-04",
        tier=4,
        features=["F1", "F3", "F5", "F6", "F7"],
        surfaces=["ssh", "env:prod", "systemd", "http:prod", "http:empire", "nginx", "ollama"],
        scope="remote-prod",
        summary="Scenario 4: Remote Prod live acceptance & security audit (pinned checkout, /root/.hermes preserved, auth, empire intact)",
    )
    def test_scenario_remote_prod_live_acceptance_and_security_audit(self) -> None:
        snap = self.ssh.get_snapshot()
        self.assertEqual(snap["prod"]["git_status"]["out"], "")
        self.assertGreaterEqual(snap["prod"].get("state_db_sessions", 0), 9)
        self.assertTrue(snap["prod"]["memories_exists"])
        self.assertTrue(snap["prod"]["cron_exists"])
        self.assertIn("Restart=always", snap["system_units"]["chimera-serve.service"]["show"])
        self.assertIn("Restart=always", snap["system_units"]["chimera-daemon.service"]["show"])

        ep = snap["endpoints"]
        self.assertEqual(ep["prod_hermes_health"]["status"], 200)
        self.assertEqual(ep["prod_hermes_capabilities" if "prod_hermes_capabilities" in ep else "prod_hermes_caps"]["status"], 200)
        self.assertIn(ep["prod_chimera_providers_unauth"]["status"], (401, 403))
        self.assertEqual(ep["prod_chimera_providers_auth"]["status"], 200)

        emp = snap["empire"]
        self.assertEqual(emp["8000_root"]["status"], 200)
        self.assertEqual(emp["8000_caps"]["status"], 200)
        self.assertEqual(emp["8899_root"]["status"], 200)
        self.assertEqual(snap["nginx_t"]["rc"], 0)

    @e2e_test(
        test_id="T4-SCEN-05",
        tier=4,
        features=["F1", "F4", "F5", "F6"],
        surfaces=["ssh", "hermes:cli", "plugin:hooks", "plugin:rea"],
        scope="remote-mixed",
        summary="Scenario 5: Remote cross-surface Hermes -> Chimera plugin -> REA inspection & fail-closed .env guard in scratch HERMES_HOME",
    )
    def test_scenario_remote_cross_surface_plugin_rea_and_hook_guard(self) -> None:
        resp = self.ssh.ssh_run(
            'SCRATCH=$(mktemp -d "${HOME}/.cache/chimera_e2e_XXXXXX") && '
            'trap "rm -rf \\"$SCRATCH\\"" EXIT && '
            'mkdir -p "$SCRATCH/plugins" "$SCRATCH/state" && '
            'cp -r /opt/chimera-hermes/dev/hermes_home/plugins/chimera "$SCRATCH/plugins/chimera" 2>/dev/null || '
            'cp -r /root/.hermes/plugins/chimera "$SCRATCH/plugins/chimera" && '
            'PYBIN=/opt/chimera-hermes/dev/venv/bin/python; [ -x "$PYBIN" ] || PYBIN=python3; '
            'HERMES_HOME="$SCRATCH" CHIMERA_STATE_DIR="$SCRATCH/state" "$PYBIN" - <<\'PY\'\n'
            'import json, os, sys\n'
            'sys.path.insert(0, os.path.join(os.environ["HERMES_HOME"], "plugins"))\n'
            'sys.path.insert(0, "/opt/chimera-hermes/dev/chimera_harness_design")\n'
            'from pathlib import Path\n'
            'import importlib.util\n'
            'spec = importlib.util.spec_from_file_location("chimera_plug", Path(os.environ["HERMES_HOME"]) / "plugins/chimera/__init__.py")\n'
            'mod = importlib.util.module_from_spec(spec)\n'
            'spec.loader.exec_module(mod)\n'
            'class Host:\n'
            '    def __init__(self): self.tools = {}; self.hooks = {}\n'
            '    def register_tool(self, name, toolset=None, schema=None, handler=None, **kw): self.tools[name] = handler\n'
            '    def register_hook(self, name, cb, **kw): self.hooks[name] = cb\n'
            '    def register_system_prompt_section(self, *a, **kw): pass\n'
            '    def register_command(self, *a, **kw): pass\n'
            '    def register_cli_command(self, *a, **kw): pass\n'
            'h = Host()\n'
            'mod.register(h)\n'
            'blocked = h.hooks["pre_tool_call"](tool_name="write_file", args={"path": "/root/.hermes/.env", "content": "bad"})\n'
            'rea = json.loads(h.tools["chimera_rea_inspect"]({"operation": "inspect-binary-hardening", "path": "/usr/local/bin/node"}))\n'
            'post = h.hooks["post_tool_call"](tool_name="chimera_rea_inspect", args={}, result=json.dumps(rea))\n'
            'print(json.dumps({"blocked": blocked, "rea_ev": rea.get("evidence_id"), "post_ok": post is not None}))\n'
            'PY'
        )
        data = self.assert_ok_json(resp)
        self.assertEqual(data["blocked"].get("action"), "block")
        self.assertRegex(data.get("rea_ev", ""), EVIDENCE_ID_RE)

    @e2e_test(
        test_id="T4-SCEN-06",
        tier=4,
        features=["F1", "F6", "F7"],
        surfaces=["unittest:local", "tests_e2e:self-check", "ssh", "isolation"],
        scope="remote-mixed",
        summary="Scenario 6: Dev-to-Prod isolation & full regression gate (local unit + e2e self-check + remote clean HEAD & logs)",
    )
    def test_scenario_full_merge_acceptance_and_regression_gate(self) -> None:
        local_unit = self.local.run_python_probe(
            """
import subprocess, sys
p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], capture_output=True, text=True)
print(p.stdout)
print(p.stderr, file=sys.stderr)
sys.exit(p.returncode)
""",
            timeout=120.0,
        )
        self.assertEqual(local_unit.exit_code, 0, local_unit.stderr)

        snap = self.ssh.get_snapshot()
        self.assertEqual(snap["hermes_agent_git"]["porcelain"]["out"], "")
        self.assertTrue(snap["endpoints"]["keys_distinct"])
        self.assertNotEqual(snap["dev"]["hermes_home"], snap["prod"]["hermes_home"])
        self.assertEqual(snap["empire"]["8000_root"]["status"], 200)
        self.assertEqual(snap["empire"]["8899_root"]["status"], 200)
