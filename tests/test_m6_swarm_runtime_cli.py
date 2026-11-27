"""Unit and integration tests for M6: Layer 6 Swarm, ChimeraHarness Runtime & CLI."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chimera.cli import main as cli_main
from chimera.layer2_context import resolve_default_rea_mcp_dir
from chimera.layer5_tools import GateRejectedError
from chimera.layer6_swarm import (
    DAGWorkboardBridge,
    SwarmBoardCoordinator,
    SwarmMonitor,
    SwarmSupervisor,
    WorkflowRunner,
    channel_mentions,
    mentions_of,
)
from chimera.runtime import ChimeraHarness


class _TempTestCase(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m6_test_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name).resolve()
        self.state_dir = self.tmp_dir / "state"
        self.managed_dir = self.tmp_dir / "managed"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir.mkdir(parents=True, exist_ok=True)


class TestLayer6Swarm(_TempTestCase):
    def test_supervisor_briefing_archive_dispatch_heartbeat_handoff_ipc(self) -> None:
        tw_root = self.tmp_dir / "tw"
        sup = SwarmSupervisor(tw_root)
        notes = "\n".join(f"Note line {i:03d}" for i in range(140))
        notes_file = self.tmp_dir / "notes.txt"
        notes_file.write_text(notes, encoding="utf-8")

        res = sup.init_agent(
            "exec_1",
            "Executor",
            "Implement Layer 6 cleanly",
            constraints=["NO_ROOT_TMP", "READ_ONLY_TESTS_E2E"],
            notes_file=notes_file,
        )
        self.assertTrue(res["archived"])
        self.assertIsNotNone(res["archive_path"])
        self.assertLessEqual(res["line_count"], 100)
        b_txt = Path(res["briefing_path"]).read_text(encoding="utf-8")
        self.assertIn("🔒 My Identity", b_txt)
        self.assertIn("🔒 Key Constraints", b_txt)
        self.assertIn("NO_ROOT_TMP", b_txt)
        self.assertIn("READ_ONLY_TESTS_E2E", b_txt)
        self.assertTrue(Path(res["archive_path"]).is_file())

        d1 = sup.dispatch("exec_1", "Task alpha", timestamp="2026-11-19T01:00:00Z")
        d2 = sup.dispatch("exec_1", "Task alpha", timestamp="2026-11-19T01:05:00Z")
        d3 = sup.dispatch("exec_1", "Task beta", timestamp="2026-11-19T01:06:00Z")
        self.assertTrue(d1["appended"])
        self.assertTrue(d2["deduplicated"])
        self.assertEqual(d2["entry_count"], 1)
        self.assertTrue(d3["appended"])
        self.assertEqual(d3["entry_count"], 2)

        hb1 = sup.heartbeat(
            "exec_1", status_note="working", timestamp="2026-11-19T01:00:00Z"
        )
        self.assertFalse(hb1["stalled"])
        hb2 = sup.heartbeat(
            "exec_1",
            status_note="delayed",
            timestamp="2026-11-19T01:10:00Z",
            check_stall=True,
            stall_threshold_sec=300,
        )
        self.assertTrue(hb2["stalled"])

        with self.assertRaises(ValueError):
            sup.handoff(
                "exec_1",
                handoff_type="Soft",
                sections={
                    "Observation": "obs",
                    "Logic Chain": "logic",
                    "Caveats": "none",
                    "Conclusion": "done",
                    "Verification Method": "pytest",
                },
            )
        ho = sup.handoff(
            "exec_1",
            handoff_type="Soft",
            sections={
                "Observation": "obs",
                "Logic Chain": "logic",
                "Caveats": "none",
                "Conclusion": "partial",
                "Verification Method": "unittest",
                "Remaining Work": "step 2",
            },
        )
        self.assertTrue(ho["valid"])
        self.assertTrue(Path(ho["handoff_path"]).is_file())

        ipc_ok = SwarmSupervisor.validate_ipc(
            "**Context**: M6\n**Content**: Ready\n**Action**: inspect_report\n"
        )
        self.assertTrue(ipc_ok["valid"])
        ipc_bad = SwarmSupervisor.validate_ipc("**Context**: M6\n**Content**: Ready\n")
        self.assertFalse(ipc_bad["valid"])

    def test_swarm_board_channels_mentions_view_and_stall(self) -> None:
        self.assertEqual(
            mentions_of("Ping @worker-1 and @all", ["worker-1", "worker-2", "worker"])["mentions"],
            ["worker-1"],
        )
        self.assertEqual(
            mentions_of("Ping @worker", ["worker-1", "worker-2"])["mentions"],
            ["worker-1", "worker-2"],
        )
        self.assertEqual(channel_mentions("check @#parser and @#main"), ["parser", "main"])

        sw_dir = self.tmp_dir / "swarm_board"
        coord = SwarmBoardCoordinator(sw_dir)
        coord.set_title("Test Swarm")
        coord.channel_op("create", channel="parser", topic="AST")
        coord.add_member("parser", brief="Parse AST", channels=["parser"])
        coord.add_member("verifier", brief="Verify AST", channels=["main"])
        coord.add_member("narrator", brief="Narrate", channels=["main"])

        with self.assertRaises(ValueError):
            coord.add_member("coordinator", brief="bad")
        with self.assertRaises(ValueError):
            coord.add_member("all", brief="bad")

        coord.kill_member("narrator")
        with self.assertRaises(ValueError):
            coord.add_member("narrator", brief="reuse killed")
        coord.add_member("narrator-2", brief="replacement", channels=["main"])

        with self.assertRaises(ValueError):
            coord.post(sender="coordinator", text="hey @#main", channel="main")

        p2 = coord.post(
            sender="parser", text="@verifier please check #1", channel="parser"
        )
        self.assertIn("verifier", p2["woken_members"])

        rd = coord.read(reader="verifier", since=0)
        self.assertGreaterEqual(len(rd["messages"]), 2)

        mon = SwarmMonitor(coord)
        self.assertTrue(mon.check_stall()["stalled"])

        coord.post(sender="coordinator", text="[done] All verified.", channel="main")
        done_st = mon.check_stall()
        self.assertFalse(done_st["stalled"])
        self.assertTrue(done_st["dormant"])

        valid_view = {
            "headline": "Healthy",
            "workstreams": [{"id": "ws-1", "state": "done"}],
            "attention": [{"id": "att-1", "kind": "fyi", "severity": "low"}],
        }
        coord.write_view(valid_view)
        prior_bytes = (sw_dir / "view.json").read_bytes()

        with self.assertRaises(ValueError):
            coord.write_view(
                {
                    "headline": "Bad state",
                    "workstreams": [{"id": "ws-1", "state": "invented_state"}],
                }
            )
        self.assertEqual((sw_dir / "view.json").read_bytes(), prior_bytes)

        with self.assertRaises(ValueError):
            coord.write_view({"headline": "X" * 70000})
        self.assertEqual((sw_dir / "view.json").read_bytes(), prior_bytes)

    def test_workflow_runner_parallel_and_pipeline(self) -> None:
        script = (
            "phase('fanout')\n"
            "res = await parallel(args['items'], lambda x: agent(f'Echo {x}', {'type': 'string'}, role=f'w-{x}'))\n"
            "phase('pipe')\n"
            "out = await pipeline(res, lambda r: agent(f'Step {r}', {'type': 'string'}))\n"
            "log('count=' + str(len(out)))\n"
            "print('WF_OK')\n"
        )
        res = WorkflowRunner().run(script, args={"items": ["a", "b", "c"]})
        self.assertTrue(res["success"])
        self.assertEqual(res["phases"], ["fanout", "pipe"])
        self.assertEqual(res["logs"], ["count=3"])
        self.assertEqual(res["agents_run"], 6)
        self.assertIn("WF_OK", res["output"])

    def test_dag_workboard_bridge_lifecycle_cycles_and_sync(self) -> None:
        wb_dir = self.tmp_dir / "wb"
        wb_sync = self.tmp_dir / "wb_sync"
        wb_dir.mkdir(parents=True, exist_ok=True)
        wb_sync.mkdir(parents=True, exist_ok=True)
        art = self.tmp_dir / "art.txt"
        art.write_text("ok\n", encoding="utf-8")

        bridge = DAGWorkboardBridge(wb_dir, node_id="node_a", actor="tester")
        bridge.execute_op("init", epic="M6 Test Epic")
        bridge.execute_op("lease-acquire", node="node_a", ttl=600)
        with self.assertRaises(RuntimeError):
            bridge.execute_op("lease-acquire", node="node_b", ttl=600)

        bridge.execute_op("add", task_id="T1", title="Root", dedup_key="dk-1")
        bridge.execute_op(
            "add", task_id="T2", title="Child", dedup_key="dk-2", depends_on=["T1"]
        )
        with self.assertRaises(ValueError) as ctx_self:
            bridge.execute_op(
                "add",
                task_id="T-SELF",
                title="Self",
                dedup_key="dk-self",
                depends_on=["T-SELF"],
            )
        self.assertIn("cycle", str(ctx_self.exception).lower())

        with self.assertRaises(ValueError):
            bridge.execute_op(
                "add",
                task_id="T-MISS",
                title="Missing dep",
                dedup_key="dk-miss",
                depends_on=["NOPE"],
            )

        bridge.execute_op("claim", task_id="T1")
        bridge.execute_op(
            "complete",
            task_id="T1",
            artifact=str(art),
            summary="done",
            knowledge="k1",
        )
        bridge.execute_op("tombstone", task_id="T2", reason="archived")
        bridge.execute_op("lease-release", node="node_a")

        for fname in (
            "workboard_state.json",
            "workboard_history.jsonl",
            "AI_HARNESS_WORKBOARD.md",
        ):
            shutil.copyfile(wb_dir / fname, wb_sync / fname)

        st = bridge.status(compare_sync_dir=wb_sync)
        self.assertFalse(st["has_cycle"])
        self.assertTrue(st["sync_identical"])
        self.assertIsInstance(st["counts"]["DONE"], list)
        self.assertIn("T1", st["counts"]["DONE"])
        self.assertIn("T2", st["counts"]["TOMBSTONE"])
        self.assertEqual(st["lease"]["holder_node"], "unlocked")


class TestRuntimeAndCLI(_TempTestCase):
    def test_runtime_termux_guard_and_live_e2e_verify_resource_clean(self) -> None:
        warnings.simplefilter("error", ResourceWarning)
        real_target = os.path.realpath(
            shutil.which("bunzip2") or shutil.which("bzip2") or sys.executable
        )
        sym_target = self.tmp_dir / "target_symlink"
        sym_target.symlink_to(real_target)

        with ChimeraHarness(
            self.state_dir,
            self.managed_dir,
            local_model_params_billions=3.0,
            max_rss_mb=250,
            allow_override=False,
        ) as h_bad:
            with self.assertRaises(GateRejectedError):
                h_bad.run(f"Inspect {sym_target}")

        with ChimeraHarness(
            self.state_dir,
            self.managed_dir,
            local_model_params_billions=1.5,
            max_rss_mb=250,
        ) as harness:
            rea_dir = resolve_default_rea_mcp_dir()
            has_full_host_catalog = (
                rea_dir.is_dir()
                and len(list(rea_dir.glob("*.json"))) == 255
                and int(harness.skills_registry.get_catalog_summary().get("total_unique", 0)) >= 24
            )
            if has_full_host_catalog:
                res = harness.e2e_verify(target_binary=str(sym_target))
                self.assertEqual(res["rea_mcp_count"], 255)
                self.assertGreaterEqual(res["skills_total_unique"], 24)
            else:
                res = harness.run(
                    "Verify Chimera 7-layer pipeline and binary hardening",
                    target_binary=str(sym_target),
                    mode="solo",
                )
            self.assertEqual(res["status"], "verified")
            for gid in ("G0", "G1", "G2", "G3", "G4"):
                self.assertTrue(res["gates"][gid]["passed"])
            self.assertTrue(res["coverage"]["complete"])
            self.assertAlmostEqual(res["coverage"]["coverage_ratio"], 1.0)
            self.assertTrue(res["was_symlink"])

        gc.collect()

    def test_cli_entry_version_pre_post_json_and_graceful_exit2(self) -> None:
        p_ver = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "chimera_harness.py"), "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(p_ver.stdout.strip(), "chimera-harness 1.0.0")

        # Shared --json before AND after subcommand must both emit JSON
        for argv in (
            ["--json", "ingress", "--prompt", "Inspect binary hardening"],
            ["ingress", "--prompt", "Inspect binary hardening", "--json"],
        ):
            p = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "chimera_harness.py"), *argv],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(p.stdout)
            self.assertTrue(data["gate_g0"]["passed"])
            self.assertEqual(data["provenance"], "user_direct")

        # Empty prompt -> exit 2, JSON with gate_g0.passed == False, zero traceback
        p_bad = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "chimera_harness.py"),
                "ingress",
                "--prompt",
                "   ",
                "--json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_bad.returncode, 2)
        self.assertNotIn("Traceback (most recent call last):", p_bad.stderr)
        err_json = json.loads(p_bad.stdout)
        self.assertFalse(err_json["gate_g0"]["passed"])

        # Direct in-process CLI test for sanitize-output
        rc = cli_main(["--version"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
