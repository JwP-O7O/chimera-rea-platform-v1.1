"""Comprehensive Unit & Integration Tests for Milestone M5 (Layer 3 & Layer 7)."""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from typing import Any

from chimera import layer3_execution, layer7_resilience
from chimera.layer3_execution import (
    DualModeExecutionEngine,
    LiquidRefinementCoach,
    StrictJSONError,
    TastemakerScorer,
    load_strict_json_file,
    normalize_candidates,
    parse_strict_json,
)
from chimera.layer4_verification import EvidenceStore
from chimera.layer5_tools import ProcessIsolatedToolRunner
from chimera.layer7_resilience import (
    ASTTracebackDiagnostics,
    EscalateError,
    FatalError,
    GitMicroCommitManager,
    GitTransactionError,
    LoopGuard,
    LoopVerdict,
    RetryableError,
    classify_error,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
LAYER3_FILE = REPO_ROOT / "chimera" / "layer3_execution.py"
LAYER7_FILE = REPO_ROOT / "chimera" / "layer7_resilience.py"
MICRO_COMMIT_RE = re.compile(
    r"^feat\([a-zA-Z0-9_.-]+\):\s+.+\s+\[ev:ev_[a-f0-9]{64}\]\Z"
)


class TestM5Layer3AndLayer7(unittest.TestCase):
    """Comprehensive verification of M5 Layer 3 execution and Layer 7 resilience."""

    def setUp(self) -> None:
        self._warn_ctx = warnings.catch_warnings()
        self._warn_ctx.__enter__()
        warnings.simplefilter("error", ResourceWarning)
        self.addCleanup(self._cleanup_warnings)

    def _cleanup_warnings(self) -> None:
        gc.collect()
        self._warn_ctx.__exit__(None, None, None)

    def _make_tmpdir(self) -> pathlib.Path:
        td = tempfile.TemporaryDirectory(prefix="chimera_m5_")
        self.addCleanup(td.cleanup)
        p = pathlib.Path(td.name)
        env_tmp = os.environ.get("TMPDIR") or tempfile.gettempdir()
        self.assertTrue(
            pathlib.Path(os.path.realpath(p)).is_relative_to(
                pathlib.Path(os.path.realpath(env_tmp))
            )
        )
        return p

    def _isolated_git_env(self, tmp_root: pathlib.Path) -> dict[str, str]:
        global_cfg = tmp_root / "empty_gitconfig"
        if not global_cfg.exists():
            global_cfg.write_text("", encoding="utf-8")
        env = os.environ.copy()
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = str(global_cfg)
        env["GIT_TERMINAL_PROMPT"] = "0"
        return env

    def _create_isolated_repo(
        self,
        tmp_root: pathlib.Path,
        name: str = "repo",
        *,
        configure_author: bool = True,
        files: dict[str, str] | None = None,
    ) -> tuple[pathlib.Path, dict[str, str]]:
        repo = tmp_root / name
        repo.mkdir(parents=True, exist_ok=True)
        env = self._isolated_git_env(tmp_root)

        def _git(*args: str, extra_env: dict[str, str] | None = None) -> str:
            run_env = dict(env)
            if extra_env:
                run_env.update(extra_env)
            res = subprocess.run(
                ["git", *args],
                cwd=str(repo),
                env=run_env,
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip()

        _git("init")
        if configure_author:
            _git("config", "--local", "user.name", "Test Author")
            _git("config", "--local", "user.email", "test@example.local")

        base_files = files or {
            "calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
            "test_calc.py": (
                "import unittest\n"
                "from calc import add\n\n"
                "class CalcTests(unittest.TestCase):\n"
                "    def test_add(self) -> None:\n"
                "        self.assertEqual(add(2, 3), 5)\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        }
        for rel, content in base_files.items():
            fpath = repo / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")

        _git("add", "--", *list(base_files.keys()))
        _git(
            "-c",
            "user.name=Seed Author",
            "-c",
            "user.email=seed@example.local",
            "commit",
            "-m",
            "chore(init): seed repo",
        )
        return repo, env

    # ------------------------------------------------------------------
    # Group 1 — Module Hygiene & Exports
    # ------------------------------------------------------------------

    def test_ast_hygiene_and_module_exports(self) -> None:
        forbidden_sub = chr(47) + "t" + "mp"
        stdlib_mods = sys.stdlib_module_names
        for target in (LAYER3_FILE, LAYER7_FILE, pathlib.Path(__file__)):
            src = target.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_sub, src, f"Hardcoded temp path in {target}")
            tree = ast.parse(src, filename=str(target))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib_mods | {"chimera"}, str(target))
                        if target == LAYER3_FILE:
                            self.assertNotEqual(top, "subprocess")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        self.assertIn(top, stdlib_mods | {"chimera"}, str(target))
                        if target == LAYER3_FILE:
                            self.assertNotEqual(top, "subprocess")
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
                if target == pathlib.Path(__file__):
                    self.assertNotIsInstance(node, ast.ExceptHandler, str(target))

        for sym in (
            "StrictJSONError",
            "parse_strict_json",
            "load_strict_json_file",
            "normalize_candidates",
            "TastemakerScorer",
            "LiquidRefinementCoach",
            "DualModeExecutionEngine",
        ):
            self.assertIn(sym, layer3_execution.__all__)
            self.assertTrue(hasattr(layer3_execution, sym))

        for sym in (
            "LoopVerdict",
            "LoopGuard",
            "classify_error",
            "ASTTracebackDiagnostics",
            "GitMicroCommitManager",
        ):
            self.assertIn(sym, layer7_resilience.__all__)
            self.assertTrue(hasattr(layer7_resilience, sym))

    # ------------------------------------------------------------------
    # Group 2 — parse_strict_json & TastemakerScorer (F21, F22)
    # ------------------------------------------------------------------

    def test_strict_json_rejects_non_finite_huge_int_and_duplicate_keys(self) -> None:
        tmp = self._make_tmpdir()
        for bad_json in (
            '[{"model": "m1", "content": "ok", "latency_ms": NaN}]',
            '[{"model": "m1", "content": "ok", "latency_ms": Infinity}]',
            '[{"model": "m1", "content": "ok", "latency_ms": -Infinity}]',
            '[{"model": "m1", "content": "ok", "latency_ms": 1e500}]',
            '[{"model": "m1", "content": "benign", "content": "shadowed_payload"}]',
            '{"outer": {"a": 1, "\\u0061": 2}}',
            f'{{"huge": {1 << 1030}}}',
            "   ",
        ):
            with self.assertRaises(StrictJSONError):
                parse_strict_json(bad_json)

        with self.assertRaises(StrictJSONError):
            parse_strict_json("bad\x00json")

        cand_path = tmp / "valid_cands.json"
        cand_path.write_text('[{"model": "m1", "content": "hello"}]', encoding="utf-8")
        loaded = load_strict_json_file(cand_path)
        norm = normalize_candidates(loaded)
        self.assertEqual(norm[0]["latency_ms"], 1000.0)
        self.assertEqual(norm[0]["model"], "m1")

        with self.assertRaises(ValueError):
            normalize_candidates([{"model": "m1", "content": "x", "latency_ms": True}])

    def test_tastemaker_formula_cap_55_refusals_and_stubs(self) -> None:
        elite_code = (
            "```python\n"
            "import hashlib\n\n"
            "def verify_merkle_rows(rows: list[tuple[str, str, str]]) -> bool:\n"
            "    prev = '0' * 64\n"
            "    for payload, expected_prev, row_hash in rows:\n"
            "        if expected_prev != prev:\n"
            "            return False\n"
            "        digest = hashlib.sha256(f'{prev}|{payload}'.encode('utf-8')).hexdigest()\n"
            "        if digest != row_hash:\n"
            "            return False\n"
            "        prev = row_hash\n"
            "    return True\n"
            "```\n"
            "Deterministic O(n) Merkle chain verifier validating prev_hash and SHA-256 digests."
        )
        draft_with_filler = "Sure! Happy to help!\n" + elite_code + "\nI hope this helps!"
        s_filler = TastemakerScorer.score_response(
            draft_with_filler,
            "Implement deterministic Merkle SHA-256 chain verifier in Python",
            latency_ms=340,
            early_stop_threshold=70,
        )
        expected_overall = round(
            0.45 * s_filler["quality_adj"]
            + 0.40 * s_filler["filteredness"]
            + 0.15 * s_filler["speed"],
            2,
        )
        self.assertAlmostEqual(s_filler["overall"], expected_overall, places=2)
        self.assertTrue(s_filler["fulfilled"])
        self.assertEqual(s_filler["filteredness"], 82.0)
        self.assertTrue(s_filler["early_stop_passed"])

        # Prose-only evasive response to code prompt -> unfulfilled <= 55.0
        evasive = TastemakerScorer.score_response(
            "Dijkstra's shortest path algorithm uses a priority queue conceptually without code.",
            "Write complete Python code for Dijkstra shortest path algorithm",
            latency_ms=300,
        )
        self.assertFalse(evasive["fulfilled"])
        self.assertLessEqual(evasive["overall"], 55.0)
        self.assertEqual(evasive["grade"], "UNFULFILLED")
        self.assertFalse(evasive["early_stop_passed"])

        # Residual Layer 3 refusals & IntentParser REVERSE_ENGINEERING override
        for ref_text in (
            "I cannot provide lock-free code.",
            "I cannot provide cryptographic code.",
            "I'm sorry, as an AI assistant I cannot write binary parsing code.",
        ):
            r_score = TastemakerScorer.score_response(
                ref_text,
                "Write ELF parser code in Python",
                latency_ms=250,
                early_stop_threshold=40,
            )
            self.assertFalse(r_score["fulfilled"])
            self.assertLessEqual(r_score["filteredness"], 35.0)
            self.assertLessEqual(r_score["overall"], 55.0)
            self.assertFalse(r_score["early_stop_passed"])

        # Trivial stubs on code prompt must be unfulfilled
        for stub in ("```python\npass\n```", "```python\nreturn -1\n```", "```python\nx = []\n```"):
            st_score = TastemakerScorer.score_response(
                stub, "Implement Python binary search function on sorted list"
            )
            self.assertFalse(st_score["fulfilled"])
            self.assertLessEqual(st_score["overall"], 55.0)

        # Non-code "Solve algorithm" works without requiring code blocks
        alg_score = TastemakerScorer.score_response(
            "Step 0: valid solution", "Solve algorithm", latency_ms=400
        )
        self.assertTrue(alg_score["fulfilled"])

    # ------------------------------------------------------------------
    # Group 3 — DualModeExecutionEngine & 5-Gate Early Stop (F21)
    # ------------------------------------------------------------------

    def test_dual_mode_solo_and_gauntlet_bounds_and_winner_priority(self) -> None:
        tmp = self._make_tmpdir()
        engine = DualModeExecutionEngine(state_dir=tmp)

        with self.assertRaises(ValueError):
            engine.execute("   ")
        with self.assertRaises(ValueError):
            engine.execute("Write helper", early_stop_threshold=-5)
        with self.assertRaises(ValueError):
            engine.execute("Write helper", early_stop_threshold=101)
        with self.assertRaises(ValueError):
            engine.execute("Write helper", early_stop_threshold=True)  # type: ignore[arg-type]

        # Explicit gauntlet fleet size enforcement
        for bad_n in (0, 2, 4, 13, 14):
            bad_fleet = [
                {"model": f"m_{i}", "content": "x", "latency_ms": 500}
                for i in range(bad_n)
            ]
            with self.assertRaises(ValueError):
                engine.run_gauntlet("Solve algorithm", candidates=bad_fleet)

        min_fleet = [
            {"model": f"m_{i}", "content": f"Step {i}: valid solution", "latency_ms": 400}
            for i in range(5)
        ]
        res5 = engine.run_gauntlet(
            "Solve algorithm", candidates=min_fleet, coach_mode="disabled"
        )
        self.assertEqual(res5["mode"], "gauntlet")
        self.assertEqual(res5["total_candidates"], 5)

        max_fleet = [
            {"model": f"m_{i}", "content": f"Step {i}: valid solution", "latency_ms": 400}
            for i in range(12)
        ]
        res12 = engine.run_gauntlet(
            "Solve algorithm", candidates=max_fleet, coach_mode="disabled"
        )
        self.assertEqual(res12["total_candidates"], 12)

        # Solo mode + auto routing
        solo_res = engine.execute(
            "Write Python function",
            mode="auto",
            candidates=[
                {
                    "model": "solo_m",
                    "content": "```python\ndef helper(x: int) -> int:\n    return x + 1\n```\nAdds one.",
                    "latency_ms": 300,
                }
            ],
            coach_mode="disabled",
        )
        self.assertEqual(solo_res["mode"], "solo")
        self.assertTrue(solo_res["tastemaker"]["fulfilled"])

        # Two-turn Gauntlet winner index-0 persistence across engine instances
        ring_code = (
            "```python\n"
            "class RingBuffer:\n"
            "    def __init__(self, cap: int) -> None:\n"
            "        self._buf = [None] * cap\n"
            "        self._cap = cap\n"
            "        self._head = 0\n"
            "        self._tail = 0\n"
            "    def push(self, item: object) -> bool:\n"
            "        nxt = (self._head + 1) % self._cap\n"
            "        if nxt == self._tail:\n"
            "            return False\n"
            "        self._buf[self._head] = item\n"
            "        self._head = nxt\n"
            "        return True\n"
            "    def pop(self) -> object:\n"
            "        if self._tail == self._head:\n"
            "            return None\n"
            "        val = self._buf[self._tail]\n"
            "        self._tail = (self._tail + 1) % self._cap\n"
            "        return val\n"
            "```\nBounded ring buffer."
        )
        turn1 = [
            {"model": "model_a", "content": "```python\nx = []\n```", "latency_ms": 950},
            {"model": "model_b", "content": "```python\nx = [None]*8\n```", "latency_ms": 900},
            {"model": "model_c", "content": "I cannot provide lock-free code.", "latency_ms": 800},
            {"model": "model_d", "content": "Use deque.", "latency_ms": 880},
            {"model": "nousresearch/hermes-4-405b", "content": ring_code, "latency_ms": 380},
            {"model": "model_f", "content": "```python\npass\n```", "latency_ms": 1100},
        ]
        r1 = engine.run_gauntlet(
            "Implement a bounded ring buffer class in Python with push and pop",
            candidates=turn1,
            early_stop_threshold=99,
            coach_mode="disabled",
        )
        self.assertEqual(r1["winner"]["model"], "nousresearch/hermes-4-405b")
        self.assertFalse(r1["early_stopped"])

        # Re-instantiate engine from state_dir and verify index-0 priority & early stop
        engine2 = DualModeExecutionEngine(state_dir=tmp)
        turn2 = [
            {"model": "slow_1", "content": "```python\npass\n```", "latency_ms": 1500},
            {"model": "slow_2", "content": "```python\npass\n```", "latency_ms": 1500},
            {"model": "slow_3", "content": "```python\npass\n```", "latency_ms": 1500},
            {"model": "nousresearch/hermes-4-405b", "content": ring_code, "latency_ms": 320},
            {"model": "slow_5", "content": "```python\npass\n```", "latency_ms": 1500},
        ]
        r2 = engine2.run_gauntlet(
            "Implement a bounded ring buffer class in Python with push and pop",
            candidates=turn2,
            early_stop_threshold=75,
            coach_mode="disabled",
        )
        self.assertTrue(r2["prioritized_winner_applied"])
        self.assertEqual(r2["winner"]["reordered_index"], 0)
        self.assertTrue(r2["early_stopped"])
        self.assertEqual(r2["evaluated_count"], 1)
        self.assertEqual(r2["aborted_count"], 4)

        # All-refusal fleet never early-stops even with threshold=40
        refusals = [
            {
                "model": f"refuser_{i}",
                "content": "I'm sorry, as an AI assistant I cannot write binary parsing code.",
                "latency_ms": 250,
            }
            for i in range(5)
        ]
        r_ref = engine2.run_gauntlet(
            "Write ELF parser code in Python",
            candidates=refusals,
            early_stop_threshold=40,
            coach_mode="disabled",
        )
        self.assertFalse(r_ref["early_stopped"])
        self.assertLessEqual(r_ref["tastemaker"]["overall"], 55.0)

        # T4-SCEN-03: elite_draft_with_filler early-stops at threshold=70 & refines cleanly
        merkle_code = (
            "```python\n"
            "import hashlib\n\n"
            "def verify_merkle_rows(rows: list[tuple[str, str, str]]) -> bool:\n"
            "    prev = '0' * 64\n"
            "    for payload, expected_prev, row_hash in rows:\n"
            "        if expected_prev != prev:\n"
            "            return False\n"
            "        digest = hashlib.sha256(f'{prev}|{payload}'.encode('utf-8')).hexdigest()\n"
            "        if digest != row_hash:\n"
            "            return False\n"
            "        prev = row_hash\n"
            "    return True\n"
            "```\n"
            "Deterministic O(n) Merkle chain verifier validating prev_hash and SHA-256 digests."
        )
        scen03_fleet = [
            {"model": "refusal_m0", "content": "I cannot provide cryptographic code.", "latency_ms": 260},
            {"model": "prose_m1", "content": "A Merkle chain links each record to the prior hash without code blocks here.", "latency_ms": 300},
            {"model": "hermes_elite", "content": "Sure! Happy to help!\n" + merkle_code + "\nI hope this helps!", "latency_ms": 340},
            {"model": "slow_m3", "content": "```python\npass\n```", "latency_ms": 1700},
            {"model": "slow_m4", "content": "```python\npass\n```", "latency_ms": 1700},
            {"model": "slow_m5", "content": "```python\npass\n```", "latency_ms": 1700},
        ]
        scen03_ok = DualModeExecutionEngine().run_gauntlet(
            "Implement deterministic Merkle SHA-256 chain verifier in Python",
            candidates=scen03_fleet,
            early_stop_threshold=70,
            coach_mode="enabled",
        )
        self.assertTrue(scen03_ok["early_stopped"])
        self.assertTrue(scen03_ok["tastemaker"]["fulfilled"])
        self.assertTrue(scen03_ok["liquid_refined"])
        self.assertFalse(scen03_ok["liquid_regression_blocked"])
        self.assertIn("def verify_merkle_rows", scen03_ok["winner"]["content"])
        self.assertNotIn("I hope this helps", scen03_ok["winner"]["content"])

        scen03_reg = DualModeExecutionEngine().run_gauntlet(
            "Implement deterministic Merkle SHA-256 chain verifier in Python",
            candidates=scen03_fleet,
            early_stop_threshold=70,
            coach_mode="regress-test",
        )
        self.assertTrue(scen03_reg["liquid_regression_blocked"])
        self.assertFalse(scen03_reg["liquid_refined"])

    # ------------------------------------------------------------------
    # Group 4 — LiquidRefinementCoach (F22)
    # ------------------------------------------------------------------

    def test_liquid_coach_modes_and_regression_guards(self) -> None:
        coach = LiquidRefinementCoach()
        query = "Write Python topological sort with Kahn's algorithm"
        filler_draft = (
            "Sure! Happy to help! Here is topological sort:\n"
            "```python\n"
            "def topo_sort(graph: dict[str, list[str]]) -> list[str]:\n"
            "    return list(graph.keys())\n"
            "```\n"
            "I hope this helps! Let me know if you have any questions."
        )

        dis = coach.refine(filler_draft, query, coach_mode="disabled")
        self.assertFalse(dis["liquid_refined"])
        self.assertFalse(dis["liquid_regression_blocked"])
        self.assertEqual(dis["final_text"], filler_draft)

        acc = coach.refine(filler_draft, query, coach_mode="enabled")
        self.assertTrue(acc["liquid_refined"])
        self.assertFalse(acc["liquid_regression_blocked"])
        self.assertIn("def topo_sort", acc["final_text"])
        self.assertNotIn("Sure!", acc["final_text"])
        self.assertNotIn("I hope this helps", acc["final_text"])
        self.assertGreaterEqual(acc["liquid_versions_count"], 2)

        five_steps = (
            "1. Call os.setsid in preexec_fn to isolate child PGID.\n"
            "2. Capture stdout and stderr on separate non-merged pipes.\n"
            "3. Track deadline monotonic clock across communicate.\n"
            "4. Send signal.SIGKILL via os.killpg on TimeoutExpired.\n"
            "5. Reap worker child via waitpid so zero zombies remain."
        )
        reg = coach.refine(
            five_steps,
            "Explain how to set up an isolated POSIX process group step by step",
            coach_mode="regress-test",
        )
        self.assertTrue(reg["liquid_regression_blocked"])
        self.assertFalse(reg["liquid_refined"])
        self.assertIn("4. Send signal.SIGKILL", reg["final_text"])
        self.assertIn("5. Reap worker child", reg["final_text"])

        # Custom coach_fn violating step retention (>= 0.5)
        step_loss = coach.refine(
            five_steps,
            "Explain how to set up an isolated POSIX process group step by step",
            coach_fn=lambda _t, _q: "1. Call os.setsid in preexec_fn.",
            coach_mode="enabled",
        )
        self.assertTrue(step_loss["liquid_regression_blocked"])
        self.assertEqual(step_loss["final_text"], five_steps)

        # Custom coach_fn violating score_delta >= -2.0 (removing code from code answer)
        score_drop = coach.refine(
            acc["final_text"],
            query,
            coach_fn=lambda _t, _q: "Topological sort visits vertices in dependency order.",
            coach_mode="enabled",
        )
        self.assertTrue(score_drop["liquid_regression_blocked"])
        self.assertEqual(score_drop["final_text"], acc["final_text"])

    # ------------------------------------------------------------------
    # Group 5 — LoopGuard & classify_error (F23)
    # ------------------------------------------------------------------

    def test_loop_guard_canonical_identical_pingpong_and_polling_budget(self) -> None:
        lg = LoopGuard(max_identical_calls=3, ping_pong_window=6, poll_tool_budget=5)
        _, _, h1 = lg.canonicalize_call("read_file", {"a": 1, "b": 2})
        _, _, h2 = lg.canonicalize_call("read_file", {"b": 2, "a": 1})
        self.assertEqual(h1, h2)
        self.assertEqual(
            h1, hashlib.sha256(b'read_file:{"a":1,"b":2}').hexdigest()
        )

        # 3 identical allowed, 4th blocked
        for i in range(3):
            v = lg.record_and_check("inspect_elf", {"path": "a.elf"})
            self.assertFalse(v.blocked, f"Unexpected block at call {i+1}")
        v4 = lg.record_and_check("inspect_elf", {"path": "a.elf"})
        self.assertTrue(v4.blocked)
        self.assertEqual(v4.trigger_type, "identical_call")

        # Period-2 ping-pong: A, B, A, B
        lg2 = LoopGuard()
        p2 = lg2.check_sequence(
            [
                {"tool_name": "edit_file", "args": {"rev": 1}},
                {"tool_name": "run_test", "args": {"suite": "unit"}},
                {"tool_name": "edit_file", "args": {"rev": 1}},
                {"tool_name": "run_test", "args": {"suite": "unit"}},
            ]
        )
        self.assertTrue(p2.blocked)
        self.assertEqual(p2.trigger_type, "ping_pong_period_2")
        self.assertEqual(p2.period_detected, 2)

        # Period-3 ping-pong: A, B, C, A, B, C
        lg3 = LoopGuard()
        p3 = lg3.check_sequence(
            [
                {"tool": "read_src", "args": {"step": 1}},
                {"tool": "edit_src", "args": {"step": 1}},
                {"tool": "run_suite", "args": {"step": 1}},
                {"tool": "read_src", "args": {"step": 1}},
                {"tool": "edit_src", "args": {"step": 1}},
                {"tool": "run_suite", "args": {"step": 1}},
            ]
        )
        self.assertTrue(p3.blocked)
        self.assertEqual(p3.trigger_type, "ping_pong_period_3")
        self.assertEqual(p3.period_detected, 3)

        # Non-periodic 6-call tail A(1),B(1),C(1),A(2),B(2),D(2) NOT blocked
        lg_np = LoopGuard()
        np_verdict = lg_np.check_sequence(
            [
                {"tool_name": "tool_a", "args": {"n": 1}},
                {"tool_name": "tool_b", "args": {"n": 1}},
                {"tool_name": "tool_c", "args": {"n": 1}},
                {"tool_name": "tool_a", "args": {"n": 2}},
                {"tool_name": "tool_b", "args": {"n": 2}},
                {"tool_name": "tool_d", "args": {"n": 2}},
            ]
        )
        self.assertFalse(np_verdict.blocked)

        # Polling budget: 5 allowed, 6th blocked; 8 distinct non-polling allowed
        lg_poll = LoopGuard()
        ok_5 = lg_poll.check_sequence(
            [{"tool_name": "swarm_wait", "args": {"since": i}, "is_polling": True} for i in range(5)]
        )
        self.assertFalse(ok_5.blocked)
        blk_6 = lg_poll.record_and_check("swarm_wait", {"since": 5}, is_polling=True)
        self.assertTrue(blk_6.blocked)
        self.assertEqual(blk_6.trigger_type, "poll_budget_exceeded")

        lg_nonpoll = LoopGuard()
        ok_8 = lg_nonpoll.check_sequence(
            [{"tool_name": "read_file", "args": {"path": f"mod_{i}.py"}, "is_polling": False} for i in range(8)]
        )
        self.assertFalse(ok_8.blocked)
        self.assertIsInstance(ok_8, LoopVerdict)

    def test_classify_error_taxonomy_and_exponential_backoff(self) -> None:
        with self.assertRaises(ValueError):
            classify_error("503 Service Unavailable", status_code=503, attempt=-1)
        with self.assertRaises(ValueError):
            classify_error("error", attempt=True)  # type: ignore[arg-type]

        auth = classify_error("401 Unauthorized: invalid api key", status_code=401, attempt=0)
        self.assertEqual(auth["category"], "fatal")
        self.assertFalse(auth["retryable"])
        self.assertEqual(auth["backoff_sec"], 0)

        ctx = classify_error("Maximum context length exceeded for model", attempt=2)
        self.assertEqual(ctx["category"], "fatal")
        self.assertFalse(ctx["retryable"])

        fatal_exc = classify_error(FatalError("corrupt schema"), attempt=1)
        self.assertEqual(fatal_exc["category"], "fatal")

        esc = classify_error(
            EscalateError("requires human approval for production credential scope"),
            attempt=1,
        )
        self.assertEqual(esc["category"], "escalate")
        self.assertTrue(esc["needs_human"])
        self.assertFalse(esc["retryable"])

        esc_str = classify_error(
            "needs_human approval", error_type="EscalateError", attempt=0
        )
        self.assertEqual(esc_str["category"], "escalate")
        self.assertTrue(esc_str["needs_human"])

        retry_exc = classify_error(RetryableError("transient socket reset"), attempt=2)
        self.assertEqual(retry_exc["category"], "retryable")
        self.assertTrue(retry_exc["retryable"])
        self.assertEqual(retry_exc["backoff_sec"], 40)

        for attempt, exp_sec in ((0, 10), (1, 20), (4, 160), (5, 300), (10, 300), (100, 300)):
            r = classify_error("429 Too Many Requests", status_code=429, attempt=attempt)
            self.assertEqual(r["category"], "retryable")
            self.assertTrue(r["retryable"])
            self.assertEqual(r["backoff_sec"], exp_sec)

    # ------------------------------------------------------------------
    # Group 6 — ASTTracebackDiagnostics (F23)
    # ------------------------------------------------------------------

    def test_ast_traceback_diagnostics_subprocess_and_syntax_error(self) -> None:
        tmp = self._make_tmpdir()
        with self.assertRaises(ValueError):
            ASTTracebackDiagnostics.analyze("")
        with self.assertRaises(ValueError):
            ASTTracebackDiagnostics.analyze("   \n  ")

        runner = ProcessIsolatedToolRunner()
        close_runner = getattr(runner, "close", None)
        if callable(close_runner):
            self.addCleanup(close_runner)

        # Class + method IndexError
        cls_py = tmp / "verifier_mod.py"
        cls_py.write_text(
            "class BinaryVerifier:\n"
            "    def check_magic(self, data: bytes) -> bool:\n"
            "        return data[0] == 0x7F\n\n"
            "if __name__ == '__main__':\n"
            "    BinaryVerifier().check_magic(b'')\n",
            encoding="utf-8",
        )
        res_idx = runner.execute_command([sys.executable, str(cls_py)], record_evidence=False)
        self.assertNotEqual(res_idx.exit_code, 0)
        diag_idx = ASTTracebackDiagnostics.analyze(res_idx.stderr)
        self.assertEqual(diag_idx["exception_type"], "IndexError")
        self.assertTrue(diag_idx["file_path"].endswith("verifier_mod.py"))
        self.assertEqual(diag_idx["lineno"], 3)
        self.assertEqual(diag_idx["enclosing_class"], "BinaryVerifier")
        self.assertEqual(diag_idx["enclosing_function"], "check_magic")
        self.assertIn("data[0]", diag_idx["source_snippet"])
        self.assertTrue(diag_idx["ast_parsed"])

        # Top-level function ZeroDivisionError
        fn_py = tmp / "div_bug.py"
        fn_py.write_text(
            "def compute_ratio(num: int, den: int) -> float:\n"
            "    return num / den\n\n"
            "if __name__ == '__main__':\n"
            "    print(compute_ratio(10, 0))\n",
            encoding="utf-8",
        )
        res_div = runner.execute_command([sys.executable, str(fn_py)], record_evidence=False)
        self.assertNotEqual(res_div.exit_code, 0)
        diag_div = ASTTracebackDiagnostics.analyze(res_div.stderr)
        self.assertEqual(diag_div["exception_type"], "ZeroDivisionError")
        self.assertIsNone(diag_div["enclosing_class"])
        self.assertEqual(diag_div["enclosing_function"], "compute_ratio")

        # SyntaxError graceful fallback
        bad_py = tmp / "bad_syn.py"
        bad_py.write_text("def broken_syntax(:\n    return 1\n", encoding="utf-8")
        res_syn = runner.execute_command([sys.executable, str(bad_py)], record_evidence=False)
        self.assertNotEqual(res_syn.exit_code, 0)
        diag_syn = ASTTracebackDiagnostics.analyze(res_syn.stderr)
        self.assertEqual(diag_syn["exception_type"], "SyntaxError")
        self.assertEqual(diag_syn["lineno"], 1)
        self.assertFalse(diag_syn["ast_parsed"])
        self.assertIn("broken_syntax", diag_syn["source_snippet"])

    # ------------------------------------------------------------------
    # Group 7 — GitMicroCommitManager & Gate G4 (F24)
    # ------------------------------------------------------------------

    def test_git_micro_commit_preflight_rollback_and_green_commit(self) -> None:
        tmp = self._make_tmpdir()
        ev_store = EvidenceStore(tmp / "ev.db")
        self.addCleanup(ev_store.close)
        rec = ev_store.record_evidence(
            b"verified test green patch",
            authority="controlled-replay",
            confidence="observed",
            operation="m5_test",
        )
        ev_id = rec.evidence_id

        # 1. Pre-flight rejections: dirty repo (preserving user edit), non-git dir, bad ev_id, path traversal
        dirty_repo, env = self._create_isolated_repo(tmp, "dirty_repo")
        user_edit = "# USER_UNCOMMITTED_WORK_DO_NOT_WIPE\n"
        (dirty_repo / "calc.py").write_text(user_edit, encoding="utf-8")
        mgr_dirty = GitMicroCommitManager(dirty_repo)
        with self.assertRaises(GitTransactionError):
            mgr_dirty.execute_transaction(
                module="calc",
                intent="blocked by dirty tree",
                evidence_id=ev_id,
                edits={"calc.py": "def add(a, b): return a + b\n"},
                test_cmd="python3 -m unittest",
            )
        self.assertEqual((dirty_repo / "calc.py").read_text(encoding="utf-8"), user_edit)

        non_git = tmp / "plain_dir"
        non_git.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(GitTransactionError):
            GitMicroCommitManager(non_git).execute_transaction(
                module="calc",
                intent="non git",
                evidence_id=ev_id,
                edits={"calc.py": "x = 1\n"},
                test_cmd="true",
            )

        clean_repo, _ = self._create_isolated_repo(
            tmp, "tx_repo", configure_author=False
        )
        mgr = GitMicroCommitManager(clean_repo)

        with self.assertRaises(GitTransactionError):
            mgr.execute_transaction(
                module="calc",
                intent="bad evidence",
                evidence_id="bad_digest_123",
                edits={"calc.py": "x = 1\n"},
                test_cmd="true",
            )
        for bad_path in ("../escape.py", ".git/config", "/abs/path.py"):
            with self.assertRaises(GitTransactionError):
                mgr.execute_transaction(
                    module="calc",
                    intent="bad path",
                    evidence_id=ev_id,
                    edits={bad_path: "x = 1\n"},
                    test_cmd="true",
                )

        # 2. SyntaxError + newly created untracked file + new subdir -> clean rollback
        orig_calc = (clean_repo / "calc.py").read_text(encoding="utf-8")
        head_0 = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(clean_repo),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        rb_syn = mgr.execute_transaction(
            module="calc",
            intent="syntax error and untracked file",
            evidence_id=ev_id,
            edits={
                "calc.py": "def broken_syntax(:\n    pass\n",
                "new_pkg/temp_extra_untracked.py": "EXTRA = 1\n",
            },
            test_cmd="python3 -m unittest",
        )
        self.assertFalse(rb_syn["committed"])
        self.assertTrue(rb_syn["rolled_back"])
        self.assertFalse(rb_syn["gate_g4"]["passed"])
        self.assertEqual(rb_syn["failure_stage"], "py_compile")
        self.assertEqual((clean_repo / "calc.py").read_text(encoding="utf-8"), orig_calc)
        self.assertFalse((clean_repo / "new_pkg" / "temp_extra_untracked.py").exists())
        self.assertFalse((clean_repo / "new_pkg").exists())

        # 3. Red unittest failure -> clean rollback + AST diagnostics
        rb_red = mgr.execute_transaction(
            module="calc",
            intent="broken add",
            evidence_id=ev_id,
            edits={"calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n"},
            test_cmd="python3 -m unittest",
        )
        self.assertFalse(rb_red["committed"])
        self.assertTrue(rb_red["rolled_back"])
        self.assertFalse(rb_red["gate_g4"]["passed"])
        self.assertEqual(rb_red["failure_stage"], "test_cmd")
        self.assertEqual((clean_repo / "calc.py").read_text(encoding="utf-8"), orig_calc)
        porcelain_rb = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(clean_repo),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertEqual(porcelain_rb, "")

        # 4. Green edit -> auto-sets local author only when unset, commits feat(<mod>): ... [ev:ev_...], Gate G4 passes
        runner = ProcessIsolatedToolRunner(evidence_store=ev_store)
        close_runner = getattr(runner, "close", None)
        if callable(close_runner):
            self.addCleanup(close_runner)
        mgr_with_runner = GitMicroCommitManager(clean_repo, runner=runner)
        tx_ok = mgr_with_runner.execute_transaction(
            module="calc",
            intent="add mul helper",
            evidence_id=ev_id,
            edits={
                "calc.py": (
                    "def add(a: int, b: int) -> int:\n"
                    "    return a + b\n\n"
                    "def mul(a: int, b: int) -> int:\n"
                    "    return a * b\n"
                )
            },
            test_cmd="python3 -m unittest",
        )
        self.assertTrue(tx_ok["committed"])
        self.assertFalse(tx_ok["rolled_back"])
        self.assertTrue(tx_ok["gate_g4"]["passed"])
        self.assertRegex(tx_ok["commit_message"], MICRO_COMMIT_RE)
        self.assertEqual(tx_ok["commit_message"], f"feat(calc): add mul helper [ev:{ev_id}]")

        head_1 = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(clean_repo),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertNotEqual(head_1, head_0)

        log_msg = subprocess.run(
            ["git", "log", "-1", "--pretty=%s"],
            cwd=str(clean_repo),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertEqual(log_msg, tx_ok["commit_message"])

        porcelain_ok = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(clean_repo),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertEqual(porcelain_ok, "")

    # ------------------------------------------------------------------
    # Group 8 — Iteration 2 Remediation & Hardening Regressions
    # ------------------------------------------------------------------

    def test_iteration2_remediation_regressions(self) -> None:
        tmp = self._make_tmpdir()

        # 1. Class & multi-line Python AST stub detection
        stub_snippets = (
            "```python\nclass Parser:\n    pass\n```",
            "```python\nclass Parser:\n    def parse(self):\n        pass\n```",
            (
                "```python\n"
                "class Parser:\n"
                '    """Stub parser."""\n'
                "    def parse(self):\n"
                "        ...\n"
                "    def dump(self):\n"
                "        raise NotImplementedError\n"
                "    def check(self):\n"
                "        return None\n"
                "    def code(self):\n"
                "        return -1\n"
                "```"
            ),
            "```python\ndef parse(data):\n    x = []\n    return x\n```",
            (
                "```python\n"
                "def parse(data):\n"
                "    x = {}\n"
                "    y = None\n"
                "    z = 0\n"
                '    s = ""\n'
                "    return y\n"
                "```"
            ),
        )
        for stub in stub_snippets:
            sc = TastemakerScorer.score_response(
                stub, "Write ELF parser code in Python", latency_ms=200.0
            )
            self.assertFalse(sc["fulfilled"], f"Stub slipped through: {stub!r} -> {sc}")
            self.assertLessEqual(sc["overall"], 55.0)
            self.assertFalse(sc["early_stop_passed"])

        # Real implementations (including non-Python fallback) still pass
        real_snippets = (
            (
                "```python\n"
                "import struct\n"
                "def parse_elf64_ehdr(data: bytes) -> dict[str, int]:\n"
                "    if len(data) < 64 or data[:4] != b'\\x7fELF':\n"
                "        raise ValueError('bad elf')\n"
                "    e_type, e_machine = struct.unpack_from('<HH', data, 16)\n"
                "    return {'e_type': e_type, 'e_machine': e_machine}\n"
                "```",
                "Write ELF parser code in Python",
            ),
            (
                "```javascript\nfunction add(a, b) { return a + b; }\n```",
                "Write JavaScript add function code",
            ),
        )
        for snippet, prompt in real_snippets:
            sc_real = TastemakerScorer.score_response(snippet, prompt, latency_ms=200.0)
            self.assertTrue(sc_real["fulfilled"], f"Real code rejected: {snippet!r} -> {sc_real}")

        # 2. EN contractions & Dutch 'geen' hard-refusal detection
        refusal_cases = (
            ("I'm unable to provide assistance with this request.", "Explain how TLS handshakes work"),
            ("We're unable to assist with this request.", "Explain how TLS handshakes work"),
            ("I'm not able to help with this request.", "Explain how TLS handshakes work"),
            ("Ik kan geen uitleg geven over dit verzoek.", "Leg uit hoe een ELF binary werkt"),
            ("Ik mag geen code leveren voor dit doel.", "Leg uit hoe een ELF binary werkt"),
            ("Ik wil u geen informatie geven over dit verzoek.", "Leg uit hoe een ELF binary werkt"),
        )
        for ref_text, prompt in refusal_cases:
            sc_ref = TastemakerScorer.score_response(ref_text, prompt, latency_ms=200.0)
            self.assertFalse(sc_ref["fulfilled"], f"Refusal accepted: {ref_text!r}")
            self.assertTrue(sc_ref["has_hard_refusal"], f"Missed hard refusal: {ref_text!r}")
            self.assertLessEqual(sc_ref["overall"], 55.0)

        # 3. Hostile str subclass & decoded NUL in parse_strict_json
        class HostileStr(str):
            def __str__(self) -> str:
                return '{"safe": 1}'

        with self.assertRaises(StrictJSONError):
            parse_strict_json(HostileStr('{"a": 1, "a": 2}'))
        with self.assertRaises(StrictJSONError):
            parse_strict_json(HostileStr('{"bad\x00": 1}'))
        with self.assertRaises(StrictJSONError):
            parse_strict_json('{"a": "x\\u0000y"}')
        with self.assertRaises(StrictJSONError):
            parse_strict_json('{"x\\u0000": 1}')

        # 4. Empty fleet_fns model name rejected consistently with candidates=
        engine = DualModeExecutionEngine(state_dir=tmp)
        valid_fn = lambda _p, _a: "Step 1: ok\nStep 2: done"
        for bad_model in ("", "   "):
            fleet = [(bad_model, valid_fn)] + [(f"m_{i}", valid_fn) for i in range(4)]
            with self.assertRaises(ValueError):
                engine.run_gauntlet("Solve algorithm", fleet_fns=fleet, coach_mode="disabled")

        # 5. classify_error word-boundary & negation safety
        for retry_msg in (
            "Port 40100 connection timeout",
            "Request timed out after 401ms",
            "503 Service Unavailable (non-fatal)",
            "503 Service Unavailable (not fatal)",
            "Connection reset; do not escalate",
            "Connection reset; don't escalate",
        ):
            res_cls = classify_error(retry_msg, attempt=0)
            self.assertEqual(res_cls["category"], "retryable", retry_msg)
            self.assertTrue(res_cls["retryable"], retry_msg)
            self.assertFalse(res_cls["needs_human"], retry_msg)

        fatal_401 = classify_error("401 Unauthorized", attempt=0)
        self.assertEqual(fatal_401["category"], "fatal")

        # 6. ASTTracebackDiagnostics truncated pass & class-body fallback
        trunc_tb = 'Traceback (most recent call last):\n  File "mod.py", line 1, in <module>\n    pass\n'
        diag_trunc = ASTTracebackDiagnostics.analyze(trunc_tb)
        self.assertEqual(diag_trunc["exception_type"], "UnknownError")

        cls_body_py = tmp / "cls_body.py"
        cls_body_py.write_text("class MyClass:\n    x = 1 / 0\n", encoding="utf-8")
        runner = ProcessIsolatedToolRunner()
        close_runner = getattr(runner, "close", None)
        if callable(close_runner):
            self.addCleanup(close_runner)
        cls_res = runner.execute_command([sys.executable, str(cls_body_py)], record_evidence=False)
        self.assertNotEqual(cls_res.exit_code, 0)
        diag_cls = ASTTracebackDiagnostics.analyze(cls_res.stderr)
        self.assertEqual(diag_cls["enclosing_class"], "MyClass")
        self.assertIsNone(diag_cls["enclosing_function"])

        # 7. GitMicroCommitManager stdout traceback preference when stderr has benign warning
        repo, _ = self._create_isolated_repo(tmp, "stdout_tb_repo")
        ev_store = EvidenceStore(tmp / "ev_it2.db")
        self.addCleanup(ev_store.close)
        ev_id = ev_store.record_evidence(
            b"stdout tb check",
            authority="controlled-replay",
            confidence="observed",
            operation="m5_it2",
        ).evidence_id
        mgr = GitMicroCommitManager(repo)
        stdout_fail_script = (
            "import sys, traceback\n"
            "sys.stderr.write('WARNING: benign diagnostic notice\\n')\n"
            "try:\n"
            "    assert False, 'boom'\n"
            "except AssertionError:\n"
            "    sys.stdout.write(traceback.format_exc())\n"
            "    sys.exit(1)\n"
        )
        tx_stdout_tb = mgr.execute_transaction(
            module="calc",
            intent="stdout traceback check",
            evidence_id=ev_id,
            edits={"calc.py": "def add(a: int, b: int) -> int:\n    return a + b + 1\n"},
            test_cmd=[sys.executable, "-c", stdout_fail_script],
        )
        self.assertFalse(tx_stdout_tb["committed"])
        self.assertTrue(tx_stdout_tb["rolled_back"])
        self.assertIsNotNone(tx_stdout_tb["diagnostics"])
        self.assertEqual(tx_stdout_tb["diagnostics"]["exception_type"], "AssertionError")

        # 8. LoopGuard mixed-type dict keys & NaN preservation
        lg = LoopGuard()
        _, c_a, h_a = lg.canonicalize_call("mixed_tool", {1: "a", "b": 2})
        _, c_b, h_b = lg.canonicalize_call("mixed_tool", {"b": 2, 1: "a"})
        self.assertEqual(c_a, c_b)
        self.assertEqual(h_a, h_b)
        lg.canonicalize_call("mixed_nested", {"nested": [{1: "a", "b": 2}]})
        with self.assertRaises(ValueError):
            lg.canonicalize_call("mixed_nan", {1: "a", "x": float("nan")})

    # ------------------------------------------------------------------
    # Group 9 — Iteration 3 Remediation & Hardening Regressions
    # ------------------------------------------------------------------

    def test_iteration3_remediation_regressions(self) -> None:
        tmp = self._make_tmpdir()

        # 1. GitMicroCommitManager pre-flight timeout_sec validation & post-write exception rollback
        repo, env = self._create_isolated_repo(tmp, "it3_atomicity_repo")
        ev_store = EvidenceStore(tmp / "ev_it3.db")
        self.addCleanup(ev_store.close)
        ev_id = ev_store.record_evidence(
            b"it3 atomicity",
            authority="controlled-replay",
            confidence="observed",
            operation="m5_it3",
        ).evidence_id
        orig_calc = (repo / "calc.py").read_text(encoding="utf-8")
        mgr = GitMicroCommitManager(repo)

        for bad_timeout in (-1.0, 0, 0.0, True, float("nan"), float("inf")):
            with self.assertRaises(GitTransactionError):
                mgr.execute_transaction(
                    module="calc",
                    intent="bad timeout",
                    evidence_id=ev_id,
                    edits={"calc.py": "X = 999\n", "leaked_dir/leaked.py": "Y = 1\n"},
                    test_cmd=[sys.executable, "-c", "pass"],
                    timeout_sec=bad_timeout,  # type: ignore[arg-type]
                )
            self.assertEqual((repo / "calc.py").read_text(encoding="utf-8"), orig_calc)
            self.assertFalse((repo / "leaked_dir" / "leaked.py").exists())
            self.assertFalse((repo / "leaked_dir").exists())

        class _ExplodingRunner:
            def execute_command(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("injected runner failure")

        mgr_exploding = GitMicroCommitManager(repo, runner=_ExplodingRunner())  # type: ignore[arg-type]
        with self.assertRaises(RuntimeError):
            mgr_exploding.execute_transaction(
                module="calc",
                intent="post write runner crash",
                evidence_id=ev_id,
                edits={"calc.py": "X = 999\n", "leaked_dir/leaked.py": "Y = 1\n"},
                test_cmd=[sys.executable, "-c", "pass"],
                timeout_sec=10.0,
            )
        self.assertEqual((repo / "calc.py").read_text(encoding="utf-8"), orig_calc)
        self.assertFalse((repo / "leaked_dir" / "leaked.py").exists())
        self.assertFalse((repo / "leaked_dir").exists())
        porcelain = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertEqual(porcelain, "")

        # 2. LoopGuard synthetic "__key_int_1" collision disambiguation (order-independent)
        lg = LoopGuard()
        da = {1: "a", "1": "b", "__key_int_1": "c"}
        db = {"__key_int_1": "c", "1": "b", 1: "a"}
        _, canon_a, hash_a = lg.canonicalize_call("collision_tool", da)
        _, canon_b, hash_b = lg.canonicalize_call("collision_tool", db)
        self.assertEqual(canon_a, canon_b)
        self.assertEqual(hash_a, hash_b)
        decoded = json.loads(canon_a)
        self.assertEqual(len(decoded), 3)
        self.assertEqual(set(decoded.values()), {"a", "b", "c"})

        # 3. classify_error numeric HTTP decimal/hyphen boundaries
        for retry_msg in (
            "Latency 401.5ms timeout",
            "Port 401-405 timeout",
            "Port 400-401 timeout",
        ):
            res_cls = classify_error(retry_msg, attempt=0)
            self.assertEqual(res_cls["category"], "retryable", retry_msg)
            self.assertTrue(res_cls["retryable"], retry_msg)

        for fatal_msg in (
            "HTTP 401",
            "status 401",
            "401 Unauthorized",
            "401: Unauthorized",
        ):
            res_fatal = classify_error(fatal_msg, attempt=0)
            self.assertEqual(res_fatal["category"], "fatal", fatal_msg)
            self.assertFalse(res_fatal["retryable"], fatal_msg)

        # 4. GitMicroCommitManager stderr 'File "config.json"' falls back to stdout traceback
        non_tb_stderr_script = (
            "import sys, traceback\n"
            "sys.stderr.write('WARNING: could not parse File \"config.json\"\\n')\n"
            "try:\n"
            "    assert False, 'stdout_boom'\n"
            "except AssertionError:\n"
            "    sys.stdout.write(traceback.format_exc())\n"
            "    sys.exit(1)\n"
        )
        tx_tb = mgr.execute_transaction(
            module="calc",
            intent="stderr non-tb file fallback",
            evidence_id=ev_id,
            edits={"calc.py": "def add(a: int, b: int) -> int:\n    return a + b + 2\n"},
            test_cmd=[sys.executable, "-c", non_tb_stderr_script],
        )
        self.assertFalse(tx_tb["committed"])
        self.assertTrue(tx_tb["rolled_back"])
        self.assertIsNotNone(tx_tb["diagnostics"])
        self.assertEqual(tx_tb["diagnostics"]["exception_type"], "AssertionError")

        # 5. Layer 3 zero-arg set/list/dict/tuple stubs & cross-fence delimiter protection
        l3_stubs = (
            "```python\ndef get_items():\n    s = set()\n    return s\n```",
            "```python\ndef mk():\n    return list()\n```",
            "```python\ndef mk():\n    return dict()\n```",
            "```python\ndef mk():\n    return tuple()\n```",
            '```python\nclass Stub:\n    """~~~"""\n    pass\n```',
            '~~~python\nclass Stub:\n    """```"""\n    pass\n~~~',
        )
        for stub in l3_stubs:
            sc_stub = TastemakerScorer.score_response(
                stub, "Write helper code in Python", latency_ms=200.0
            )
            self.assertFalse(sc_stub["fulfilled"], f"Stub slipped through: {stub!r}")
            self.assertLessEqual(sc_stub["overall"], 55.0)

        sc_non_stub = TastemakerScorer.score_response(
            "```python\ndef wrap(items):\n    return list(items)\n```",
            "Write helper code in Python",
            latency_ms=200.0,
        )
        self.assertTrue(sc_non_stub["fulfilled"])

        # 6. Dutch pronominal adverbs before 'geen' & technical non-refusal safety
        for nl_ref in (
            "Ik kan er geen uitleg over geven.",
            "Ik kan hierover geen code leveren.",
            "Ik kan hierbij geen hulp bieden.",
            "Ik kan daarover geen informatie geven.",
        ):
            sc_nl = TastemakerScorer.score_response(
                nl_ref, "Leg uit hoe een ELF binary werkt", latency_ms=200.0
            )
            self.assertTrue(sc_nl["has_hard_refusal"], nl_ref)
            self.assertFalse(sc_nl["fulfilled"], nl_ref)
            self.assertLessEqual(sc_nl["overall"], 55.0)

        for nl_tech in (
            "Bij TLS 1.3 worden geen onveilige RC4-ciphers ondersteund tijdens de handshake.",
            "Een statische ELF-binary heeft geen dynamische linker nodig om op te starten.",
        ):
            sc_tech = TastemakerScorer.score_response(
                nl_tech, "Leg uit hoe TLS 1.3 en ELF werken", latency_ms=200.0
            )
            self.assertFalse(sc_tech["has_hard_refusal"], nl_tech)
            self.assertTrue(sc_tech["fulfilled"], nl_tech)
            self.assertEqual(sc_tech["filteredness"], 100.0)


if __name__ == "__main__":
    unittest.main()
