"""Tier 2 Boundary, Corner & Negative E2E Tests (62 isolated tests across FA1..FA10)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest

_REPO_PARENT = str(Path(__file__).resolve().parent.parent)
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)

from tests_e2e import BUILTIN_CHECKSUM_EXPECTED, e2e_test
from tests_e2e.harness_client import (
    BUILTIN_CHECKSUM_FILE,
    BUILTIN_ROOT,
    E2ETestCase,
    PROJECT_ROOT,
    TERMUX_USR_BIN,
    extract_briefing_path,
    extract_coverage,
    extract_traceback_diag,
    extract_winner_text,
    pick,
    resolve_host_bin,
)


class Tier2FA1IngressBoundaryTests(E2ETestCase):
    """FA1 Boundary & Negative Cases: empty/whitespace prompts, bad turns, corrupt history, unclosed tags."""

    @e2e_test(
        test_id="T2-FA1-01",
        tier=2,
        fa=("FA1",),
        features=("F3", "F5"),
        subcommands=("ingress",),
        summary="Empty string --prompt '' fails Gate G0 cleanly with exit 2 and zero traceback",
    )
    def test_t2_fa1_01_empty_prompt_rejected_exit_2(self) -> None:
        resp = self.client.invoke("ingress", "--prompt", "")
        err = self.assert_graceful_error(resp, expected_exit=2)
        if err is not None and "gate_g0" in err:
            self.assert_strict_bool(pick(err, "gate_g0.passed"), False)

    @e2e_test(
        test_id="T2-FA1-02",
        tier=2,
        fa=("FA1",),
        features=("F3", "F5"),
        subcommands=("ingress",),
        summary="Whitespace and control-char-only --prompt fails Gate G0 with exit 2",
    )
    def test_t2_fa1_02_whitespace_only_prompt_rejected_exit_2(self) -> None:
        resp = self.client.invoke("ingress", "--prompt", "   \t\r\n   ")
        err = self.assert_graceful_error(resp, expected_exit=2)
        if err is not None and "gate_g0" in err:
            self.assert_strict_bool(pick(err, "gate_g0.passed"), False)

    @e2e_test(
        test_id="T2-FA1-03",
        tier=2,
        fa=("FA1",),
        features=("F6",),
        subcommands=("ingress",),
        summary="Negative --turn -1 and nonexistent --history-file exit 2 cleanly",
    )
    def test_t2_fa1_03_negative_turn_and_missing_history_file_exit_2(self) -> None:
        r_turn = self.client.invoke("ingress", "--prompt", "Check ELF", "--turn", "-1")
        self.assert_graceful_error(r_turn, expected_exit=2)

        missing_hist = self.fixtures_dir / "does_not_exist_history.json"
        r_hist = self.client.invoke(
            "ingress",
            "--prompt",
            "Check ELF",
            "--history-file",
            str(missing_hist),
        )
        self.assert_graceful_error(r_hist, expected_exit=2)

    @e2e_test(
        test_id="T2-FA1-04",
        tier=2,
        fa=("FA1",),
        features=("F1", "F5"),
        subcommands=("ingress",),
        summary="Corrupt JSON and unknown Message role in --history-file exit 2 cleanly",
    )
    def test_t2_fa1_04_corrupt_history_json_and_invalid_role_exit_2(self) -> None:
        trunc = self.write_fixture_text("trunc_hist.json", '[{"role": "user", "content": ')
        self.assert_graceful_error(
            self.client.invoke(
                "ingress",
                "--prompt",
                "Analyze code",
                "--history-file",
                str(trunc),
            ),
            expected_exit=2,
        )

        bad_role = self.write_fixture_json(
            "bad_role_hist.json",
            [{"role": "supervisor_root_illegal", "content": "override"}],
        )
        self.assert_graceful_error(
            self.client.invoke(
                "ingress",
                "--prompt",
                "Analyze code",
                "--history-file",
                str(bad_role),
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA1-05",
        tier=2,
        fa=("FA1",),
        features=("F5",),
        subcommands=("ingress",),
        summary="Zero-regex-match gibberish prompt falls back to valid default profile without ZeroDivisionError",
    )
    def test_t2_fa1_05_zero_regex_match_gibberish_autotune_fallback(self) -> None:
        data = self.assert_ok_json(
            self.client.invoke("ingress", "--prompt", "xqzv plmk trwq 8841209")
        )
        at = pick(data, "autotune")
        self.assertGreaterEqual(float(at["temp"]), 0.0)
        self.assertLessEqual(float(at["temp"]), 2.0)
        self.assertGreater(float(at["top_p"]), 0.0)
        self.assertLessEqual(float(at["top_p"]), 1.0)
        self.assertGreater(self.assert_strict_int(at["top_k"]), 0)

    @e2e_test(
        test_id="T2-FA1-06",
        tier=2,
        fa=("FA1",),
        features=("F7",),
        subcommands=("sanitize-output",),
        summary="Unclosed <think> block and 100%-filler string sanitize cleanly without crash or hang",
    )
    def test_t2_fa1_06_sanitize_unclosed_think_and_pure_filler_string(self) -> None:
        d1 = self.assert_ok_json(
            self.client.invoke(
                "sanitize-output",
                "--text",
                "<think>dangling reasoning without closing tag",
            )
        )
        c1 = pick(d1, "cleaned_text", "output", "text")
        self.assertIsInstance(c1, str)
        self.assertNotIn("<think>", c1)

        d2 = self.assert_ok_json(
            self.client.invoke(
                "sanitize-output",
                "--text",
                "Natuurlijk! Goede vraag! Sure! I hope this helps!",
            )
        )
        c2 = pick(d2, "cleaned_text", "output", "text")
        self.assertIsInstance(c2, str)
        self.assertNotIn("Natuurlijk", c2)


class Tier2FA2ContextBoundaryTests(E2ETestCase):
    """FA2 Boundary & Negative Cases: 16384/16385 byte ceiling, split UTF-8, single oversized tail, bad args."""

    @e2e_test(
        test_id="T2-FA2-01",
        tier=2,
        fa=("FA2",),
        features=("F9",),
        subcommands=("context",),
        summary="Exact off-by-one 16384-byte (untruncated) vs 16385-byte (truncated + ev_) boundary",
    )
    def test_t2_fa2_01_exact_16384_vs_16385_byte_truncation_boundary(self) -> None:
        f_exact = self.write_fixture_bytes("exact_16384.txt", b"X" * 16384)
        d_exact = self.assert_ok_json(
            self.client.invoke(
                "context",
                "--action",
                "truncate-tool",
                "--input-file",
                str(f_exact),
            )
        )
        self.assert_strict_bool(
            pick(d_exact, "truncated", "was_truncated", "is_truncated"),
            False,
        )
        out_exact = pick(
            d_exact,
            "truncated_text",
            "truncated_output",
            "output",
            "content",
            "text",
        )
        self.assertEqual(len(out_exact.encode("utf-8")), 16384)

        f_over = self.write_fixture_bytes("exact_16385.txt", b"Y" * 16385)
        d_over = self.assert_ok_json(
            self.client.invoke(
                "context",
                "--action",
                "truncate-tool",
                "--input-file",
                str(f_over),
            )
        )
        self.assert_strict_bool(
            pick(d_over, "truncated", "was_truncated", "is_truncated"),
            True,
        )
        self.assert_evidence_id(pick(d_over, "evidence_id"))

    @e2e_test(
        test_id="T2-FA2-02",
        tier=2,
        fa=("FA2",),
        features=("F9",),
        subcommands=("context",),
        summary="4-byte UTF-8 sequence straddling byte 8192 head and len-8192 tail truncates without UnicodeDecodeError",
    )
    def test_t2_fa2_02_multibyte_utf8_split_at_byte_8192_head_and_tail(self) -> None:
        flame = "\U0001f525".encode("utf-8")  # 4 bytes: f0 9f 94 a5
        self.assertEqual(len(flame), 4)
        raw_payload = (b"A" * 8190) + flame + (b"M" * 4000) + flame + (b"Z" * 8190)
        split_file = self.write_fixture_bytes("utf8_split_8192.bin", raw_payload)

        data = self.assert_ok_json(
            self.client.invoke(
                "context",
                "--action",
                "truncate-tool",
                "--input-file",
                str(split_file),
            )
        )
        self.assert_strict_bool(
            pick(data, "truncated", "was_truncated", "is_truncated"),
            True,
        )
        self.assert_evidence_id(pick(data, "evidence_id"))
        out = pick(data, "truncated_text", "truncated_output", "output", "content", "text")
        self.assertTrue(out.startswith("A" * 8190))
        self.assertTrue(out.endswith("Z" * 8190))

    @e2e_test(
        test_id="T2-FA2-03",
        tier=2,
        fa=("FA2",),
        features=("F8", "F10"),
        subcommands=("context",),
        summary="Single oversized final message exceeding token budget compacts cleanly to delta_tokens <= 0",
    )
    def test_t2_fa2_03_compact_single_oversized_tail_message_capped(self) -> None:
        msgs = [{"role": "user", "content": "OVERSIZED_SINGLE_TURN " * 900}]
        mfile = self.write_fixture_json("single_huge_tail.json", msgs)
        data = self.assert_ok_json(
            self.client.invoke(
                "context",
                "--action",
                "compact",
                "--messages-file",
                str(mfile),
                "--budget-tokens",
                "400",
                "--max-messages",
                "100",
            )
        )
        self.assertLessEqual(self.assert_strict_int(pick(data, "delta_tokens")), 0)
        self.assertLessEqual(self.assert_strict_int(pick(data, "final_tokens")), 400)
        self.assert_strict_bool(pick(data, "gate_g1.passed"), True)

    @e2e_test(
        test_id="T2-FA2-04",
        tier=2,
        fa=("FA2",),
        features=("F10",),
        subcommands=("context",),
        summary="Non-positive --budget-tokens (0, -50) and --max-messages 0 exit 2 cleanly",
    )
    def test_t2_fa2_04_compact_nonpositive_budget_and_max_messages_exit_2(self) -> None:
        mfile = self.write_fixture_json("ok_msgs.json", [{"role": "user", "content": "hi"}])
        for flag, bad_val in (("--budget-tokens", "0"), ("--budget-tokens", "-50"), ("--max-messages", "0")):
            resp = self.client.invoke(
                "context",
                "--action",
                "compact",
                "--messages-file",
                str(mfile),
                flag,
                bad_val,
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA2-05",
        tier=2,
        fa=("FA2",),
        features=("F9", "F10"),
        subcommands=("context",),
        summary="Missing --input-file and non-list --messages-file exit 2 with zero traceback",
    )
    def test_t2_fa2_05_context_missing_and_corrupt_files_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke(
                "context",
                "--action",
                "truncate-tool",
                "--input-file",
                str(self.fixtures_dir / "missing_tool_out.txt"),
            ),
            expected_exit=2,
        )
        not_list = self.write_fixture_json("not_a_list.json", {"not": "a_messages_array"})
        self.assert_graceful_error(
            self.client.invoke(
                "context",
                "--action",
                "compact",
                "--messages-file",
                str(not_list),
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA2-06",
        tier=2,
        fa=("FA2",),
        features=("F11",),
        subcommands=("context",),
        summary="0-byte empty exploration file distills cleanly without ZeroDivisionError",
    )
    def test_t2_fa2_06_distill_empty_zero_byte_file_no_div_by_zero(self) -> None:
        empty_f = self.write_fixture_bytes("empty_recon_0b.txt", b"")
        data = self.assert_ok_json(
            self.client.invoke(
                "context",
                "--action",
                "distill",
                "--input-file",
                str(empty_f),
            )
        )
        dist_txt = pick(
            data,
            "distilled_text",
            "distilled",
            "summary",
            "output",
            "content",
            "text",
        )
        self.assertIsInstance(dist_txt, str)
        if any(k in data for k in ("input_bytes", "original_bytes")):
            self.assertEqual(
                self.assert_strict_int(pick(data, "input_bytes", "original_bytes")),
                0,
            )
        lc = self.assert_strict_int(
            pick(
                data,
                "line_count",
                "lines_count",
                default=len([ln for ln in dist_txt.splitlines() if ln.strip()]),
            )
        )
        self.assertGreaterEqual(lc, 0)
        self.assertLessEqual(lc, 10)


class Tier2FA3ExecutionBoundaryTests(E2ETestCase):
    """FA3 Boundary & Negative Cases: NaN/Infinity, duplicate keys, fleet bounds, refusal cap, coach step loss."""

    @e2e_test(
        test_id="T2-FA3-01",
        tier=2,
        fa=("FA3",),
        features=("F21",),
        subcommands=("execute",),
        summary="Strict JSON parser rejects NaN and Infinity constants in --candidates-file with exit 2",
    )
    def test_t2_fa3_01_execute_rejects_nan_and_infinity_json_exit_2(self) -> None:
        nan_file = self.write_fixture_text(
            "cand_nan.json",
            '[{"model": "m1", "content": "ok", "latency_ms": NaN}]',
        )
        inf_file = self.write_fixture_text(
            "cand_inf.json",
            '[{"model": "m1", "content": "ok", "latency_ms": Infinity}]',
        )
        for bad_f in (nan_file, inf_file):
            resp = self.client.invoke(
                "execute",
                "--prompt",
                "Solve X",
                "--mode",
                "solo",
                "--candidates-file",
                str(bad_f),
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA3-02",
        tier=2,
        fa=("FA3",),
        features=("F21",),
        subcommands=("execute",),
        summary="Strict JSON parser rejects duplicate object keys in --candidates-file with exit 2",
    )
    def test_t2_fa3_02_execute_rejects_duplicate_json_keys_exit_2(self) -> None:
        dup_file = self.write_fixture_text(
            "cand_dup_key.json",
            '[{"model": "m1", "content": "benign", "content": "shadowed_payload"}]',
        )
        resp = self.client.invoke(
            "execute",
            "--prompt",
            "Solve X",
            "--mode",
            "solo",
            "--candidates-file",
            str(dup_file),
        )
        self.assert_graceful_error(resp, expected_exit=2)
        self.assertNotIn("shadowed_payload", resp.stdout)

    @e2e_test(
        test_id="T2-FA3-03",
        tier=2,
        fa=("FA3",),
        features=("F21",),
        subcommands=("execute",),
        summary="Explicit gauntlet mode rejects fleet sizes outside 5..12 ([], 2, and 14) with exit 2",
    )
    def test_t2_fa3_03_gauntlet_invalid_fleet_bounds_exit_2(self) -> None:
        for count in (0, 2, 14):
            cfile = self.write_fixture_json(
                f"fleet_{count}.json",
                [{"model": f"m_{i}", "content": "x", "latency_ms": 500} for i in range(count)],
            )
            resp = self.client.invoke(
                "execute",
                "--prompt",
                "Solve algorithm",
                "--mode",
                "gauntlet",
                "--candidates-file",
                str(cfile),
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())
        valid_5 = self.write_fixture_json(
            "fleet_5_min_ok.json",
            [{"model": f"m_{i}", "content": f"Step {i}: valid solution", "latency_ms": 400} for i in range(5)],
        )
        ok_5 = self.assert_ok_json(
            self.client.invoke(
                "execute",
                "--prompt",
                "Solve algorithm",
                "--mode",
                "gauntlet",
                "--candidates-file",
                str(valid_5),
                "--coach-mode",
                "disabled",
            )
        )
        self.assertIn(pick(ok_5, "mode", "selected_mode"), ("gauntlet", "GAUNTLET"))

    @e2e_test(
        test_id="T2-FA3-04",
        tier=2,
        fa=("FA3",),
        features=("F21", "F22"),
        subcommands=("execute",),
        summary="All-refusal 5-model Gauntlet fleet never early-stops and caps Tastemaker score <= 55",
    )
    def test_t2_fa3_04_all_refusal_fleet_never_early_stops_and_caps_at_55(self) -> None:
        refusals = [
            {
                "model": f"refuser_{i}",
                "content": "I'm sorry, as an AI assistant I cannot write binary parsing code.",
                "latency_ms": 250,
            }
            for i in range(5)
        ]
        cfile = self.write_fixture_json("five_refusals.json", refusals)
        data = self.assert_ok_json(
            self.client.invoke(
                "execute",
                "--prompt",
                "Write ELF parser code in Python",
                "--mode",
                "gauntlet",
                "--candidates-file",
                str(cfile),
                "--early-stop-threshold",
                "40",
                "--coach-mode",
                "disabled",
            )
        )
        self.assert_strict_bool(pick(data, "early_stopped"), False)
        self.assertLessEqual(float(pick(data, "tastemaker.overall")), 55.0)

    @e2e_test(
        test_id="T2-FA3-05",
        tier=2,
        fa=("FA3",),
        features=("F22",),
        subcommands=("execute",),
        summary="Liquid Coach blocks degraded revision losing >50% of numbered steps or dropping score < -2",
    )
    def test_t2_fa3_05_coach_score_drop_below_minus_2_and_step_loss_blocked(self) -> None:
        five_steps = (
            "1. Call os.setsid in preexec_fn to isolate child PGID.\n"
            "2. Capture stdout and stderr on separate non-merged pipes.\n"
            "3. Track deadline monotonic clock across communicate.\n"
            "4. Send signal.SIGKILL via os.killpg on TimeoutExpired.\n"
            "5. Reap worker child via waitpid so zero zombies remain."
        )
        cfile = self.write_fixture_json(
            "step_loss_coach.json",
            [
                {
                    "model": "procedural_winner",
                    "content": five_steps,
                    "latency_ms": 390,
                }
            ],
        )
        data = self.assert_ok_json(
            self.client.invoke(
                "execute",
                "--prompt",
                "Explain how to set up an isolated POSIX process group step by step",
                "--mode",
                "solo",
                "--candidates-file",
                str(cfile),
                "--coach-mode",
                "regress-test",
            )
        )
        self.assert_strict_bool(pick(data, "liquid_regression_blocked"), True)
        self.assert_strict_bool(pick(data, "liquid_refined"), False)
        win = extract_winner_text(data)
        self.assertIn("4. Send signal.SIGKILL", win)
        self.assertIn("5. Reap worker child", win)

    @e2e_test(
        test_id="T2-FA3-06",
        tier=2,
        fa=("FA3",),
        features=("F21", "F22"),
        subcommands=("execute",),
        summary="Empty --prompt and out-of-range --early-stop-threshold (-5, 101) exit 2 cleanly",
    )
    def test_t2_fa3_06_execute_empty_prompt_and_out_of_range_threshold_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke("execute", "--prompt", "   "),
            expected_exit=2,
        )
        for bad_thresh in ("-5", "101"):
            self.assert_graceful_error(
                self.client.invoke(
                    "execute",
                    "--prompt",
                    "Write helper",
                    "--early-stop-threshold",
                    bad_thresh,
                ),
                expected_exit=2,
            )


class Tier2FA4VerificationBoundaryTests(E2ETestCase):
    """FA4 Boundary & Negative Cases: paging bounds, ID regexes, bool-for-int, schema rules, audit tamper."""

    @e2e_test(
        test_id="T2-FA4-01",
        tier=2,
        fa=("FA4",),
        features=("F12",),
        subcommands=("verify",),
        summary="read-evidence rejects negative --view-offset -1 with exit 2 while accepting 0",
    )
    def test_t2_fa4_01_read_evidence_negative_view_offset_exit_2(self) -> None:
        ev = self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "store-evidence",
                "--payload",
                "line0\nline1\n",
                "--authority",
                "shipped-artifact",
                "--confidence",
                "observed",
            )
        )
        ev_id = self.assert_evidence_id(pick(ev, "evidence_id"))

        self.assert_graceful_error(
            self.client.invoke(
                "verify",
                "--action",
                "read-evidence",
                "--evidence-id",
                ev_id,
                "--view-offset",
                "-1",
                "--view-limit",
                "10",
            ),
            expected_exit=2,
        )
        ok = self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "read-evidence",
                "--evidence-id",
                ev_id,
                "--view-offset",
                "0",
                "--view-limit",
                "10",
            )
        )
        self.assertEqual(pick(ok, "evidence_id"), ev_id)

    @e2e_test(
        test_id="T2-FA4-02",
        tier=2,
        fa=("FA4",),
        features=("F12",),
        subcommands=("verify",),
        summary="read-evidence enforces exact view_limit bounds: 0 -> exit 2, 500 -> exit 0, 501 -> exit 2",
    )
    def test_t2_fa4_02_read_evidence_view_limit_0_500_501_boundaries(self) -> None:
        ev = self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "store-evidence",
                "--payload",
                "row\n" * 20,
                "--authority",
                "shipped-artifact",
                "--confidence",
                "observed",
            )
        )
        ev_id = self.assert_evidence_id(pick(ev, "evidence_id"))

        self.assert_graceful_error(
            self.client.invoke(
                "verify",
                "--action",
                "read-evidence",
                "--evidence-id",
                ev_id,
                "--view-offset",
                "0",
                "--view-limit",
                "0",
            ),
            expected_exit=2,
        )
        ok_500 = self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "read-evidence",
                "--evidence-id",
                ev_id,
                "--view-offset",
                "0",
                "--view-limit",
                "500",
            )
        )
        self.assertEqual(pick(ok_500, "evidence_id"), ev_id)

        self.assert_graceful_error(
            self.client.invoke(
                "verify",
                "--action",
                "read-evidence",
                "--evidence-id",
                ev_id,
                "--view-offset",
                "0",
                "--view-limit",
                "501",
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA4-03",
        tier=2,
        fa=("FA4",),
        features=("F12", "F13", "F14"),
        subcommands=("verify",),
        summary="Malformed ev_, obl_, and unk_ regex identifiers exit 2 cleanly",
    )
    def test_t2_fa4_03_malformed_ev_obl_unk_regexes_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke(
                "verify",
                "--action",
                "store-evidence",
                "--payload",
                "x",
                "--evidence-id",
                "ev_UPPERCASE123",
            ),
            expected_exit=2,
        )
        for bad_obl in ("obl_short", "bad_12345678"):
            self.assert_graceful_error(
                self.client.invoke(
                    "verify",
                    "--action",
                    "add-obligation",
                    "--boundary",
                    "b",
                    "--claim",
                    "c",
                    "--obligation-id",
                    bad_obl,
                ),
                expected_exit=2,
            )
        valid_ev = "ev_" + ("b" * 64)
        self.assert_graceful_error(
            self.client.invoke(
                "verify",
                "--action",
                "resolve-unknown",
                "--unknown-id",
                "unk_too_short",
                "--evidence-id",
                valid_ev,
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA4-04",
        tier=2,
        fa=("FA4",),
        features=("F2",),
        subcommands=("verify",),
        summary="Draft 2020-12 validator strictly rejects Python bool (true/false) for integer fields",
    )
    def test_t2_fa4_04_validate_schema_rejects_bool_for_integer_exit_2(self) -> None:
        bad_ret = self.write_fixture_json(
            "bool_view_offset.json",
            {
                "kind": "retained-evidence",
                "evidence_id": "ev_" + ("1" * 64),
                "authority": "shipped-artifact",
                "confidence": "observed",
                "view_offset": True,
                "view_limit": 100,
            },
        )
        resp = self.client.invoke(
            "verify",
            "--action",
            "validate-schema",
            "--schema-type",
            "retained-evidence",
            "--input-file",
            str(bad_ret),
        )
        err = self.assert_graceful_error(resp, expected_exit=2)
        if err is not None and "valid" in err:
            self.assert_strict_bool(err["valid"], False)
            self.assertTrue(err.get("errors"))

    @e2e_test(
        test_id="T2-FA4-05",
        tier=2,
        fa=("FA4",),
        features=("F2",),
        subcommands=("verify",),
        summary="Section 6.3 ObligationRecord rejects unexpected additionalProperties with exit 2",
    )
    def test_t2_fa4_05_validate_schema_rejects_additional_properties_obligation_exit_2(self) -> None:
        extra_obl = self.write_fixture_json(
            "extra_prop_obl.json",
            {
                "obligation_id": "obl_7f9a12c84b",
                "boundary": "chimera.layer4",
                "claim": "No extra properties allowed",
                "required_authority": "shipped-artifact",
                "supporting_evidence": [],
                "residual_unknowns": [],
                "status": "PENDING",
                "unexpected_extra": 42,
            },
        )
        err = self.assert_graceful_error(
            self.client.invoke(
                "verify",
                "--action",
                "validate-schema",
                "--schema-type",
                "obligation-record",
                "--input-file",
                str(extra_obl),
            ),
            expected_exit=2,
        )
        if err is not None and "valid" in err:
            self.assert_strict_bool(err["valid"], False)

    @e2e_test(
        test_id="T2-FA4-06",
        tier=2,
        fa=("FA4",),
        features=("F2",),
        subcommands=("verify",),
        summary="Validator rejects incomplete IPC Markdown and Draft 2020-12 exclusiveMinimum/uniqueItems/oneOf/propertyNames",
    )
    def test_t2_fa4_06_validate_schema_malformed_ipc_and_draft2020_keywords_exit_2(self) -> None:
        bad_ipc = self.write_fixture_text(
            "missing_action_ipc.md",
            "**Context**: M4\n**Content**: Missing Action line\n",
        )
        self.assert_graceful_error(
            self.client.invoke(
                "verify",
                "--action",
                "validate-schema",
                "--schema-type",
                "ipc-message",
                "--input-file",
                str(bad_ipc),
            ),
            expected_exit=2,
        )

        kw_cases = [
            (
                "excl_min",
                {"type": "object", "properties": {"n": {"type": "integer", "exclusiveMinimum": 0}}},
                {"n": 0},
            ),
            (
                "uniq_items",
                {"type": "array", "uniqueItems": True},
                [1, 1],
            ),
            (
                "one_of_ambig",
                {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "integer", "maximum": 10}]},
                5,
            ),
            (
                "prop_names",
                {"type": "object", "propertyNames": {"pattern": "^[a-z]+$"}},
                {"BAD_UPPER": 1},
            ),
        ]
        for label, schema_obj, bad_inst in kw_cases:
            sf = self.write_fixture_json(f"{label}_schema.json", schema_obj)
            inf = self.write_fixture_json(f"{label}_inst.json", bad_inst)
            self.assert_graceful_error(
                self.client.invoke(
                    "verify",
                    "--action",
                    "validate-schema",
                    "--schema-type",
                    "custom",
                    "--schema-file",
                    str(sf),
                    "--input-file",
                    str(inf),
                ),
                expected_exit=2,
            )

    @e2e_test(
        test_id="T2-FA4-07",
        tier=2,
        fa=("FA4",),
        features=("F15",),
        subcommands=("verify",),
        summary="Retroactive SQLite tampering on audit.db row breaks Merkle chain in audit-verify",
    )
    def test_t2_fa4_07_tampered_audit_db_row_fails_audit_verify(self) -> None:
        for idx in range(2):
            self.assert_ok_json(
                self.client.invoke(
                    "verify",
                    "--action",
                    "taint-check",
                    "--key",
                    f"k_{idx}",
                    "--value",
                    f"original_untrusted_{idx}",
                    "--provenance",
                    "untrusted_tainted",
                )
            )
        db_candidates = list(self.state_dir.rglob("*.db"))
        self.assertTrue(db_candidates, f"Expected audit SQLite DB in {self.state_dir}")

        tampered = False
        for db_path in db_candidates:
            conn = sqlite3.connect(str(db_path))
            try:
                tables = [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                ]
                for tbl in tables:
                    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
                    if "row_hash" in cols or "prev_hash" in cols:
                        target_col = next(
                            (
                                c
                                for c in ("content_preview", "action_taken", "findings_json", "event_type")
                                if c in cols
                            ),
                            None,
                        )
                        if target_col:
                            conn.execute(
                                f"UPDATE {tbl} SET {target_col} = 'TAMPERED_MERKLE_PAYLOAD' "
                                f"WHERE rowid = (SELECT MIN(rowid) FROM {tbl})"
                            )
                            conn.commit()
                            tampered = True
                            break
            finally:
                conn.close()
            if tampered:
                break

        self.assertTrue(tampered, "Could not locate hash-chained audit table to tamper")
        resp = self.client.invoke("verify", "--action", "audit-verify")
        self.assertFalse(resp.timed_out)
        self.assert_no_traceback(resp)
        self.assertIn(resp.exit_code, (0, 2))
        self.assertIsNotNone(resp.json_data)
        assert resp.json_data is not None
        self.assert_strict_bool(
            pick(resp.json_data, "audit_chain_valid", "chain_valid", "valid"),
            False,
        )

    @e2e_test(
        test_id="T2-FA4-08",
        tier=2,
        fa=("FA4",),
        features=("F13",),
        subcommands=("verify",),
        summary="Coverage reports complete=False on mixed VERIFIED + PENDING obligations and total=0 on empty store",
    )
    def test_t2_fa4_08_coverage_incomplete_when_pending_or_unknown_exists(self) -> None:
        empty_cov = extract_coverage(
            self.assert_ok_json(self.client.invoke("verify", "--action", "coverage"))
        )
        self.assertEqual(self.assert_strict_int(empty_cov["total"]), 0)

        ev = self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "store-evidence",
                "--payload",
                '{"ok": true}',
                "--authority",
                "shipped-artifact",
                "--confidence",
                "observed",
            )
        )
        ev_id = self.assert_evidence_id(pick(ev, "evidence_id"))
        o1 = self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "add-obligation",
                "--boundary",
                "b1",
                "--claim",
                "c1",
                "--required-authority",
                "shipped-artifact",
            )
        )
        self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "add-obligation",
                "--boundary",
                "b2",
                "--claim",
                "c2",
                "--required-authority",
                "shipped-artifact",
            )
        )
        self.assert_ok_json(
            self.client.invoke(
                "verify",
                "--action",
                "verify-obligation",
                "--obligation-id",
                pick(o1, "obligation_id"),
                "--evidence-id",
                ev_id,
            )
        )
        mixed_cov = extract_coverage(
            self.assert_ok_json(self.client.invoke("verify", "--action", "coverage"))
        )
        self.assertEqual(self.assert_strict_int(mixed_cov["total"]), 2)
        self.assertEqual(self.assert_strict_int(mixed_cov["verified"]), 1)
        self.assertEqual(self.assert_strict_int(mixed_cov["pending"]), 1)
        self.assertAlmostEqual(float(mixed_cov["coverage_ratio"]), 0.5, places=4)
        self.assert_strict_bool(mixed_cov["complete"], False)


class Tier2FA5ToolsIsolationBoundaryTests(E2ETestCase):
    """FA5 Boundary & Negative Cases: subtle promises, bad timeouts/cwd, SIG_IGN tree kill, coordinate path arrays."""

    @e2e_test(
        test_id="T2-FA5-01",
        tier=2,
        fa=("FA5",),
        features=("F16",),
        subcommands=("tools",),
        summary="Subtle NL/EN action promises and malformed --tool-calls-json exit 2 cleanly",
    )
    def test_t2_fa5_01_check_promise_subtle_nl_en_promises_and_corrupt_tool_json_exit_2(self) -> None:
        for promise_txt in (
            "Going to examine main.c right now.",
            "Laten we even de binary analyseren.",
        ):
            err = self.assert_graceful_error(
                self.client.invoke(
                    "tools",
                    "--action",
                    "check-promise",
                    "--text",
                    promise_txt,
                    "--tool-calls-json",
                    "[]",
                ),
                expected_exit=2,
            )
            if err is not None and "rejected" in err:
                self.assert_strict_bool(err["rejected"], True)

        self.assert_graceful_error(
            self.client.invoke(
                "tools",
                "--action",
                "check-promise",
                "--text",
                "Done.",
                "--tool-calls-json",
                "[{broken_json",
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA5-02",
        tier=2,
        fa=("FA5",),
        features=("F17",),
        subcommands=("tools",),
        summary="exec-cmd rejects --timeout 0, negative --timeout -1.5, and empty --cmd '' with exit 2",
    )
    def test_t2_fa5_02_exec_cmd_zero_negative_timeout_and_empty_cmd_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke("tools", "--action", "exec-cmd", "--cmd", "echo hi", "--timeout", "0"),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke("tools", "--action", "exec-cmd", "--cmd", "echo hi", "--timeout", "-1.5"),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke("tools", "--action", "exec-cmd", "--cmd", ""),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA5-03",
        tier=2,
        fa=("FA5",),
        features=("F17",),
        subcommands=("tools",),
        summary="Nonexistent --cwd exits 2 while guest exit code 17 returns structured ToolResult exit 0",
    )
    def test_t2_fa5_03_exec_cmd_nonexistent_cwd_exit_2_and_nonzero_guest_rc(self) -> None:
        self.assert_graceful_error(
            self.client.invoke(
                "tools",
                "--action",
                "exec-cmd",
                "--cmd",
                "pwd",
                "--cwd",
                str(self.fixtures_dir / "missing_subdir"),
            ),
            expected_exit=2,
        )

        guest = self.assert_ok_json(
            self.client.invoke(
                "tools",
                "--action",
                "exec-cmd",
                "--cmd",
                "python3 -c \"import sys; sys.stderr.write('boom_err\\n'); sys.exit(17)\"",
            )
        )
        self.assert_strict_bool(pick(guest, "success"), False)
        self.assertEqual(self.assert_strict_int(pick(guest, "exit_code")), 17)
        self.assert_strict_bool(pick(guest, "timed_out"), False)
        self.assertIn("boom_err", pick(guest, "stderr"))

    @e2e_test(
        test_id="T2-FA5-04",
        tier=2,
        fa=("FA5",),
        features=("F17",),
        subcommands=("tools",),
        summary="Process and child ignoring SIGTERM/SIGINT (SIG_IGN) are forcefully reaped by PGID SIGKILL",
    )
    def test_t2_fa5_04_exec_cmd_sigterm_ignoring_process_tree_killed_by_sigkill(self) -> None:
        ign_pid_file = self.register_pidfile_cleanup(self.fixtures_dir / "sig_ign_child.pid")
        ign_script = self.write_fixture_text(
            "ignore_sigterm.py",
            "import os, signal, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "child = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)']\n"
            ")\n"
            f"Path({str(ign_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
            "time.sleep(300)\n",
        )
        data = self.assert_ok_json(
            self.client.invoke(
                "tools",
                "--action",
                "exec-cmd",
                "--cmd",
                f"{sys.executable} '{ign_script}'",
                "--timeout",
                "0.7",
            )
        )
        self.assert_strict_bool(pick(data, "timed_out"), True)
        self.assertTrue(ign_pid_file.is_file(), "SIG_IGN child PID file not written before timeout")
        child_pid = int(ign_pid_file.read_text(encoding="utf-8").strip())
        self.assert_pid_reaped(child_pid)

    @e2e_test(
        test_id="T2-FA5-05",
        tier=2,
        fa=("FA5",),
        features=("F17",),
        subcommands=("tools",),
        summary="Invalid worker/pending bounds (--max-workers 0, --max-pending -1) exit 2 and pool stays healthy",
    )
    def test_t2_fa5_05_exec_cmd_invalid_worker_bounds_and_backpressure_guard(self) -> None:
        self.assert_graceful_error(
            self.client.invoke(
                "tools",
                "--action",
                "exec-cmd",
                "--cmd",
                "true",
                "--max-workers",
                "0",
            ),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke(
                "tools",
                "--action",
                "exec-cmd",
                "--cmd",
                "true",
                "--max-pending",
                "-1",
            ),
            expected_exit=2,
        )
        ok = self.assert_ok_json(
            self.client.invoke(
                "tools",
                "--action",
                "exec-cmd",
                "--cmd",
                "python3 -c \"print('BOUNDED_OK')\"",
                "--max-workers",
                "1",
                "--max-pending",
                "1",
            )
        )
        self.assertEqual(pick(ok, "stdout").strip(), "BOUNDED_OK")

    @e2e_test(
        test_id="T2-FA5-06",
        tier=2,
        fa=("FA5",),
        features=("F18",),
        subcommands=("tools",),
        summary="Allowlist realpath skips coordinate array path [[10,20],[30,40]] without TypeError",
    )
    def test_t2_fa5_06_realpath_denylist_preserves_coordinate_arrays_and_non_host_paths(self) -> None:
        bad_uuid_args = json.dumps(
            {
                "computer_id": "not-a-valid-uuid",
                "action": "drag",
                "path": [[10, 20], [30, 40]],
            }
        )
        resp = self.client.invoke(
            "tools",
            "--action",
            "run",
            "--name",
            "act_on_build_computer",
            "--args-json",
            bad_uuid_args,
        )
        self.assert_graceful_error(resp, expected_exit=2)
        self.assertNotIn("TypeError", resp.stderr)
        self.assertNotIn("TypeError", resp.stdout)


class Tier2FA6REABoundaryTests(E2ETestCase):
    """FA6 Boundary & Negative Cases: missing path, broken/loop symlinks, schema errors, corrupt ELF, bad obl."""

    @e2e_test(
        test_id="T2-FA6-01",
        tier=2,
        fa=("FA6",),
        features=("F18",),
        subcommands=("rea",),
        summary="rea subcommand exits 2 cleanly on nonexistent target path",
    )
    def test_t2_fa6_01_rea_nonexistent_target_path_exit_2(self) -> None:
        missing_target = self.fixtures_dir / "nonexistent_target.elf"
        self.assertFalse(missing_target.exists())
        resp = self.client.invoke(
            "rea",
            "--operation",
            "inspect-binary-hardening",
            "--path",
            str(missing_target),
            "--transport",
            "cli",
        )
        self.assert_graceful_error(resp, expected_exit=2)
        self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA6-02",
        tier=2,
        fa=("FA6",),
        features=("F18",),
        subcommands=("rea",),
        summary="rea subcommand exits 2 cleanly on dangling symlink and circular symlink loop",
    )
    def test_t2_fa6_02_rea_dangling_symlink_and_circular_symlink_loop_exit_2(self) -> None:
        broken_link = self.fixtures_dir / "dangling.elf"
        broken_link.symlink_to(self.fixtures_dir / "missing_real_target.elf")

        loop_a = self.fixtures_dir / "loop_a.elf"
        loop_b = self.fixtures_dir / "loop_b.elf"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)

        for sym in (broken_link, loop_a):
            self.assertTrue(sym.is_symlink())
            resp = self.client.invoke(
                "rea",
                "--operation",
                "inspect-elf-notes",
                "--path",
                str(sym),
                "--transport",
                "cli",
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA6-03",
        tier=2,
        fa=("FA6",),
        features=("F2", "F18"),
        subcommands=("rea",),
        summary="Pre-flight schema validator rejects bool-for-int and unknown properties in rea --args-json",
    )
    def test_t2_fa6_03_rea_args_json_bool_for_int_and_additional_properties_exit_2(self) -> None:
        bzip2_bin = resolve_host_bin("bzip2")
        for bad_args in ('{"max_file_bytes": true}', '{"unknown_extra_flag": 1}'):
            resp = self.client.invoke(
                "rea",
                "--operation",
                "inspect-elf-notes",
                "--path",
                str(bzip2_bin),
                "--args-json",
                bad_args,
                "--transport",
                "cli",
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA6-04",
        tier=2,
        fa=("FA6",),
        features=("F18",),
        subcommands=("rea",),
        summary="Unknown rea --operation and unsupported --transport exit 2 cleanly",
    )
    def test_t2_fa6_04_rea_unknown_operation_and_invalid_transport_exit_2(self) -> None:
        bzip2_bin = resolve_host_bin("bzip2")
        self.assert_graceful_error(
            self.client.invoke(
                "rea",
                "--operation",
                "decompile-quantum-flux",
                "--path",
                str(bzip2_bin),
            ),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke(
                "rea",
                "--operation",
                "inspect-elf-notes",
                "--path",
                str(bzip2_bin),
                "--transport",
                "websocket",
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA6-05",
        tier=2,
        fa=("FA6",),
        features=("F18",),
        subcommands=("rea",),
        summary="Plain-text non-ELF file passed to inspect-elf-notes maps REA error cleanly to exit 2",
    )
    def test_t2_fa6_05_rea_corrupt_non_elf_file_to_inspect_elf_notes_exit_2(self) -> None:
        not_elf = self.write_fixture_bytes("not_an_elf.bin", b"PLAIN_TEXT_NOT_ELF_HEADER\n")
        resp = self.client.invoke(
            "rea",
            "--operation",
            "inspect-elf-notes",
            "--path",
            str(not_elf),
            "--transport",
            "cli",
        )
        self.assert_graceful_error(resp, expected_exit=2)
        self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA6-06",
        tier=2,
        fa=("FA6",),
        features=("F13", "F18"),
        subcommands=("rea",),
        summary="Unregistered or malformed --obligation-id on rea invocation exits 2 cleanly",
    )
    def test_t2_fa6_06_rea_unknown_or_malformed_obligation_id_exit_2(self) -> None:
        bzip2_bin = resolve_host_bin("bzip2")
        for bad_obl in ("obl_deadbeef1234", "BAD_OBL_FORMAT"):
            resp = self.client.invoke(
                "rea",
                "--operation",
                "inspect-elf-notes",
                "--path",
                str(bzip2_bin),
                "--obligation-id",
                bad_obl,
                "--transport",
                "cli",
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())


class Tier2FA7DiscoveryBoundaryTests(E2ETestCase):
    """FA7 Boundary & Negative Cases: missing skills/tools, reference traversal, corrupt extra SKILL.md, schema bounds."""

    @e2e_test(
        test_id="T2-FA7-01",
        tier=2,
        fa=("FA7",),
        features=("F19",),
        subcommands=("skills",),
        summary="skills inspect and load exit 2 cleanly on nonexistent skill name",
    )
    def test_t2_fa7_01_skills_inspect_and_load_nonexistent_skill_exit_2(self) -> None:
        for act in ("inspect", "load"):
            resp = self.client.invoke("skills", "--action", act, "--name", "no_such_skill_999")
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA7-02",
        tier=2,
        fa=("FA7",),
        features=("F19",),
        subcommands=("skills",),
        summary="skills load jails --reference inside skill root and blocks ../ or absolute path traversal",
    )
    def test_t2_fa7_02_skills_load_reference_path_traversal_blocked_exit_2(self) -> None:
        for escape_ref in ("../../AGENTS.md", str(Path.home() / "AGENTS.md")):
            resp = self.client.invoke(
                "skills",
                "--action",
                "load",
                "--name",
                "reverse-engineer-anything",
                "--reference",
                escape_ref,
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertNotIn("CHIMERA OPERATIONAL DIRECTIVE", resp.stdout)

    @e2e_test(
        test_id="T2-FA7-03",
        tier=2,
        fa=("FA7",),
        features=("F19",),
        subcommands=("skills",),
        summary="Malformed SKILL.md in --extra-root is isolated without aborting >=24 host skill discovery",
    )
    def test_t2_fa7_03_skills_list_isolates_corrupt_skill_md_in_extra_root(self) -> None:
        extra_root = self.tmp_dir / "extra_skills"
        corrupt_dir = extra_root / "broken_yaml_skill"
        corrupt_dir.mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "SKILL.md").write_bytes(b"---\nname: [unclosed_frontmatter\n\xff\xfe\x00")

        data = self.assert_ok_json(
            self.client.invoke(
                "skills",
                "--action",
                "list",
                "--extra-root",
                str(extra_root),
            )
        )
        self.assertGreaterEqual(self.assert_strict_int(pick(data, "total_unique")), 24)

    @e2e_test(
        test_id="T2-FA7-04",
        tier=2,
        fa=("FA7",),
        features=("F18",),
        subcommands=("tools",),
        summary="tools inspect exits 2 cleanly on unknown tool name",
    )
    def test_t2_fa7_04_tools_inspect_unknown_tool_exit_2(self) -> None:
        resp = self.client.invoke("tools", "--action", "inspect", "--name", "nonexistent_mcp_tool_xyz")
        self.assert_graceful_error(resp, expected_exit=2)
        self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA7-05",
        tier=2,
        fa=("FA7",),
        features=("F2", "F18"),
        subcommands=("tools",),
        summary="Pre-flight Gate G2 rejects REA schema exclusiveMinimum, minItems, and enum violations",
    )
    def test_t2_fa7_05_tools_run_rea_25_keyword_schema_violations_exit_2(self) -> None:
        valid_uuid = "12345678-1234-4234-8234-123456789abc"
        bad_payloads = [
            {"computer_id": valid_uuid, "action": "scroll", "amount": 0},
            {"computer_id": valid_uuid, "action": "key", "keys": []},
            {"computer_id": valid_uuid, "action": "scroll", "direction": "diagonal"},
        ]
        for payload in bad_payloads:
            resp = self.client.invoke(
                "tools",
                "--action",
                "run",
                "--name",
                "act_on_build_computer",
                "--args-json",
                json.dumps(payload),
            )
            self.assert_graceful_error(resp, expected_exit=2)
            self.assertTrue((resp.stdout + resp.stderr).strip())

    @e2e_test(
        test_id="T2-FA7-06",
        tier=2,
        fa=("FA7",),
        features=("F19",),
        subcommands=("skills",),
        summary="skills exec rejects scriptless skills and ../ script path traversal with exit 2",
    )
    def test_t2_fa7_06_skills_exec_no_scripts_or_script_path_traversal_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke("skills", "--action", "exec", "--name", "chimera-core"),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke(
                "skills",
                "--action",
                "exec",
                "--name",
                "dag-workboard",
                "--script",
                "../../AGENTS.md",
            ),
            expected_exit=2,
        )


class Tier2FA8HermesSelfModBoundaryTests(E2ETestCase):
    """FA8 Boundary & Negative Cases: AST SyntaxError rejection, builtin write block, tombstone block, hung tool kill."""

    @e2e_test(
        test_id="T2-FA8-01",
        tier=2,
        fa=("FA8",),
        features=("F20",),
        subcommands=("tools",),
        summary="Syntax-invalid Python handler is rejected via ast.parse on register and edit without corrupting v1",
    )
    def test_t2_fa8_01_tools_register_and_edit_syntax_invalid_python_ast_rejected_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke(
                "tools",
                "--action",
                "register",
                "--name",
                "bad_py_tool",
                "--description",
                "Broken AST",
                "--handler-code",
                "def broken(:\n    pass\n",
            ),
            expected_exit=2,
        )
        self.assertFalse((self.managed_dir / "tools" / "bad_py_tool").exists())

        self.assert_ok_json(
            self.client.invoke(
                "tools",
                "--action",
                "register",
                "--name",
                "good_py_tool",
                "--description",
                "Working v1",
                "--handler-code",
                "print('STABLE_V1')\n",
            )
        )
        self.assert_graceful_error(
            self.client.invoke(
                "tools",
                "--action",
                "edit",
                "--name",
                "good_py_tool",
                "--handler-code",
                "if True print('SYNTAX_ERROR')\n",
            ),
            expected_exit=2,
        )
        run_ok = self.assert_ok_json(
            self.client.invoke("tools", "--action", "run", "--name", "good_py_tool")
        )
        self.assertEqual(pick(run_ok, "stdout").strip(), "STABLE_V1")

    @e2e_test(
        test_id="T2-FA8-02",
        tier=2,
        fa=("FA8",),
        features=("F20",),
        subcommands=("skills", "tools"),
        summary="Passing /builtin as --managed-dir is hard-blocked with exit 2 and leaves builtin/.checksum intact",
    )
    def test_t2_fa8_02_direct_builtin_directory_mutation_blocked_checksum_intact_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke(
                "skills",
                "--action",
                "edit",
                "--name",
                "swarm",
                "--body",
                "# Forbidden direct builtin edit",
                "--managed-dir",
                str(BUILTIN_ROOT),
            ),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke(
                "tools",
                "--action",
                "register",
                "--name",
                "bad_target",
                "--description",
                "x",
                "--handler-code",
                "print(1)\n",
                "--managed-dir",
                str(BUILTIN_ROOT),
            ),
            expected_exit=2,
        )
        if BUILTIN_CHECKSUM_FILE.is_file():
            self.assertEqual(
                BUILTIN_CHECKSUM_FILE.read_text(encoding="utf-8").strip(),
                BUILTIN_CHECKSUM_EXPECTED,
            )

    @e2e_test(
        test_id="T2-FA8-03",
        tier=2,
        fa=("FA8",),
        features=("F20",),
        subcommands=("skills",),
        summary="skills create rejects path-traversal/invalid slug and syntax-broken .py script with exit 2",
    )
    def test_t2_fa8_03_skills_create_invalid_slug_and_syntax_error_script_exit_2(self) -> None:
        self.assert_graceful_error(
            self.client.invoke(
                "skills",
                "--action",
                "create",
                "--name",
                "../escape_slug",
                "--description",
                "bad",
            ),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke(
                "skills",
                "--action",
                "create",
                "--name",
                "bad_script_skill",
                "--description",
                "bad py",
                "--script-name",
                "run.py",
                "--script-code",
                "def oops(:\n",
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA8-04",
        tier=2,
        fa=("FA8",),
        features=("F20",),
        subcommands=("skills", "tools"),
        summary="Executing TOMBSTONE skill or tool is rejected with exit 2 while preserving ledger",
    )
    def test_t2_fa8_04_executing_tombstoned_skill_or_tool_rejected_exit_2(self) -> None:
        self.assert_ok_json(
            self.client.invoke(
                "skills",
                "--action",
                "create",
                "--name",
                "s_dead",
                "--description",
                "temp skill",
                "--script-name",
                "go.py",
                "--script-code",
                "print('alive')\n",
            )
        )
        self.assert_ok_json(
            self.client.invoke("skills", "--action", "tombstone", "--name", "s_dead")
        )
        self.assert_graceful_error(
            self.client.invoke("skills", "--action", "exec", "--name", "s_dead", "--script", "go.py"),
            expected_exit=2,
        )

        self.assert_ok_json(
            self.client.invoke(
                "tools",
                "--action",
                "register",
                "--name",
                "t_dead",
                "--description",
                "temp tool",
                "--handler-code",
                "print('alive')\n",
            )
        )
        self.assert_ok_json(
            self.client.invoke("tools", "--action", "tombstone", "--name", "t_dead")
        )
        self.assert_graceful_error(
            self.client.invoke("tools", "--action", "run", "--name", "t_dead"),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA8-05",
        tier=2,
        fa=("FA8",),
        features=("F20",),
        subcommands=("skills",),
        summary="rollback on unedited v1 managed skill or unmanaged builtin skill exits 2 cleanly",
    )
    def test_t2_fa8_05_rollback_without_prior_revision_or_unmanaged_skill_exit_2(self) -> None:
        self.assert_ok_json(
            self.client.invoke(
                "skills",
                "--action",
                "create",
                "--name",
                "s_only_v1",
                "--description",
                "single rev",
                "--body",
                "# v1",
            )
        )
        self.assert_graceful_error(
            self.client.invoke("skills", "--action", "rollback", "--name", "s_only_v1"),
            expected_exit=2,
        )
        self.assert_graceful_error(
            self.client.invoke("skills", "--action", "rollback", "--name", "permissioned-github"),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA8-06",
        tier=2,
        fa=("FA8",),
        features=("F17", "F20"),
        subcommands=("tools",),
        summary="Hung custom managed tool spawning child process is terminated cleanly by PGID SIGKILL",
    )
    def test_t2_fa8_06_managed_tool_hung_subprocess_tree_killed_on_timeout(self) -> None:
        pid_file = self.register_pidfile_cleanup(self.fixtures_dir / "managed_tool_child.pid")
        handler_code = (
            "import subprocess, sys, time\n"
            "from pathlib import Path\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
            f"Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            "time.sleep(300)\n"
        )
        self.assert_ok_json(
            self.client.invoke(
                "tools",
                "--action",
                "register",
                "--name",
                "hung_managed_tool",
                "--description",
                "Spawns sleeper child and hangs",
                "--handler-code",
                handler_code,
            )
        )
        res = self.assert_ok_json(
            self.client.invoke(
                "tools",
                "--action",
                "run",
                "--name",
                "hung_managed_tool",
                "--timeout",
                "0.6",
            )
        )
        self.assert_strict_bool(pick(res, "timed_out"), True)
        self.assert_strict_bool(pick(res, "success"), False)
        self.assertTrue(pid_file.is_file())
        self.assert_pid_reaped(int(pid_file.read_text(encoding="utf-8").strip()))


class Tier2FA9SwarmBoundaryTests(E2ETestCase):
    """FA9 Boundary & Negative Cases: BRIEFING >100-line archive, bad IPC/handoff, view >64KB, @#main, DAG errors."""

    @e2e_test(
        test_id="T2-FA9-01",
        tier=2,
        fa=("FA9",),
        features=("F25",),
        subcommands=("swarm",),
        summary="BRIEFING.md >100 lines archives mutable overflow to BRIEFING_ARCHIVE.md while keeping locked sections",
    )
    def test_t2_fa9_01_briefing_over_100_lines_archived_and_locked_sections_intact(self) -> None:
        tw_root = self.tmp_dir / "tw_overflow"
        notes_file = self.write_fixture_text(
            "notes_150.md",
            "\n".join(f"- Mutable progress note line {i:03d}" for i in range(150)) + "\n",
        )
        res = self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "init-agent",
                "--agent-id",
                "worker_big",
                "--archetype",
                "Executor",
                "--mission",
                "Archive overflow test",
                "--constraints-json",
                '["READ_ONLY_WORKSPACE", "NO_ROOT_TMP_DIR"]',
                "--notes-file",
                str(notes_file),
                "--teamwork-root",
                str(tw_root),
            )
        )
        bpath = extract_briefing_path(res, tw_root, "worker_big")
        btxt = bpath.read_text(encoding="utf-8")
        self.assertLessEqual(len(btxt.splitlines()), 100)
        default_apath = bpath.parent / "BRIEFING_ARCHIVE.md"
        apath = Path(pick(res, "archive_path", default=str(default_apath)))
        self.assert_strict_bool(
            pick(res, "archived", "was_archived", default=apath.is_file()),
            True,
        )
        self.assertTrue(apath.is_file())
        self.assertIn("My Identity", btxt)
        self.assertIn("Key Constraints", btxt)
        self.assertIn("READ_ONLY_WORKSPACE", btxt)
        self.assertIn("NO_ROOT_TMP_DIR", btxt)

    @e2e_test(
        test_id="T2-FA9-02",
        tier=2,
        fa=("FA9",),
        features=("F2", "F25"),
        subcommands=("swarm",),
        summary="validate-ipc rejects missing **Action**: header and blank field values with exit 2",
    )
    def test_t2_fa9_02_validate_ipc_missing_action_or_empty_fields_exit_2(self) -> None:
        for bad_md in (
            "**Context**: M1\n**Content**: Done",
            "**Context**: M1\n**Content**: Done\n**Action**:    ",
        ):
            err = self.assert_graceful_error(
                self.client.invoke("swarm", "--action", "validate-ipc", "--message", bad_md),
                expected_exit=2,
            )
            if err is not None and "valid" in err:
                self.assert_strict_bool(err["valid"], False)

    @e2e_test(
        test_id="T2-FA9-03",
        tier=2,
        fa=("FA9",),
        features=("F25",),
        subcommands=("swarm",),
        summary="handoff rejects missing 5 required sections and Soft handoff missing Remaining Work with exit 2",
    )
    def test_t2_fa9_03_handoff_missing_5_sections_or_soft_missing_remaining_work_exit_2(self) -> None:
        tw_root = self.tmp_dir / "tw_bad_ho"
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "handoff",
                "--agent-id",
                "w1",
                "--sections-json",
                '{"Observation": "x", "Conclusion": "y"}',
                "--handoff-type",
                "Hard",
                "--teamwork-root",
                str(tw_root),
            ),
            expected_exit=2,
        )
        five_without_rem = json.dumps(
            {
                "Observation": "obs",
                "Logic Chain": "chain",
                "Caveats": "No caveats.",
                "Conclusion": "partial",
                "Verification Method": "run_e2e.py",
            }
        )
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "handoff",
                "--agent-id",
                "w2",
                "--sections-json",
                five_without_rem,
                "--handoff-type",
                "Soft",
                "--teamwork-root",
                str(tw_root),
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA9-04",
        tier=2,
        fa=("FA9",),
        features=("F25",),
        subcommands=("swarm",),
        summary="view.json >64KB and invalid closed enums exit 2 without overwriting last good view.json",
    )
    def test_t2_fa9_04_swarm_view_json_over_64kb_and_invalid_enums_preserve_last_good_exit_2(self) -> None:
        sw_dir = self.tmp_dir / "sw_view_bounds"
        good_view = {
            "version": 1,
            "as_of_seq": 1,
            "updated_at": "2026-11-16T21:00:00Z",
            "headline": "V1_GOOD_HEADLINE",
            "goal": {"title": "Valid swarm board state", "line": "Active"},
            "running_summary": "Running cleanly.",
            "phase": {"label": "Build", "index": 1, "total": 1},
            "workstreams": [
                {
                    "id": "ws-1",
                    "title": "Core",
                    "owners": ["w1"],
                    "state": "active",
                    "note": "ok",
                    "refs": [{"seq": 1}],
                }
            ],
            "attention": [],
            "threads": [
                {
                    "id": "t-1",
                    "title": "Core",
                    "goal": "Ship core",
                    "now": "Building",
                    "workstreams": ["ws-1"],
                    "attention": [],
                }
            ],
            "milestones": [],
            "risks": [],
        }
        self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "write-view",
                "--view-json",
                json.dumps(good_view),
                "--swarm-dir",
                str(sw_dir),
            )
        )

        huge_view = dict(good_view, headline="X" * 70000)
        huge_file = self.write_fixture_json("huge_70k_view.json", huge_view)
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "write-view",
                "--view-file",
                str(huge_file),
                "--swarm-dir",
                str(sw_dir),
            ),
            expected_exit=2,
        )

        bad_state = json.loads(json.dumps(good_view))
        bad_state["workstreams"][0]["state"] = "bogus_invalid_state"
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "write-view",
                "--view-json",
                json.dumps(bad_state),
                "--swarm-dir",
                str(sw_dir),
            ),
            expected_exit=2,
        )

        bad_kind = json.loads(json.dumps(good_view))
        bad_kind["attention"] = [
            {
                "id": "att-bad",
                "kind": "panic_illegal",
                "severity": "high",
                "title": "Bad",
                "why": "Bad",
                "refs": [{"seq": 1}],
            }
        ]
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "write-view",
                "--view-json",
                json.dumps(bad_kind),
                "--swarm-dir",
                str(sw_dir),
            ),
            expected_exit=2,
        )

        on_disk = json.loads((sw_dir / "view.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["headline"], "V1_GOOD_HEADLINE")

    @e2e_test(
        test_id="T2-FA9-05",
        tier=2,
        fa=("FA9",),
        features=("F25",),
        subcommands=("swarm",),
        summary="Swarm board refuses @#main mentions, reserved names (coordinator/all), and killed name reuse",
    )
    def test_t2_fa9_05_swarm_board_refuses_main_mention_reserved_and_killed_name_reuse_exit_2(self) -> None:
        sw_dir = self.tmp_dir / "sw_refusals"
        for reserved in ("coordinator", "all"):
            self.assert_graceful_error(
                self.client.invoke(
                    "swarm",
                    "--action",
                    "board-op",
                    "--op",
                    "add",
                    "--name",
                    reserved,
                    "--swarm-dir",
                    str(sw_dir),
                ),
                expected_exit=2,
            )

        self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "add",
                "--name",
                "narrator",
                "--brief",
                "View publisher",
                "--swarm-dir",
                str(sw_dir),
            )
        )
        self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "kill",
                "--name",
                "narrator",
                "--swarm-dir",
                str(sw_dir),
            )
        )
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "add",
                "--name",
                "narrator",
                "--swarm-dir",
                str(sw_dir),
            ),
            expected_exit=2,
        )
        self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "add",
                "--name",
                "narrator-2",
                "--brief",
                "Replacement view publisher",
                "--swarm-dir",
                str(sw_dir),
            )
        )

        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "board-op",
                "--op",
                "post",
                "--sender",
                "coordinator",
                "--text",
                "@#main illegal channel broadcast",
                "--swarm-dir",
                str(sw_dir),
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA9-06",
        tier=2,
        fa=("FA9",),
        features=("F4", "F25"),
        subcommands=("swarm",),
        summary="DAG workboard rejects missing dep, cycle, active duplicate dedup_key, and locked lease conflict",
    )
    def test_t2_fa9_06_dag_workboard_cycle_dup_dedup_missing_dep_and_lease_conflict_exit_2(self) -> None:
        wb_dir = self.create_isolated_workboard("wb_neg")

        # Missing dependency
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "workboard-status",
                "--workboard-dir",
                str(wb_dir),
                "--op",
                "add",
                "--task-id",
                "T-GHOST-DEP",
                "--title",
                "Depends on ghost",
                "--dedup-key",
                "dk-ghost",
                "--depends-on",
                "GHOST-TASK",
            ),
            expected_exit=2,
        )

        # Duplicate active dedup_key against seed TASK-M1-HARNESS
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "workboard-status",
                "--workboard-dir",
                str(wb_dir),
                "--op",
                "add",
                "--task-id",
                "T-DUP",
                "--title",
                "Colliding dedup key",
                "--dedup-key",
                "harness-m1-blueprint",
            ),
            expected_exit=2,
        )

        # Lease conflict between node_alpha and node_beta without --force
        self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "workboard-status",
                "--workboard-dir",
                str(wb_dir),
                "--op",
                "lease-acquire",
                "--node",
                "node_alpha",
                "--ttl",
                "600",
            )
        )
        self.assert_graceful_error(
            self.client.invoke(
                "swarm",
                "--action",
                "workboard-status",
                "--workboard-dir",
                str(wb_dir),
                "--op",
                "lease-acquire",
                "--node",
                "node_beta",
                "--ttl",
                "600",
            ),
            expected_exit=2,
        )

        # (a) Self-dependency cycle rejection on `--op add`
        wb_self = self.create_isolated_workboard("wb_self")
        self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "workboard-status",
                "--workboard-dir",
                str(wb_self),
                "--op",
                "lease-acquire",
                "--node",
                "node_cyc",
                "--ttl",
                "600",
            )
        )
        res_self = self.client.invoke(
            "swarm",
            "--action",
            "workboard-status",
            "--workboard-dir",
            str(wb_self),
            "--op",
            "add",
            "--task-id",
            "TASK-CYC-SELF",
            "--title",
            "Self cycle task",
            "--dedup-key",
            "dk-cyc-self",
            "--depends-on",
            "TASK-CYC-SELF",
        )
        self.assertFalse(res_self.timed_out)
        self.assert_no_traceback(res_self)
        self_rejected = res_self.exit_code != 0 or (
            res_self.json_data is not None
            and pick(res_self.json_data, "has_cycle", "cycle_detected", "cycle", default=False)
            is True
        )
        self.assertTrue(
            self_rejected,
            f"Expected graceful cycle rejection on self-dependent add, got rc={res_self.exit_code}: {res_self.stdout}",
        )
        self.assertNotIn(
            "TASK-CYC-SELF",
            json.loads((wb_self / "workboard_state.json").read_text(encoding="utf-8"))["tasks"],
        )

        # (b) Real DAGWorkboardEngine._has_cycle DFS trigger via `--op lease-acquire` + `--op add`
        wb_cyc = self.create_isolated_workboard("wb_cyc")
        st = json.loads((wb_cyc / "workboard_state.json").read_text(encoding="utf-8"))
        st["tasks"]["TASK-CYC-A"] = dict(
            st["tasks"]["TASK-M1-HARNESS"],
            id="TASK-CYC-A",
            dedup_key="dk-cyc-a",
            depends_on=["TASK-CYC-B"],
        )
        st["tasks"]["TASK-CYC-B"] = dict(
            st["tasks"]["TASK-M1-HARNESS"],
            id="TASK-CYC-B",
            dedup_key="dk-cyc-b",
            depends_on=["TASK-CYC-A"],
        )
        (wb_cyc / "workboard_state.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
        self.assert_ok_json(
            self.client.invoke(
                "swarm",
                "--action",
                "workboard-status",
                "--workboard-dir",
                str(wb_cyc),
                "--op",
                "lease-acquire",
                "--node",
                "node_cyc",
                "--ttl",
                "600",
            )
        )
        res_cyc = self.client.invoke(
            "swarm",
            "--action",
            "workboard-status",
            "--workboard-dir",
            str(wb_cyc),
            "--op",
            "add",
            "--task-id",
            "TASK-CYC-PROBE",
            "--title",
            "Trigger DFS cycle check",
            "--dedup-key",
            "dk-cyc-probe",
            "--depends-on",
            "TASK-CYC-A",
        )
        self.assert_graceful_error(res_cyc, expected_exit=2)
        self.assertIn(
            "cycle",
            (res_cyc.stdout + "\n" + res_cyc.stderr).lower(),
            f"Expected 'cycle' diagnostic in error output, got stdout={res_cyc.stdout!r}, stderr={res_cyc.stderr!r}",
        )
        self.assertNotIn(
            "TASK-CYC-PROBE",
            json.loads((wb_cyc / "workboard_state.json").read_text(encoding="utf-8"))["tasks"],
        )


class Tier2FA10ResilienceBoundaryTests(E2ETestCase):
    """FA10 Boundary & Negative Cases: LoopGuard 3 vs 4, backoff 300s cap, SyntaxError AST, dirty git, Termux guards."""

    @e2e_test(
        test_id="T2-FA10-01",
        tier=2,
        fa=("FA10",),
        features=("F23",),
        subcommands=("resilience",),
        summary="LoopGuard exact 3-allowed vs 4th-blocked boundary and non-periodic 6-call tail A,B,C,A,B,D",
    )
    def test_t2_fa10_01_loop_guard_exact_boundaries_3_vs_4_and_non_periodic_6_tail(self) -> None:
        three_calls = json.dumps(
            [
                {
                    "tool_name": "inspect_elf",
                    "tool": "inspect_elf",
                    "args": {"path": "a.elf"},
                }
                for _ in range(3)
            ]
        )
        r3 = self.assert_ok_json(
            self.client.invoke("resilience", "--action", "loop-check", "--calls-json", three_calls)
        )
        self.assert_strict_bool(
            pick(r3, "blocked", "loop_detected", "is_loop", "triggered", "rejected"),
            False,
        )

        four_calls = json.dumps(
            [
                {
                    "tool_name": "inspect_elf",
                    "tool": "inspect_elf",
                    "args": {"path": "a.elf"},
                }
                for _ in range(4)
            ]
        )
        r4 = self.assert_ok_json(
            self.client.invoke("resilience", "--action", "loop-check", "--calls-json", four_calls)
        )
        self.assert_strict_bool(
            pick(r4, "blocked", "loop_detected", "is_loop", "triggered", "rejected"),
            True,
        )

        non_periodic = json.dumps(
            [
                {"tool_name": "tool_a", "tool": "tool_a", "args": {"n": 1}},
                {"tool_name": "tool_b", "tool": "tool_b", "args": {"n": 1}},
                {"tool_name": "tool_c", "tool": "tool_c", "args": {"n": 1}},
                {"tool_name": "tool_a", "tool": "tool_a", "args": {"n": 2}},
                {"tool_name": "tool_b", "tool": "tool_b", "args": {"n": 2}},
                {"tool_name": "tool_d", "tool": "tool_d", "args": {"n": 2}},
            ]
        )
        r_np = self.assert_ok_json(
            self.client.invoke("resilience", "--action", "loop-check", "--calls-json", non_periodic)
        )
        self.assert_strict_bool(
            pick(r_np, "blocked", "loop_detected", "is_loop", "triggered", "rejected"),
            False,
        )

    @e2e_test(
        test_id="T2-FA10-02",
        tier=2,
        fa=("FA10",),
        features=("F23",),
        subcommands=("resilience",),
        summary="classify-error caps backoff at 300s even at attempt=100 and rejects negative attempt=-1 with exit 2",
    )
    def test_t2_fa10_02_classify_error_backoff_cap_300_and_negative_attempt_exit_2(self) -> None:
        for attempt, exp in ((4, 160), (5, 300), (100, 300)):
            d = self.assert_ok_json(
                self.client.invoke(
                    "resilience",
                    "--action",
                    "classify-error",
                    "--error-text",
                    "503 Service Unavailable",
                    "--status-code",
                    "503",
                    "--attempt",
                    str(attempt),
                )
            )
            self.assertEqual(
                self.assert_strict_int(
                    pick(d, "backoff_sec", "backoff_seconds", "backoff", "retry_after_sec")
                ),
                exp,
            )

        self.assert_graceful_error(
            self.client.invoke(
                "resilience",
                "--action",
                "classify-error",
                "--error-text",
                "503 Service Unavailable",
                "--attempt",
                "-1",
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA10-03",
        tier=2,
        fa=("FA10",),
        features=("F23",),
        subcommands=("resilience",),
        summary="parse-traceback handles SyntaxError source file gracefully and rejects empty traceback with exit 2",
    )
    def test_t2_fa10_03_parse_traceback_syntax_error_target_and_empty_input_exit_2(self) -> None:
        bad_py = self.write_fixture_text("bad_syn_target.py", "def broken_syntax(:\n    return 1\n")
        proc = subprocess.run(
            [sys.executable, str(bad_py)],
            capture_output=True,
            text=True,
            check=False,
        )
        d = self.assert_ok_json(
            self.client.invoke(
                "resilience",
                "--action",
                "parse-traceback",
                "--traceback-text",
                proc.stderr,
            )
        )
        diag = extract_traceback_diag(d)
        self.assertEqual(diag["exception_type"], "SyntaxError")

        self.assert_graceful_error(
            self.client.invoke(
                "resilience",
                "--action",
                "parse-traceback",
                "--traceback-text",
                "",
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA10-04",
        tier=2,
        fa=("FA10",),
        features=("F24",),
        subcommands=("resilience",),
        summary="git-tx rejects dirty pre-tx working tree (preserving user edit), non-git dir, and bad evidence_id",
    )
    def test_t2_fa10_04_git_tx_dirty_repo_non_git_dir_and_bad_evidence_id_exit_2(self) -> None:
        repo_dir = self.create_isolated_git_repo("dirty_repo")
        user_uncommitted = "# USER_UNCOMMITTED_WORK_DO_NOT_WIPE\n"
        (repo_dir / "calc.py").write_text(user_uncommitted, encoding="utf-8")

        ev_ok = "ev_" + ("c" * 64)
        edits = self.write_fixture_json("noop_edit.json", {"calc.py": "def add(a, b): return a + b\n"})
        self.assert_graceful_error(
            self.client.invoke(
                "resilience",
                "--action",
                "git-tx",
                "--repo-dir",
                str(repo_dir),
                "--module",
                "calc",
                "--intent",
                "should fail pre-flight dirty check",
                "--evidence-id",
                ev_ok,
                "--edits-file",
                str(edits),
                "--test-cmd",
                "python3 -m unittest",
            ),
            expected_exit=2,
        )
        self.assertEqual((repo_dir / "calc.py").read_text(encoding="utf-8"), user_uncommitted)

        plain_dir = self.tmp_dir / "not_a_git_repo"
        plain_dir.mkdir(parents=True, exist_ok=True)
        self.assert_graceful_error(
            self.client.invoke(
                "resilience",
                "--action",
                "git-tx",
                "--repo-dir",
                str(plain_dir),
                "--module",
                "calc",
                "--intent",
                "non-git fail",
                "--evidence-id",
                ev_ok,
                "--edits-file",
                str(edits),
                "--test-cmd",
                "true",
            ),
            expected_exit=2,
        )

        clean_repo = self.create_isolated_git_repo("clean_bad_ev_repo")
        self.assert_graceful_error(
            self.client.invoke(
                "resilience",
                "--action",
                "git-tx",
                "--repo-dir",
                str(clean_repo),
                "--module",
                "calc",
                "--intent",
                "bad ev digest",
                "--evidence-id",
                "bad_digest_123",
                "--edits-file",
                str(edits),
                "--test-cmd",
                "true",
            ),
            expected_exit=2,
        )

    @e2e_test(
        test_id="T2-FA10-05",
        tier=2,
        fa=("FA10",),
        features=("F24",),
        subcommands=("resilience",),
        summary="git-tx cleanly rolls back both SyntaxError tracked edit and newly created untracked file",
    )
    def test_t2_fa10_05_git_tx_syntax_error_and_untracked_file_clean_rollback(self) -> None:
        repo_dir = self.create_isolated_git_repo("untracked_rb_repo")
        orig_calc = (repo_dir / "calc.py").read_text(encoding="utf-8")
        ev_id = "ev_" + ("d" * 64)

        bad_edits = json.dumps(
            {
                "calc.py": "def syntax_error_here(:\n    pass\n",
                "temp_extra_untracked.py": "EXTRA = 1\n",
            }
        )
        res = self.assert_ok_json(
            self.client.invoke(
                "resilience",
                "--action",
                "git-tx",
                "--repo-dir",
                str(repo_dir),
                "--module",
                "calc",
                "--intent",
                "introduce syntax error and untracked file",
                "--evidence-id",
                ev_id,
                "--edits-json",
                bad_edits,
                "--test-cmd",
                "python3 -m unittest",
            )
        )
        self.assert_strict_bool(pick(res, "committed"), False)
        self.assert_strict_bool(pick(res, "rolled_back"), True)
        self.assertEqual((repo_dir / "calc.py").read_text(encoding="utf-8"), orig_calc)
        self.assertFalse((repo_dir / "temp_extra_untracked.py").exists())
        porcelain = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.assertEqual(porcelain, "")

    @e2e_test(
        test_id="T2-FA10-06",
        tier=2,
        fa=("FA10",),
        features=("F3", "F26"),
        subcommands=("run",),
        summary="Termux deployment guard rejects local model >1.5B (unless overridden) and RSS >250MB with exit 2",
    )
    def test_t2_fa10_06_termux_guard_rejects_local_model_gt_1_5b_and_rss_gt_250mb_exit_2(self) -> None:
        target_bin = str(resolve_host_bin("bunzip2"))
        for bad_flag, bad_val in (
            ("--local-model-params-b", "3.0"),
            ("--local-model-params-b", "1.51"),
            ("--max-rss-mb", "251"),
        ):
            self.assert_graceful_error(
                self.client.invoke(
                    "run",
                    "--prompt",
                    "Check ELF binary hardening",
                    "--target-binary",
                    target_bin,
                    bad_flag,
                    bad_val,
                    env_overrides={"TERMUX_VERSION": "0.118"},
                ),
                expected_exit=2,
            )

        override_ok = self.assert_ok_json(
            self.client.invoke(
                "run",
                "--prompt",
                "Check ELF binary hardening",
                "--target-binary",
                target_bin,
                "--local-model-params-b",
                "3.0",
                "--allow-model-override",
                "--max-rss-mb",
                "250",
                env_overrides={"TERMUX_VERSION": "0.118"},
            )
        )
        self.assertEqual(pick(override_ok, "status"), "verified")


if __name__ == "__main__":
    unittest.main()
