#!/usr/bin/env python3
"""Canonical CLI runner, enumerator, and static AST self-auditor for tests_e2e_hermes_merge."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import importlib
import inspect
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import unittest

SUITE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SUITE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests_e2e_hermes_merge import ALL_FEATURES, E2ETestMeta

EXPECTED_SUITE_FILES: tuple[str, ...] = (
    "__init__.py",
    "client.py",
    "run_e2e.py",
    "test_tier1_features.py",
    "test_tier2_boundaries.py",
    "test_tier3_combinations.py",
    "test_tier4_scenarios.py",
)

TIER_MODULES: dict[int, str] = {
    1: "tests_e2e_hermes_merge.test_tier1_features",
    2: "tests_e2e_hermes_merge.test_tier2_boundaries",
    3: "tests_e2e_hermes_merge.test_tier3_combinations",
    4: "tests_e2e_hermes_merge.test_tier4_scenarios",
}

ALLOWED_LOCAL_IMPORTS: frozenset[str] = frozenset(
    {
        "tests_e2e_hermes_merge",
        "client",
        "run_e2e",
        "test_tier1_features",
        "test_tier2_boundaries",
        "test_tier3_combinations",
        "test_tier4_scenarios",
    }
)

FORBIDDEN_INTERNAL_TOP_MODULES: frozenset[str] = frozenset(
    {"chimera", "hermes_plugin", "mock"}
)

REAL_INVOCATION_ATTRS: frozenset[str] = frozenset(
    {
        "invoke",
        "run",
        "run_python_probe",
        "start_serve",
        "start_local_serve",
        "http_request",
        "build_isolated_venv",
        "get_snapshot",
        "ssh_run",
        "ssh_python",
        "probe_tcp_closed",
    }
)


def _discover_decorated_tests(
    selected_tiers: tuple[int, ...],
    *,
    local_only: bool = False,
) -> tuple[list[tuple[str, E2ETestMeta | None, tuple[type[unittest.TestCase], str]]], int]:
    """Import tier modules and collect (qualified_name, E2ETestMeta, (cls, attr)) entries."""
    records: list[tuple[str, E2ETestMeta | None, tuple[type[unittest.TestCase], str]]] = []
    skipped_remote = 0
    for tier in selected_tiers:
        mod_name = TIER_MODULES[tier]
        mod = importlib.import_module(mod_name)
        for cls_name, cls_obj in sorted(inspect.getmembers(mod, inspect.isclass)):
            if not issubclass(cls_obj, unittest.TestCase) or cls_obj.__module__ != mod_name:
                continue
            for attr_name in sorted(dir(cls_obj)):
                if not attr_name.startswith("test_"):
                    continue
                fn = getattr(cls_obj, attr_name)
                if not callable(fn):
                    continue
                meta = getattr(fn, "__e2e_meta__", None)
                if local_only and meta is not None and meta.scope != "local":
                    skipped_remote += 1
                    continue
                qual = f"{mod_name}.{cls_name}.{attr_name}"
                records.append((qual, meta, (cls_obj, attr_name)))
    return records, skipped_remote


def run_list(
    selected_tiers: tuple[int, ...],
    *,
    local_only: bool = False,
    json_mode: bool = False,
) -> int:
    records, skipped_remote = _discover_decorated_tests(selected_tiers, local_only=local_only)
    tier_counts: Counter[int] = Counter()
    items: list[dict[str, Any]] = []
    for qual, meta, _ in records:
        if meta is None:
            if json_mode:
                print(json.dumps({"ok": False, "error": f"Unannotated test: {qual}"}))
            else:
                print(f"UNANNOTATED | ? | {qual}")
            return 1
        tier_counts[meta.tier] += 1
        items.append(
            {
                "test_id": meta.test_id,
                "tier": meta.tier,
                "scope": meta.scope,
                "features": list(meta.features),
                "surfaces": list(meta.surfaces),
                "summary": meta.summary,
                "qualname": qual,
            }
        )
        if not json_mode:
            print(
                f"{meta.test_id} | T{meta.tier} | {meta.scope} | "
                f"F={','.join(meta.features)} | S={','.join(meta.surfaces)} | {qual}"
            )

    if json_mode:
        print(
            json.dumps(
                {
                    "ok": True,
                    "total": len(items),
                    "skipped_remote": skipped_remote,
                    "tiers": {f"T{t}": tier_counts[t] for t in selected_tiers},
                    "tests": items,
                },
                indent=2,
            )
        )
    else:
        print("-" * 88)
        summary_parts = [f"Tier {t}: {tier_counts[t]}" for t in selected_tiers]
        print(
            f"Listed {len(records)} tests ({', '.join(summary_parts)}; "
            f"skipped_remote={skipped_remote})"
        )
    return 0


def run_self_check(*, json_mode: bool = False) -> int:
    """Run strict static AST, zero-internal-import, zero-mock, quota, and non-vacuous checks."""
    checks_report: list[dict[str, Any]] = []
    failures: list[str] = []

    def record_check(name: str, ok: bool, detail: str) -> None:
        checks_report.append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. Clean ast.parse on all 7 suite files
    trees: dict[str, ast.Module] = {}
    missing_files: list[str] = []
    parse_errors: list[str] = []
    for fname in EXPECTED_SUITE_FILES:
        fpath = SUITE_DIR / fname
        if not fpath.is_file():
            missing_files.append(fname)
            continue
        try:
            src = fpath.read_text(encoding="utf-8")
            trees[fname] = ast.parse(src, filename=str(fpath))
        except SyntaxError as exc:
            parse_errors.append(f"{fname}:{exc.lineno}: {exc.msg}")
    record_check(
        "1. AST Parse Clean (7 suite files)",
        not missing_files and not parse_errors,
        f"parsed={len(trees)}/{len(EXPECTED_SUITE_FILES)}, missing={missing_files}, errors={parse_errors}",
    )
    if missing_files or parse_errors:
        if json_mode:
            print(json.dumps({"ok": False, "checks": checks_report, "failures": failures}, indent=2))
        else:
            for item in checks_report:
                print(f"[{'PASS' if item['ok'] else 'FAIL'}] {item['name']} — {item['detail']}")
        return 1

    # 2 & 3. Zero chimera/hermes_plugin/mock imports + Zero third-party imports
    internal_or_mock_imports: list[str] = []
    non_stdlib_imports: list[str] = []
    allowed_roots = set(sys.stdlib_module_names) | set(ALLOWED_LOCAL_IMPORTS)

    for fname, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_INTERNAL_TOP_MODULES or alias.name == "unittest.mock":
                        internal_or_mock_imports.append(f"{fname}:{node.lineno}:{alias.name}")
                    elif top not in allowed_roots:
                        non_stdlib_imports.append(f"{fname}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    if (
                        top in FORBIDDEN_INTERNAL_TOP_MODULES
                        or node.module == "unittest.mock"
                        or (node.module == "unittest" and any(a.name == "mock" for a in node.names))
                    ):
                        internal_or_mock_imports.append(f"{fname}:{node.lineno}:{node.module}")
                    elif node.level == 0 and top not in allowed_roots:
                        non_stdlib_imports.append(f"{fname}:{node.lineno}:{node.module}")
            elif isinstance(node, ast.Call):
                is_dyn_import = (
                    isinstance(node.func, ast.Name) and node.func.id == "__import__"
                ) or (
                    isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                )
                if is_dyn_import and node.args and isinstance(node.args[0], ast.Constant):
                    arg0 = node.args[0].value
                    if isinstance(arg0, str):
                        top = arg0.split(".")[0]
                        if top in FORBIDDEN_INTERNAL_TOP_MODULES or arg0 == "unittest.mock":
                            internal_or_mock_imports.append(f"{fname}:{node.lineno}:dyn:{arg0}")

    record_check(
        "2. Zero chimera/hermes_plugin/mock Imports (100% Opaque-Box)",
        len(internal_or_mock_imports) == 0,
        f"violations={internal_or_mock_imports}",
    )
    record_check(
        "3. Zero Third-Party Imports (Pure Python >=3.10 Stdlib)",
        len(non_stdlib_imports) == 0,
        f"violations={non_stdlib_imports}",
    )

    # 4. Zero hardcoded /tmp literals
    forbidden_tmp = chr(47) + "tmp"
    forbidden_tmp_slash = forbidden_tmp + chr(47)
    tmp_violations: list[str] = []
    for fname, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                sval = node.value
                if (
                    sval == forbidden_tmp
                    or sval.startswith(forbidden_tmp_slash)
                    or (" " + forbidden_tmp_slash) in sval
                    or ("'" + forbidden_tmp_slash) in sval
                    or ('"' + forbidden_tmp_slash) in sval
                ):
                    tmp_violations.append(f"{fname}:{getattr(node, 'lineno', 0)}:{sval!r}")
    record_check(
        "4. Zero Hardcoded Root Temp Strings",
        len(tmp_violations) == 0,
        f"violations={tmp_violations}",
    )

    # Discover all decorated tests across Tiers 1..4
    records, _ = _discover_decorated_tests((1, 2, 3, 4), local_only=False)
    unannotated = [qual for qual, meta, _ in records if meta is None]
    metas = [meta for _, meta, _ in records if meta is not None]

    # 5. Per-Feature Quotas across F1..F7 (T1>=5, T2>=5, T3>=1, T4>=1)
    feat_tier_counts: dict[tuple[str, int], int] = defaultdict(int)
    for m in metas:
        for feat in m.features:
            feat_tier_counts[(feat, m.tier)] += 1
    quota_deficits: list[str] = []
    for feat in ALL_FEATURES:
        c1 = feat_tier_counts[(feat, 1)]
        c2 = feat_tier_counts[(feat, 2)]
        c3 = feat_tier_counts[(feat, 3)]
        c4 = feat_tier_counts[(feat, 4)]
        if c1 < 5:
            quota_deficits.append(f"{feat} T1={c1}<5")
        if c2 < 5:
            quota_deficits.append(f"{feat} T2={c2}<5")
        if c3 < 1:
            quota_deficits.append(f"{feat} T3={c3}<1")
        if c4 < 1:
            quota_deficits.append(f"{feat} T4={c4}<1")
    record_check(
        "5. Per-Feature Quotas (F1..F7: T1>=5, T2>=5, T3>=1, T4>=1)",
        len(quota_deficits) == 0,
        "all 7 features meet quotas" if not quota_deficits else f"deficits={quota_deficits}",
    )

    # 6. Tier Totals & Suite Total >= 82
    tier_totals = Counter(m.tier for m in metas)
    t1, t2, t3, t4 = tier_totals[1], tier_totals[2], tier_totals[3], tier_totals[4]
    total_tests = len(metas)
    tiers_ok = t1 >= 35 and t2 >= 35 and t3 >= 7 and t4 >= 5 and total_tests >= 82 and not unannotated
    record_check(
        "6. Tier & Suite Minimums (T1>=35, T2>=35, T3>=7, T4>=5, Total>=82, zero unannotated)",
        tiers_ok,
        f"T1={t1}, T2={t2}, T3={t3}, T4={t4}, total={total_tests}, unannotated={unannotated}",
    )

    # 7. Unique Test IDs & File-Tier Alignment
    id_counts = Counter(m.test_id for m in metas)
    dup_ids = sorted(tid for tid, cnt in id_counts.items() if cnt > 1)
    tier_mismatches: list[str] = []
    for qual, m, _ in records:
        if m is None:
            continue
        for tier_num, mod_prefix in TIER_MODULES.items():
            if qual.startswith(mod_prefix + ".") and m.tier != tier_num:
                tier_mismatches.append(f"{qual} marked tier={m.tier}")
    record_check(
        "7. Unique Test IDs & File-Tier Alignment",
        not dup_ids and not tier_mismatches,
        f"unique_ids={len(id_counts)}, duplicates={dup_ids}, mismatches={tier_mismatches}",
    )

    # 8. Non-Vacuous Test Bodies (>=2 assertions, >=1 real invocation, zero assertTrue(True))
    vacuous_methods: list[str] = []
    for fname in (
        "test_tier1_features.py",
        "test_tier2_boundaries.py",
        "test_tier3_combinations.py",
        "test_tier4_scenarios.py",
    ):
        for node in ast.walk(trees[fname]):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                assert_calls = 0
                invoke_calls = 0
                trivial_true = False
                for subnode in ast.walk(node):
                    if isinstance(subnode, ast.Assert):
                        assert_calls += 1
                    elif isinstance(subnode, ast.Call) and isinstance(subnode.func, ast.Attribute):
                        attr = subnode.func.attr
                        if attr.startswith("assert"):
                            assert_calls += 1
                            if (
                                attr == "assertTrue"
                                and subnode.args
                                and isinstance(subnode.args[0], ast.Constant)
                                and subnode.args[0].value is True
                            ):
                                trivial_true = True
                        if attr in REAL_INVOCATION_ATTRS:
                            invoke_calls += 1
                if assert_calls < 2 or invoke_calls < 1 or trivial_true:
                    vacuous_methods.append(
                        f"{fname}:{node.name}(asserts={assert_calls}, invokes={invoke_calls}, trivial={trivial_true})"
                    )
    record_check(
        "8. Non-Vacuous Test Bodies (>=2 assertions & >=1 real invocation, zero assertTrue(True))",
        len(vacuous_methods) == 0,
        f"verified={total_tests} test bodies, vacuous={vacuous_methods}",
    )

    ok_all = len(failures) == 0
    if json_mode:
        print(
            json.dumps(
                {
                    "ok": ok_all,
                    "total_tests": total_tests,
                    "tiers": {"T1": t1, "T2": t2, "T3": t3, "T4": t4},
                    "features": {
                        f: {
                            "T1": feat_tier_counts[(f, 1)],
                            "T2": feat_tier_counts[(f, 2)],
                            "T3": feat_tier_counts[(f, 3)],
                            "T4": feat_tier_counts[(f, 4)],
                        }
                        for f in ALL_FEATURES
                    },
                    "checks": checks_report,
                    "failures": failures,
                },
                indent=2,
            )
        )
    else:
        print("=" * 88)
        print("HERMES + CHIMERA MERGE E2E SUITE STATIC SELF-CHECK REPORT")
        print("=" * 88)
        for item in checks_report:
            print(f"[{'PASS' if item['ok'] else 'FAIL'}] {item['name']} — {item['detail']}")
        print("-" * 88)
        if not ok_all:
            print(f"SELF-CHECK FAILED ({len(failures)} failing check(s)).")
        else:
            print(
                f"SELF-CHECK PASSED: {total_tests} opaque-box E2E tests verified "
                f"(T1={t1}, T2={t2}, T3={t3}, T4={t4}; 7/7 Features F1..F7)."
            )
    return 0 if ok_all else 1


def _run_live_tests(
    selected_tiers: tuple[int, ...],
    *,
    local_only: bool,
    verbose: bool,
    failfast: bool,
    json_mode: bool,
) -> int:
    records, skipped_remote = _discover_decorated_tests(selected_tiers, local_only=local_only)
    suite = unittest.TestSuite()
    meta_by_id: dict[str, E2ETestMeta] = {}
    for qual, meta, (cls_obj, attr_name) in records:
        case = cls_obj(attr_name)
        if meta is not None:
            meta_by_id[case.id()] = meta
        suite.addTest(case)

    t0 = time.monotonic()
    stream = io.StringIO() if json_mode else sys.stderr
    runner = unittest.TextTestRunner(
        stream=stream,
        verbosity=2 if verbose else 1,
        failfast=failfast,
    )
    result = runner.run(suite)
    dur = round(time.monotonic() - t0, 3)

    if json_mode:
        failure_map = {t.id(): msg for t, msg in result.failures}
        error_map = {t.id(): msg for t, msg in result.errors}
        case_rows: list[dict[str, Any]] = []
        for qual, meta, (cls_obj, attr_name) in records:
            uid = f"{cls_obj.__module__}.{cls_obj.__name__}.{attr_name}"
            if uid in failure_map:
                st, msg = "FAIL", failure_map[uid]
            elif uid in error_map:
                st, msg = "ERROR", error_map[uid]
            else:
                st, msg = "PASS", ""
            case_rows.append(
                {
                    "test_id": meta.test_id if meta else uid,
                    "tier": meta.tier if meta else None,
                    "scope": meta.scope if meta else None,
                    "features": list(meta.features) if meta else [],
                    "status": st,
                    "message": msg[:1000] if msg else "",
                }
            )
        ran = result.testsRun
        failed = len(result.failures)
        errors = len(result.errors)
        passed = ran - failed - errors
        payload = {
            "ok": result.wasSuccessful(),
            "local_only": local_only,
            "ran": ran,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped_remote": skipped_remote,
            "duration_sec": dur,
            "results": case_rows,
        }
        print(json.dumps(payload, indent=2))
    elif local_only and skipped_remote:
        print(f"Note: --local-only active; omitted {skipped_remote} remote test(s).")

    return 0 if result.wasSuccessful() else 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hermes + Chimera Merge 4-Tier Opaque-Box E2E Test Runner"
    )
    parser.add_argument(
        "--tier",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Select E2E test tier to run (default: all)",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run static AST, isolation, quota, and non-vacuous self-audit and exit",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Enumerate discovered E2E tests with metadata and exit 0",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Run only local-scope tests (omit remote SSH tests)",
    )
    parser.add_argument(
        "--ssh-host",
        default=None,
        help="Override target SSH host (default: root@2.31.30.14)",
    )
    parser.add_argument(
        "--ssh-key",
        default=None,
        help="Override SSH private key path (default: ~/.ssh/id_ed25519)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Run unittest with verbosity=2",
    )
    parser.add_argument(
        "--failfast",
        action="store_true",
        help="Stop test execution on first failure or error",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    if args.ssh_host:
        os.environ["CHIMERA_E2E_SSH_HOST"] = str(args.ssh_host)
    if args.ssh_key:
        os.environ["CHIMERA_E2E_SSH_KEY"] = str(args.ssh_key)

    selected_tiers: tuple[int, ...] = (
        (1, 2, 3, 4) if args.tier == "all" else (int(args.tier),)
    )

    if args.self_check:
        return run_self_check(json_mode=args.json)
    if args.list:
        return run_list(selected_tiers, local_only=args.local_only, json_mode=args.json)

    return _run_live_tests(
        selected_tiers,
        local_only=args.local_only,
        verbose=args.verbose,
        failfast=args.failfast,
        json_mode=args.json,
    )


if __name__ == "__main__":
    raise SystemExit(main())
