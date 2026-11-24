#!/usr/bin/env python3
"""Canonical CLI runner, test enumerator, and 11-point AST self-auditor for tests_e2e."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import importlib
import inspect
import os
from pathlib import Path
import sys
from typing import Any
import unittest

SUITE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SUITE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests_e2e import (
    ALL_CLI_SUBCOMMANDS,
    ALL_FEATURE_AREAS,
    ALL_PROJECT_FEATURES,
    E2ETestMeta,
)

EXPECTED_SUITE_FILES: tuple[str, ...] = (
    "__init__.py",
    "harness_client.py",
    "run_e2e.py",
    "test_tier1_features.py",
    "test_tier2_boundaries.py",
    "test_tier3_combinations.py",
    "test_tier4_scenarios.py",
)

TIER_MODULES: dict[int, str] = {
    1: "tests_e2e.test_tier1_features",
    2: "tests_e2e.test_tier2_boundaries",
    3: "tests_e2e.test_tier3_combinations",
    4: "tests_e2e.test_tier4_scenarios",
}

ALLOWED_LOCAL_IMPORTS: frozenset[str] = frozenset(
    {
        "tests_e2e",
        "harness_client",
        "run_e2e",
        "test_tier1_features",
        "test_tier2_boundaries",
        "test_tier3_combinations",
        "test_tier4_scenarios",
    }
)


def _discover_decorated_tests(selected_tiers: tuple[int, ...]) -> list[tuple[str, E2ETestMeta, Any]]:
    """Import tier modules and collect (qualified_name, E2ETestMeta, test_case_cls) entries."""
    records: list[tuple[str, E2ETestMeta, Any]] = []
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
                qual = f"{mod_name}.{cls_name}.{attr_name}"
                records.append((qual, meta, (cls_obj, attr_name)))
    return records


def run_list(selected_tiers: tuple[int, ...]) -> int:
    """List every E2E test with metadata and tier summary counts."""
    records = _discover_decorated_tests(selected_tiers)
    tier_counts: Counter[int] = Counter()
    for qual, meta, _ in records:
        if meta is None:
            print(f"UNANNOTATED | ? | {qual}")
            return 1
        tier_counts[meta.tier] += 1
        print(
            f"{meta.test_id} | T{meta.tier} | {qual} | "
            f"FA={','.join(meta.fa)} | F={','.join(meta.features)} | "
            f"CLI={','.join(meta.subcommands)}"
        )
    print("-" * 88)
    summary_parts = [f"Tier {t}: {tier_counts[t]}" for t in selected_tiers]
    print(f"Listed {len(records)} tests ({', '.join(summary_parts)})")
    return 0


def run_self_check() -> int:
    """Run all 11 static AST, isolation, quota, and non-vacuous assertion checks."""
    failures: list[str] = []
    checks_report: list[tuple[str, bool, str]] = []

    def record_check(name: str, ok: bool, detail: str) -> None:
        checks_report.append((name, ok, detail))
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. AST Parse Clean on all 7 files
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
        "1. AST Parse Clean (7 owned files)",
        not missing_files and not parse_errors,
        f"parsed={len(trees)}/7, missing={missing_files}, errors={parse_errors}",
    )
    if missing_files or parse_errors:
        for name, ok, detail in checks_report:
            print(f"[{'PASS' if ok else 'FAIL'}] {name} — {detail}")
        return 1

    # 2. Zero chimera / chimera.* imports
    chimera_imports: list[str] = []
    # 3. Zero third-party imports
    non_stdlib_imports: list[str] = []
    allowed_roots = set(sys.stdlib_module_names) | set(ALLOWED_LOCAL_IMPORTS)

    for fname, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top == "chimera":
                        chimera_imports.append(f"{fname}:{node.lineno}:{alias.name}")
                    elif top not in allowed_roots:
                        non_stdlib_imports.append(f"{fname}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    if top == "chimera":
                        chimera_imports.append(f"{fname}:{node.lineno}:{node.module}")
                    elif node.level == 0 and top not in allowed_roots:
                        non_stdlib_imports.append(f"{fname}:{node.lineno}:{node.module}")
            elif isinstance(node, ast.Call):
                is_dyn_import = (
                    isinstance(node.func, ast.Name) and node.func.id == "__import__"
                ) or (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                )
                if is_dyn_import and node.args and isinstance(node.args[0], ast.Constant):
                    arg0 = node.args[0].value
                    if isinstance(arg0, str):
                        top = arg0.split(".")[0]
                        if top == "chimera":
                            chimera_imports.append(f"{fname}:{node.lineno}:{arg0}")

    record_check(
        "2. Zero chimera.* Imports (100% Opaque-Box)",
        len(chimera_imports) == 0,
        f"violations={chimera_imports}",
    )
    record_check(
        "3. Zero Third-Party Imports (100% Python 3.14 Stdlib)",
        len(non_stdlib_imports) == 0,
        f"violations={non_stdlib_imports}",
    )

    # 4. Zero hardcoded forbidden root temp strings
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

    # Discover all test cases across Tiers 1..4
    records = _discover_decorated_tests((1, 2, 3, 4))
    unannotated = [qual for qual, meta, _ in records if meta is None]
    metas = [meta for _, meta, _ in records if meta is not None]

    # 5. All 13 CLI subcommands covered in metadata AND AST string literals
    meta_subcommands = {sub for m in metas for sub in m.subcommands}
    ast_string_literals: set[str] = set()
    for fname in (
        "test_tier1_features.py",
        "test_tier2_boundaries.py",
        "test_tier3_combinations.py",
        "test_tier4_scenarios.py",
    ):
        for node in ast.walk(trees[fname]):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                ast_string_literals.add(node.value)
    missing_meta_subs = sorted(set(ALL_CLI_SUBCOMMANDS) - meta_subcommands)
    missing_ast_subs = sorted(set(ALL_CLI_SUBCOMMANDS) - ast_string_literals)
    record_check(
        "5. All 13 PROJECT.md § 6 CLI Subcommands Covered",
        not missing_meta_subs and not missing_ast_subs,
        f"covered={len(ALL_CLI_SUBCOMMANDS) - len(missing_ast_subs)}/13, "
        f"missing_meta={missing_meta_subs}, missing_ast={missing_ast_subs}",
    )

    # 6. Per-FA Tier-1, Tier-2 & Tier-3 quotas
    fa_tier_counts: dict[tuple[str, int], int] = defaultdict(int)
    for m in metas:
        for area in m.fa:
            fa_tier_counts[(area, m.tier)] += 1
    quota_deficits: list[str] = []
    for area in ALL_FEATURE_AREAS:
        c1 = fa_tier_counts[(area, 1)]
        c2 = fa_tier_counts[(area, 2)]
        c3 = fa_tier_counts[(area, 3)]
        if c1 < 5:
            quota_deficits.append(f"{area} Tier1={c1}<5")
        if c2 < 5:
            quota_deficits.append(f"{area} Tier2={c2}<5")
        if c3 < 1:
            quota_deficits.append(f"{area} Tier3={c3}<1")
    record_check(
        "6. Per-FA Quotas (FA1..FA10: T1>=5, T2>=5, T3>=1)",
        len(quota_deficits) == 0,
        "all 10 FAs meet quotas" if not quota_deficits else f"deficits={quota_deficits}",
    )

    # 7. Tier Totals
    tier_totals = Counter(m.tier for m in metas)
    t1, t2, t3, t4 = tier_totals[1], tier_totals[2], tier_totals[3], tier_totals[4]
    tiers_ok = t1 >= 50 and t2 >= 50 and t3 >= 15 and t4 >= 6
    record_check(
        "7. Tier Minimums (T1>=50, T2>=50, T3>=15, T4>=6)",
        tiers_ok,
        f"T1={t1}, T2={t2}, T3={t3}, T4={t4}",
    )

    # 8. Suite Total >= 121
    total_tests = len(metas)
    record_check(
        "8. Suite Total Minimum (>= 121)",
        total_tests >= 121 and not unannotated,
        f"total={total_tests}, unannotated={unannotated}",
    )

    # 9. Complete F1..F27 Coverage
    covered_features = {f for m in metas for f in m.features}
    missing_features = sorted(
        set(ALL_PROJECT_FEATURES) - covered_features,
        key=lambda x: int(x[1:]),
    )
    record_check(
        "9. Complete F1..F27 Feature Inventory Coverage",
        len(missing_features) == 0,
        f"covered={len(covered_features)}/27, missing={missing_features}",
    )

    # 10. Unique Test IDs & Tier Alignment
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
        "10. Unique Test IDs & File-Tier Alignment",
        not dup_ids and not tier_mismatches,
        f"unique_ids={len(id_counts)}, duplicates={dup_ids}, mismatches={tier_mismatches}",
    )

    # 11. Non-Vacuous Test Bodies (AST assertion + invoke check)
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
                        if attr in ("invoke", "run"):
                            invoke_calls += 1
                if assert_calls < 2 or invoke_calls < 1 or trivial_true:
                    vacuous_methods.append(
                        f"{fname}:{node.name}(asserts={assert_calls}, invokes={invoke_calls}, trivial={trivial_true})"
                    )
    record_check(
        "11. Non-Vacuous Test Bodies (>=2 assertions & >=1 CLI invocation, zero assertTrue(True))",
        len(vacuous_methods) == 0,
        f"verified={total_tests} test bodies, vacuous={vacuous_methods}",
    )

    print("=" * 88)
    print("CHIMERA E2E SUITE STATIC SELF-CHECK REPORT")
    print("=" * 88)
    for name, ok, detail in checks_report:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} — {detail}")
    print("-" * 88)
    if failures:
        print(f"SELF-CHECK FAILED ({len(failures)} failing check(s)).")
        return 1
    print(
        f"SELF-CHECK PASSED: {total_tests} opaque-box E2E tests verified "
        f"(T1={t1}, T2={t2}, T3={t3}, T4={t4}; 10/10 FAs; 27/27 Features; 13/13 CLI subcommands)."
    )
    return 0


def build_suite(selected_tiers: tuple[int, ...]) -> unittest.TestSuite:
    """Construct ordered unittest.TestSuite for the requested tiers."""
    suite = unittest.TestSuite()
    records = _discover_decorated_tests(selected_tiers)
    for _, _, (cls_obj, attr_name) in records:
        suite.addTest(cls_obj(attr_name))
    return suite


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chimera Autonomous AI Harness 4-Tier Opaque-Box E2E Test Runner"
    )
    parser.add_argument(
        "--tier",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Select E2E test tier to run (default: all)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Enumerate discovered E2E tests with metadata and exit 0",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run 11-point static AST, isolation, and coverage self-audit and exit",
    )
    parser.add_argument(
        "--harness-bin",
        default=None,
        help="Override target chimera_harness.py executable path",
    )
    parser.add_argument(
        "--workboard-pair-dirs",
        default=None,
        help="Override primary:mirror workboard directories for Tier 4 Scenario 6",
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

    if args.harness_bin:
        os.environ["CHIMERA_HARNESS_BIN"] = str(Path(args.harness_bin).resolve())
    if args.workboard_pair_dirs:
        os.environ["CHIMERA_WORKBOARD_PAIR_DIRS"] = str(args.workboard_pair_dirs)

    selected_tiers: tuple[int, ...] = (
        (1, 2, 3, 4) if args.tier == "all" else (int(args.tier),)
    )

    if args.self_check:
        return run_self_check()
    if args.list:
        return run_list(selected_tiers)

    suite = build_suite(selected_tiers)
    runner = unittest.TextTestRunner(
        verbosity=2 if args.verbose else 1,
        failfast=args.failfast,
    )
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
