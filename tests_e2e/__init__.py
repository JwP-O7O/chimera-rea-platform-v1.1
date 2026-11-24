"""Opaque-box 4-tier E2E test suite metadata & decorator contract for Chimera Harness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

SUITE_VERSION = "1.0.0"

ALL_FEATURE_AREAS: tuple[str, ...] = tuple(f"FA{i}" for i in range(1, 11))
ALL_PROJECT_FEATURES: tuple[str, ...] = tuple(f"F{i}" for i in range(1, 28))

ALL_CLI_SUBCOMMANDS: tuple[str, ...] = (
    "--version",
    "ingress",
    "sanitize-output",
    "context",
    "execute",
    "verify",
    "tools",
    "rea",
    "skills",
    "swarm",
    "resilience",
    "run",
    "e2e-verify",
)

STATELESS_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "--version",
        "ingress",
        "sanitize-output",
    }
)

STATEFUL_SUBCOMMANDS: frozenset[str] = frozenset(
    set(ALL_CLI_SUBCOMMANDS) - set(STATELESS_SUBCOMMANDS)
)

MANAGED_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "tools",
        "skills",
        "run",
        "e2e-verify",
    }
)

FEATURE_AREA_MAP: dict[str, tuple[str, ...]] = {
    "FA1": ("F1", "F3", "F5", "F6", "F7"),
    "FA2": ("F8", "F9", "F10", "F11"),
    "FA3": ("F21", "F22"),
    "FA4": ("F2", "F12", "F13", "F14", "F15"),
    "FA5": ("F16", "F17"),
    "FA6": ("F18",),
    "FA7": ("F18", "F19"),
    "FA8": ("F20",),
    "FA9": ("F4", "F25", "F27"),
    "FA10": ("F1", "F3", "F23", "F24", "F26", "F27"),
}

READONLY_WORKSPACE_SHA256: dict[str, str] = {
    "ARCHITECTURE_DESIGN.md": "b239a612fc04ce9ef18d793dd5a425ba3ebfc611fb74f6a04649c9d39493e34d",
    "RESEARCH_REPORT.md": "54ff47697057939a33482e77c7dee040fe911406c8db3152d67324e30427ac0a",
    "COMPARATIVE_MATRIX.md": "2d6a718b0fb2084cccdb75a4a11da974a9ee0aede3fcfc344a45d3845796f5ad",
    "dag_workboard_engine.py": "098986c4d65a44ee03652b5722d827bf501340b3a7d0f956c37021cf882d6984",
    "sync_harness_drive.sh": "c7f3c4ac177848fcc391641dd7a3c2ee50f2381eb29a238f691bde7f7843f622",
}

_HOST_BUILTIN_CHECKSUM_PATH = Path(
    "/data/data/com.termux/files/home/.gemini/antigravity-cli/builtin/.checksum"
)
BUILTIN_CHECKSUM_EXPECTED = (
    _HOST_BUILTIN_CHECKSUM_PATH.read_text(encoding="utf-8").strip()
    if _HOST_BUILTIN_CHECKSUM_PATH.is_file()
    else "builtin:3499ad6076a126f6e771af72116f855fe25dd61709f7fc2565ac0aba63701e44"
)


@dataclass(frozen=True)
class E2ETestMeta:
    """Declarative metadata attached to each opaque-box E2E test method."""

    test_id: str
    tier: int
    fa: tuple[str, ...]
    features: tuple[str, ...]
    subcommands: tuple[str, ...]
    summary: str = ""


F = TypeVar("F", bound=Callable[..., Any])


def e2e_test(
    test_id: str,
    tier: int,
    fa: Sequence[str],
    features: Sequence[str],
    subcommands: Sequence[str],
    summary: str = "",
) -> Callable[[F], F]:
    """Attach validated E2ETestMeta metadata onto a unittest test_* method."""
    if tier not in (1, 2, 3, 4):
        raise ValueError(f"Invalid tier {tier!r} for {test_id}")
    fa_tuple = tuple(fa)
    feat_tuple = tuple(features)
    sub_tuple = tuple(subcommands)
    if not fa_tuple:
        raise ValueError(f"Empty FA list on {test_id}")
    if not feat_tuple:
        raise ValueError(f"Empty features list on {test_id}")
    if not sub_tuple:
        raise ValueError(f"Empty subcommands list on {test_id}")
    for area in fa_tuple:
        if area not in ALL_FEATURE_AREAS:
            raise ValueError(f"Unknown FA {area!r} on {test_id}")
    for feat in feat_tuple:
        if feat not in ALL_PROJECT_FEATURES:
            raise ValueError(f"Unknown feature {feat!r} on {test_id}")
    for sub in sub_tuple:
        if sub not in ALL_CLI_SUBCOMMANDS:
            raise ValueError(f"Unknown CLI subcommand {sub!r} on {test_id}")

    meta = E2ETestMeta(
        test_id=test_id,
        tier=tier,
        fa=fa_tuple,
        features=feat_tuple,
        subcommands=sub_tuple,
        summary=summary,
    )

    def _decorator(fn: F) -> F:
        setattr(fn, "__e2e_meta__", meta)
        return fn

    return _decorator
