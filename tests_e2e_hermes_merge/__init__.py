"""Opaque-box 4-tier E2E test suite metadata & decorator contract for Hermes + Chimera merge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence, TypeVar

SUITE_VERSION = "1.0.0"

ALL_FEATURES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")

ALL_SCOPES: tuple[str, ...] = (
    "local",
    "remote-dev",
    "remote-prod",
    "remote-mixed",
    "mixed",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "F1": "Remote Server & Local Baseline Visibility",
    "F2": "Chimera Cross-Platform Portability & Asset Packaging",
    "F3": "Unified LLM Provider & Web Auth Security",
    "F4": "Native chimera Hermes Plugin & Persona/Skill Bridge",
    "F5": "Hermes Server Preparation on 2.31.30.14",
    "F6": "Dual-Environment Dev/Integration & Prod/Live Provisioning",
    "F7": "Automated Checks, Healthchecks & E2E Acceptance",
}


@dataclass(frozen=True)
class E2ETestMeta:
    """Declarative metadata attached to each opaque-box E2E test method."""

    test_id: str
    tier: int
    features: tuple[str, ...]
    surfaces: tuple[str, ...]
    scope: str
    summary: str = ""


F = TypeVar("F", bound=Callable[..., Any])


def e2e_test(
    test_id: str,
    tier: int,
    features: Sequence[str],
    surfaces: Sequence[str],
    scope: str = "local",
    summary: str = "",
) -> Callable[[F], F]:
    """Attach validated E2ETestMeta metadata onto a unittest test_* method."""
    if tier not in (1, 2, 3, 4):
        raise ValueError(f"Invalid tier {tier!r} for {test_id}")
    feat_tuple = tuple(features)
    surf_tuple = tuple(surfaces)
    if not feat_tuple:
        raise ValueError(f"Empty features list on {test_id}")
    if not surf_tuple:
        raise ValueError(f"Empty surfaces list on {test_id}")
    for feat in feat_tuple:
        if feat not in ALL_FEATURES:
            raise ValueError(f"Unknown feature {feat!r} on {test_id}")
    if scope not in ALL_SCOPES:
        raise ValueError(f"Unknown scope {scope!r} on {test_id}")

    meta = E2ETestMeta(
        test_id=test_id,
        tier=tier,
        features=feat_tuple,
        surfaces=surf_tuple,
        scope=scope,
        summary=summary,
    )

    def _decorator(fn: F) -> F:
        setattr(fn, "__e2e_meta__", meta)
        return fn

    return _decorator
