"""Layer 5 / R4: 4-Tier 24-Skill Discovery, Progressive Disclosure, & Hermes CoW Skills/Tools Registry."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, Union

from .gates import QualityGateController
from .layer2_context import (
    DEFAULT_SKILL_ROOTS,
    DynamicSuffixBuilder,
    FrozenPrefixBuilder,
    resolve_default_skill_roots,
)
from .layer4_verification import EvidenceStore
from .layer5_tools import GateRejectedError, ProcessIsolatedToolRunner
from .schemas import parse_yaml_frontmatter, validate_json_schema
from .types import ToolResult, ToolSpec, utc_now_iso

__all__ = [
    "DEFAULT_CUSTOM_SKILL_ROOTS",
    "DEFAULT_BUILTIN_SKILL_ROOT",
    "DEFAULT_PROTECTED_HOST_ROOTS",
    "resolve_default_custom_skill_roots",
    "resolve_default_builtin_skill_root",
    "resolve_protected_host_roots",
    "SkillRegistryError",
    "SkillNotFoundError",
    "ToolNotFoundError",
    "HostRootMutationError",
    "PathJailViolationError",
    "TombstonedEntryError",
    "RollbackUnavailableError",
    "CorruptSkillDefinitionError",
    "SkillRecord",
    "ManagedToolRecord",
    "ChimeraSkillAndToolRegistry",
]

_UNSET: Any = object()


def resolve_default_builtin_skill_root() -> Path:
    return Path.home() / ".gemini" / "antigravity-cli" / "builtin" / "skills"


def resolve_default_custom_skill_roots() -> tuple[Path, ...]:
    builtin_root = resolve_default_builtin_skill_root()
    return tuple(r for r in resolve_default_skill_roots() if r != builtin_root)


def resolve_protected_host_roots() -> tuple[Path, ...]:
    home = Path.home()
    roots = [
        home / ".gemini" / "antigravity-cli" / "builtin",
        home / ".gemini" / "antigravity-cli" / "mcp",
        home / ".agents" / "skills",
        home / ".hermes" / "skills",
        home / ".gemini" / "antigravity-cli" / "skills",
        home / ".gemini" / "config" / "skills",
    ]
    for extra in resolve_default_skill_roots():
        if extra not in roots:
            roots.append(extra)
    return tuple(roots)


DEFAULT_CUSTOM_SKILL_ROOTS: tuple[Path, ...] = DEFAULT_SKILL_ROOTS[:-1]
DEFAULT_BUILTIN_SKILL_ROOT: Path = DEFAULT_SKILL_ROOTS[-1]

DEFAULT_PROTECTED_HOST_ROOTS: tuple[Path, ...] = resolve_protected_host_roots()

_SLUG_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_REV_DIR_RE: re.Pattern[str] = re.compile(r"^rev_(\d{4,})\Z")
_VALID_INTERPRETERS: frozenset[str] = frozenset({"python3", "sh", "bash"})


class SkillRegistryError(ValueError):
    """Base error for skill discovery, jail, AST validation, and CoW lifecycle."""


class SkillNotFoundError(SkillRegistryError):
    """Raised when a skill name or alias cannot be resolved."""


class ToolNotFoundError(SkillRegistryError):
    """Raised when a managed dynamic tool cannot be resolved."""


class HostRootMutationError(PermissionError):
    """Raised when a mutation targets builtin, global, or MCP host directories."""


class PathJailViolationError(PermissionError):
    """Raised on path traversal or symlink escape outside a jailed skill directory."""


class TombstonedEntryError(SkillRegistryError):
    """Raised when attempting to execute a tombstoned skill or managed tool."""


class RollbackUnavailableError(SkillRegistryError):
    """Raised when rollback is requested on an unmanaged or unedited entry."""


class CorruptSkillDefinitionError(SkillRegistryError):
    """Raised internally to isolate corrupt SKILL.md entries during discovery."""


@dataclass(frozen=True)
class SkillRecord:
    """Immutable metadata record for a discovered or CoW-managed skill."""

    canonical_name: str
    dir_name: str
    aliases: tuple[str, ...]
    description: str
    source_tier: str
    origin_tier: str
    skill_dir: Path
    skill_md_path: Path
    sha256_digest: str
    always_on: bool
    disable_slash_command: bool
    slash_enabled: bool
    scripts: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    frontmatter: dict[str, Any] = field(default_factory=dict)
    status: str = "ACTIVE"
    cow_cloned: bool = False
    revision_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_name": self.canonical_name,
            "dir_name": self.dir_name,
            "aliases": list(self.aliases),
            "description": self.description,
            "source_tier": self.source_tier,
            "origin_tier": self.origin_tier,
            "skill_dir": str(self.skill_dir),
            "skill_md_path": str(self.skill_md_path),
            "sha256_digest": self.sha256_digest,
            "always_on": self.always_on,
            "disable_slash_command": self.disable_slash_command,
            "slash_enabled": self.slash_enabled,
            "user_invocable": self.slash_enabled,
            "scripts": list(self.scripts),
            "references": list(self.references),
            "frontmatter": copy.deepcopy(self.frontmatter),
            "status": self.status,
            "cow_cloned": self.cow_cloned,
            "revision_count": self.revision_count,
        }


@dataclass(frozen=True)
class ManagedToolRecord:
    """Immutable metadata record for a Hermes CoW dynamic managed tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    interpreter: str
    handler_path: Path
    tool_dir: Path
    timeout_sec: float
    status: str
    sha256_digest: str
    evidence_id: Optional[str] = None
    revision_count: int = 0

    def to_tool_spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=copy.deepcopy(self.parameters),
            source="managed",
            transport="inprocess",
            timeout_sec=self.timeout_sec,
            handler=str(self.handler_path),
            metadata={
                "interpreter": self.interpreter,
                "status": self.status,
                "sha256_digest": self.sha256_digest,
                "evidence_id": self.evidence_id,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
            "interpreter": self.interpreter,
            "handler_path": str(self.handler_path),
            "tool_dir": str(self.tool_dir),
            "timeout_sec": self.timeout_sec,
            "status": self.status,
            "sha256_digest": self.sha256_digest,
            "evidence_id": self.evidence_id,
            "revision_count": self.revision_count,
        }


def _validate_slug(slug: Any, field_name: str = "name") -> str:
    if not isinstance(slug, str) or "\x00" in slug or not _SLUG_RE.match(slug):
        raise SkillRegistryError(
            f"Invalid {field_name} slug {slug!r}; expected ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$"
        )
    return slug


def _validate_safe_rel_filename(filename: Any, field_name: str = "script_name") -> str:
    if not isinstance(filename, str) or not filename.strip() or "\x00" in filename:
        raise SkillRegistryError(f"Invalid {field_name}: {filename!r}")
    if os.path.isabs(filename) or "/" in filename or "\\" in filename:
        raise PathJailViolationError(
            f"{field_name} must be a plain filename without path separators: {filename!r}"
        )
    if filename in (".", "..") or ".." in Path(filename).parts:
        raise PathJailViolationError(f"Path traversal forbidden in {field_name}: {filename!r}")
    return filename


def _validate_python_ast(code: str, filename: str) -> None:
    if not isinstance(code, str):
        raise SkillRegistryError(f"Python code must be a string, got {type(code).__name__}")
    if "\x00" in code:
        raise SkillRegistryError("Python code must not contain NUL bytes")
    try:
        ast.parse(code, filename=filename)
    except SyntaxError as exc:
        raise SkillRegistryError(
            f"Python syntax error in {filename} at line {exc.lineno}: {exc.msg}"
        ) from exc


def _validate_timeout_sec(timeout_sec: Any) -> float:
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
        raise SkillRegistryError("timeout_sec must be a finite number > 0")
    try:
        val = float(timeout_sec)
    except OverflowError as exc:
        raise SkillRegistryError("timeout_sec must be a finite number > 0") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise SkillRegistryError("timeout_sec must be a finite number > 0")
    return val


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_text(target: Path, text: str) -> None:
    _atomic_write_bytes(target, text.encode("utf-8"))


def _resolve_jailed_path(
    jail_root: Path, rel_path: str, *, must_be_file: bool = True
) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
        raise PathJailViolationError(f"Invalid jailed path {rel_path!r}")
    if os.path.isabs(rel_path) or Path(rel_path).is_absolute():
        raise PathJailViolationError(f"Absolute path forbidden inside skill jail: {rel_path!r}")
    parts = Path(rel_path).parts
    if ".." in parts:
        raise PathJailViolationError(f"Parent traversal '..' forbidden inside skill jail: {rel_path!r}")
    root_real = os.path.realpath(jail_root)
    candidate_real = os.path.realpath(os.path.join(root_real, rel_path))
    try:
        common = os.path.commonpath([root_real, candidate_real])
    except ValueError as exc:
        raise PathJailViolationError(f"Path outside skill jail: {rel_path!r}") from exc
    if common != root_real or candidate_real == root_real:
        raise PathJailViolationError(
            f"Path escapes skill jail ({root_real}): {rel_path!r}"
        )
    cand = Path(candidate_real)
    if must_be_file and not cand.is_file():
        raise SkillRegistryError(f"Target file does not exist inside skill: {rel_path!r}")
    return cand


def _format_frontmatter_skill_md(
    canonical_name: str,
    description: str,
    body: str,
    extra_frontmatter: Optional[Mapping[str, Any]] = None,
) -> str:
    fm: dict[str, Any] = dict(extra_frontmatter or {})
    fm["name"] = canonical_name
    fm["description"] = description
    lines = ["---"]
    for key, val in fm.items():
        if isinstance(val, bool):
            lines.append(f"{key}: {'true' if val else 'false'}")
        elif isinstance(val, (int, float)):
            lines.append(f"{key}: {val}")
        elif isinstance(val, str):
            lines.append(f"{key}: {json.dumps(val, ensure_ascii=False)}")
        else:
            lines.append(f"{key}: {json.dumps(val, ensure_ascii=False)}")
    lines.append("---")
    clean_body = body.lstrip("\n")
    return "\n".join(lines) + ("\n\n" + clean_body if clean_body else "\n")


def _list_revision_dirs(revisions_root: Path) -> list[tuple[int, Path]]:
    if not revisions_root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in revisions_root.iterdir():
        if child.is_dir():
            m = _REV_DIR_RE.match(child.name)
            if m:
                found.append((int(m.group(1)), child))
    found.sort(key=lambda item: item[0])
    return found


def _copy_skill_payload(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item_name in ("SKILL.md", "TOMBSTONE", ".cow_meta.json"):
        src_f = src_dir / item_name
        if src_f.is_file():
            _atomic_write_bytes(dst_dir / item_name, src_f.read_bytes())
    for subdir_name in ("scripts", "references", "docs"):
        src_sub = src_dir / subdir_name
        if src_sub.is_dir():
            dst_sub = dst_dir / subdir_name
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub, symlinks=False)


def _copy_tool_payload(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in src_dir.iterdir():
        if child.name == ".revisions":
            continue
        if child.is_file():
            _atomic_write_bytes(dst_dir / child.name, child.read_bytes())


class ChimeraSkillAndToolRegistry:
    """4-tier Skill Catalog & Hermes Copy-on-Write Self-Modifiable Skills/Tools Registry (F19, F20)."""

    def __init__(
        self,
        managed_root: Union[str, os.PathLike[str]],
        runner: ProcessIsolatedToolRunner,
        evidence_store: Optional[EvidenceStore] = None,
        *,
        workspace_root: Optional[Union[str, os.PathLike[str]]] = None,
        global_skill_roots: Optional[Sequence[Union[str, os.PathLike[str]]]] = None,
        builtin_skill_root: Optional[Union[str, os.PathLike[str]]] = _UNSET,
        extra_skill_roots: Optional[Sequence[Union[str, os.PathLike[str]]]] = None,
        gate_controller: Optional[QualityGateController] = None,
    ) -> None:
        if isinstance(managed_root, bool) or not isinstance(
            managed_root, (str, os.PathLike)
        ):
            raise ValueError("managed_root must be a valid path")
        self._managed_root = Path(os.path.abspath(os.fspath(managed_root)))
        self._runner = runner
        self._evidence_store = evidence_store or getattr(runner, "evidence_store", None)
        self._workspace_root = Path(workspace_root) if workspace_root is not None else None
        self._global_roots: tuple[Path, ...] = (
            tuple(Path(r) for r in global_skill_roots)
            if global_skill_roots is not None
            else resolve_default_custom_skill_roots()
        )
        if builtin_skill_root is _UNSET:
            self._builtin_root: Optional[Path] = resolve_default_builtin_skill_root()
        else:
            self._builtin_root = (
                Path(builtin_skill_root) if builtin_skill_root is not None else None
            )
        self._extra_roots: tuple[Path, ...] = tuple(
            Path(r) for r in (extra_skill_roots or ())
        )
        self._gate_controller = (
            gate_controller if gate_controller is not None else QualityGateController()
        )

        self._skills: dict[str, SkillRecord] = {}
        self._alias_index: dict[str, str] = {}
        self._norm_alias_index: dict[str, str] = {}
        self._tools: dict[str, ManagedToolRecord] = {}
        self._isolated_errors: list[dict[str, str]] = []
        self._discover_all()

    @property
    def managed_root(self) -> Path:
        return self._managed_root

    @property
    def isolated_errors(self) -> list[dict[str, str]]:
        return [dict(err) for err in self._isolated_errors]

    def _assert_safe_managed_root(self) -> None:
        managed_real = os.path.realpath(self._managed_root)
        protected: list[Path] = list(resolve_protected_host_roots())
        protected.extend(self._global_roots)
        if self._builtin_root is not None:
            protected.append(self._builtin_root)
        protected.extend(self._extra_roots)
        if self._workspace_root is not None:
            protected.append(self._workspace_root / ".agents" / "skills")

        for prot in protected:
            prot_real = os.path.realpath(prot)
            try:
                common = os.path.commonpath([prot_real, managed_real])
            except ValueError:
                continue
            if common in (prot_real, managed_real):
                raise HostRootMutationError(
                    f"Refusing to mutate protected host/builtin root via managed_root={str(self._managed_root)!r} "
                    f"(overlaps {prot_real!r})"
                )

    def _collect_tier_roots(self) -> list[tuple[str, Path]]:
        roots: list[tuple[str, Path]] = [
            ("managed", self._managed_root / "skills")
        ]
        if self._workspace_root is not None:
            roots.append(("workspace", self._workspace_root / ".agents" / "skills"))
        for g_root in self._global_roots:
            roots.append(("custom_rea", g_root))
        if self._builtin_root is not None:
            roots.append(("builtin", self._builtin_root))
        for e_root in self._extra_roots:
            roots.append(("extra", e_root))
        return roots

    @staticmethod
    def _scan_subfiles(base_dir: Path) -> tuple[str, ...]:
        if not base_dir.is_dir():
            return ()
        rels: list[str] = []
        for p in sorted(base_dir.rglob("*")):
            if p.is_file():
                rels.append(p.relative_to(base_dir).as_posix())
        return tuple(rels)

    def _discover_all(self) -> None:
        skills: dict[str, SkillRecord] = {}
        origin_overrides: dict[str, str] = {}
        exact_aliases: dict[str, str] = {}
        norm_aliases: dict[str, str] = {}
        isolated_errors: list[dict[str, str]] = []

        for tier, root in self._collect_tier_roots():
            if not root.is_dir():
                continue
            try:
                entries = sorted(root.iterdir(), key=lambda p: p.name)
            except OSError as exc:
                isolated_errors.append(
                    {"path": str(root), "tier": tier, "error": str(exc)}
                )
                continue

            for entry in entries:
                if not entry.is_dir():
                    continue
                skill_md = entry / "SKILL.md"
                if not skill_md.is_file():
                    continue
                try:
                    raw_bytes = skill_md.read_bytes()
                    sha256_digest = hashlib.sha256(raw_bytes).hexdigest()
                    raw_text = raw_bytes.decode("utf-8", errors="strict")
                    fm, _body = parse_yaml_frontmatter(raw_text)
                    if not isinstance(fm, dict):
                        raise ValueError("Frontmatter must parse to a YAML mapping")
                except (UnicodeDecodeError, ValueError, TypeError, OSError) as exc:
                    isolated_errors.append(
                        {"path": str(skill_md), "tier": tier, "error": str(exc)}
                    )
                    continue

                raw_fm_name = fm.get("name")
                if raw_fm_name is not None:
                    if not isinstance(raw_fm_name, str) or not raw_fm_name.strip():
                        isolated_errors.append(
                            {
                                "path": str(skill_md),
                                "tier": tier,
                                "error": "Frontmatter 'name' must be a non-empty string",
                            }
                        )
                        continue
                    canonical_name = raw_fm_name.strip()
                else:
                    canonical_name = entry.name

                if canonical_name in skills:
                    # Preserve true origin_tier when managed CoW shadows custom_rea/builtin
                    existing = skills[canonical_name]
                    if existing.source_tier == "managed" and tier in (
                        "custom_rea",
                        "builtin",
                        "workspace",
                    ):
                        origin_overrides.setdefault(canonical_name, tier)
                    continue

                cow_meta_path = entry / ".cow_meta.json"
                cow_cloned = False
                origin_tier = tier
                if tier == "managed" and cow_meta_path.is_file():
                    try:
                        cow_meta = json.loads(cow_meta_path.read_text(encoding="utf-8"))
                        if isinstance(cow_meta, dict) and cow_meta.get("origin_tier"):
                            origin_tier = str(cow_meta["origin_tier"])
                            cow_cloned = origin_tier != "managed"
                    except (OSError, ValueError):
                        pass

                desc_raw = fm.get("description")
                description = str(desc_raw).strip() if desc_raw is not None else ""
                always_on = bool(fm.get("always_on") is True)
                disable_slash = bool(
                    fm.get("disable-slash-command") is True
                    or fm.get("disable_slash_command") is True
                )
                scripts = self._scan_subfiles(entry / "scripts")
                refs = tuple(
                    [f"references/{r}" for r in self._scan_subfiles(entry / "references")]
                    + [f"docs/{d}" for d in self._scan_subfiles(entry / "docs")]
                )
                tombstone_file = entry / "TOMBSTONE"
                status = (
                    "TOMBSTONE"
                    if tier == "managed" and tombstone_file.is_file()
                    else "ACTIVE"
                )
                rev_count = (
                    len(_list_revision_dirs(entry / ".revisions"))
                    if tier == "managed"
                    else 0
                )

                alias_candidates = [canonical_name]
                if entry.name != canonical_name:
                    alias_candidates.append(entry.name)
                for base_k in tuple(alias_candidates):
                    for alt in (base_k.replace("_", "-"), base_k.replace("-", "_")):
                        if alt not in alias_candidates:
                            alias_candidates.append(alt)

                rec = SkillRecord(
                    canonical_name=canonical_name,
                    dir_name=entry.name,
                    aliases=tuple(alias_candidates),
                    description=description,
                    source_tier=tier,
                    origin_tier=origin_tier,
                    skill_dir=entry,
                    skill_md_path=skill_md,
                    sha256_digest=sha256_digest,
                    always_on=always_on,
                    disable_slash_command=disable_slash,
                    slash_enabled=not disable_slash,
                    scripts=scripts,
                    references=refs,
                    frontmatter=copy.deepcopy(fm),
                    status=status,
                    cow_cloned=cow_cloned,
                    revision_count=rev_count,
                )
                skills[canonical_name] = rec
                exact_aliases.setdefault(canonical_name, canonical_name)
                exact_aliases.setdefault(entry.name, canonical_name)
                for alt in alias_candidates:
                    norm_aliases.setdefault(alt, canonical_name)

        # Apply origin_tier overrides from shadowed host/builtin tiers
        for cname, true_origin in origin_overrides.items():
            rec = skills[cname]
            if rec.origin_tier == "managed" and true_origin in ("custom_rea", "builtin"):
                skills[cname] = SkillRecord(
                    canonical_name=rec.canonical_name,
                    dir_name=rec.dir_name,
                    aliases=rec.aliases,
                    description=rec.description,
                    source_tier=rec.source_tier,
                    origin_tier=true_origin,
                    skill_dir=rec.skill_dir,
                    skill_md_path=rec.skill_md_path,
                    sha256_digest=rec.sha256_digest,
                    always_on=rec.always_on,
                    disable_slash_command=rec.disable_slash_command,
                    slash_enabled=rec.slash_enabled,
                    scripts=rec.scripts,
                    references=rec.references,
                    frontmatter=rec.frontmatter,
                    status=rec.status,
                    cow_cloned=True,
                    revision_count=rec.revision_count,
                )

        # Discover managed dynamic tools
        tools: dict[str, ManagedToolRecord] = {}
        tools_root = self._managed_root / "tools"
        if tools_root.is_dir():
            for tdir in sorted(tools_root.iterdir(), key=lambda p: p.name):
                if not tdir.is_dir():
                    continue
                meta_file = tdir / "tool.json"
                if not meta_file.is_file():
                    continue
                try:
                    raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if not isinstance(raw_meta, dict):
                        continue
                    raw_name = raw_meta["name"]
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        raise SkillRegistryError("Managed tool 'name' must be a non-empty string")
                    tname = raw_name.strip()
                    handler_rel = raw_meta["handler"]
                    if not isinstance(handler_rel, str):
                        raise SkillRegistryError("Managed tool 'handler' must be a string")
                    handler_path = _resolve_jailed_path(tdir, handler_rel, must_be_file=True)
                    timeout_val = _validate_timeout_sec(raw_meta.get("timeout_sec", 60.0))
                    status = (
                        "TOMBSTONE"
                        if (tdir / "TOMBSTONE").is_file()
                        or raw_meta.get("status") == "TOMBSTONE"
                        else "ACTIVE"
                    )
                    handler_bytes = handler_path.read_bytes()
                    digest = hashlib.sha256(
                        meta_file.read_bytes() + handler_bytes
                    ).hexdigest()
                    tools[tname] = ManagedToolRecord(
                        name=tname,
                        description=str(raw_meta.get("description", "")),
                        parameters=dict(
                            raw_meta.get("parameters")
                            or {"type": "object", "properties": {}}
                        ),
                        interpreter=str(raw_meta.get("interpreter", "python3")),
                        handler_path=handler_path,
                        tool_dir=tdir,
                        timeout_sec=timeout_val,
                        status=status,
                        sha256_digest=digest,
                        evidence_id=raw_meta.get("evidence_id"),
                        revision_count=len(_list_revision_dirs(tdir / ".revisions")),
                    )
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    isolated_errors.append(
                        {"path": str(meta_file), "tier": "managed_tools", "error": str(exc)}
                    )

        self._skills = skills
        self._alias_index = exact_aliases
        self._norm_alias_index = norm_aliases
        self._tools = tools
        self._isolated_errors = isolated_errors

    def list_skills(self, *, include_tombstoned: bool = True) -> list[SkillRecord]:
        items = [self._skills[k] for k in sorted(self._skills)]
        if not include_tombstoned:
            items = [s for s in items if s.status != "TOMBSTONE"]
        return items

    def get_catalog_summary(self) -> dict[str, Any]:
        skills = self.list_skills(include_tombstoned=True)
        custom_rea_count = sum(1 for s in skills if s.origin_tier == "custom_rea")
        builtin_count = sum(1 for s in skills if s.origin_tier == "builtin")
        managed_count = sum(1 for s in skills if s.source_tier == "managed")
        swarm_present = any(
            "swarm" in s.canonical_name.lower() or "swarm" in s.dir_name.lower()
            for s in skills
        )
        return {
            "total_unique": len(skills),
            "custom_rea_count": custom_rea_count,
            "builtin_count": builtin_count,
            "managed_count": managed_count,
            "swarm_skills_present": swarm_present,
            "isolated_errors": self.isolated_errors,
            "skills": [s.to_dict() for s in skills],
        }

    def get_skill(self, name_or_alias: str) -> SkillRecord:
        if not isinstance(name_or_alias, str) or not name_or_alias.strip():
            raise SkillNotFoundError("Skill name must be a non-empty string")
        key = name_or_alias.strip()
        if key in self._skills:
            return self._skills[key]
        if key in self._alias_index:
            return self._skills[self._alias_index[key]]
        if key in self._norm_alias_index:
            return self._skills[self._norm_alias_index[key]]
        raise SkillNotFoundError(f"Unknown skill or alias: {name_or_alias!r}")

    def load_skill_markdown(
        self, name_or_alias: str, reference: Optional[str] = None
    ) -> dict[str, Any]:
        rec = self.get_skill(name_or_alias)
        raw_bytes = rec.skill_md_path.read_bytes()
        sha256_digest = hashlib.sha256(raw_bytes).hexdigest()
        raw_text = raw_bytes.decode("utf-8", errors="strict")
        fm, body = parse_yaml_frontmatter(raw_text)

        result = rec.to_dict()
        result.update(
            {
                "sha256_digest": sha256_digest,
                "frontmatter": fm,
                "markdown_body": body,
                "raw_markdown": raw_text,
            }
        )

        if reference is not None:
            try:
                ref_file = _resolve_jailed_path(rec.skill_dir, reference, must_be_file=True)
            except SkillRegistryError:
                # Allow bare reference filename inside references/ if unambiguous & safe
                if (
                    isinstance(reference, str)
                    and "/" not in reference
                    and "\\" not in reference
                    and ".." not in reference
                    and not os.path.isabs(reference)
                ):
                    ref_file = _resolve_jailed_path(
                        rec.skill_dir, f"references/{reference}", must_be_file=True
                    )
                else:
                    raise
            ref_bytes = ref_file.read_bytes()
            result["reference_path"] = str(ref_file.relative_to(rec.skill_dir).as_posix())
            result["reference_content"] = ref_bytes.decode("utf-8", errors="replace")
            result["reference_sha256"] = hashlib.sha256(ref_bytes).hexdigest()

        return result

    def _record_command_evidence(
        self,
        *,
        result: ToolResult,
        raw_stdout_bytes: bytes,
        raw_stderr_bytes: bytes,
        authority: str,
        operation: str,
        subject_path: Optional[str] = None,
    ) -> Optional[str]:
        if self._evidence_store is None:
            return result.evidence_id
        if (
            result.evidence_id is None
            and not raw_stdout_bytes
            and not raw_stderr_bytes
            and result.retryable
            and result.error
        ):
            return None

        ev_id = result.evidence_id
        existing_runner_ev = (
            self._evidence_store.get_evidence(ev_id)
            if (self._runner.evidence_store is self._evidence_store and ev_id is not None)
            else None
        )
        already_in_runner_store = (
            existing_runner_ev is not None
            and (bool(raw_stdout_bytes) or not raw_stderr_bytes or existing_runner_ev.byte_length > 0)
        )
        if already_in_runner_store:
            return ev_id

        if raw_stdout_bytes:
            payload_bytes = raw_stdout_bytes
            target_ev_id: Optional[str] = ev_id
        elif raw_stderr_bytes:
            payload_bytes = raw_stderr_bytes
            target_ev_id = None
        else:
            payload_bytes = b""
            target_ev_id = ev_id

        expected_sha256 = hashlib.sha256(payload_bytes).hexdigest()
        expected_ev_id = (
            target_ev_id if target_ev_id is not None else f"ev_{expected_sha256}"
        )
        existing = self._evidence_store.get_evidence(expected_ev_id)
        if existing is not None and existing.sha256 == expected_sha256:
            result.evidence_id = existing.evidence_id
            return existing.evidence_id

        rec_ev = self._evidence_store.record_evidence(
            payload_bytes,
            authority=authority,
            confidence="observed",
            evidence_id=target_ev_id,
            subject_path=subject_path,
            operation=operation,
        )
        result.evidence_id = rec_ev.evidence_id
        return rec_ev.evidence_id

    def execute_skill_script(
        self,
        name_or_alias: str,
        script_name: Optional[str] = None,
        script_args: Optional[Sequence[str]] = None,
        timeout: Optional[float] = None,
        cwd: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> dict[str, Any]:
        rec = self.get_skill(name_or_alias)
        if rec.status == "TOMBSTONE":
            raise TombstonedEntryError(
                f"Skill {rec.canonical_name!r} is tombstoned and cannot be executed"
            )
        if not rec.scripts:
            raise SkillRegistryError(
                f"Skill {rec.canonical_name!r} has no executable scripts"
            )

        if script_name is None:
            if len(rec.scripts) != 1:
                raise SkillRegistryError(
                    f"Skill {rec.canonical_name!r} has multiple scripts {rec.scripts!r}; specify script_name"
                )
            matched_rel = rec.scripts[0]
        else:
            if (
                not isinstance(script_name, str)
                or not script_name.strip()
                or "\x00" in script_name
            ):
                raise PathJailViolationError(f"Invalid script_name {script_name!r}")
            if os.path.isabs(script_name) or Path(script_name).is_absolute():
                raise PathJailViolationError(
                    f"Absolute script path forbidden: {script_name!r}"
                )
            if ".." in Path(script_name).parts:
                raise PathJailViolationError(
                    f"Path traversal forbidden in script_name: {script_name!r}"
                )
            candidate_norm = script_name.strip()
            if candidate_norm.startswith("scripts/"):
                candidate_norm = candidate_norm[len("scripts/") :]
            if candidate_norm in rec.scripts:
                matched_rel = candidate_norm
            else:
                basename_matches = [
                    rel for rel in rec.scripts if Path(rel).name == candidate_norm
                ]
                if len(basename_matches) == 1:
                    matched_rel = basename_matches[0]
                elif len(basename_matches) > 1:
                    raise SkillRegistryError(
                        f"Ambiguous script basename {script_name!r} in {rec.canonical_name!r}"
                    )
                else:
                    raise SkillRegistryError(
                        f"Script {script_name!r} not found in skill {rec.canonical_name!r}"
                    )

        scripts_root = rec.skill_dir / "scripts"
        script_real_path = _resolve_jailed_path(
            scripts_root, matched_rel, must_be_file=True
        )
        # Double-verify inside overall skill_dir jail as well
        _resolve_jailed_path(
            rec.skill_dir,
            str(script_real_path.relative_to(Path(os.path.realpath(rec.skill_dir)))),
            must_be_file=True,
        )
        script_real_str = str(script_real_path)

        suffix = script_real_path.suffix.lower()
        if suffix == ".py":
            cmd_prefix = [sys.executable, script_real_str]
        elif suffix in (".sh", ".bash"):
            cmd_prefix = ["bash" if suffix == ".bash" else "sh", script_real_str]
        elif suffix in (".js", ".mjs"):
            cmd_prefix = ["node", script_real_str]
        else:
            cmd_prefix = [script_real_str]

        if script_args is None:
            args_list: list[str] = []
        elif isinstance(script_args, (str, bytes, bytearray)) or not isinstance(
            script_args, Sequence
        ):
            raise SkillRegistryError(
                f"script_args must be a sequence of strings, got {type(script_args).__name__}"
            )
        else:
            args_list = [str(a) for a in script_args]

        g2_verdict = self._gate_controller.evaluate_g2(
            tool_name=f"skill:{rec.canonical_name}:{script_real_path.name}",
            tool_registered=True,
            rea_target_path=script_real_str,
        )
        if not g2_verdict.passed:
            raise GateRejectedError("; ".join(g2_verdict.reasons))

        if hasattr(self._runner, "_execute_command_raw"):
            res, raw_stdout_bytes, raw_stderr_bytes = self._runner._execute_command_raw(
                [*cmd_prefix, *args_list],
                timeout=timeout,
                cwd=cwd,
                shell=False,
                tool_name=f"skill:{rec.canonical_name}:{script_real_path.name}",
                record_evidence=True,
            )
        else:
            res = self._runner.execute_command(
                [*cmd_prefix, *args_list],
                timeout=timeout,
                cwd=cwd,
                shell=False,
                tool_name=f"skill:{rec.canonical_name}:{script_real_path.name}",
                record_evidence=True,
            )
            raw_stdout_bytes = res.stdout.encode("utf-8") if res.stdout else b""
            raw_stderr_bytes = res.stderr.encode("utf-8") if res.stderr else b""

        ev_id = self._record_command_evidence(
            result=res,
            raw_stdout_bytes=raw_stdout_bytes,
            raw_stderr_bytes=raw_stderr_bytes,
            authority="controlled-replay",
            operation="skill_exec",
            subject_path=script_real_str,
        )

        return {
            "skill_name": rec.canonical_name,
            "script": matched_rel,
            "script_path": script_real_str,
            "success": res.success,
            "exit_code": res.exit_code,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "timed_out": res.timed_out,
            "killed_pgid": res.killed_pgid,
            "truncated": res.truncated,
            "byte_length": res.byte_length,
            "evidence_id": ev_id,
            "provenance": res.provenance.value,
            "gate_g2": g2_verdict.to_dict(),
        }

    def create_skill(
        self,
        name: str,
        *,
        description: str = "",
        body: str = "",
        script_name: Optional[str] = None,
        script_code: Optional[str] = None,
        extra_frontmatter: Optional[Mapping[str, Any]] = None,
    ) -> SkillRecord:
        self._assert_safe_managed_root()
        slug = _validate_slug(name, "skill name")
        if not isinstance(description, str) or not isinstance(body, str):
            raise SkillRegistryError("description and body must be strings")

        if script_name is not None:
            clean_script = _validate_safe_rel_filename(script_name, "script_name")
            if script_code is None or not isinstance(script_code, str):
                raise SkillRegistryError("script_code must be provided with script_name")
            if clean_script.endswith(".py"):
                _validate_python_ast(script_code, clean_script)
        else:
            clean_script = None

        target_dir = self._managed_root / "skills" / slug
        if target_dir.exists():
            raise SkillRegistryError(
                f"Managed skill {slug!r} already exists; use edit_skill()"
            )

        md_text = _format_frontmatter_skill_md(
            slug, description, body, extra_frontmatter=extra_frontmatter
        )
        try:
            parse_yaml_frontmatter(md_text)
        except Exception as exc:
            raise SkillRegistryError(f"Invalid SKILL.md frontmatter: {exc}") from exc
        target_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(target_dir / "SKILL.md", md_text)
        if clean_script is not None and script_code is not None:
            _atomic_write_text(target_dir / "scripts" / clean_script, script_code)

        self._discover_all()
        return self.get_skill(slug)

    def edit_skill(
        self,
        name_or_alias: str,
        *,
        description: Optional[str] = None,
        body: Optional[str] = None,
        script_name: Optional[str] = None,
        script_code: Optional[str] = None,
        skill_md_content: Optional[str] = None,
    ) -> SkillRecord:
        self._assert_safe_managed_root()
        existing = self.get_skill(name_or_alias)
        target_slug = _validate_slug(existing.dir_name, "skill dir_name")

        if script_name is not None:
            clean_script = _validate_safe_rel_filename(script_name, "script_name")
            if script_code is None or not isinstance(script_code, str):
                raise SkillRegistryError("script_code must be provided with script_name")
            if clean_script.endswith(".py"):
                _validate_python_ast(script_code, clean_script)
        else:
            clean_script = None

        if skill_md_content is not None:
            if not isinstance(skill_md_content, str):
                raise SkillRegistryError("skill_md_content must be a string")
            fm_new, body_new = parse_yaml_frontmatter(skill_md_content)
            eff_desc = (
                str(fm_new.get("description", ""))
                if description is None
                else description
            )
            eff_body = body_new if body is None else body
            extra_fm = dict(fm_new)
        else:
            _, cur_body = parse_yaml_frontmatter(
                existing.skill_md_path.read_text(encoding="utf-8")
            )
            eff_desc = existing.description if description is None else description
            eff_body = cur_body if body is None else body
            extra_fm = dict(existing.frontmatter)

        if not isinstance(eff_desc, str) or not isinstance(eff_body, str):
            raise SkillRegistryError("description and body must be strings")

        # Validate rendered markdown before touching disk
        rendered_md = _format_frontmatter_skill_md(
            existing.canonical_name, eff_desc, eff_body, extra_frontmatter=extra_fm
        )
        parse_yaml_frontmatter(rendered_md)

        managed_dir = self._managed_root / "skills" / target_slug
        revs_root = managed_dir / ".revisions"

        if existing.source_tier != "managed":
            # CoW-clone host/workspace/builtin skill into managed_root, snapshot rev_0001
            _copy_skill_payload(existing.skill_dir, managed_dir)
            _atomic_write_text(
                managed_dir / ".cow_meta.json",
                json.dumps(
                    {
                        "origin_tier": existing.origin_tier,
                        "source_dir": str(existing.skill_dir),
                        "canonical_name": existing.canonical_name,
                    },
                    indent=2,
                ),
            )
            rev_dir = revs_root / "rev_0001"
            _copy_skill_payload(managed_dir, rev_dir)
        else:
            existing_revs = _list_revision_dirs(revs_root)
            next_idx = (existing_revs[-1][0] + 1) if existing_revs else 1
            rev_dir = revs_root / f"rev_{next_idx:04d}"
            _copy_skill_payload(managed_dir, rev_dir)

        _atomic_write_text(managed_dir / "SKILL.md", rendered_md)
        if clean_script is not None and script_code is not None:
            _atomic_write_text(managed_dir / "scripts" / clean_script, script_code)
        tomb_file = managed_dir / "TOMBSTONE"
        if tomb_file.exists():
            tomb_file.unlink()

        self._discover_all()
        return self.get_skill(existing.canonical_name)

    def create_or_update_skill(
        self,
        name_or_alias: str,
        *,
        description: Optional[str] = None,
        body: Optional[str] = None,
        script_name: Optional[str] = None,
        script_code: Optional[str] = None,
        skill_md_content: Optional[str] = None,
    ) -> SkillRecord:
        try:
            self.get_skill(name_or_alias)
            exists = True
        except SkillNotFoundError:
            exists = False

        if exists:
            return self.edit_skill(
                name_or_alias,
                description=description,
                body=body,
                script_name=script_name,
                script_code=script_code,
                skill_md_content=skill_md_content,
            )
        if skill_md_content is not None:
            fm, parsed_body = parse_yaml_frontmatter(skill_md_content)
            eff_desc = (
                str(fm.get("description", ""))
                if description is None
                else description
            )
            eff_body = parsed_body if body is None else body
            extra_fm = fm
        else:
            eff_desc = "" if description is None else description
            eff_body = "" if body is None else body
            extra_fm = None
        return self.create_skill(
            name_or_alias,
            description=eff_desc,
            body=eff_body,
            script_name=script_name,
            script_code=script_code,
            extra_frontmatter=extra_fm,
        )

    @staticmethod
    def _validate_tool_schema(parameters: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(parameters, Mapping):
            raise SkillRegistryError(
                f"Tool parameters must be a JSON Schema mapping, got {type(parameters).__name__}"
            )
        schema_copy = copy.deepcopy(dict(parameters))
        try:
            json.dumps(schema_copy, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise SkillRegistryError(f"Tool parameters must be JSON-serializable: {exc}") from exc
        # Verify schema structure itself is valid (ignore instance-level errors)
        if "type" in schema_copy and not isinstance(schema_copy["type"], (str, list)):
            raise SkillRegistryError("Tool parameters 'type' must be string or list")
        return schema_copy

    def register_tool(
        self,
        name: str,
        *,
        description: str = "",
        parameters: Optional[Mapping[str, Any]] = None,
        handler_code: str,
        interpreter: str = "python3",
        timeout_sec: float = 60.0,
    ) -> ManagedToolRecord:
        self._assert_safe_managed_root()
        slug = _validate_slug(name, "tool name")
        if interpreter not in _VALID_INTERPRETERS:
            raise SkillRegistryError(
                f"Unsupported interpreter {interpreter!r}; expected one of {sorted(_VALID_INTERPRETERS)}"
            )
        if not isinstance(handler_code, str) or not handler_code.strip():
            raise SkillRegistryError("handler_code must be a non-empty string")
        eff_timeout = _validate_timeout_sec(timeout_sec)

        schema_dict = self._validate_tool_schema(
            parameters if parameters is not None else {"type": "object", "properties": {}}
        )
        ext = ".py" if interpreter == "python3" else ".sh"
        handler_filename = f"handler{ext}"
        if interpreter == "python3":
            _validate_python_ast(handler_code, handler_filename)

        tool_dir = self._managed_root / "tools" / slug
        if tool_dir.exists():
            raise SkillRegistryError(
                f"Managed tool {slug!r} already exists; use edit_tool()"
            )

        ev_id: Optional[str] = None
        if self._evidence_store is not None:
            rec_ev = self._evidence_store.record_evidence(
                handler_code,
                authority="controlled-replay",
                confidence="observed",
                operation=f"register_tool:{slug}",
            )
            ev_id = rec_ev.evidence_id

        tool_meta = {
            "name": slug,
            "description": str(description),
            "parameters": schema_dict,
            "interpreter": interpreter,
            "handler": handler_filename,
            "timeout_sec": eff_timeout,
            "status": "ACTIVE",
            "evidence_id": ev_id,
            "updated_at": utc_now_iso(),
        }
        tool_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(tool_dir / handler_filename, handler_code)
        _atomic_write_text(
            tool_dir / "tool.json",
            json.dumps(tool_meta, indent=2, ensure_ascii=False, allow_nan=False),
        )
        self._discover_all()
        return self.get_managed_tool(slug)

    def edit_tool(
        self,
        name: str,
        *,
        description: Optional[str] = None,
        parameters: Optional[Mapping[str, Any]] = None,
        handler_code: Optional[str] = None,
        interpreter: Optional[str] = None,
        timeout_sec: Optional[float] = None,
    ) -> ManagedToolRecord:
        self._assert_safe_managed_root()
        existing = self.get_managed_tool(name)
        eff_interp = existing.interpreter if interpreter is None else interpreter
        if eff_interp not in _VALID_INTERPRETERS:
            raise SkillRegistryError(f"Unsupported interpreter {eff_interp!r}")
        eff_desc = existing.description if description is None else str(description)
        eff_params = (
            existing.parameters
            if parameters is None
            else self._validate_tool_schema(parameters)
        )
        eff_timeout = (
            existing.timeout_sec
            if timeout_sec is None
            else _validate_timeout_sec(timeout_sec)
        )

        eff_code = (
            existing.handler_path.read_text(encoding="utf-8")
            if handler_code is None
            else handler_code
        )
        if not isinstance(eff_code, str) or not eff_code.strip():
            raise SkillRegistryError("handler_code must be a non-empty string")
        ext = ".py" if eff_interp == "python3" else ".sh"
        handler_filename = f"handler{ext}"
        if eff_interp == "python3":
            _validate_python_ast(eff_code, handler_filename)

        revs_root = existing.tool_dir / ".revisions"
        existing_revs = _list_revision_dirs(revs_root)
        next_idx = (existing_revs[-1][0] + 1) if existing_revs else 1
        _copy_tool_payload(existing.tool_dir, revs_root / f"rev_{next_idx:04d}")

        ev_id = existing.evidence_id
        if self._evidence_store is not None:
            rec_ev = self._evidence_store.record_evidence(
                eff_code,
                authority="controlled-replay",
                confidence="observed",
                operation=f"edit_tool:{existing.name}",
            )
            ev_id = rec_ev.evidence_id

        tool_meta = {
            "name": existing.name,
            "description": eff_desc,
            "parameters": eff_params,
            "interpreter": eff_interp,
            "handler": handler_filename,
            "timeout_sec": eff_timeout,
            "status": "ACTIVE",
            "evidence_id": ev_id,
            "updated_at": utc_now_iso(),
        }
        if existing.handler_path.name != handler_filename and existing.handler_path.exists():
            existing.handler_path.unlink()
        tomb_file = existing.tool_dir / "TOMBSTONE"
        if tomb_file.exists():
            tomb_file.unlink()
        _atomic_write_text(existing.tool_dir / handler_filename, eff_code)
        _atomic_write_text(
            existing.tool_dir / "tool.json",
            json.dumps(tool_meta, indent=2, ensure_ascii=False, allow_nan=False),
        )
        self._discover_all()
        return self.get_managed_tool(existing.name)

    def register_or_update_tool(
        self,
        name: str,
        *,
        description: Optional[str] = None,
        parameters: Optional[Mapping[str, Any]] = None,
        handler_code: Optional[str] = None,
        interpreter: Optional[str] = None,
        timeout_sec: Optional[float] = None,
    ) -> ManagedToolRecord:
        if not isinstance(name, str) or not name.strip():
            raise SkillRegistryError("Tool name must be a non-empty string")
        clean_name = name.strip()
        if clean_name in self._tools:
            return self.edit_tool(
                clean_name,
                description=description,
                parameters=parameters,
                handler_code=handler_code,
                interpreter=interpreter,
                timeout_sec=timeout_sec,
            )
        if handler_code is None:
            raise SkillRegistryError("handler_code is required when registering a new tool")
        return self.register_tool(
            clean_name,
            description="" if description is None else description,
            parameters=parameters,
            handler_code=handler_code,
            interpreter="python3" if interpreter is None else interpreter,
            timeout_sec=60.0 if timeout_sec is None else timeout_sec,
        )

    def list_managed_tools(self, *, include_tombstoned: bool = True) -> list[ManagedToolRecord]:
        items = [self._tools[k] for k in sorted(self._tools)]
        if not include_tombstoned:
            items = [t for t in items if t.status != "TOMBSTONE"]
        return items

    def get_managed_tool(self, name: str) -> ManagedToolRecord:
        if not isinstance(name, str) or not name.strip():
            raise ToolNotFoundError("Tool name must be a non-empty string")
        rec = self._tools.get(name.strip())
        if rec is None:
            raise ToolNotFoundError(f"Unknown managed tool: {name!r}")
        return rec

    def execute_managed_tool(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        tool = self.get_managed_tool(name)
        if tool.status == "TOMBSTONE":
            raise TombstonedEntryError(
                f"Managed tool {tool.name!r} is tombstoned and cannot be executed"
            )
        args_dict = dict(arguments or {})
        schema_valid, schema_errors = validate_json_schema(args_dict, tool.parameters)
        verdict = self._gate_controller.evaluate_g2(
            tool_name=tool.name,
            arguments=args_dict,
            tool_spec=tool.to_tool_spec(),
            tool_registered=True,
            schema_valid=schema_valid,
            schema_errors=schema_errors,
        )
        if not verdict.passed:
            raise GateRejectedError("; ".join(verdict.reasons))

        args_json = json.dumps(args_dict, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        exe = sys.executable if tool.interpreter == "python3" else tool.interpreter
        eff_timeout = timeout if timeout is not None else tool.timeout_sec

        if hasattr(self._runner, "_execute_command_raw"):
            result, raw_stdout_bytes, raw_stderr_bytes = self._runner._execute_command_raw(
                [exe, str(tool.handler_path), args_json],
                timeout=eff_timeout,
                env={"CHIMERA_TOOL_ARGS": args_json},
                stdin_data=args_json,
                shell=False,
                tool_name=tool.name,
                record_evidence=True,
            )
        else:
            result = self._runner.execute_command(
                [exe, str(tool.handler_path), args_json],
                timeout=eff_timeout,
                env={"CHIMERA_TOOL_ARGS": args_json},
                stdin_data=args_json,
                shell=False,
                tool_name=tool.name,
                record_evidence=True,
            )
            raw_stdout_bytes = result.stdout.encode("utf-8") if result.stdout else b""
            raw_stderr_bytes = result.stderr.encode("utf-8") if result.stderr else b""

        self._record_command_evidence(
            result=result,
            raw_stdout_bytes=raw_stdout_bytes,
            raw_stderr_bytes=raw_stderr_bytes,
            authority="external-service",
            operation=tool.name,
            subject_path=str(tool.handler_path),
        )
        return result

    def tombstone_entry(
        self,
        kind: Literal["skill", "tool"],
        name_or_alias: str,
        reason: str = "",
    ) -> dict[str, Any]:
        self._assert_safe_managed_root()
        if kind == "skill":
            rec = self.get_skill(name_or_alias)
            if rec.source_tier != "managed":
                raise HostRootMutationError(
                    f"Cannot tombstone unmanaged {rec.source_tier!r} skill {rec.canonical_name!r}"
                )
            revs_root = rec.skill_dir / ".revisions"
            existing_revs = _list_revision_dirs(revs_root)
            next_idx = (existing_revs[-1][0] + 1) if existing_revs else 1
            _copy_skill_payload(rec.skill_dir, revs_root / f"rev_{next_idx:04d}")
            _atomic_write_text(
                rec.skill_dir / "TOMBSTONE",
                json.dumps(
                    {
                        "name": rec.canonical_name,
                        "reason": str(reason),
                        "tombstoned_at": utc_now_iso(),
                    },
                    indent=2,
                ),
            )
            self._discover_all()
            updated = self.get_skill(rec.canonical_name)
            return {
                "kind": "skill",
                "name": updated.canonical_name,
                "status": "tombstone",
                "tombstoned": True,
                "revision_count": updated.revision_count,
            }
        if kind == "tool":
            tool = self.get_managed_tool(name_or_alias)
            revs_root = tool.tool_dir / ".revisions"
            existing_revs = _list_revision_dirs(revs_root)
            next_idx = (existing_revs[-1][0] + 1) if existing_revs else 1
            _copy_tool_payload(tool.tool_dir, revs_root / f"rev_{next_idx:04d}")
            meta = json.loads((tool.tool_dir / "tool.json").read_text(encoding="utf-8"))
            meta["status"] = "TOMBSTONE"
            meta["tombstone_reason"] = str(reason)
            _atomic_write_text(
                tool.tool_dir / "tool.json",
                json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False),
            )
            _atomic_write_text(
                tool.tool_dir / "TOMBSTONE",
                json.dumps(
                    {"name": tool.name, "reason": str(reason), "tombstoned_at": utc_now_iso()},
                    indent=2,
                ),
            )
            self._discover_all()
            updated_tool = self.get_managed_tool(tool.name)
            return {
                "kind": "tool",
                "name": updated_tool.name,
                "status": "tombstone",
                "tombstoned": True,
                "revision_count": updated_tool.revision_count,
            }
        raise SkillRegistryError(f"Invalid kind {kind!r}; expected 'skill' or 'tool'")

    def rollback_entry(
        self, kind: Literal["skill", "tool"], name_or_alias: str
    ) -> dict[str, Any]:
        self._assert_safe_managed_root()
        if kind == "skill":
            rec = self.get_skill(name_or_alias)
            if rec.source_tier != "managed":
                raise RollbackUnavailableError(
                    f"Skill {rec.canonical_name!r} is unmanaged ({rec.source_tier}); no rollback available"
                )
            revs_root = rec.skill_dir / ".revisions"
            revs = _list_revision_dirs(revs_root)
            if not revs:
                raise RollbackUnavailableError(
                    f"Managed skill {rec.canonical_name!r} has no prior revisions to roll back to"
                )
            _, latest_rev = revs[-1]
            # Remove current active payload except .revisions, then restore snapshot
            for child in list(rec.skill_dir.iterdir()):
                if child.name == ".revisions":
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            _copy_skill_payload(latest_rev, rec.skill_dir)
            shutil.rmtree(latest_rev)
            self._discover_all()
            restored = self.get_skill(rec.canonical_name)
            return {
                "kind": "skill",
                "name": restored.canonical_name,
                "status": "active" if restored.status == "ACTIVE" else "tombstone",
                "rolled_back": True,
                "sha256_digest": restored.sha256_digest,
                "revision_count": restored.revision_count,
            }
        if kind == "tool":
            tool = self.get_managed_tool(name_or_alias)
            revs_root = tool.tool_dir / ".revisions"
            revs = _list_revision_dirs(revs_root)
            if not revs:
                raise RollbackUnavailableError(
                    f"Managed tool {tool.name!r} has no prior revisions to roll back to"
                )
            _, latest_rev = revs[-1]
            for child in list(tool.tool_dir.iterdir()):
                if child.name == ".revisions":
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            _copy_tool_payload(latest_rev, tool.tool_dir)
            shutil.rmtree(latest_rev)
            self._discover_all()
            restored_tool = self.get_managed_tool(tool.name)
            return {
                "kind": "tool",
                "name": restored_tool.name,
                "status": "active" if restored_tool.status == "ACTIVE" else "tombstone",
                "rolled_back": True,
                "sha256_digest": restored_tool.sha256_digest,
                "revision_count": restored_tool.revision_count,
            }
        raise SkillRegistryError(f"Invalid kind {kind!r}; expected 'skill' or 'tool'")

    def reload(
        self, *, frozen_prefix: Optional[FrozenPrefixBuilder] = None
    ) -> dict[str, Any]:
        self._assert_safe_managed_root()
        prefix_obj = frozen_prefix if frozen_prefix is not None else FrozenPrefixBuilder()
        sha_before = prefix_obj.sha256

        state_file = self._managed_root / "registry_state.json"
        prev_state: dict[str, dict[str, dict[str, str]]] = {"skills": {}, "tools": {}}
        if state_file.is_file():
            try:
                loaded = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    prev_state["skills"] = dict(loaded.get("skills") or {})
                    prev_state["tools"] = dict(loaded.get("tools") or {})
            except (OSError, ValueError):
                pass

        self._discover_all()

        curr_skills = {
            s.canonical_name: {"sha256": s.sha256_digest, "status": s.status}
            for s in self.list_skills(include_tombstoned=True)
            if s.source_tier == "managed"
        }
        curr_tools = {
            t.name: {"sha256": t.sha256_digest, "status": t.status}
            for t in self.list_managed_tools(include_tombstoned=True)
        }

        deltas: list[str] = []
        for sname, sinfo in sorted(curr_skills.items()):
            prev = prev_state["skills"].get(sname)
            if prev is None:
                deltas.append(f"skill:{sname}:created:{sinfo['sha256'][:12]}")
            elif prev.get("status") != sinfo["status"]:
                action = "tombstoned" if sinfo["status"] == "TOMBSTONE" else "restored"
                deltas.append(f"skill:{sname}:{action}:{sinfo['sha256'][:12]}")
            elif prev.get("sha256") != sinfo["sha256"]:
                deltas.append(f"skill:{sname}:updated:{sinfo['sha256'][:12]}")

        for tname, tinfo in sorted(curr_tools.items()):
            prev = prev_state["tools"].get(tname)
            if prev is None:
                deltas.append(f"tool:{tname}:created:{tinfo['sha256'][:12]}")
            elif prev.get("status") != tinfo["status"]:
                action = "tombstoned" if tinfo["status"] == "TOMBSTONE" else "restored"
                deltas.append(f"tool:{tname}:{action}:{tinfo['sha256'][:12]}")
            elif prev.get("sha256") != tinfo["sha256"]:
                deltas.append(f"tool:{tname}:updated:{tinfo['sha256'][:12]}")

        if self._managed_root.exists():
            _atomic_write_text(
                state_file,
                json.dumps(
                    {"skills": curr_skills, "tools": curr_tools},
                    indent=2,
                    sort_keys=True,
                ),
            )

        suffix_builder = DynamicSuffixBuilder()
        dynamic_suffix = suffix_builder.build(registry_deltas=deltas)
        sha_after = prefix_obj.sha256
        prefix_invariant = sha_before == sha_after

        return {
            "reloaded": True,
            "deltas": deltas,
            "dynamic_suffix": dynamic_suffix,
            "prefix_invariant": prefix_invariant,
            "prefix_sha256": sha_after,
            "total_unique_skills": len(self._skills),
            "managed_tools_count": len(self._tools),
        }
