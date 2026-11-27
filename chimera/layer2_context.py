"""Layer 2: Prompt Cache & Token-Budget Compaction Engine (Features F8, F9, F10, F11, Gate G1).

Implements SHA-256 byte-invariant FrozenPrefixBuilder and DynamicSuffixBuilder,
UTF-8 codepoint-safe 16KB proactive tool output truncation, a mathematically
reachable 4-stage token-deficit compaction ladder preserving 100% tool-call
referential integrity, L0-L2 tiered summary pyramids, and 100:1 subagent
reconnaissance output distillation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Union

from chimera.gates import QualityGateController
from chimera.schemas import parse_yaml_frontmatter
from chimera.types import (
    AUTHORITY_RANK,
    CONFIDENCE_RANK,
    EVIDENCE_ID_PATTERN,
    EVIDENCE_ID_RE,
    MAX_TOOL_RESULT_BYTES,
    OBLIGATION_ID_PATTERN,
    SHA256_HEX_RE,
    UNKNOWN_ID_PATTERN,
    VALID_GATE_IDS,
    GateVerdict,
    Message,
    ObligationRecord,
    ProvenanceLevel,
    Role,
    ToolSpec,
    _require_non_bool_int,
    _require_non_str_sequence,
    _safe_value_preview,
    mint_evidence_id,
)

__all__ = [
    "PromptCacheSegment",
    "PromptSection",
    "resolve_default_soul_path",
    "resolve_default_skill_roots",
    "resolve_default_rea_mcp_dir",
    "FrozenPrefixBuilder",
    "DynamicSuffixBuilder",
    "truncate_tool_output",
    "truncate_tool_output_dict",
    "estimate_text_tokens",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "verify_tool_referential_integrity",
    "CompactionResult",
    "TokenDeficitCompactor",
    "TieredSummaryPyramid",
    "build_summary_pyramid",
    "DistilledReconResult",
    "distill_recon_output",
    "distill_recon_text",
]

PromptCacheSegment = Literal["frozen_prefix", "dynamic_suffix"]
_UNSET: Any = object()


def resolve_default_soul_path() -> Path:
    """Resolve AGENTS.md / SOUL.md dynamically via env override, cwd, and HOME."""
    env_soul = os.environ.get("CHIMERA_SOUL_PATH", "").strip()
    if env_soul:
        return Path(env_soul).expanduser()
    home = Path.home()
    for candidate in (
        Path.cwd() / "AGENTS.md",
        home / "AGENTS.md",
        home / ".hermes" / "SOUL.md",
    ):
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return home / "AGENTS.md"


def resolve_default_skill_roots() -> tuple[Path, ...]:
    """Resolve skill search directories dynamically via CHIMERA_SKILL_ROOTS or HOME."""
    env_roots = os.environ.get("CHIMERA_SKILL_ROOTS", "").strip()
    if env_roots:
        parsed = [
            Path(entry.strip()).expanduser()
            for entry in env_roots.split(os.pathsep)
            if entry.strip()
        ]
        if parsed:
            return tuple(parsed)
    home = Path.home()
    return (
        home / ".agents" / "skills",
        home / ".hermes" / "skills",
        home / ".gemini" / "antigravity-cli" / "skills",
        home / ".gemini" / "config" / "skills",
        home / ".gemini" / "antigravity-cli" / "builtin" / "skills",
    )


def resolve_default_rea_mcp_dir() -> Path:
    """Resolve REA MCP schema directory dynamically via CHIMERA_REA_MCP_DIR or HOME."""
    env_dir = os.environ.get("CHIMERA_REA_MCP_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".gemini" / "antigravity-cli" / "mcp" / "rea"


DEFAULT_SOUL_PATH: Path = resolve_default_soul_path()
DEFAULT_SKILL_ROOTS: tuple[Path, ...] = resolve_default_skill_roots()
DEFAULT_REA_MCP_DIR: Path = resolve_default_rea_mcp_dir()

STANDALONE_REA_STATIC_TOOLS: tuple[str, ...] = (
    "inspect-binary-hardening",
    "inspect-elf-notes",
    "inspect-native-exports",
    "inspect-byte-entropy",
    "inspect-artifact",
    "analyze-javascript-application",
)

# Per-file mtime+size caches for <1ms warm prefix construction
_SKILL_FILE_CACHE: dict[tuple[str, int, int], tuple[dict[str, Any], str]] = {}
_REA_DIR_CACHE: dict[
    tuple[str, int, Optional[tuple[int, int]]], tuple[tuple[str, ...], str]
] = {}

_MAX_JSON_INT_BITS: int = 1024
_MAX_BOUND_INT_BITS: int = 4096
_MAX_TURN_INDEX: int = 10_000_000
_VALID_ROLE_VALUES: frozenset[str] = frozenset(r.value for r in Role)
_VALID_PROVENANCE_VALUES: frozenset[str] = frozenset(p.value for p in ProvenanceLevel)


def _require_bounded_non_bool_int(
    value: Any,
    field_name: str,
    *,
    max_bits: int = _MAX_BOUND_INT_BITS,
) -> int:
    """Validate non-bool int and reject >max_bits integers cleanly without 4300-digit crashes."""
    ival = _require_non_bool_int(value, field_name)
    if abs(ival).bit_length() > max_bits:
        raise ValueError(
            f"{field_name} exceeds {max_bits}-bit integer bound, got {_safe_value_preview(ival)}"
        )
    return ival


def _validate_json_safe(value: Any, field_name: str, _depth: int = 0) -> None:
    """Ensure nested JSON values contain no NaN/Infinity floats or >1024-bit integers."""
    if _depth > 64:
        raise ValueError(f"{field_name} exceeds maximum nesting depth (64)")
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        if abs(value).bit_length() > _MAX_JSON_INT_BITS:
            raise ValueError(
                f"{field_name} contains integer exceeding {_MAX_JSON_INT_BITS}-bit limit: {_safe_value_preview(value)}"
            )
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must not contain NaN or Infinity")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"{field_name} mapping keys must be str, got {type(k).__name__}"
                )
            _validate_json_safe(v, field_name, _depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_safe(item, field_name, _depth + 1)
        return
    raise TypeError(
        f"{field_name} contains non-JSON-serializable value of type {type(value).__name__}"
    )


def _prevalidate_mapping_message(data: Mapping[str, Any]) -> None:
    """Validate Mapping message fields BEFORE calling str(...) or Message.from_dict(...)."""
    raw_role = data.get("role")
    if raw_role is not None:
        if not isinstance(raw_role, (Role, str)):
            raise TypeError(
                f"Message role must be str or Role, got {type(raw_role).__name__}"
            )
        if isinstance(raw_role, str) and raw_role.strip().lower() not in _VALID_ROLE_VALUES:
            raise ValueError(f"Invalid Role: {_safe_value_preview(raw_role)}")

    raw_content = data.get("content")
    if raw_content is not None and not isinstance(raw_content, str):
        raise TypeError(
            f"Message content must be str or None, got {type(raw_content).__name__}"
        )

    raw_name = data.get("name")
    if raw_name is not None and not isinstance(raw_name, str):
        raise TypeError(
            f"Message name must be str or None, got {type(raw_name).__name__}"
        )

    raw_tc_id = data.get("tool_call_id")
    if raw_tc_id is not None and not isinstance(raw_tc_id, str):
        raise TypeError(
            f"Message tool_call_id must be str or None, got {type(raw_tc_id).__name__}"
        )

    raw_ev_id = data.get("evidence_id")
    if raw_ev_id is not None:
        if not isinstance(raw_ev_id, str):
            raise TypeError(
                f"Message evidence_id must be str or None, got {type(raw_ev_id).__name__}"
            )
        if not EVIDENCE_ID_RE.match(raw_ev_id):
            raise ValueError(
                f"Invalid evidence_id {_safe_value_preview(raw_ev_id)}; expected {EVIDENCE_ID_PATTERN}"
            )

    raw_prov = data.get("provenance")
    if raw_prov is not None:
        if not isinstance(raw_prov, (ProvenanceLevel, str)):
            raise TypeError(
                f"Message provenance must be str or ProvenanceLevel, got {type(raw_prov).__name__}"
            )
        if (
            isinstance(raw_prov, str)
            and raw_prov.strip().lower() not in _VALID_PROVENANCE_VALUES
        ):
            raise ValueError(
                f"Invalid ProvenanceLevel: {_safe_value_preview(raw_prov)}"
            )

    raw_tcs = data.get("tool_calls")
    if raw_tcs is not None:
        tcs_seq = _require_non_str_sequence(raw_tcs, "Message.tool_calls")
        for tc in tcs_seq:
            if not isinstance(tc, Mapping):
                raise ValueError(
                    f"Message.tool_calls entries must be mappings, got {type(tc).__name__}"
                )
            _validate_json_safe(tc, "Message.tool_calls")

    raw_meta = data.get("metadata")
    if raw_meta is not None:
        if not isinstance(raw_meta, Mapping):
            raise ValueError(
                f"Message.metadata must be a mapping, got {type(raw_meta).__name__}"
            )
        _validate_json_safe(raw_meta, "Message.metadata")


def _normalize_utf8_str(text: str) -> str:
    """Normalize lone UTF-16 surrogates to U+FFFD so UTF-8 encoding never raises."""
    if type(text) is not str:
        text = str.__str__(text)
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", errors="replace").decode("utf-8")


def _normalize_json_surrogates(value: Any) -> Any:
    """Recursively normalize any lone UTF-16 surrogates inside nested JSON structures."""
    if isinstance(value, str):
        return _normalize_utf8_str(value)
    if isinstance(value, list):
        return [_normalize_json_surrogates(x) for x in value]
    if isinstance(value, tuple):
        return [_normalize_json_surrogates(x) for x in value]
    if isinstance(value, Mapping):
        return {
            _normalize_utf8_str(k) if isinstance(k, str) else k: _normalize_json_surrogates(v)
            for k, v in value.items()
        }
    return value


def _coerce_message_strict(
    msg: Union[Message, Mapping[str, Any]], *, copy_message: bool = False
) -> Message:
    """Safely validate and coerce a Message or Mapping without huge-int or surrogate crashes."""
    if isinstance(msg, Message):
        if not isinstance(msg.content, str):
            raise TypeError(
                f"Message content must be str, got {type(msg.content).__name__}"
            )
        if msg.name is not None and not isinstance(msg.name, str):
            raise TypeError(
                f"Message name must be str or None, got {type(msg.name).__name__}"
            )
        if msg.tool_call_id is not None and not isinstance(msg.tool_call_id, str):
            raise TypeError(
                f"Message tool_call_id must be str or None, got {type(msg.tool_call_id).__name__}"
            )
        if msg.tool_calls:
            _validate_json_safe(msg.tool_calls, "Message.tool_calls")
        if msg.metadata:
            _validate_json_safe(msg.metadata, "Message.metadata")
        norm_content = _normalize_utf8_str(msg.content)
        norm_name = _normalize_utf8_str(msg.name) if msg.name is not None else None
        norm_tc_id = (
            _normalize_utf8_str(msg.tool_call_id)
            if msg.tool_call_id is not None
            else None
        )
        norm_tcs = (
            _normalize_json_surrogates(msg.tool_calls)
            if msg.tool_calls
            else msg.tool_calls
        )
        norm_meta = (
            _normalize_json_surrogates(msg.metadata)
            if msg.metadata
            else msg.metadata
        )
        changed = (
            norm_content != msg.content
            or norm_name != msg.name
            or norm_tc_id != msg.tool_call_id
            or norm_tcs != msg.tool_calls
            or norm_meta != msg.metadata
        )
        if copy_message or changed:
            cloned = copy.deepcopy(msg)
            cloned.content = norm_content
            cloned.name = norm_name
            cloned.tool_call_id = norm_tc_id
            if cloned.tool_calls:
                cloned.tool_calls = norm_tcs
            if cloned.metadata:
                cloned.metadata = norm_meta
            return cloned
        return msg
    if isinstance(msg, Mapping):
        _prevalidate_mapping_message(msg)
        built = Message.from_dict(msg)
        built.content = _normalize_utf8_str(built.content)
        if built.name is not None:
            built.name = _normalize_utf8_str(built.name)
        if built.tool_call_id is not None:
            built.tool_call_id = _normalize_utf8_str(built.tool_call_id)
        if built.tool_calls:
            built.tool_calls = _normalize_json_surrogates(built.tool_calls)
        if built.metadata:
            built.metadata = _normalize_json_surrogates(built.metadata)
        return built
    raise TypeError(f"msg must be Message or Mapping, got {type(msg).__name__}")


_CANONICAL_ID_TOKEN_RE: re.Pattern[str] = re.compile(
    r"\b(?:ev_[a-f0-9]{64}|unk_[a-f0-9]{64}|obl_[a-f0-9]{8,64})\b"
)
_HIGH_SIGNAL_RE: re.Pattern[str] = re.compile(
    r"\b(?:Traceback|Error|Exception|CRITICAL|FATAL|FAIL(?:ED)?|CVE-\d{4}-\d+|"
    r"RELRO|PIE|NX|canary|SHA-256|sha256|VERIFIED|UNKNOWN|TAINT_QUARANTINE_BLOCK)\b",
    re.IGNORECASE,
)
_PATH_LINE_RE: re.Pattern[str] = re.compile(
    r"(?:/[A-Za-z0-9._-]+){2,}(?::\d+)?|\b[A-Za-z0-9_.-]+\.(?:py|js|ts|rs|c|h|elf|so|json|md)(?::\d+)?"
)
_SYMBOL_SIGNAL_RE: re.Pattern[str] = re.compile(
    r"\b(?:def\s+\w+|class\s+\w+|export(?:ed|s)?|entry_point|section|symbol|status|passed|coverage)\b",
    re.IGNORECASE,
)
_NOISE_LINE_RE: re.Pattern[str] = re.compile(
    r"\A\s*(?:[=\-*#~_]{4,}|\[\s*(?:INFO|DEBUG|TRACE)\s*\][\s.]*|\d+%\s*\|.*)\s*\Z",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PromptSection:
    """Immutable prompt section annotated with KV-cache segment residency."""

    name: str
    content: str
    source: str
    cache_segment: PromptCacheSegment

    def __post_init__(self) -> None:
        if isinstance(self.name, str):
            norm_name = _normalize_utf8_str(self.name)
            if norm_name != self.name or type(self.name) is not str:
                object.__setattr__(self, "name", norm_name)
        if isinstance(self.content, str):
            norm_content = _normalize_utf8_str(self.content)
            if norm_content != self.content or type(self.content) is not str:
                object.__setattr__(self, "content", norm_content)
        if isinstance(self.source, str):
            norm_source = _normalize_utf8_str(self.source)
            if norm_source != self.source or type(self.source) is not str:
                object.__setattr__(self, "source", norm_source)


def _load_cached_skill_md(skill_md: Path) -> tuple[dict[str, Any], str]:
    try:
        st = skill_md.stat()
    except OSError:
        return {}, ""
    key = (str(skill_md), st.st_mtime_ns, st.st_size)
    cached = _SKILL_FILE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        raw = skill_md.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        try:
            raw = skill_md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {}, ""
    except OSError:
        return {}, ""
    try:
        fm, body = parse_yaml_frontmatter(raw)
        if not isinstance(fm, dict):
            fm = {}
        else:
            fm = _normalize_json_surrogates(fm)
        result: tuple[dict[str, Any], str] = (
            fm,
            _normalize_utf8_str(str(body)).strip(),
        )
    except (ValueError, TypeError, OSError, UnicodeDecodeError):
        result = ({}, _normalize_utf8_str(raw).strip())
    if len(_SKILL_FILE_CACHE) > 256:
        _SKILL_FILE_CACHE.clear()
    _SKILL_FILE_CACHE[key] = result
    return result


def _load_cached_rea_dir(rea_dir: Path) -> tuple[tuple[str, ...], str]:
    try:
        if not rea_dir.is_dir():
            return (), ""
        st = rea_dir.stat()
    except OSError:
        return (), ""

    inst_path = rea_dir / "instructions.md"
    inst_sig: Optional[tuple[int, int]] = None
    try:
        inst_st = inst_path.stat()
        inst_sig = (inst_st.st_mtime_ns, inst_st.st_size)
    except OSError:
        inst_sig = None

    key = (str(rea_dir), st.st_mtime_ns, inst_sig)
    cached = _REA_DIR_CACHE.get(key)
    if cached is not None:
        return cached

    names: list[str] = []
    instructions_text = ""
    try:
        with os.scandir(rea_dir) as it:
            for entry in it:
                try:
                    if not entry.is_file():
                        continue
                except OSError:
                    continue
                ename = entry.name
                if ename.endswith(".json"):
                    norm_rname = _normalize_utf8_str(ename[:-5]).strip()
                    if norm_rname:
                        names.append(norm_rname)
                elif ename == "instructions.md":
                    try:
                        instructions_text = _normalize_utf8_str(
                            Path(entry.path).read_text(encoding="utf-8", errors="replace")
                        ).strip()
                    except OSError:
                        instructions_text = ""
    except (OSError, UnicodeError):
        return (), ""
    sorted_names = tuple(sorted(set(names)))
    result = (sorted_names, instructions_text)
    if len(_REA_DIR_CACHE) > 16:
        _REA_DIR_CACHE.clear()
    _REA_DIR_CACHE[key] = result
    return result


class FrozenPrefixBuilder:
    """Builds and guards the SHA-256 byte-invariant static system prompt prefix (F8, Gate G1)."""

    def __init__(
        self,
        *,
        soul_path: Optional[Union[Path, str]] = _UNSET,
        skill_roots: Optional[Sequence[Union[Path, str]]] = None,
        rea_mcp_dir: Optional[Union[Path, str]] = _UNSET,
        extra_tools: Optional[Sequence[Union[ToolSpec, Mapping[str, Any], str]]] = None,
        agent_role: str = "Chimera Autonomous AI Harness",
    ) -> None:
        if soul_path is _UNSET:
            soul_path = resolve_default_soul_path()
        if rea_mcp_dir is _UNSET:
            rea_mcp_dir = resolve_default_rea_mcp_dir()
        if not isinstance(agent_role, str):
            raise ValueError("agent_role must be a non-empty string")
        norm_role = _normalize_utf8_str(agent_role).strip()
        if not norm_role:
            raise ValueError("agent_role must be a non-empty string")
        self._agent_role = norm_role

        if soul_path is not None and (
            isinstance(soul_path, bool) or not isinstance(soul_path, (str, os.PathLike))
        ):
            raise TypeError(
                f"soul_path must be str, PathLike, or None, got {type(soul_path).__name__}"
            )
        if rea_mcp_dir is not None and (
            isinstance(rea_mcp_dir, bool)
            or not isinstance(rea_mcp_dir, (str, os.PathLike))
        ):
            raise TypeError(
                f"rea_mcp_dir must be str, PathLike, or None, got {type(rea_mcp_dir).__name__}"
            )

        resolved_roots: list[Path] = []
        if skill_roots is None:
            resolved_roots = list(resolve_default_skill_roots())
        else:
            raw_roots = _require_non_str_sequence(skill_roots, "skill_roots")
            for r in raw_roots:
                if isinstance(r, bool) or not isinstance(r, (str, os.PathLike)):
                    raise TypeError(
                        f"skill_roots entries must be str or PathLike, got {type(r).__name__}"
                    )
                resolved_roots.append(Path(r))

        extra_tool_entries: list[str] = []
        if extra_tools is not None:
            raw_extra = _require_non_str_sequence(extra_tools, "extra_tools")
            for item in raw_extra:
                if isinstance(item, ToolSpec):
                    t_entry = _normalize_utf8_str(
                        f"{_normalize_utf8_str(item.name)}: {_normalize_utf8_str(item.description)}"
                    ).strip(": ")
                    if t_entry:
                        extra_tool_entries.append(t_entry)
                elif isinstance(item, Mapping):
                    raw_tname = item.get("name", "")
                    raw_tdesc = item.get("description", "")
                    if not isinstance(raw_tname, str) or (
                        raw_tdesc is not None and not isinstance(raw_tdesc, str)
                    ):
                        raise TypeError("extra_tools mapping name/description must be strings")
                    tname = _normalize_utf8_str(raw_tname).strip()
                    tdesc = _normalize_utf8_str(raw_tdesc or "").strip()
                    if tname:
                        extra_tool_entries.append(f"{tname}: {tdesc}".strip(": "))
                elif isinstance(item, str):
                    norm_item = _normalize_utf8_str(item).strip()
                    if norm_item:
                        extra_tool_entries.append(norm_item)
                    else:
                        raise ValueError(
                            f"Invalid extra_tools entry: {_safe_value_preview(item)}"
                        )
                else:
                    raise ValueError(
                        f"Invalid extra_tools entry: {_safe_value_preview(item)}"
                    )
        extra_tool_entries.sort()

        # 1. Soul & Always-On Directives
        soul_text = ""
        soul_source = "builtin_soul"
        if soul_path is not None:
            sp = Path(soul_path)
            try:
                is_soul_file = sp.is_file()
            except (OSError, UnicodeError):
                is_soul_file = False
            if is_soul_file:
                try:
                    soul_text = _normalize_utf8_str(
                        sp.read_text(encoding="utf-8", errors="replace")
                    ).strip()
                    soul_source = _normalize_utf8_str(str(sp))
                except (OSError, UnicodeError):
                    soul_text = ""
        if not soul_text:
            soul_text = (
                f"# {self._agent_role}\n"
                "Direct technical execution, zero sycophantic filler, verified ground truth."
            )

        # Scan & deduplicate skills across roots in priority order, then sort deterministically
        dedup_skills: dict[str, dict[str, Any]] = {}
        for root in resolved_roots:
            try:
                if not root.is_dir():
                    continue
                entries = sorted(
                    root.iterdir(), key=lambda p: _normalize_utf8_str(p.name)
                )
            except (OSError, UnicodeError):
                continue
            for entry in entries:
                skill_md = entry / "SKILL.md"
                try:
                    if not (entry.is_dir() and skill_md.is_file()):
                        continue
                except (OSError, UnicodeError):
                    continue
                fm, body = _load_cached_skill_md(skill_md)
                raw_fm_name = fm.get("name")
                norm_dir_name = _normalize_utf8_str(entry.name).strip()
                norm_fm_name = (
                    _normalize_utf8_str(raw_fm_name).strip()
                    if isinstance(raw_fm_name, str)
                    else ""
                )
                canonical_name = norm_fm_name if norm_fm_name else norm_dir_name
                if not canonical_name or canonical_name in dedup_skills:
                    continue
                raw_fm_desc = fm.get("description")
                desc = (
                    " ".join(_normalize_utf8_str(raw_fm_desc).split())
                    if isinstance(raw_fm_desc, str)
                    else ""
                )
                always_on = bool(fm.get("always_on") is True)
                dedup_skills[canonical_name] = {
                    "name": canonical_name,
                    "dir_name": norm_dir_name or canonical_name,
                    "description": desc,
                    "always_on": always_on,
                    "body": _normalize_utf8_str(body) if always_on else "",
                    "source": _normalize_utf8_str(str(skill_md)),
                }

        sorted_skill_names = tuple(sorted(dedup_skills.keys()))
        always_on_blocks: list[str] = []
        skill_xml_lines: list[str] = []
        for sname in sorted_skill_names:
            info = dedup_skills[sname]
            if info["always_on"] and info["body"]:
                always_on_blocks.append(
                    f"<always_on_skill name=\"{sname}\">\n{info['body']}\n</always_on_skill>"
                )
            alias_attr = (
                f' alias="{info["dir_name"]}"'
                if info["dir_name"] != sname
                else ""
            )
            ao_attr = ' always_on="true"' if info["always_on"] else ""
            skill_xml_lines.append(
                f'  <skill name="{sname}"{alias_attr}{ao_attr}>{info["description"]}</skill>'
            )

        soul_section_body = f"<chimera_soul role=\"{self._agent_role}\">\n{soul_text}\n</chimera_soul>"
        if always_on_blocks:
            soul_section_body += "\n\n" + "\n\n".join(always_on_blocks)

        sec_soul = PromptSection(
            name="soul_and_directives",
            content=soul_section_body,
            source=soul_source,
            cache_segment="frozen_prefix",
        )

        # 2. Compact Sorted Skill & Tool/MCP Catalog
        rea_names: tuple[str, ...] = ()
        rea_instructions = ""
        rea_source = "none"
        if rea_mcp_dir is not None:
            rdir = Path(rea_mcp_dir)
            raw_rea_names, raw_rea_inst = _load_cached_rea_dir(rdir)
            rea_names = tuple(
                sorted({_normalize_utf8_str(n) for n in raw_rea_names if n})
            )
            rea_instructions = _normalize_utf8_str(raw_rea_inst)
            if rea_names:
                rea_source = _normalize_utf8_str(str(rdir))

        catalog_lines: list[str] = [
            "<chimera_catalog>",
            f'  <skills count="{len(sorted_skill_names)}">',
            *skill_xml_lines,
            "  </skills>",
            "  <hermes_tool_grammar>",
            "    Invoke tools directly in the active turn whenever inspection, execution, or verification is required; never emit bare action promises without tool calls.",
            "  </hermes_tool_grammar>",
            f'  <rea_standalone_static count="{len(STANDALONE_REA_STATIC_TOOLS)}">'
            + ", ".join(STANDALONE_REA_STATIC_TOOLS)
            + "</rea_standalone_static>",
            f'  <rea_mcp_tools count="{len(rea_names)}">'
            + ", ".join(rea_names)
            + "</rea_mcp_tools>",
        ]
        if extra_tool_entries:
            catalog_lines.append(
                f'  <extra_tools count="{len(extra_tool_entries)}">'
                + " | ".join(extra_tool_entries)
                + "</extra_tools>"
            )
        if rea_instructions:
            catalog_lines.append(
                f"  <rea_mcp_instructions>{rea_instructions}</rea_mcp_instructions>"
            )
        catalog_lines.append("</chimera_catalog>")

        sec_catalog = PromptSection(
            name="skill_and_tool_catalog",
            content="\n".join(catalog_lines),
            source=rea_source,
            cache_segment="frozen_prefix",
        )

        # 3. REA Verification & Sequential Quality Gate Contracts
        authorities_ordered = ", ".join(
            f"{k}:{v}" for k, v in AUTHORITY_RANK.items()
        )
        confidences_ordered = ", ".join(
            f"{k}:{v}" for k, v in CONFIDENCE_RANK.items()
        )
        contracts_content = "\n".join(
            [
                "<chimera_verification_contracts>",
                f"  <evidence_id_pattern>{EVIDENCE_ID_PATTERN}</evidence_id_pattern>",
                f"  <obligation_id_pattern>{OBLIGATION_ID_PATTERN}</obligation_id_pattern>",
                f"  <unknown_id_pattern>{UNKNOWN_ID_PATTERN}</unknown_id_pattern>",
                f"  <authority_hierarchy>{authorities_ordered}</authority_hierarchy>",
                f"  <confidence_hierarchy>{confidences_ordered}</confidence_hierarchy>",
                f"  <proactive_tool_ceiling_bytes>{MAX_TOOL_RESULT_BYTES}</proactive_tool_ceiling_bytes>",
                "  <retained_evidence_paging>view_offset >= 0, 1 <= view_limit <= 500</retained_evidence_paging>",
                "  <taint_quarantine>untrusted_tainted tool/external outputs blocked from memory.db unless user-confirmed or REA-promoted</taint_quarantine>",
                f"  <quality_gates>{', '.join(VALID_GATE_IDS)}</quality_gates>",
                "</chimera_verification_contracts>",
            ]
        )

        sec_contracts = PromptSection(
            name="rea_and_gate_contracts",
            content=contracts_content,
            source="ARCHITECTURE_DESIGN.md",
            cache_segment="frozen_prefix",
        )

        self._sections: tuple[PromptSection, ...] = (
            sec_soul,
            sec_catalog,
            sec_contracts,
        )
        self._skill_names: tuple[str, ...] = sorted_skill_names
        self._rea_tool_names: tuple[str, ...] = rea_names
        self._content: str = _normalize_utf8_str(
            "\n\n".join(sec.content for sec in self._sections)
        )
        self._sha256: str = hashlib.sha256(self._content.encode("utf-8")).hexdigest()

    @property
    def content(self) -> str:
        return self._content

    @property
    def sha256(self) -> str:
        return self._sha256

    @property
    def sections(self) -> tuple[PromptSection, ...]:
        return self._sections

    @property
    def skill_names(self) -> tuple[str, ...]:
        return self._skill_names

    @property
    def rea_tool_names(self) -> tuple[str, ...]:
        return self._rea_tool_names

    @property
    def skill_count(self) -> int:
        return len(self._skill_names)

    @property
    def rea_tool_count(self) -> int:
        return len(self._rea_tool_names)

    def verify_or_restore(
        self,
        candidate_prefix: Any,
        *,
        gate_controller: Optional[QualityGateController] = None,
    ) -> tuple[bool, str, bool]:
        """Verify candidate_prefix SHA-256 invariance or restore canonical frozen_prefix."""
        ctrl = gate_controller if gate_controller is not None else QualityGateController()
        if isinstance(candidate_prefix, str):
            raw_cand = (
                str.__str__(candidate_prefix)
                if type(candidate_prefix) is not str
                else candidate_prefix
            )
            cand_sha = hashlib.sha256(
                raw_cand.encode("utf-8", errors="surrogatepass")
            ).hexdigest()
            matched = (cand_sha == self._sha256) and (raw_cand == self._content)
            ctrl.evaluate_g1(
                expected_prefix_sha256=self._sha256,
                current_prefix_sha256=cand_sha,
                frozen_prefix=_normalize_utf8_str(raw_cand),
            )
        else:
            matched = False
            ctrl.evaluate_g1(
                expected_prefix_sha256=self._sha256,
                frozen_prefix=candidate_prefix,
            )

        restored = not matched
        return matched, self._content, restored

    def inspect_and_verify(
        self,
        mutate_probe: Optional[str] = None,
        *,
        gate_controller: Optional[QualityGateController] = None,
    ) -> dict[str, Any]:
        """Inspect static prefix metadata and optionally test mutation detection & restoration."""
        ctrl = gate_controller if gate_controller is not None else QualityGateController()
        if mutate_probe is None:
            candidate = self._content
        elif isinstance(mutate_probe, str):
            raw_probe = (
                str.__str__(mutate_probe)
                if type(mutate_probe) is not str
                else mutate_probe
            )
            candidate = (
                f"{self._content}\n{raw_probe}" if raw_probe else f"{self._content} "
            )
        else:
            raise TypeError(
                f"mutate_probe must be str or None, got {type(mutate_probe).__name__}"
            )

        matched, canonical, restored = self.verify_or_restore(
            candidate, gate_controller=ctrl
        )
        initial_verdict = ctrl.latest_verdicts.get("G1")
        if restored:
            post_verdict = ctrl.evaluate_g1(
                expected_prefix_sha256=self._sha256,
                current_prefix_sha256=self._sha256,
                frozen_prefix=canonical,
            )
        else:
            post_verdict = (
                initial_verdict
                if initial_verdict is not None
                else ctrl.evaluate_g1(
                    expected_prefix_sha256=self._sha256,
                    current_prefix_sha256=self._sha256,
                    frozen_prefix=canonical,
                )
            )

        return {
            "prefix_sha256": self._sha256,
            "matched": matched,
            "restored": restored,
            "prefix_bytes": len(self._content.encode("utf-8")),
            "skill_count": len(self._skill_names),
            "rea_tool_count": len(self._rea_tool_names),
            "initial_gate_g1": (
                initial_verdict.to_dict() if initial_verdict is not None else None
            ),
            "gate_g1": post_verdict.to_dict(),
        }


class DynamicSuffixBuilder:
    """Builds per-turn mutable context suffix strictly isolated from frozen_prefix (F8)."""

    def sections(
        self,
        *,
        hof_framing: Optional[str] = None,
        working_directory: Optional[Union[str, Path]] = None,
        turn_index: int = 0,
        autotune_params: Optional[Mapping[str, Any]] = None,
        registry_deltas: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        obligations_summary: Optional[
            Union[Sequence[Union[Mapping[str, Any], ObligationRecord]], str]
        ] = None,
        memory_pyramid: Optional[Mapping[str, str]] = None,
        diagnostics: Optional[Union[Sequence[str], str]] = None,
        extra_notes: Optional[str] = None,
    ) -> list[PromptSection]:
        valid_turn = _require_non_bool_int(turn_index, "turn_index")
        if valid_turn < 0 or valid_turn > _MAX_TURN_INDEX:
            raise ValueError(
                f"turn_index must be in [0, {_MAX_TURN_INDEX}], got {_safe_value_preview(valid_turn)}"
            )

        built: list[PromptSection] = []
        state_attrs = [f'turn="{valid_turn}"']
        if working_directory is not None:
            if isinstance(working_directory, bool) or not isinstance(
                working_directory, (str, os.PathLike)
            ):
                raise TypeError(
                    f"working_directory must be str, PathLike, or None, got {type(working_directory).__name__}"
                )
            cwd_str = os.fspath(working_directory)
            if not isinstance(cwd_str, str):
                raise TypeError("working_directory PathLike must resolve to str")
            cwd_norm = _normalize_utf8_str(cwd_str)
            if "\x00" in cwd_norm:
                raise ValueError("working_directory must not contain NUL bytes")
            cwd_safe = cwd_norm.replace('"', "&quot;")
            state_attrs.append(f'cwd="{cwd_safe}"')
        built.append(
            PromptSection(
                name="turn_state",
                content=f"<dynamic_turn_state {' '.join(state_attrs)} />",
                source="layer2_dynamic",
                cache_segment="dynamic_suffix",
            )
        )

        if hof_framing is not None:
            if not isinstance(hof_framing, str):
                raise TypeError("hof_framing must be str or None")
            hof_norm = _normalize_utf8_str(hof_framing).strip()
            if hof_norm:
                built.append(
                    PromptSection(
                        name="boundary_framing",
                        content=hof_norm,
                        source="layer1_ingress",
                        cache_segment="dynamic_suffix",
                    )
                )

        if autotune_params is not None:
            if not isinstance(autotune_params, Mapping):
                raise ValueError("autotune_params must be a mapping")
            _validate_json_safe(autotune_params, "autotune_params")
            serialized_at = json.dumps(
                _normalize_json_surrogates(dict(autotune_params)),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            built.append(
                PromptSection(
                    name="autotune_profile",
                    content=f"<autotune_profile>{serialized_at}</autotune_profile>",
                    source="layer1_autotune",
                    cache_segment="dynamic_suffix",
                )
            )

        if registry_deltas is not None:
            deltas_seq = _require_non_str_sequence(registry_deltas, "registry_deltas")
            if deltas_seq:
                delta_lines: list[str] = []
                for item in deltas_seq:
                    if isinstance(item, str):
                        delta_lines.append(_normalize_utf8_str(item))
                    elif isinstance(item, Mapping):
                        _validate_json_safe(item, "registry_deltas")
                        delta_lines.append(
                            json.dumps(
                                _normalize_json_surrogates(dict(item)),
                                sort_keys=True,
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                        )
                    else:
                        raise TypeError(
                            f"registry_deltas items must be str or Mapping, got {type(item).__name__}"
                        )
                built.append(
                    PromptSection(
                        name="registry_deltas",
                        content="<registry_update>\n"
                        + "\n".join(delta_lines)
                        + "\n</registry_update>",
                        source="skills_registry",
                        cache_segment="dynamic_suffix",
                    )
                )

        if obligations_summary is not None:
            if isinstance(obligations_summary, str):
                obl_text = _normalize_utf8_str(obligations_summary).strip()
            else:
                obl_seq = _require_non_str_sequence(
                    obligations_summary, "obligations_summary"
                )
                obl_lines: list[str] = []
                for entry in obl_seq:
                    if isinstance(entry, ObligationRecord):
                        obl_lines.append(
                            _normalize_utf8_str(
                                f"{entry.obligation_id}:{entry.status}:{entry.boundary}"
                            )
                        )
                    elif isinstance(entry, Mapping):
                        raw_oid = entry.get("obligation_id")
                        if raw_oid is None:
                            raw_oid = entry.get("id")
                        raw_status = entry.get("status")
                        raw_boundary = entry.get("boundary")
                        for fld_val, fld_name in (
                            (raw_oid, "obligation_id"),
                            (raw_status, "status"),
                            (raw_boundary, "boundary"),
                        ):
                            if fld_val is not None and not isinstance(fld_val, str):
                                raise TypeError(
                                    f"obligations_summary {fld_name} must be str or None, got {type(fld_val).__name__}"
                                )
                        oid = _normalize_utf8_str(raw_oid) if raw_oid else "?"
                        st_s = (
                            _normalize_utf8_str(raw_status)
                            if raw_status is not None
                            else "?"
                        )
                        bd_s = (
                            _normalize_utf8_str(raw_boundary)
                            if raw_boundary is not None
                            else "?"
                        )
                        obl_lines.append(f"{oid}:{st_s}:{bd_s}")
                    else:
                        raise ValueError("Invalid entry in obligations_summary")
                obl_text = "\n".join(obl_lines)
            if obl_text:
                built.append(
                    PromptSection(
                        name="obligations_summary",
                        content=f"<active_obligations>\n{obl_text}\n</active_obligations>",
                        source="layer4_verification",
                        cache_segment="dynamic_suffix",
                    )
                )

        if memory_pyramid is not None:
            if not isinstance(memory_pyramid, Mapping):
                raise ValueError("memory_pyramid must be a mapping")
            raw_l2 = memory_pyramid.get("L2", "")
            raw_l1 = memory_pyramid.get("L1", "")
            if (raw_l2 is not None and not isinstance(raw_l2, str)) or (
                raw_l1 is not None and not isinstance(raw_l1, str)
            ):
                raise TypeError("memory_pyramid L1 and L2 values must be strings")
            l2 = _normalize_utf8_str(raw_l2 or "").strip()
            l1 = _normalize_utf8_str(raw_l1 or "").strip()
            if l2 or l1:
                built.append(
                    PromptSection(
                        name="memory_pyramid",
                        content=f"<memory_pyramid>\nL2: {l2}\nL1: {l1}\n</memory_pyramid>",
                        source="layer2_pyramid",
                        cache_segment="dynamic_suffix",
                    )
                )

        if diagnostics is not None:
            if isinstance(diagnostics, str):
                diag_text = _normalize_utf8_str(diagnostics).strip()
            else:
                diag_seq = _require_non_str_sequence(diagnostics, "diagnostics")
                diag_items: list[str] = []
                for x in diag_seq:
                    if not isinstance(x, str):
                        raise TypeError(
                            f"diagnostics items must be str, got {type(x).__name__}"
                        )
                    nx = _normalize_utf8_str(x)
                    if nx.strip():
                        diag_items.append(nx)
                diag_text = "\n".join(diag_items)
            if diag_text:
                built.append(
                    PromptSection(
                        name="diagnostics",
                        content=f"<diagnostics>\n{diag_text}\n</diagnostics>",
                        source="layer7_resilience",
                        cache_segment="dynamic_suffix",
                    )
                )

        if extra_notes is not None:
            if not isinstance(extra_notes, str):
                raise TypeError("extra_notes must be str or None")
            notes_norm = _normalize_utf8_str(extra_notes).strip()
            if notes_norm:
                built.append(
                    PromptSection(
                        name="extra_notes",
                        content=f"<notes>{notes_norm}</notes>",
                        source="runtime",
                        cache_segment="dynamic_suffix",
                    )
                )

        return built

    def build(self, **kwargs: Any) -> str:
        """Render all active dynamic suffix sections into a single string."""
        secs = self.sections(**kwargs)
        return "\n".join(sec.content for sec in secs)

    def assemble_system_prompt(
        self, frozen_prefix: FrozenPrefixBuilder, **kwargs: Any
    ) -> tuple[str, str, str]:
        """Combine frozen_prefix and dynamic_suffix without mutating frozen_prefix."""
        if not isinstance(frozen_prefix, FrozenPrefixBuilder):
            raise TypeError("frozen_prefix must be a FrozenPrefixBuilder instance")
        sha_before = frozen_prefix.sha256
        suffix = self.build(**kwargs)
        if frozen_prefix.sha256 != sha_before or not SHA256_HEX_RE.match(
            frozen_prefix.sha256
        ):
            raise RuntimeError("frozen_prefix invariance violated during assembly")
        combined = (
            f"{frozen_prefix.content}\n\n{suffix}"
            if suffix
            else frozen_prefix.content
        )
        return frozen_prefix.content, suffix, combined


def _utf8_safe_head(utf8_bytes: bytes, max_head_bytes: int) -> str:
    """Slice up to max_head_bytes from start of valid UTF-8 bytes without splitting codepoints."""
    if max_head_bytes <= 0 or not utf8_bytes:
        return ""
    if len(utf8_bytes) <= max_head_bytes:
        return utf8_bytes.decode("utf-8")
    end = max_head_bytes
    while end > 0 and (utf8_bytes[end] & 0xC0) == 0x80:
        end -= 1
    return utf8_bytes[:end].decode("utf-8")


def _utf8_safe_tail(utf8_bytes: bytes, max_tail_bytes: int) -> str:
    """Slice up to max_tail_bytes from end of valid UTF-8 bytes without splitting codepoints."""
    if max_tail_bytes <= 0 or not utf8_bytes:
        return ""
    if len(utf8_bytes) <= max_tail_bytes:
        return utf8_bytes.decode("utf-8")
    start = len(utf8_bytes) - max_tail_bytes
    while start < len(utf8_bytes) and (utf8_bytes[start] & 0xC0) == 0x80:
        start += 1
    return utf8_bytes[start:].decode("utf-8")


def truncate_tool_output(
    raw_output: Union[str, bytes, bytearray, memoryview],
    evidence_id: Optional[str] = None,
    max_bytes: int = MAX_TOOL_RESULT_BYTES,
) -> tuple[str, str, bool]:
    """Proactively cap tool output at max_bytes with UTF-8 safety and ev_<sha256> pointer (F9)."""
    max_b = _require_bounded_non_bool_int(max_bytes, "max_bytes")
    if max_b <= 0:
        raise ValueError(
            f"max_bytes must be a positive integer (> 0), got {_safe_value_preview(max_b)}"
        )

    if isinstance(raw_output, str):
        raw_bytes = raw_output.encode("utf-8", errors="replace")
        utf8_bytes = raw_bytes
    elif isinstance(raw_output, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw_output)
        utf8_bytes = raw_bytes.decode("utf-8", errors="replace").encode("utf-8")
    else:
        raise TypeError(
            f"raw_output must be str or bytes-like, got {type(raw_output).__name__}"
        )

    if evidence_id is None:
        ev_id, _ = mint_evidence_id(raw_bytes)
    else:
        if not isinstance(evidence_id, str) or not EVIDENCE_ID_RE.match(evidence_id):
            raise ValueError(
                f"Invalid evidence_id {_safe_value_preview(evidence_id)}; expected {EVIDENCE_ID_PATTERN}"
            )
        ev_id = evidence_id

    if len(raw_bytes) <= max_b and len(utf8_bytes) <= max_b:
        return utf8_bytes.decode("utf-8"), ev_id, False

    marker = f"\n...[OUTPUT TRUNCATED: Exceeded 16KB limit; see {ev_id}]...\n"
    marker_bytes = marker.encode("utf-8")  # 120 UTF-8 bytes
    if max_b >= len(marker_bytes):
        head_budget = max_b // 2
        tail_budget = max_b - head_budget
        truncated = (
            f"{_utf8_safe_head(utf8_bytes, head_budget)}"
            f"{marker}"
            f"{_utf8_safe_tail(utf8_bytes, tail_budget)}"
        )
    else:
        compact_marker = f"[OUTPUT TRUNCATED: {ev_id}]"  # 88 UTF-8 bytes
        cm_bytes = compact_marker.encode("utf-8")
        if max_b >= len(cm_bytes):
            head_budget = max_b - len(cm_bytes)
            truncated = f"{_utf8_safe_head(utf8_bytes, head_budget)}{compact_marker}"
        else:
            truncated = _utf8_safe_head(utf8_bytes, max_b)

    return truncated, ev_id, True


def truncate_tool_output_dict(
    raw_output: Union[str, bytes, bytearray, memoryview],
    evidence_id: Optional[str] = None,
    max_bytes: int = MAX_TOOL_RESULT_BYTES,
) -> dict[str, Any]:
    """Dictionary wrapper around truncate_tool_output for CLI serialization."""
    text, ev_id, was_truncated = truncate_tool_output(
        raw_output, evidence_id=evidence_id, max_bytes=max_bytes
    )
    return {
        "output": text,
        "evidence_id": ev_id,
        "truncated": was_truncated,
        "byte_length": len(text.encode("utf-8")),
        "max_bytes": max_bytes,
    }


def estimate_text_tokens(text: str) -> int:
    """Deterministic UTF-8 byte-based token estimator (~4 UTF-8 bytes per token)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text:
        return 0
    return (len(text.encode("utf-8", errors="replace")) + 3) // 4


def estimate_message_tokens(msg: Union[Message, Mapping[str, Any]]) -> int:
    """Estimate token footprint of a single Message (>= 1 token per message)."""
    coerced_msg = _coerce_message_strict(msg, copy_message=False)
    content_bytes = len((coerced_msg.content or "").encode("utf-8", errors="replace"))
    tc_bytes = (
        len(
            json.dumps(
                coerced_msg.tool_calls,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8", errors="replace")
        )
        if coerced_msg.tool_calls
        else 0
    )
    name_bytes = len(coerced_msg.name.encode("utf-8")) if coerced_msg.name else 0
    id_bytes = (
        len(coerced_msg.tool_call_id.encode("utf-8"))
        if coerced_msg.tool_call_id
        else 0
    )

    total_bytes = content_bytes + tc_bytes + name_bytes + id_bytes
    return max(1, (total_bytes + 3) // 4)


def estimate_messages_tokens(
    messages: Sequence[Union[Message, Mapping[str, Any]]],
) -> int:
    """Estimate total token count across a sequence of messages."""
    seq = _require_non_str_sequence(messages, "messages")
    return sum(estimate_message_tokens(m) for m in seq)


def _extract_declared_call_ids(msg: Message) -> list[str]:
    ids: list[str] = []
    for idx, tc in enumerate(msg.tool_calls):
        raw_id = (
            tc.get("id")
            if isinstance(tc.get("id"), str) and tc.get("id", "").strip()
            else tc.get("tool_call_id")
        )
        if isinstance(raw_id, str) and raw_id.strip():
            ids.append(raw_id.strip())
        else:
            ids.append(f"__anon_call_{idx}__")
    return ids


def verify_tool_referential_integrity(
    messages: Sequence[Union[Message, Mapping[str, Any]]],
) -> tuple[bool, list[str]]:
    """Verify 0 orphan role='tool' responses and 0 unanswered assistant.tool_calls."""
    seq = _require_non_str_sequence(messages, "messages")
    coerced: list[Message] = [
        _coerce_message_strict(m, copy_message=False) for m in seq
    ]
    errors: list[str] = []
    idx = 0
    n = len(coerced)
    while idx < n:
        msg = coerced[idx]
        if msg.role == Role.ASSISTANT.value and msg.tool_calls:
            declared_named = {
                raw_id.strip()
                for tc in msg.tool_calls
                if isinstance(
                    raw_id := (
                        tc.get("id")
                        if isinstance(tc.get("id"), str) and tc.get("id", "").strip()
                        else tc.get("tool_call_id")
                    ),
                    str,
                )
                and raw_id.strip()
            }
            expected_count = len(msg.tool_calls)
            matched_named: set[str] = set()
            observed_tools = 0
            j = idx + 1
            while j < n and coerced[j].role == Role.TOOL.value:
                tmsg = coerced[j]
                observed_tools += 1
                if tmsg.tool_call_id is not None and tmsg.tool_call_id.strip():
                    tid = tmsg.tool_call_id.strip()
                    if declared_named and tid not in declared_named:
                        errors.append(
                            f"Orphan tool_call_id={tid!r} at index {j} does not match preceding assistant tool_calls {sorted(declared_named)!r}."
                        )
                    else:
                        matched_named.add(tid)
                j += 1
            if declared_named:
                missing = declared_named - matched_named
                if missing:
                    errors.append(
                        f"Unanswered assistant tool_calls {sorted(missing)!r} declared at index {idx}."
                    )
            if observed_tools < expected_count:
                errors.append(
                    f"Assistant at index {idx} declared {expected_count} tool_calls but only {observed_tools} tool responses followed."
                )
            idx = j
            continue

        if msg.role == Role.TOOL.value:
            errors.append(
                f"Orphan role='tool' message at index {idx} (tool_call_id={msg.tool_call_id!r}) without preceding assistant tool_calls."
            )
        idx += 1

    return len(errors) == 0, errors


def _bounded_char_slice(text: str, max_chars: int) -> str:
    """Deterministically bound string length to <= max_chars without splitting words mid-way when avoidable."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    cut_limit = max_chars - 3
    prefix = text[:cut_limit]
    last_space = prefix.rfind(" ")
    if last_space >= cut_limit // 2:
        prefix = prefix[:last_space].rstrip(" ,;:-")
    return f"{prefix}..."


def build_summary_pyramid(
    source: Union[str, Sequence[Union[Message, Mapping[str, Any]]]],
) -> dict[str, str]:
    """Build 3-tier summary pyramid {'L0': verbatim, 'L1': <=200 chars, 'L2': <=50 chars} (F11)."""
    if isinstance(source, str):
        if "\x00" in source:
            raise ValueError("source must not contain NUL bytes")
        source = _normalize_utf8_str(source)
        l0 = source
        normalized = " ".join(source.split())
        if not normalized:
            return {"L0": l0, "L1": "", "L2": ""}
        return {
            "L0": l0,
            "L1": _bounded_char_slice(normalized, 200),
            "L2": _bounded_char_slice(normalized, 50),
        }

    seq = _require_non_str_sequence(source, "source")
    if not seq:
        return {"L0": "", "L1": "", "L2": ""}

    msgs: list[Message] = [
        _coerce_message_strict(m, copy_message=False) for m in seq
    ]
    l0 = msgs[-1].content or ""

    # L1: concise factual summary across up to last 5 turns (<= 200 chars)
    recent_snippets: list[str] = []
    for m in msgs[-5:]:
        compact_c = " ".join((m.content or "").split())
        if compact_c:
            recent_snippets.append(f"{m.role}: {compact_c[:60]}")
        elif m.tool_calls:
            names = ",".join(str(tc.get("name", "tool")) for tc in m.tool_calls[:2])
            recent_snippets.append(f"{m.role}[{names}]")
    l1_raw = " | ".join(recent_snippets)
    l1 = _bounded_char_slice(l1_raw, 200) if l1_raw else ""

    # L2: ultra-compact index bullet for session milestone (<= 50 chars)
    non_sys = [m for m in msgs if m.role != Role.SYSTEM.value]
    anchor = non_sys[0] if non_sys else msgs[0]
    anchor_text = " ".join((anchor.content or "").split())
    if anchor_text:
        l2_raw = f"[{len(msgs)}m] {anchor_text}"
    else:
        l2_raw = f"[{len(msgs)}m] {anchor.role}"
    l2 = _bounded_char_slice(l2_raw, 50) if l1 or anchor_text else ""

    return {"L0": l0, "L1": l1, "L2": l2}


class TieredSummaryPyramid:
    """Object wrapper around build_summary_pyramid exposing L0, L1, L2 tiers (F11)."""

    def __init__(
        self, source: Union[str, Sequence[Union[Message, Mapping[str, Any]]]]
    ) -> None:
        tiers = build_summary_pyramid(source)
        self.L0: str = tiers["L0"]
        self.L1: str = tiers["L1"]
        self.L2: str = tiers["L2"]

    def to_dict(self) -> dict[str, str]:
        return {"L0": self.L0, "L1": self.L1, "L2": self.L2}

    @classmethod
    def build(
        cls, source: Union[str, Sequence[Union[Message, Mapping[str, Any]]]]
    ) -> dict[str, str]:
        return build_summary_pyramid(source)

    @classmethod
    def build_structured(
        cls, source: Union[str, Sequence[Union[Message, Mapping[str, Any]]]]
    ) -> dict[str, Any]:
        """Build CLI-ready structured pyramid {'L0': str, 'L1': list[str], 'L2': list[str]} (T1-FA2-05)."""
        if isinstance(source, str):
            if "\x00" in source:
                raise ValueError("source must not contain NUL bytes")
            norm_src = _normalize_utf8_str(source)
            collapsed = " ".join(norm_src.split())
            if not collapsed:
                return {"L0": norm_src, "L1": [], "L2": []}
            return {
                "L0": norm_src,
                "L1": [_bounded_char_slice(collapsed, 200)],
                "L2": [_bounded_char_slice(collapsed, 50)],
            }

        seq = _require_non_str_sequence(source, "source")
        if not seq:
            return {"L0": "", "L1": [], "L2": []}

        msgs: list[Message] = [
            _coerce_message_strict(m, copy_message=False) for m in seq
        ]
        l0 = msgs[-1].content or ""

        l1_items: list[str] = []
        for m in msgs[-5:]:
            compact_c = " ".join((m.content or "").split())
            if compact_c:
                l1_items.append(_bounded_char_slice(f"{m.role}: {compact_c}", 200))
            elif m.tool_calls:
                names = ",".join(
                    str(tc.get("name", "tool")) for tc in m.tool_calls[:2]
                )
                l1_items.append(_bounded_char_slice(f"{m.role}[{names}]", 200))
            else:
                l1_items.append(_bounded_char_slice(f"{m.role}: (empty)", 200))
        l1_items = l1_items[:5]

        non_sys = [m for m in msgs if m.role != Role.SYSTEM.value]
        anchor = non_sys[0] if non_sys else msgs[0]
        anchor_text = " ".join((anchor.content or "").split()) or anchor.role
        l2_items: list[str] = [
            _bounded_char_slice(f"[{len(msgs)}m] {anchor_text}", 50)
        ]
        if len(non_sys) > 1:
            tail_m = non_sys[-1]
            tail_txt = " ".join((tail_m.content or "").split()) or tail_m.role
            tail_bullet = _bounded_char_slice(f"tail:{tail_m.role} {tail_txt}", 50)
            if tail_bullet not in l2_items:
                l2_items.append(tail_bullet)

        return {"L0": l0, "L1": l1_items, "L2": l2_items}


def _build_briefing_summary(discarded: Sequence[Message], max_words: int = 100) -> str:
    """Condense discarded conversation messages into a <=100-word state brief."""
    if not discarded:
        return "Active session tail fallback active; zero prior turns discarded."

    parts: list[str] = [f"Condensed {len(discarded)} prior turns:"]
    seen_ev: list[str] = []
    highlights: list[str] = []
    for m in discarded:
        if m.evidence_id and m.evidence_id not in seen_ev:
            seen_ev.append(m.evidence_id)
        for found_id in _CANONICAL_ID_TOKEN_RE.findall(m.content or ""):
            if found_id not in seen_ev:
                seen_ev.append(found_id)
        snippet_words = (m.content or "").split()[:10]
        if snippet_words and len(highlights) < 5:
            highlights.append(f"{m.role}: {' '.join(snippet_words)}")

    if seen_ev:
        parts.append("Evidence/IDs: " + ", ".join(seen_ev[:3]) + ".")
    if highlights:
        parts.append("Summary: " + " | ".join(highlights))

    words = " ".join(parts).split()
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


@dataclass
class CompactionResult:
    """Result of TokenDeficitCompactor.compact including Stage 0..4 telemetry and Gate G1."""

    messages: list[Message]
    initial_tokens: int
    final_tokens: int
    budget_tokens: int
    delta_tokens: int
    stage_reached: int
    pyramid: dict[str, str]
    briefing_summary: str
    gate_g1: GateVerdict
    _structured_pyramid: dict[str, Any] = field(
        default_factory=dict, repr=False, compare=False
    )

    def to_cli_pyramid(self) -> dict[str, Any]:
        """Return M6 CLI-compatible structured pyramid {'L0': str, 'L1': list[str], 'L2': list[str]}."""
        if self._structured_pyramid:
            return copy.deepcopy(self._structured_pyramid)
        if self.messages:
            built = TieredSummaryPyramid.build_structured(self.messages)
            if "L0" in self.pyramid:
                built["L0"] = self.pyramid["L0"]
            return built
        l0 = self.pyramid.get("L0", "")
        l1_str = self.pyramid.get("L1", "")
        l2_str = self.pyramid.get("L2", "")
        return {
            "L0": l0,
            "L1": [_bounded_char_slice(l1_str, 200)] if l1_str else [],
            "L2": [_bounded_char_slice(l2_str, 50)] if l2_str else [],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": [m.to_dict() for m in self.messages],
            "message_count": len(self.messages),
            "initial_tokens": self.initial_tokens,
            "final_tokens": self.final_tokens,
            "budget_tokens": self.budget_tokens,
            "delta_tokens": self.delta_tokens,
            "stage_reached": self.stage_reached,
            "pyramid": dict(self.pyramid),
            "cli_pyramid": self.to_cli_pyramid(),
            "briefing_summary": self.briefing_summary,
            "gate_g1": self.gate_g1.to_dict(),
        }


def _group_atomic_units(non_system: list[Message]) -> list[list[Message]]:
    """Group assistant tool_calls with their matching role='tool' responses atomically."""
    units: list[list[Message]] = []
    idx = 0
    n = len(non_system)
    while idx < n:
        msg = non_system[idx]
        if msg.role == Role.ASSISTANT.value and msg.tool_calls:
            call_ids = {
                raw_id.strip()
                for tc in msg.tool_calls
                if isinstance(
                    raw_id := (
                        tc.get("id")
                        if isinstance(tc.get("id"), str) and tc.get("id", "").strip()
                        else tc.get("tool_call_id")
                    ),
                    str,
                )
                and raw_id.strip()
            }
            unit = [msg]
            j = idx + 1
            while j < n and non_system[j].role == Role.TOOL.value:
                cand_tool = non_system[j]
                if (
                    not call_ids
                    or cand_tool.tool_call_id is None
                    or not cand_tool.tool_call_id.strip()
                    or cand_tool.tool_call_id.strip() in call_ids
                ):
                    unit.append(cand_tool)
                    j += 1
                else:
                    break
            units.append(unit)
            idx = j
        else:
            units.append([msg])
            idx += 1
    return units


def _is_tool_pair_unit(unit: list[Message]) -> bool:
    return bool(
        unit
        and (
            (unit[0].role == Role.ASSISTANT.value and bool(unit[0].tool_calls))
            or any(m.role == Role.TOOL.value for m in unit)
        )
    )


def _collapse_tool_unit_to_single_message(unit: list[Message]) -> Message:
    """Collapse an atomic (assistant tool_calls, tool...) unit into 1 plain observation message."""
    tool_names = [
        str(tc.get("name") or "tool")
        for m in unit
        if m.role == Role.ASSISTANT.value
        for tc in m.tool_calls
    ]
    ev_ids = [m.evidence_id for m in unit if m.evidence_id]
    prefix = f"[Collapsed tool exchange: {','.join(tool_names[:2]) or 'tool'}"
    if ev_ids:
        prefix += f" {ev_ids[0]}"
    prefix += "]"
    tail_text = " ".join((unit[-1].content or "").split())[:120]
    combined = f"{prefix} {tail_text}".strip()
    return Message(
        role=Role.ASSISTANT.value,
        content=combined,
        provenance=unit[0].provenance,
        tool_calls=[],
        evidence_id=ev_ids[0] if ev_ids else None,
    )


class TokenDeficitCompactor:
    """Mathematically reachable 4-stage token-deficit compaction engine (F10, Gate G1)."""

    def __init__(
        self,
        *,
        token_counter: Optional[Callable[[Sequence[Message]], int]] = None,
        max_tool_result_bytes: int = MAX_TOOL_RESULT_BYTES,
        floor_turns: int = 8,
    ) -> None:
        max_b = _require_bounded_non_bool_int(
            max_tool_result_bytes, "max_tool_result_bytes"
        )
        if max_b <= 0:
            raise ValueError(
                f"max_tool_result_bytes must be > 0, got {_safe_value_preview(max_b)}"
            )
        ft = _require_bounded_non_bool_int(floor_turns, "floor_turns")
        if ft < 1:
            raise ValueError(
                f"floor_turns must be >= 1, got {_safe_value_preview(ft)}"
            )
        self.token_counter = token_counter
        self.max_tool_result_bytes = max_b
        self.floor_turns = ft

    def _count_tokens(self, msgs: Sequence[Message]) -> int:
        if self.token_counter is not None:
            val = self.token_counter(msgs)
            ival = int(val)
            if abs(ival).bit_length() > _MAX_BOUND_INT_BITS:
                raise ValueError("token_counter returned integer exceeding supported bit bound")
            return max(0, ival)
        return estimate_messages_tokens(msgs)

    def _tool_bytes_compliant(self, msgs: Sequence[Message]) -> bool:
        for m in msgs:
            if m.role == Role.TOOL.value:
                blen = len((m.content or "").encode("utf-8", errors="replace"))
                has_marker = "[OUTPUT TRUNCATED:" in (m.content or "") and (
                    re.search(r"ev_[a-f0-9]{64}", m.content or "") is not None
                )
                ceiling = (
                    self.max_tool_result_bytes + 256
                    if has_marker
                    else self.max_tool_result_bytes
                )
                if blen > ceiling:
                    return False
        return True

    def compact(
        self,
        messages: Sequence[Union[Message, Mapping[str, Any]]],
        context_window_tokens: int = 32768,
        max_context_messages: int = 100,
        *,
        budget_tokens: Optional[int] = None,
        budget_ratio: float = 0.85,
        frozen_prefix: Optional[Union[FrozenPrefixBuilder, str]] = None,
        expected_prefix_sha256: Optional[str] = None,
        gate_controller: Optional[QualityGateController] = None,
    ) -> CompactionResult:
        """Compact messages across reachable Stages 0..4 until delta_tokens <= 0 and count <= max."""
        raw_seq = _require_non_str_sequence(messages, "messages")
        work_msgs: list[Message] = [
            _coerce_message_strict(m, copy_message=True) for m in raw_seq
        ]

        cw = _require_bounded_non_bool_int(
            context_window_tokens, "context_window_tokens"
        )
        if cw <= 0:
            raise ValueError(
                f"context_window_tokens must be > 0, got {_safe_value_preview(cw)}"
            )

        max_msgs = _require_bounded_non_bool_int(
            max_context_messages, "max_context_messages"
        )
        if max_msgs < 0 or (len(work_msgs) > 0 and max_msgs < 1):
            raise ValueError(
                f"max_context_messages must be >= 1 when messages are present, got {_safe_value_preview(max_msgs)}"
            )

        if isinstance(budget_ratio, bool) or not isinstance(
            budget_ratio, (int, float)
        ):
            raise ValueError(
                f"budget_ratio must be in (0.0, 1.0], got {_safe_value_preview(budget_ratio)}"
            )
        if isinstance(budget_ratio, int):
            if budget_ratio != 1:
                raise ValueError(
                    f"budget_ratio must be in (0.0, 1.0], got {_safe_value_preview(budget_ratio)}"
                )
            ratio_f = 1.0
        else:
            if not math.isfinite(budget_ratio) or not (0.0 < budget_ratio <= 1.0):
                raise ValueError(
                    f"budget_ratio must be in (0.0, 1.0], got {_safe_value_preview(budget_ratio)}"
                )
            ratio_f = float(budget_ratio)

        if budget_tokens is not None:
            eff_budget = _require_bounded_non_bool_int(budget_tokens, "budget_tokens")
            if eff_budget <= 0:
                raise ValueError(
                    f"budget_tokens must be > 0, got {_safe_value_preview(eff_budget)}"
                )
        else:
            if cw.bit_length() > 900:
                scaled_num = round(ratio_f * 10000)
                eff_budget = max(1, (cw * scaled_num) // 10000)
            else:
                eff_budget = max(1, int(math.floor(cw * ratio_f)))

        ctrl = gate_controller if gate_controller is not None else QualityGateController()

        prefix_str: Optional[str] = None
        cur_prefix_sha: Optional[str] = None
        exp_sha: Optional[str] = (
            _normalize_utf8_str(expected_prefix_sha256)
            if isinstance(expected_prefix_sha256, str)
            else expected_prefix_sha256
        )
        if isinstance(frozen_prefix, FrozenPrefixBuilder):
            prefix_str = frozen_prefix.content
            cur_prefix_sha = frozen_prefix.sha256
            if exp_sha is None:
                exp_sha = frozen_prefix.sha256
        elif isinstance(frozen_prefix, str):
            raw_fp = (
                str.__str__(frozen_prefix)
                if type(frozen_prefix) is not str
                else frozen_prefix
            )
            cur_prefix_sha = hashlib.sha256(
                raw_fp.encode("utf-8", errors="surrogatepass")
            ).hexdigest()
            prefix_str = _normalize_utf8_str(raw_fp)
        elif frozen_prefix is not None:
            raise TypeError(
                "frozen_prefix must be FrozenPrefixBuilder, str, or None"
            )

        initial_tokens = self._count_tokens(work_msgs)
        pyramid = build_summary_pyramid(work_msgs)
        structured_pyramid = TieredSummaryPyramid.build_structured(work_msgs)

        def _fits(cand: list[Message]) -> bool:
            return (
                len(cand) <= max_msgs
                and self._count_tokens(cand) <= eff_budget
                and self._tool_bytes_compliant(cand)
            )

        def _finalize(
            final_msgs: list[Message], stage: int, brief: str
        ) -> CompactionResult:
            f_tokens = self._count_tokens(final_msgs)
            d_tokens = f_tokens - eff_budget
            verdict = ctrl.evaluate_g1(
                expected_prefix_sha256=exp_sha,
                current_prefix_sha256=cur_prefix_sha,
                frozen_prefix=prefix_str,
                messages=final_msgs,
                message_count=len(final_msgs),
                max_context_messages=max_msgs,
                delta_tokens=d_tokens,
                token_count=f_tokens,
                budget_tokens=eff_budget,
                max_tool_result_bytes=self.max_tool_result_bytes,
            )
            return CompactionResult(
                messages=final_msgs,
                initial_tokens=initial_tokens,
                final_tokens=f_tokens,
                budget_tokens=eff_budget,
                delta_tokens=d_tokens,
                stage_reached=stage,
                pyramid=pyramid,
                briefing_summary=brief,
                gate_g1=verdict,
                _structured_pyramid=structured_pyramid,
            )

        # Stage 0: Fits within token budget, message limit, and 16KB tool ceiling
        if _fits(work_msgs):
            return _finalize(work_msgs, 0, "")

        # Stage 1: Proactive >16KB truncation + historical tool observation masking in older half
        total_len = len(work_msgs)
        older_cutoff = max(1, total_len // 2)
        non_sys_indices = [
            i for i, m in enumerate(work_msgs) if m.role != Role.SYSTEM.value
        ]
        older_ns_set = set(non_sys_indices[: max(1, len(non_sys_indices) // 2)])

        for idx, msg in enumerate(work_msgs):
            if msg.role != Role.TOOL.value:
                continue
            if idx < older_cutoff or idx in older_ns_set:
                norm_c = _normalize_utf8_str(msg.content or "")
                norm_b = norm_c.encode("utf-8")
                ev_id = msg.evidence_id or mint_evidence_id(norm_b)[0]
                masked_str = f"[Tool result truncated: see {ev_id}]"
                masked_b_len = len(masked_str.encode("utf-8"))
                if (
                    masked_b_len <= len(norm_b)
                    and masked_b_len <= self.max_tool_result_bytes
                ):
                    msg.content = masked_str
                    msg.evidence_id = ev_id
            if not self._tool_bytes_compliant([msg]):
                trunc_txt, ev_id, _ = truncate_tool_output(
                    msg.content or "",
                    evidence_id=msg.evidence_id,
                    max_bytes=self.max_tool_result_bytes,
                )
                msg.content = trunc_txt
                msg.evidence_id = ev_id

        if _fits(work_msgs):
            return _finalize(work_msgs, 1, "")

        # Partition into pinned system messages and atomic non-system units
        pinned_system = [m for m in work_msgs if m.role == Role.SYSTEM.value]
        non_system = [m for m in work_msgs if m.role != Role.SYSTEM.value]
        floor_k = min(self.floor_turns, len(non_system))
        units = _group_atomic_units(non_system)
        discarded_msgs: list[Message] = []

        def _assemble_stage2(
            cur_units: list[list[Message]],
            dropped: list[Message],
            *,
            allow_drop_note: bool = False,
        ) -> list[Message]:
            flat_rem = [m for u in cur_units for m in u]
            base_msgs = pinned_system + flat_rem
            if not dropped:
                return base_msgs
            dropped_pyr = build_summary_pyramid(dropped)
            note = Message(
                role=Role.SYSTEM.value,
                content=f"[Compacted history — L2: {dropped_pyr['L2']} | L1: {dropped_pyr['L1']}]",
                provenance=ProvenanceLevel.USER_DIRECT,
            )
            with_note = pinned_system + [note] + flat_rem
            if len(with_note) > max_msgs:
                return base_msgs
            if not allow_drop_note:
                return with_note
            if (
                self._count_tokens(with_note) <= eff_budget
                or self._count_tokens(base_msgs) > eff_budget
            ):
                return with_note
            return base_msgs

        # Stage 2: Sliding window from head of dynamic suffix down to protected floor K
        while len(units) > 1:
            cand_stage2 = _assemble_stage2(units, discarded_msgs, allow_drop_note=False)
            if _fits(cand_stage2):
                break
            rem_after_pop = sum(len(u) for u in units[1:])
            if rem_after_pop < floor_k:
                break
            popped_unit = units.pop(0)
            discarded_msgs.extend(popped_unit)

        stage2_msgs = _assemble_stage2(units, discarded_msgs, allow_drop_note=True)
        if _fits(stage2_msgs):
            return _finalize(stage2_msgs, 2, "")

        # Stage 3: Atomic pruning of matched intermediate (assistant tool_calls, tool) pairs inside floor
        while len(units) >= 3:
            cand_stage3 = _assemble_stage2(units, discarded_msgs, allow_drop_note=False)
            if _fits(cand_stage3):
                break
            mid_tool_idx: Optional[int] = None
            for u_idx in range(1, len(units) - 1):
                if _is_tool_pair_unit(units[u_idx]):
                    mid_tool_idx = u_idx
                    break
            if mid_tool_idx is None:
                break
            removed_pair = units.pop(mid_tool_idx)
            discarded_msgs.extend(removed_pair)

        stage3_msgs = _assemble_stage2(units, discarded_msgs, allow_drop_note=True)
        if _fits(stage3_msgs):
            return _finalize(stage3_msgs, 3, "")

        # Stage 4: Hard tail fallback + <=100-word briefing summary + strict count/token bounding
        # Keep atomic tail units up to 4 messages (last 2 conversation exchanges)
        tail_units: list[list[Message]] = []
        tail_msg_count = 0
        for u in reversed(units):
            if tail_units and (tail_msg_count + len(u) > 4):
                break
            tail_units.append(u)
            tail_msg_count += len(u)
        tail_units.reverse()

        kept_ids = {id(m) for u in tail_units for m in u}
        for u in units:
            for m in u:
                if id(m) not in kept_ids:
                    discarded_msgs.append(m)

        # Also discard surplus pinned_system beyond first if needed
        if len(pinned_system) > 1:
            discarded_msgs.extend(pinned_system[1:])

        briefing_summary = _build_briefing_summary(discarded_msgs, max_words=100)
        brief_msg = Message(
            role=Role.SYSTEM.value,
            content=f"[BRIEFING] {briefing_summary}",
            provenance=ProvenanceLevel.USER_DIRECT,
        )

        # Max messages we can possibly hold while respecting both max_msgs and >=1 token/msg
        max_slot_count = max(1, min(max_msgs, eff_budget))

        # Collapse multi-message tool units if they cannot fit atomically in remaining slots
        normalized_tail_units: list[list[Message]] = []
        for u in tail_units:
            if len(u) > max_slot_count:
                normalized_tail_units.append([_collapse_tool_unit_to_single_message(u)])
            else:
                normalized_tail_units.append(u)

        # Assemble candidate Stage 4 list within max_slot_count preserving atomic units
        stage4_prefix: list[Message] = []
        if pinned_system and max_slot_count >= 3:
            stage4_prefix.append(copy.deepcopy(pinned_system[0]))
        if max_slot_count >= 2 and discarded_msgs:
            stage4_prefix.append(brief_msg)

        avail_tail_slots = max_slot_count - len(stage4_prefix)
        selected_tail: list[Message] = []
        chosen_tail_units: list[list[Message]] = []
        used_slots = 0
        for u in reversed(normalized_tail_units):
            if used_slots + len(u) <= avail_tail_slots:
                chosen_tail_units.append(u)
                used_slots += len(u)
            elif not chosen_tail_units and avail_tail_slots >= 1 and len(u) > 1:
                chosen_tail_units.append([_collapse_tool_unit_to_single_message(u)])
                used_slots += 1
                break
        chosen_tail_units.reverse()
        for u in chosen_tail_units:
            selected_tail.extend(copy.deepcopy(m) for m in u)

        stage4_msgs = stage4_prefix + selected_tail
        if not stage4_msgs:
            # max_slot_count == 1 fallback
            if normalized_tail_units:
                last_u = normalized_tail_units[-1]
                single = (
                    copy.deepcopy(last_u[-1])
                    if len(last_u) == 1
                    else _collapse_tool_unit_to_single_message(last_u)
                )
                if single.role == Role.TOOL.value:
                    single = _collapse_tool_unit_to_single_message(last_u)
                stage4_msgs = [single]
            elif pinned_system:
                stage4_msgs = [copy.deepcopy(pinned_system[0])]
            elif discarded_msgs:
                stage4_msgs = [brief_msg]
            else:
                stage4_msgs = []

        def _collapse_stage4_tool_units(seq_m: list[Message]) -> list[Message]:
            rebuilt: list[Message] = []
            idx_s4 = 0
            while idx_s4 < len(seq_m):
                cur_m = seq_m[idx_s4]
                if cur_m.role == Role.ASSISTANT.value and cur_m.tool_calls:
                    grp = [cur_m]
                    j_s4 = idx_s4 + 1
                    while (
                        j_s4 < len(seq_m)
                        and seq_m[j_s4].role == Role.TOOL.value
                    ):
                        grp.append(seq_m[j_s4])
                        j_s4 += 1
                    rebuilt.append(_collapse_tool_unit_to_single_message(grp))
                    idx_s4 = j_s4
                elif cur_m.role == Role.TOOL.value:
                    rebuilt.append(_collapse_tool_unit_to_single_message([cur_m]))
                    idx_s4 += 1
                else:
                    rebuilt.append(cur_m)
                    idx_s4 += 1
            return rebuilt

        def _trim_stage4_candidate(template_msgs: list[Message]) -> list[Message]:
            working = [copy.deepcopy(m) for m in template_msgs]
            if not working or self._count_tokens(working) <= eff_budget:
                return working
            n_m = len(working)
            base_tokens = eff_budget // n_m
            rem_tokens = eff_budget % n_m
            byte_caps = [
                max(1, (base_tokens + (1 if i < rem_tokens else 0)) * 4)
                for i in range(n_m)
            ]
            for _ in range(22):
                for i, m in enumerate(working):
                    overhead_b = (
                        len(m.name.encode("utf-8", errors="replace")) if m.name else 0
                    ) + (
                        len(m.tool_call_id.encode("utf-8", errors="replace"))
                        if m.tool_call_id
                        else 0
                    )
                    if overhead_b >= byte_caps[i]:
                        m.name = None
                        if m.role != Role.TOOL.value:
                            m.tool_call_id = None
                        overhead_b = (
                            len(m.tool_call_id.encode("utf-8", errors="replace"))
                            if m.tool_call_id
                            else 0
                        )
                    content_cap = max(0, byte_caps[i] - overhead_b)
                    m.content = _utf8_safe_head(
                        (m.content or "").encode("utf-8", errors="replace"), content_cap
                    )
                if self._count_tokens(working) <= eff_budget:
                    break
                if all(cap == 0 for cap in byte_caps):
                    break
                byte_caps = [cap // 2 for cap in byte_caps]
            return working

        # Enforce strict token budget via UTF-8-safe per-message byte bounding if still over eff_budget
        if stage4_msgs and self._count_tokens(stage4_msgs) > eff_budget:
            stage4_template = [copy.deepcopy(m) for m in stage4_msgs]
            per_share = max(1, eff_budget // len(stage4_template))
            has_heavy_tc = any(
                (m.tool_calls or m.role == Role.TOOL.value)
                and (
                    estimate_message_tokens(m) > per_share
                    or self._count_tokens([m]) > per_share
                )
                for m in stage4_template
            )
            if has_heavy_tc:
                stage4_template = _collapse_stage4_tool_units(stage4_template)

            trimmed_s4 = _trim_stage4_candidate(stage4_template)

            if self._count_tokens(trimmed_s4) > eff_budget:
                # (a) Collapse any remaining multi-message or standalone tool units
                if any(
                    m.tool_calls or m.role == Role.TOOL.value
                    for m in stage4_template
                ):
                    stage4_template = _collapse_stage4_tool_units(stage4_template)
                    trimmed_s4 = _trim_stage4_candidate(stage4_template)

                # (b) Iteratively drop leading messages (brief_msg first, then oldest prefix down to 1 msg)
                while (
                    self._count_tokens(trimmed_s4) > eff_budget
                    and len(stage4_template) > 1
                ):
                    brief_idx = next(
                        (
                            i
                            for i, m in enumerate(stage4_template[:-1])
                            if m.role == Role.SYSTEM.value
                            and (m.content or "").startswith("[BRIEFING] ")
                        ),
                        None,
                    )
                    drop_idx = brief_idx if brief_idx is not None else 0
                    stage4_template.pop(drop_idx)
                    trimmed_s4 = _trim_stage4_candidate(stage4_template)

            stage4_msgs = trimmed_s4

        # Ensure tool messages also obey max_tool_result_bytes compliance
        for m in stage4_msgs:
            if m.role == Role.TOOL.value:
                if not self._tool_bytes_compliant([m]):
                    trunc_txt, ev_id, _ = truncate_tool_output(
                        m.content or "",
                        evidence_id=m.evidence_id,
                        max_bytes=self.max_tool_result_bytes,
                    )
                    m.content = trunc_txt
                    m.evidence_id = ev_id

        return _finalize(stage4_msgs, 4, briefing_summary)


class DistilledReconResult(dict):  # type: ignore[type-arg]
    """Dict + attribute + string-coercible result for 100:1 subagent recon distillation (F11)."""

    def __getattr__(self, item: str) -> Any:
        if item in self:
            return self[item]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {item!r}"
        )

    def __str__(self) -> str:
        return str(self.get("distilled_text", ""))


def _compact_line_preserving_ids(line: str, max_chars: int) -> str:
    """Bound a distilled line to <= max_chars without ever truncating ev_/obl_/unk_ IDs."""
    cleaned = " ".join(line.split())
    if len(cleaned) <= max_chars:
        return cleaned

    id_tokens = list(dict.fromkeys(_CANONICAL_ID_TOKEN_RE.findall(cleaned)))
    if not id_tokens:
        return _bounded_char_slice(cleaned, max_chars)

    kept_ids: list[str] = [id_tokens[0]]
    cur_len = len(id_tokens[0])
    for extra_id in id_tokens[1:]:
        cand_len = cur_len + 1 + len(extra_id)
        if cand_len <= max_chars:
            kept_ids.append(extra_id)
            cur_len = cand_len
        else:
            break

    ids_joined = " ".join(kept_ids)
    if len(ids_joined) >= max_chars:
        return ids_joined

    # Remove IDs from remainder to grab concise context words, then recombine intact IDs + context
    stripped_rest = _CANONICAL_ID_TOKEN_RE.sub("", cleaned)
    stripped_rest = " ".join(stripped_rest.split()).strip(" :;,-|")
    rem_budget = max_chars - len(ids_joined) - 1
    if rem_budget <= 4 or not stripped_rest:
        return ids_joined
    return f"{ids_joined} {_bounded_char_slice(stripped_rest, rem_budget)}"


def _split_long_recon_line(s_ln: str) -> list[str]:
    """Split >320-char single-line logs (clauses, JSON arrays, comma/space blobs) without splitting canonical IDs."""
    if len(s_ln) <= 320:
        return [s_ln]

    initial_parts: list[str] = []
    if "; " in s_ln or ". " in s_ln:
        for cl in re.split(r"(?<=[.;])\s+", s_ln):
            if cl.strip():
                initial_parts.append(cl.strip())
    else:
        initial_parts.append(s_ln)

    mid_parts: list[str] = []
    for part in initial_parts:
        if len(part) > 320 and ("}" in part and "{" in part):
            for obj_chunk in re.split(r"(?<=\})\s*,\s*(?=\{)", part):
                if obj_chunk.strip():
                    mid_parts.append(obj_chunk.strip())
        else:
            mid_parts.append(part)

    out_chunks: list[str] = []
    for piece in mid_parts:
        if len(piece) <= 320:
            out_chunks.append(piece)
            continue
        id_spans = [
            (m.start(), m.end()) for m in _CANONICAL_ID_TOKEN_RE.finditer(piece)
        ]
        span_idx = 0
        pos = 0
        plen = len(piece)
        while pos < plen:
            if plen - pos <= 320:
                tail_chunk = piece[pos:].strip(" ,;|")
                if tail_chunk:
                    out_chunks.append(tail_chunk)
                break
            target = min(plen, pos + 240)
            while span_idx < len(id_spans) and id_spans[span_idx][1] <= pos:
                span_idx += 1
            # Pick last delimiter in [pos + 120, min(plen, pos + 280)] that does not cut an ID span
            win_lo = pos + 120
            win_hi = min(plen, pos + 280)
            cut = -1
            for cand_pos in range(win_hi - 1, win_lo - 1, -1):
                ch = piece[cand_pos]
                if ch in (" ", "\t", ",", "|", ";"):
                    in_id = any(
                        s_start < cand_pos < s_end
                        for s_start, s_end in id_spans[span_idx:]
                        if s_start < win_hi
                    )
                    if not in_id:
                        cut = cand_pos + 1
                        break
            if cut == -1:
                cut = target
                for s_start, s_end in id_spans[span_idx:]:
                    if s_start >= cut:
                        break
                    if s_start < cut < s_end:
                        cut = s_end
                        break
            chunk_txt = piece[pos:cut].strip(" ,;|")
            if chunk_txt:
                out_chunks.append(chunk_txt)
            pos = max(pos + 1, cut)
    return out_chunks


def _score_recon_line(line: str) -> int:
    if _NOISE_LINE_RE.match(line):
        return -50
    score = 0
    if _CANONICAL_ID_TOKEN_RE.search(line):
        score += 120
    if _HIGH_SIGNAL_RE.search(line):
        score += 65
    if _PATH_LINE_RE.search(line):
        score += 40
    if _SYMBOL_SIGNAL_RE.search(line):
        score += 25
    if any(ch.isdigit() for ch in line):
        score += 5
    return score


def distill_recon_output(raw_text: str, max_lines: int = 10) -> DistilledReconResult:
    """Distill verbose exploration logs into <= max_lines high-signal lines (>=100:1 on >=10KB) (F11)."""
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text must be str, got {type(raw_text).__name__}")
    if "\x00" in raw_text:
        raise ValueError("raw_text must not contain NUL bytes")
    max_l = _require_bounded_non_bool_int(max_lines, "max_lines")
    if max_l <= 0:
        raise ValueError(
            f"max_lines must be > 0, got {_safe_value_preview(max_l)}"
        )

    raw_text = _normalize_utf8_str(raw_text)
    ev_id, _ = mint_evidence_id(raw_text.encode("utf-8", errors="replace"))
    input_chars = len(raw_text)

    if not raw_text or not raw_text.strip():
        ratio = 1.0 if input_chars == 0 else float(input_chars)
        return DistilledReconResult(
            distilled_text="",
            lines=[],
            line_count=0,
            max_lines=max_l,
            input_chars=input_chars,
            output_chars=0,
            compression_ratio=ratio,
            evidence_id=ev_id,
        )

    # Expand mega single-line logs into candidate clauses without splitting canonical IDs
    raw_lines: list[str] = []
    for raw_ln in raw_text.splitlines():
        s_ln = raw_ln.strip()
        if not s_ln:
            continue
        raw_lines.extend(_split_long_recon_line(s_ln))

    deduped: list[tuple[int, int, str]] = []
    seen_norm: set[str] = set()
    for orig_idx, cand in enumerate(raw_lines):
        norm = " ".join(cand.split())
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        sc = _score_recon_line(norm)
        if sc < 0 and len(raw_lines) > 1:
            continue
        deduped.append((sc, orig_idx, norm))

    if not deduped:
        first_norm = " ".join(raw_text.split())[:120]
        deduped = [(0, 0, first_norm)]

    # Rank by (-score, orig_idx)
    ranked = sorted(deduped, key=lambda item: (-item[0], item[1]))

    # Enforce >= 100:1 char budget on >= 10KB logs while keeping canonical IDs intact
    if input_chars >= 10_000:
        total_char_budget = input_chars // 100
        per_line_cap = min(140, total_char_budget)
    else:
        total_char_budget = max(160, input_chars)
        per_line_cap = 160

    chosen_with_idx: list[tuple[int, str]] = []
    used_chars = 0
    for _sc, orig_idx, text_line in ranked:
        if len(chosen_with_idx) >= max_l:
            break
        remaining_budget = (
            total_char_budget - used_chars - (1 if chosen_with_idx else 0)
        )
        if chosen_with_idx and remaining_budget < 24:
            break
        line_cap = (
            min(per_line_cap, max(24, remaining_budget))
            if chosen_with_idx
            else min(per_line_cap, total_char_budget)
        )
        compacted = _compact_line_preserving_ids(text_line, line_cap)
        proj_chars = used_chars + (1 if chosen_with_idx else 0) + len(compacted)
        if input_chars >= 10_000 and proj_chars > total_char_budget:
            continue
        chosen_with_idx.append((orig_idx, compacted))
        used_chars = proj_chars

    chosen_with_idx.sort(key=lambda item: item[0])
    final_lines = [ln for _, ln in chosen_with_idx]
    distilled_text = "\n".join(final_lines)
    output_chars = len(distilled_text)
    compression_ratio = round(input_chars / max(1, output_chars), 2)

    return DistilledReconResult(
        distilled_text=distilled_text,
        lines=final_lines,
        line_count=len(final_lines),
        max_lines=max_l,
        input_chars=input_chars,
        output_chars=output_chars,
        compression_ratio=compression_ratio,
        evidence_id=ev_id,
    )


def distill_recon_text(raw_text: str, max_lines: int = 10) -> str:
    """Return plain distilled text string for callers expecting str."""
    return str(distill_recon_output(raw_text, max_lines=max_lines)["distilled_text"])
