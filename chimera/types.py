"""Canonical shared enums, constants, ID helpers, and dataclasses for Chimera."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Union

# Canonical Regex Patterns (ARCHITECTURE_DESIGN.md § 4.4, § 6.2, § 6.3)
EVIDENCE_ID_PATTERN: str = r"^ev_[a-f0-9]{64}$"
OBLIGATION_ID_PATTERN: str = r"^obl_[a-f0-9]{8,64}$"
UNKNOWN_ID_PATTERN: str = r"^unk_[a-f0-9]{64}$"
SHA256_HEX_PATTERN: str = r"^[a-f0-9]{64}$"

EVIDENCE_ID_RE: re.Pattern[str] = re.compile(r"^ev_[a-f0-9]{64}\Z")
OBLIGATION_ID_RE: re.Pattern[str] = re.compile(r"^obl_[a-f0-9]{8,64}\Z")
UNKNOWN_ID_RE: re.Pattern[str] = re.compile(r"^unk_[a-f0-9]{64}\Z")
SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[a-f0-9]{64}\Z")

# Architectural Bounds (ARCHITECTURE_DESIGN.md § 4.2, § 7)
MAX_TOOL_RESULT_BYTES: int = 16384
TERMUX_MAX_LOCAL_MODEL_BILLIONS: float = 1.5
TERMUX_DEFAULT_MAX_RSS_MB: int = 250
TERMUX_MAX_WORKERS: int = 4

# Authority & Confidence Rank Hierarchies (ARCHITECTURE_DESIGN.md § 3.3, § 4.4, § 6.2, § 6.3)
AUTHORITY_RANK: dict[str, int] = {
    "shipped-artifact": 5,
    "controlled-replay": 4,
    "historical-reference": 3,
    "external-service": 2,
    "analyst-inference": 1,
}

CONFIDENCE_RANK: dict[str, int] = {
    "observed": 3,
    "derived": 2,
    "inferred": 1,
}

VALID_AUTHORITIES: tuple[str, ...] = tuple(AUTHORITY_RANK.keys())
VALID_CONFIDENCES: tuple[str, ...] = tuple(CONFIDENCE_RANK.keys())
VALID_GATE_IDS: tuple[str, ...] = ("G0", "G1", "G2", "G3", "G4")
VALID_OBLIGATION_STATUSES: tuple[str, ...] = ("PENDING", "VERIFIED", "UNKNOWN")
VALID_UNKNOWN_STATUSES: tuple[str, ...] = ("OPEN", "PROBING", "RESOLVED")
VALID_UNKNOWN_REASONS: tuple[str, ...] = (
    "missing_evidence",
    "insufficient_authority",
    "contradiction",
    "stale_artifact",
    "tool_failure",
)


class ProvenanceLevel(str, Enum):
    """Information provenance and taint-quarantine level."""

    USER_DIRECT = "user_direct"
    REA_VERIFIED = "rea_verified"
    UNTRUSTED_TAINTED = "untrusted_tainted"

    def __str__(self) -> str:
        return self.value

    def __format__(self, spec: str) -> str:
        return format(self.value, spec)

    @property
    def is_trusted_for_memory(self) -> bool:
        return self in (ProvenanceLevel.USER_DIRECT, ProvenanceLevel.REA_VERIFIED)

    @classmethod
    def coerce(
        cls,
        value: Union["ProvenanceLevel", str, None],
        default: Optional["ProvenanceLevel"] = None,
    ) -> "ProvenanceLevel":
        if value is None:
            return cls.USER_DIRECT if default is None else default
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value.strip().lower())
        raise ValueError(f"Invalid ProvenanceLevel: {value!r}")


class Role(str, Enum):
    """Canonical conversation message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

    def __str__(self) -> str:
        return self.value

    def __format__(self, spec: str) -> str:
        return format(self.value, spec)

    @classmethod
    def coerce_str(cls, value: Union["Role", str]) -> str:
        if isinstance(value, cls):
            return value.value
        if isinstance(value, str):
            return cls(value.strip().lower()).value
        raise ValueError(f"Invalid Role: {value!r}")


def utc_now_iso() -> str:
    """Return UTC ISO-8601 timestamp formatted as YYYY-MM-DDTHH:MM:SSZ."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mint_evidence_id(payload: Union[bytes, str]) -> tuple[str, str]:
    """Compute SHA-256 over UTF-8/raw bytes and return ('ev_<64hex>', '<64hex>')."""
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    else:
        raise TypeError(f"payload must be bytes or str, got {type(payload).__name__}")
    digest = hashlib.sha256(raw).hexdigest()
    return f"ev_{digest}", digest


def _safe_value_preview(value: Any) -> str:
    """Format an arbitrary Python value safely without huge-int ValueError crashes."""
    if isinstance(value, bool):
        return repr(value)
    if isinstance(value, int) and abs(value).bit_length() > 1024:
        sign = "-" if value < 0 else ""
        return f"<{sign}int bit_length={abs(value).bit_length()}>"
    try:
        rendered = repr(value)
    except Exception:
        return f"<{type(value).__name__} object>"
    return rendered if len(rendered) <= 160 else rendered[:157] + "..."


def _require_non_bool_int(value: Any, field_name: str) -> int:
    """Validate that value is a genuine int and strictly not a bool."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{field_name} must be an integer (not bool), got {_safe_value_preview(value)}"
        )
    return int(value)


def _require_non_str_sequence(value: Any, field_name: str) -> list[Any]:
    """Validate that value is a non-string/bytes Sequence (or None -> [])."""
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(
        value, Sequence
    ):
        raise ValueError(
            f"{field_name} must be a non-string sequence, got {type(value).__name__}"
        )
    return list(value)


def _require_mapping_copy(value: Any, field_name: str) -> dict[str, Any]:
    """Validate that value is a Mapping (or None -> {}) and return a deep-copied dict."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(
            f"{field_name} must be a mapping, got {type(value).__name__}"
        )
    return copy.deepcopy(dict(value))


def mint_obligation_id(boundary: str, claim: str) -> str:
    """Mint deterministic collision-free obligation ID matching ^obl_[a-f0-9]{8,64}$."""
    if not isinstance(boundary, str) or not isinstance(claim, str):
        raise TypeError("boundary and claim must be strings")
    canonical = json.dumps([boundary, claim], separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"obl_{digest}"


def mint_unknown_id(obligation_id: str, boundary: str, reason: str) -> str:
    """Mint deterministic collision-free ResidualUnknown ID matching ^unk_[a-f0-9]{64}$."""
    if (
        not isinstance(obligation_id, str)
        or not isinstance(boundary, str)
        or not isinstance(reason, str)
    ):
        raise TypeError("obligation_id, boundary, and reason must be strings")
    canonical = json.dumps(
        [obligation_id, boundary, reason], separators=(",", ":"), ensure_ascii=False
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"unk_{digest}"


@dataclass
class Message:
    """Conversation message carrying provenance and optional tool/evidence linkage."""

    role: str
    content: str = ""
    provenance: ProvenanceLevel = ProvenanceLevel.USER_DIRECT
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    evidence_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.role = Role.coerce_str(self.role)
        self.content = "" if self.content is None else str(self.content)
        default_prov = (
            ProvenanceLevel.UNTRUSTED_TAINTED
            if self.role == Role.TOOL.value and self.provenance is None
            else ProvenanceLevel.USER_DIRECT
        )
        self.provenance = ProvenanceLevel.coerce(self.provenance, default_prov)
        if self.evidence_id is not None:
            if not isinstance(self.evidence_id, str) or not EVIDENCE_ID_RE.match(
                self.evidence_id
            ):
                raise ValueError(
                    f"Invalid evidence_id {self.evidence_id!r}; expected {EVIDENCE_ID_PATTERN}"
                )
        raw_tcs = _require_non_str_sequence(self.tool_calls, "Message.tool_calls")
        validated_tcs: list[dict[str, Any]] = []
        for tc in raw_tcs:
            if not isinstance(tc, Mapping):
                raise ValueError(
                    f"Message.tool_calls entries must be mappings, got {type(tc).__name__}"
                )
            validated_tcs.append(copy.deepcopy(dict(tc)))
        self.tool_calls = validated_tcs
        self.metadata = _require_mapping_copy(self.metadata, "Message.metadata")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "provenance": self.provenance.value,
            "tool_calls": copy.deepcopy(self.tool_calls),
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "evidence_id": self.evidence_id,
            "metadata": copy.deepcopy(self.metadata),
        }

    def to_openai_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }
        if self.tool_calls:
            payload["tool_calls"] = copy.deepcopy(self.tool_calls)
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload

    def to_schema_dict(self) -> dict[str, Any]:
        return self.to_openai_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Message":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"Message.from_dict requires a mapping, got {type(data).__name__}"
            )
        raw_role = data.get("role")
        role = Role.USER.value if raw_role is None else Role.coerce_str(raw_role)
        default_prov = (
            ProvenanceLevel.UNTRUSTED_TAINTED
            if role == Role.TOOL.value
            else ProvenanceLevel.USER_DIRECT
        )
        raw_prov = data.get("provenance")
        raw_tool_calls = _require_non_str_sequence(
            data.get("tool_calls"), "Message.tool_calls"
        )
        raw_meta = _require_mapping_copy(data.get("metadata"), "Message.metadata")
        return cls(
            role=role,
            content="" if data.get("content") is None else str(data.get("content")),
            provenance=ProvenanceLevel.coerce(raw_prov, default_prov),
            tool_calls=copy.deepcopy(raw_tool_calls),
            tool_call_id=(
                None
                if data.get("tool_call_id") is None
                else str(data.get("tool_call_id"))
            ),
            name=None if data.get("name") is None else str(data.get("name")),
            evidence_id=data.get("evidence_id"),
            metadata=raw_meta,
        )


@dataclass
class ParsedIntent:
    """Structured representation of a parsed user prompt at Layer 1 ingress."""

    raw_prompt: str
    sanitized_prompt: str
    query_type: str = "GENERAL"
    goals: list[str] = field(default_factory=list)
    target_paths: list[str] = field(default_factory=list)
    requires_tool: bool = False
    provenance: ProvenanceLevel = ProvenanceLevel.USER_DIRECT
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.raw_prompt = "" if self.raw_prompt is None else str(self.raw_prompt)
        self.sanitized_prompt = (
            "" if self.sanitized_prompt is None else str(self.sanitized_prompt)
        )
        self.query_type = (
            ("GENERAL" if self.query_type is None else str(self.query_type))
            .strip()
            .upper()
            or "GENERAL"
        )
        raw_goals = _require_non_str_sequence(self.goals, "ParsedIntent.goals")
        raw_paths = _require_non_str_sequence(
            self.target_paths, "ParsedIntent.target_paths"
        )
        self.goals = [str(g) for g in copy.deepcopy(raw_goals)]
        self.target_paths = [str(p) for p in copy.deepcopy(raw_paths)]
        self.requires_tool = (
            False if self.requires_tool is None else bool(self.requires_tool)
        )
        self.provenance = ProvenanceLevel.coerce(
            self.provenance, ProvenanceLevel.USER_DIRECT
        )
        self.metadata = _require_mapping_copy(self.metadata, "ParsedIntent.metadata")

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_prompt": self.raw_prompt,
            "sanitized_prompt": self.sanitized_prompt,
            "query_type": self.query_type,
            "goals": list(self.goals),
            "target_paths": list(self.target_paths),
            "requires_tool": self.requires_tool,
            "provenance": self.provenance.value,
            "metadata": copy.deepcopy(self.metadata),
        }

    def to_schema_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParsedIntent":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"ParsedIntent.from_dict requires a mapping, got {type(data).__name__}"
            )
        raw_val = data.get("raw_prompt")
        raw = "" if raw_val is None else str(raw_val)
        san_val = data.get("sanitized_prompt")
        sanitized = raw if san_val is None else str(san_val)
        qt_val = data.get("query_type")
        query_type = "GENERAL" if qt_val is None else str(qt_val)
        req_val = data.get("requires_tool")
        raw_goals = _require_non_str_sequence(data.get("goals"), "ParsedIntent.goals")
        raw_paths = _require_non_str_sequence(
            data.get("target_paths"), "ParsedIntent.target_paths"
        )
        raw_meta = _require_mapping_copy(data.get("metadata"), "ParsedIntent.metadata")
        return cls(
            raw_prompt=raw,
            sanitized_prompt=sanitized,
            query_type=query_type,
            goals=[str(g) for g in raw_goals],
            target_paths=[str(p) for p in raw_paths],
            requires_tool=False if req_val is None else bool(req_val),
            provenance=ProvenanceLevel.coerce(
                data.get("provenance"), ProvenanceLevel.USER_DIRECT
            ),
            metadata=raw_meta,
        )


@dataclass
class ToolSpec:
    """Tool/MCP declaration unified across static REA schemas, live MCP, and managed tools."""

    name: str
    description: str
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    source: str = "builtin"
    transport: str = "inprocess"
    is_polling: bool = False
    timeout_sec: float = 60.0
    handler: Optional[Any] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name is None:
            raise ValueError("ToolSpec.name must be non-empty")
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("ToolSpec.name must be non-empty")
        self.description = "" if self.description is None else str(self.description)
        if self.parameters is None:
            self.parameters = {"type": "object", "properties": {}}
        elif isinstance(self.parameters, Mapping):
            self.parameters = copy.deepcopy(dict(self.parameters))
        else:
            raise ValueError(
                f"ToolSpec.parameters must be a mapping, got {type(self.parameters).__name__}"
            )
        self.source = (
            "builtin"
            if self.source is None
            else (str(self.source).strip() or "builtin")
        )
        self.transport = (
            "inprocess"
            if self.transport is None
            else (str(self.transport).strip() or "inprocess")
        )
        self.metadata = _require_mapping_copy(self.metadata, "ToolSpec.metadata")
        if self.metadata.get("polling") is True:
            self.is_polling = True
        else:
            self.is_polling = bool(self.is_polling)
        if self.is_polling:
            self.metadata.setdefault("polling", True)
        if isinstance(self.timeout_sec, bool) or not isinstance(
            self.timeout_sec, (int, float)
        ):
            raise ValueError(
                f"ToolSpec.timeout_sec must be a finite number > 0, got {_safe_value_preview(self.timeout_sec)}"
            )
        try:
            timeout_f = float(self.timeout_sec)
        except OverflowError as exc:
            raise ValueError(
                f"ToolSpec.timeout_sec overflows float: {_safe_value_preview(self.timeout_sec)}"
            ) from exc
        if not math.isfinite(timeout_f) or timeout_f <= 0.0:
            raise ValueError(
                f"ToolSpec.timeout_sec must be a finite number > 0, got {_safe_value_preview(self.timeout_sec)}"
            )
        self.timeout_sec = timeout_f

    def to_schema_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
        }

    def to_openai_tool_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": self.to_schema_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
            "source": self.source,
            "transport": self.transport,
            "is_polling": self.is_polling,
            "timeout_sec": self.timeout_sec,
            "has_handler": self.handler is not None,
            "metadata": copy.deepcopy(self.metadata),
        }
        if isinstance(self.handler, (str, Path)):
            result["handler_path"] = str(self.handler)
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToolSpec":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"ToolSpec.from_dict requires a mapping, got {type(data).__name__}"
            )
        if (
            "parameters" in data
            and data["parameters"] is not None
            and not isinstance(data["parameters"], Mapping)
        ):
            raise ValueError(
                f"ToolSpec.parameters must be a mapping, got {type(data['parameters']).__name__}"
            )
        if (
            "inputSchema" in data
            and data["inputSchema"] is not None
            and not isinstance(data["inputSchema"], Mapping)
        ):
            raise ValueError(
                f"ToolSpec.inputSchema must be a mapping, got {type(data['inputSchema']).__name__}"
            )
        raw_params = data.get("parameters")
        if raw_params is None:
            raw_params = data.get("inputSchema")
        params = (
            copy.deepcopy(dict(raw_params))
            if isinstance(raw_params, Mapping)
            else {"type": "object", "properties": {}}
        )
        raw_meta = data.get("metadata")
        if raw_meta is not None and not isinstance(raw_meta, Mapping):
            raise ValueError(
                f"ToolSpec.metadata must be a mapping, got {type(raw_meta).__name__}"
            )
        meta = copy.deepcopy(dict(raw_meta or {}))
        known_keys = {
            "name",
            "description",
            "parameters",
            "inputSchema",
            "source",
            "transport",
            "is_polling",
            "timeout_sec",
            "handler",
            "handler_path",
            "has_handler",
            "metadata",
        }
        for key, val in data.items():
            if key not in known_keys:
                meta.setdefault(key, copy.deepcopy(val))
        handler = data.get("handler")
        if handler is None and data.get("handler_path") is not None:
            handler = str(data["handler_path"])
        raw_polling = data.get("is_polling")
        is_polling = bool(
            (False if raw_polling is None else raw_polling)
            or meta.get("polling") is True
        )
        raw_timeout: Any = (
            60.0 if data.get("timeout_sec") is None else data["timeout_sec"]
        )
        raw_name = data.get("name")
        if raw_name is None:
            raise ValueError("ToolSpec.name must be non-empty")
        raw_desc = data.get("description")
        raw_source = data.get("source")
        raw_transport = data.get("transport")
        return cls(
            name=str(raw_name),
            description="" if raw_desc is None else str(raw_desc),
            parameters=params,
            source="builtin" if raw_source is None else str(raw_source),
            transport="inprocess" if raw_transport is None else str(raw_transport),
            is_polling=is_polling,
            timeout_sec=raw_timeout,
            handler=handler,
            metadata=meta,
        )


@dataclass
class ToolResult:
    """Process-isolated tool execution outcome stamped with taint provenance."""

    tool_name: str
    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    killed_pgid: Optional[int] = None
    retryable: bool = False
    truncated: bool = False
    byte_length: int = 0
    evidence_id: Optional[str] = None
    provenance: ProvenanceLevel = ProvenanceLevel.UNTRUSTED_TAINTED
    structured_data: Any = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.tool_name is None:
            raise ValueError("ToolResult.tool_name must be non-empty")
        self.tool_name = str(self.tool_name)
        self.success = bool(self.success)
        self.stdout = "" if self.stdout is None else str(self.stdout)
        self.stderr = "" if self.stderr is None else str(self.stderr)
        self.exit_code = _require_non_bool_int(self.exit_code, "ToolResult.exit_code")
        self.timed_out = bool(self.timed_out)
        self.killed_pgid = (
            _require_non_bool_int(self.killed_pgid, "ToolResult.killed_pgid")
            if self.killed_pgid is not None
            else None
        )
        self.retryable = bool(self.retryable)
        self.truncated = bool(self.truncated)
        if self.evidence_id is not None:
            if not isinstance(self.evidence_id, str) or not EVIDENCE_ID_RE.match(
                self.evidence_id
            ):
                raise ValueError(
                    f"Invalid evidence_id {self.evidence_id!r}; expected {EVIDENCE_ID_PATTERN}"
                )
        self.provenance = ProvenanceLevel.coerce(
            self.provenance, ProvenanceLevel.UNTRUSTED_TAINTED
        )
        self.structured_data = copy.deepcopy(self.structured_data)
        self.error = None if self.error is None else str(self.error)
        raw_byte_len = _require_non_bool_int(self.byte_length, "ToolResult.byte_length")
        if raw_byte_len < 0:
            raise ValueError(
                f"ToolResult.byte_length must be >= 0, got {raw_byte_len!r}"
            )
        if raw_byte_len == 0 and self.stdout:
            self.byte_length = len(self.stdout.encode("utf-8", errors="replace"))
        else:
            self.byte_length = raw_byte_len

    @property
    def content(self) -> str:
        if self.stdout:
            return self.stdout
        if self.error:
            return self.error
        return self.stderr

    def to_message(self, tool_call_id: Optional[str] = None) -> Message:
        return Message(
            role=Role.TOOL.value,
            content=self.content,
            provenance=self.provenance,
            tool_call_id=tool_call_id,
            name=self.tool_name,
            evidence_id=self.evidence_id,
            metadata={
                "success": self.success,
                "exit_code": self.exit_code,
                "timed_out": self.timed_out,
                "truncated": self.truncated,
                "byte_length": self.byte_length,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "killed_pgid": self.killed_pgid,
            "retryable": self.retryable,
            "truncated": self.truncated,
            "byte_length": self.byte_length,
            "evidence_id": self.evidence_id,
            "provenance": self.provenance.value,
            "structured_data": copy.deepcopy(self.structured_data),
            "error": self.error,
        }

    def to_schema_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToolResult":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"ToolResult.from_dict requires a mapping, got {type(data).__name__}"
            )
        if "tool_name" not in data or data["tool_name"] is None:
            raise ValueError("ToolResult.tool_name is required")
        if "success" not in data or data["success"] is None:
            raise ValueError("ToolResult.success is required")
        raw_exit: Any = 0 if data.get("exit_code") is None else data["exit_code"]
        raw_bytes: Any = 0 if data.get("byte_length") is None else data["byte_length"]
        return cls(
            tool_name=str(data["tool_name"]),
            success=bool(data["success"]),
            stdout="" if data.get("stdout") is None else str(data.get("stdout")),
            stderr="" if data.get("stderr") is None else str(data.get("stderr")),
            exit_code=raw_exit,
            timed_out=(
                False if data.get("timed_out") is None else bool(data.get("timed_out"))
            ),
            killed_pgid=data.get("killed_pgid"),
            retryable=(
                False if data.get("retryable") is None else bool(data.get("retryable"))
            ),
            truncated=(
                False if data.get("truncated") is None else bool(data.get("truncated"))
            ),
            byte_length=raw_bytes,
            evidence_id=data.get("evidence_id"),
            provenance=ProvenanceLevel.coerce(
                data.get("provenance"), ProvenanceLevel.UNTRUSTED_TAINTED
            ),
            structured_data=copy.deepcopy(data.get("structured_data")),
            error=None if data.get("error") is None else str(data.get("error")),
        )


@dataclass
class GateVerdict:
    """Outcome emitted by sequential Quality Gates G0 through G4."""

    gate_id: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    remediation: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gate_id is None:
            raise ValueError(
                f"Invalid gate_id {self.gate_id!r}; expected one of {VALID_GATE_IDS}"
            )
        self.gate_id = str(self.gate_id).strip().upper()
        if self.gate_id not in VALID_GATE_IDS:
            raise ValueError(
                f"Invalid gate_id {self.gate_id!r}; expected one of {VALID_GATE_IDS}"
            )
        self.passed = bool(self.passed)
        raw_reasons = _require_non_str_sequence(self.reasons, "GateVerdict.reasons")
        self.reasons = [str(r) for r in copy.deepcopy(raw_reasons)]
        self.remediation = None if self.remediation is None else str(self.remediation)
        self.details = _require_mapping_copy(self.details, "GateVerdict.details")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "remediation": self.remediation,
            "details": copy.deepcopy(self.details),
        }

    def to_schema_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateVerdict":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"GateVerdict.from_dict requires a mapping, got {type(data).__name__}"
            )
        if "gate_id" not in data or data["gate_id"] is None:
            raise ValueError("GateVerdict.gate_id is required")
        if "passed" not in data or data["passed"] is None:
            raise ValueError("GateVerdict.passed is required")
        raw_reasons = _require_non_str_sequence(
            data.get("reasons"), "GateVerdict.reasons"
        )
        raw_details = _require_mapping_copy(
            data.get("details"), "GateVerdict.details"
        )
        return cls(
            gate_id=str(data["gate_id"]),
            passed=bool(data["passed"]),
            reasons=raw_reasons,
            remediation=(
                None
                if data.get("remediation") is None
                else str(data.get("remediation"))
            ),
            details=raw_details,
        )


@dataclass
class EvidenceRecord:
    """SHA-256 digested Evidence Bundle record stored in Layer 4."""

    evidence_id: str
    sha256: str
    authority: str = "shipped-artifact"
    confidence: str = "observed"
    operation: str = "generic"
    subject_path: Optional[str] = None
    payload_text: str = ""
    byte_length: int = 0
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not EVIDENCE_ID_RE.match(
            self.evidence_id
        ):
            raise ValueError(
                f"Invalid evidence_id {self.evidence_id!r}; expected {EVIDENCE_ID_PATTERN}"
            )
        if not isinstance(self.sha256, str) or not SHA256_HEX_RE.match(self.sha256):
            raise ValueError(
                f"Invalid sha256 {self.sha256!r}; expected {SHA256_HEX_PATTERN}"
            )
        if self.authority not in AUTHORITY_RANK:
            raise ValueError(
                f"Invalid authority {self.authority!r}; expected one of {VALID_AUTHORITIES}"
            )
        if self.confidence not in CONFIDENCE_RANK:
            raise ValueError(
                f"Invalid confidence {self.confidence!r}; expected one of {VALID_CONFIDENCES}"
            )
        self.operation = str(self.operation or "generic")
        self.payload_text = "" if self.payload_text is None else str(self.payload_text)
        raw_byte_len = _require_non_bool_int(
            self.byte_length, "EvidenceRecord.byte_length"
        )
        if raw_byte_len < 0:
            raise ValueError(
                f"EvidenceRecord.byte_length must be >= 0, got {_safe_value_preview(raw_byte_len)}"
            )
        if raw_byte_len == 0 and self.payload_text:
            self.byte_length = len(self.payload_text.encode("utf-8", errors="replace"))
        else:
            self.byte_length = raw_byte_len
        if not self.created_at:
            self.created_at = utc_now_iso()
        self.metadata = _require_mapping_copy(self.metadata, "EvidenceRecord.metadata")

    @property
    def authority_rank(self) -> int:
        return AUTHORITY_RANK[self.authority]

    @property
    def confidence_rank(self) -> int:
        return CONFIDENCE_RANK[self.confidence]

    def to_retained_ref(
        self, view_offset: int = 0, view_limit: int = 200
    ) -> dict[str, Any]:
        """Emit a Section 6.2 retained-evidence reference pointer."""
        return {
            "kind": "retained-evidence",
            "evidence_id": self.evidence_id,
            "authority": self.authority,
            "confidence": self.confidence,
            "view_offset": view_offset,
            "view_limit": view_limit,
        }

    def to_schema_dict(self) -> dict[str, Any]:
        return self.to_retained_ref()

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "sha256": self.sha256,
            "authority": self.authority,
            "confidence": self.confidence,
            "operation": self.operation,
            "subject_path": self.subject_path,
            "payload_text": self.payload_text,
            "byte_length": self.byte_length,
            "created_at": self.created_at,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvidenceRecord":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"EvidenceRecord.from_dict requires a mapping, got {type(data).__name__}"
            )
        if "evidence_id" not in data or data["evidence_id"] is None:
            raise ValueError("EvidenceRecord.evidence_id is required")
        if "sha256" not in data or data["sha256"] is None:
            raise ValueError("EvidenceRecord.sha256 is required")
        raw_bytes: Any = 0 if data.get("byte_length") is None else data["byte_length"]
        raw_meta = data.get("metadata")
        if raw_meta is not None and not isinstance(raw_meta, Mapping):
            raise ValueError("EvidenceRecord.metadata must be a mapping")
        return cls(
            evidence_id=data["evidence_id"],
            sha256=data["sha256"],
            authority=(
                "shipped-artifact"
                if data.get("authority") is None
                else str(data.get("authority"))
            ),
            confidence=(
                "observed"
                if data.get("confidence") is None
                else str(data.get("confidence"))
            ),
            operation=(
                "generic"
                if data.get("operation") is None
                else str(data.get("operation"))
            ),
            subject_path=(
                None
                if data.get("subject_path") is None
                else str(data.get("subject_path"))
            ),
            payload_text=(
                "" if data.get("payload_text") is None else str(data.get("payload_text"))
            ),
            byte_length=raw_bytes,
            created_at=(
                "" if data.get("created_at") is None else str(data.get("created_at"))
            ),
            metadata=copy.deepcopy(dict(raw_meta or {})),
        )


@dataclass
class ObligationRecord:
    """Deterministic Reconstruction Obligation Ledger record (Section 6.3)."""

    obligation_id: str
    boundary: str
    claim: str
    required_authority: str = "shipped-artifact"
    supporting_evidence: list[str] = field(default_factory=list)
    residual_unknowns: list[str] = field(default_factory=list)
    status: str = "PENDING"
    artifact_path: Optional[str] = None
    artifact_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.obligation_id, str) or not OBLIGATION_ID_RE.match(
            self.obligation_id
        ):
            raise ValueError(
                f"Invalid obligation_id {self.obligation_id!r}; expected {OBLIGATION_ID_PATTERN}"
            )
        if self.boundary is None:
            raise ValueError("ObligationRecord.boundary must be non-empty")
        if self.claim is None:
            raise ValueError("ObligationRecord.claim must be non-empty")
        self.boundary = str(self.boundary).strip()
        self.claim = str(self.claim).strip()
        if not self.boundary:
            raise ValueError("ObligationRecord.boundary must be non-empty")
        if not self.claim:
            raise ValueError("ObligationRecord.claim must be non-empty")
        if self.required_authority not in AUTHORITY_RANK:
            raise ValueError(
                f"Invalid required_authority {self.required_authority!r}; "
                f"expected one of {VALID_AUTHORITIES}"
            )
        if self.status is None:
            raise ValueError(
                f"Invalid status None; expected one of {VALID_OBLIGATION_STATUSES}"
            )
        self.status = str(self.status).strip().upper()
        if self.status not in VALID_OBLIGATION_STATUSES:
            raise ValueError(
                f"Invalid status {self.status!r}; expected one of {VALID_OBLIGATION_STATUSES}"
            )
        raw_ev_seq = _require_non_str_sequence(
            self.supporting_evidence, "ObligationRecord.supporting_evidence"
        )
        validated_ev: list[str] = []
        for ev in raw_ev_seq:
            if not isinstance(ev, str) or not EVIDENCE_ID_RE.match(ev):
                raise ValueError(
                    f"Invalid supporting_evidence ID {_safe_value_preview(ev)}; expected {EVIDENCE_ID_PATTERN}"
                )
            validated_ev.append(ev)
        self.supporting_evidence = validated_ev

        raw_unk_seq = _require_non_str_sequence(
            self.residual_unknowns, "ObligationRecord.residual_unknowns"
        )
        validated_unk: list[str] = []
        for unk in raw_unk_seq:
            if not isinstance(unk, str) or not UNKNOWN_ID_RE.match(unk):
                raise ValueError(
                    f"Invalid residual_unknowns ID {_safe_value_preview(unk)}; expected {UNKNOWN_ID_PATTERN}"
                )
            validated_unk.append(unk)
        self.residual_unknowns = validated_unk

        if self.artifact_path is not None:
            self.artifact_path = str(self.artifact_path)

        if self.artifact_sha256 is not None:
            if not isinstance(self.artifact_sha256, str) or not SHA256_HEX_RE.match(
                self.artifact_sha256
            ):
                raise ValueError(
                    f"Invalid artifact_sha256 {self.artifact_sha256!r}; expected 64 lowercase hex chars"
                )

    def to_schema_dict(self, include_internal: bool = False) -> dict[str, Any]:
        """Emit the canonical 7-key Section 6.3 Obligation Ledger Record."""
        payload: dict[str, Any] = {
            "obligation_id": self.obligation_id,
            "boundary": self.boundary,
            "claim": self.claim,
            "required_authority": self.required_authority,
            "supporting_evidence": list(self.supporting_evidence),
            "residual_unknowns": list(self.residual_unknowns),
            "status": self.status,
        }
        if include_internal:
            payload["artifact_path"] = self.artifact_path
            payload["artifact_sha256"] = self.artifact_sha256
        return payload

    def to_dict(self, include_null_tracking: bool = False) -> dict[str, Any]:
        payload = self.to_schema_dict(include_internal=False)
        if self.artifact_path is not None or include_null_tracking:
            payload["artifact_path"] = self.artifact_path
        if self.artifact_sha256 is not None or include_null_tracking:
            payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ObligationRecord":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"ObligationRecord.from_dict requires a mapping, got {type(data).__name__}"
            )
        if "obligation_id" not in data or data["obligation_id"] is None:
            raise ValueError("ObligationRecord.obligation_id is required")
        if "boundary" not in data or data["boundary"] is None:
            raise ValueError("ObligationRecord.boundary is required")
        if "claim" not in data or data["claim"] is None:
            raise ValueError("ObligationRecord.claim is required")
        raw_ev = _require_non_str_sequence(
            data.get("supporting_evidence"), "ObligationRecord.supporting_evidence"
        )
        raw_unk = _require_non_str_sequence(
            data.get("residual_unknowns"), "ObligationRecord.residual_unknowns"
        )
        return cls(
            obligation_id=data["obligation_id"],
            boundary=str(data["boundary"]),
            claim=str(data["claim"]),
            required_authority=(
                "shipped-artifact"
                if data.get("required_authority") is None
                else str(data.get("required_authority"))
            ),
            supporting_evidence=raw_ev,
            residual_unknowns=raw_unk,
            status=(
                "PENDING" if data.get("status") is None else str(data.get("status"))
            ),
            artifact_path=(
                None
                if data.get("artifact_path") is None
                else str(data.get("artifact_path"))
            ),
            artifact_sha256=data.get("artifact_sha256"),
        )


@dataclass
class ResidualUnknown:
    """Explicit fail-closed Residual Unknown state machine record."""

    unknown_id: str
    obligation_id: str
    boundary: str
    reason: str
    recommended_probe: str = "ExplorerSubagent"
    status: str = "OPEN"
    resolved_by_evidence: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.unknown_id, str) or not UNKNOWN_ID_RE.match(
            self.unknown_id
        ):
            raise ValueError(
                f"Invalid unknown_id {self.unknown_id!r}; expected {UNKNOWN_ID_PATTERN}"
            )
        if not isinstance(self.obligation_id, str) or not OBLIGATION_ID_RE.match(
            self.obligation_id
        ):
            raise ValueError(
                f"Invalid obligation_id {self.obligation_id!r}; expected {OBLIGATION_ID_PATTERN}"
            )
        if self.boundary is None:
            raise ValueError("ResidualUnknown.boundary must be non-empty")
        if self.reason is None:
            raise ValueError("ResidualUnknown.reason must be non-empty")
        if self.recommended_probe is None:
            raise ValueError("ResidualUnknown.recommended_probe must be non-empty")
        if self.status is None:
            raise ValueError(
                f"Invalid ResidualUnknown status None; expected one of {VALID_UNKNOWN_STATUSES}"
            )
        self.boundary = str(self.boundary).strip()
        self.reason = str(self.reason).strip()
        self.recommended_probe = str(self.recommended_probe).strip()
        if not self.boundary:
            raise ValueError("ResidualUnknown.boundary must be non-empty")
        if not self.reason:
            raise ValueError("ResidualUnknown.reason must be non-empty")
        if not self.recommended_probe:
            raise ValueError("ResidualUnknown.recommended_probe must be non-empty")
        self.status = str(self.status).strip().upper()
        if self.status not in VALID_UNKNOWN_STATUSES:
            raise ValueError(
                f"Invalid ResidualUnknown status {self.status!r}; "
                f"expected one of {VALID_UNKNOWN_STATUSES}"
            )
        if self.resolved_by_evidence is not None:
            if not isinstance(
                self.resolved_by_evidence, str
            ) or not EVIDENCE_ID_RE.match(self.resolved_by_evidence):
                raise ValueError(
                    f"Invalid resolved_by_evidence {self.resolved_by_evidence!r}; "
                    f"expected {EVIDENCE_ID_PATTERN}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "unknown_id": self.unknown_id,
            "obligation_id": self.obligation_id,
            "boundary": self.boundary,
            "reason": self.reason,
            "recommended_probe": self.recommended_probe,
            "status": self.status,
            "resolved_by_evidence": self.resolved_by_evidence,
        }

    def to_schema_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ResidualUnknown":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"ResidualUnknown.from_dict requires a mapping, got {type(data).__name__}"
            )
        if "unknown_id" not in data or data["unknown_id"] is None:
            raise ValueError("ResidualUnknown.unknown_id is required")
        if "obligation_id" not in data or data["obligation_id"] is None:
            raise ValueError("ResidualUnknown.obligation_id is required")
        if "boundary" not in data or data["boundary"] is None:
            raise ValueError("ResidualUnknown.boundary is required")
        if "reason" not in data or data["reason"] is None:
            raise ValueError("ResidualUnknown.reason is required")
        return cls(
            unknown_id=data["unknown_id"],
            obligation_id=data["obligation_id"],
            boundary=str(data["boundary"]),
            reason=str(data["reason"]),
            recommended_probe=(
                "ExplorerSubagent"
                if data.get("recommended_probe") is None
                else str(data.get("recommended_probe"))
            ),
            status="OPEN" if data.get("status") is None else str(data.get("status")),
            resolved_by_evidence=data.get("resolved_by_evidence"),
        )
