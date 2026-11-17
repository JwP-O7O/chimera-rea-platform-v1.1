"""Zero-dependency Draft 2020-12 JSON Schema validator, Section 6 contracts, and YAML parser."""

from __future__ import annotations

import functools
import math
import re
import urllib.parse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Collection, Mapping, Optional, Union

from .types import (
    VALID_AUTHORITIES,
    VALID_CONFIDENCES,
    VALID_OBLIGATION_STATUSES,
    VALID_UNKNOWN_STATUSES,
)

AUTHORITY_VALUES: tuple[str, ...] = VALID_AUTHORITIES
CONFIDENCE_VALUES: tuple[str, ...] = VALID_CONFIDENCES

ALLOWED_IPC_ACTIONS: frozenset[str] = frozenset(
    {
        "inspect_report",
        "verify_evidence",
        "continue_loop",
        "fix_regression",
        "abort",
        "escalate",
        "probe_unknown",
        "complete_task",
        "acknowledge",
    }
)

RETAINED_EVIDENCE_REF_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["kind", "evidence_id", "authority", "confidence"],
    "properties": {
        "kind": {"type": "string", "const": "retained-evidence"},
        "evidence_id": {"type": "string", "pattern": r"^ev_[a-f0-9]{64}$"},
        "authority": {"type": "string", "enum": list(AUTHORITY_VALUES)},
        "confidence": {"type": "string", "enum": list(CONFIDENCE_VALUES)},
        "view_offset": {"type": "integer", "minimum": 0},
        "view_limit": {"type": "integer", "minimum": 1, "maximum": 500},
    },
    "additionalProperties": False,
}

OBLIGATION_RECORD_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": [
        "obligation_id",
        "boundary",
        "claim",
        "required_authority",
        "supporting_evidence",
        "residual_unknowns",
        "status",
    ],
    "properties": {
        "obligation_id": {"type": "string", "pattern": r"^obl_[a-f0-9]{8,64}$"},
        "boundary": {"type": "string", "minLength": 1},
        "claim": {"type": "string", "minLength": 1},
        "required_authority": {"type": "string", "enum": list(AUTHORITY_VALUES)},
        "supporting_evidence": {
            "type": "array",
            "items": {"type": "string", "pattern": r"^ev_[a-f0-9]{64}$"},
        },
        "residual_unknowns": {
            "type": "array",
            "items": {"type": "string", "pattern": r"^unk_[a-f0-9]{64}$"},
        },
        "status": {"type": "string", "enum": list(VALID_OBLIGATION_STATUSES)},
        "artifact_path": {
            "anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]
        },
        "artifact_sha256": {
            "anyOf": [
                {"type": "string", "pattern": r"^[a-f0-9]{64}$"},
                {"type": "null"},
            ]
        },
    },
    "additionalProperties": False,
}

RESIDUAL_UNKNOWN_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": [
        "unknown_id",
        "obligation_id",
        "boundary",
        "reason",
        "recommended_probe",
        "status",
    ],
    "properties": {
        "unknown_id": {"type": "string", "pattern": r"^unk_[a-f0-9]{64}$"},
        "obligation_id": {"type": "string", "pattern": r"^obl_[a-f0-9]{8,64}$"},
        "boundary": {"type": "string", "minLength": 1},
        "reason": {"type": "string", "minLength": 1},
        "recommended_probe": {"type": "string", "minLength": 1},
        "status": {"type": "string", "enum": list(VALID_UNKNOWN_STATUSES)},
        "resolved_by_evidence": {
            "anyOf": [
                {"type": "string", "pattern": r"^ev_[a-f0-9]{64}$"},
                {"type": "null"},
            ]
        },
    },
    "additionalProperties": False,
}

REA_EVIDENCE_ENVELOPE_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": [
        "evidence_id",
        "authority",
        "confidence",
        "operation",
        "normalized_result",
    ],
    "properties": {
        "evidence_id": {"type": "string", "pattern": r"^ev_[a-f0-9]{64}$"},
        "authority": {"type": "string", "enum": list(AUTHORITY_VALUES)},
        "confidence": {"type": "string", "enum": list(CONFIDENCE_VALUES)},
        "operation": {"type": "string", "minLength": 1},
        "normalized_result": {"type": "object"},
        "predicate_type": {"type": "string", "minLength": 1},
        "provider": {
            "type": "object",
            "required": ["id", "name"],
            "properties": {
                "id": {"type": "string", "minLength": 1},
                "name": {"type": "string", "minLength": 1},
                "version": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
        "subject": {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "digest": {
                            "type": "object",
                            "required": ["sha256"],
                            "properties": {
                                "sha256": {
                                    "type": "string",
                                    "pattern": r"^[a-f0-9]{64}$",
                                },
                                "sha1": {"type": ["string", "null"]},
                                "md5": {"type": ["string", "null"]},
                            },
                            "additionalProperties": False,
                        },
                        "local_path": {"type": ["string", "null"]},
                        "format": {"type": "string", "minLength": 1},
                        "architecture": {"type": ["string", "null"]},
                    },
                    "additionalProperties": False,
                },
                {"type": "null"},
            ]
        },
        "parameters": {"type": "object"},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "locations": {"type": "array", "items": {"type": "object"}},
        "evidence_links": {
            "type": "array",
            "items": {"type": "string", "pattern": r"^ev_[a-f0-9]{64}$"},
        },
        "analysis_profile": {"type": ["object", "null"]},
        "environment": {"type": ["object", "null"]},
        "relationship_coverage": {"type": ["object", "null"]},
        "raw_result": {},
        "caller_input_path": {"type": ["string", "null"]},
        "caller_input_paths": {"type": ["object", "null"]},
        "_meta": {"type": "object"},
    },
    "additionalProperties": False,
}

_UUID_FORMAT_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z"
)
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*\Z")
_MAX_VALIDATION_DEPTH: int = 200
_VALID_JSON_TYPES: frozenset[str] = frozenset(
    {"null", "boolean", "object", "array", "number", "string", "integer"}
)


class _SchemaError(Exception):
    """Internal exception raised when a JSON Schema definition itself is invalid."""


class _ValidationDepthError(Exception):
    """Internal exception raised when instance/schema traversal exceeds _MAX_VALIDATION_DEPTH."""


def _translate_ecma_end_anchors(pattern: str) -> str:
    """Translate unescaped ECMA-262 '$' outside '[...]' character classes into Python '\\Z'."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    in_char_class = False
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            out.append("\\")
            if i + 1 < n:
                out.append(pattern[i + 1])
                i += 2
            else:
                i += 1
            continue
        if in_char_class:
            if ch == "]":
                in_char_class = False
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            in_char_class = True
            out.append("[")
            i += 1
            if i < n and pattern[i] == "^":
                out.append("^")
                i += 1
            if i < n and pattern[i] == "]":
                out.append("]")
                i += 1
            continue
        if ch == "$":
            out.append(r"\Z")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


@functools.lru_cache(maxsize=512)
def _compile_regex(pattern: str) -> re.Pattern[str]:
    return re.compile(_translate_ecma_end_anchors(pattern))


def _is_json_integer(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value) and value.is_integer()
    return False


def _is_json_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _safe_repr(value: Any, *, _depth: int = 0) -> str:
    """Format arbitrary Python/JSON values safely in O(1) without huge-int crashes or DAG blowups."""
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        bit_len = abs(value).bit_length()
        if bit_len <= 1024:
            try:
                return repr(value)
            except ValueError:
                pass
        sign = "-" if value < 0 else ""
        return f"<{sign}int bit_length={bit_len}>"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return repr(value) if len(value) <= 120 else repr(value[:117] + "...")
    if isinstance(value, (bytes, bytearray)):
        preview = repr(bytes(value[:64]))
        return preview + ("..." if len(value) > 64 else "")
    if isinstance(value, list):
        if _depth >= 3:
            return f"[...({len(value)} items)]"
        parts = [_safe_repr(item, _depth=_depth + 1) for item in value[:4]]
        if len(value) > 4:
            parts.append("...")
        return "[" + ", ".join(parts) + "]"
    if isinstance(value, tuple):
        if _depth >= 3:
            return f"(...({len(value)} items))"
        parts = [_safe_repr(item, _depth=_depth + 1) for item in value[:4]]
        if len(value) > 4:
            parts.append("...")
        if len(value) == 1:
            return f"({parts[0]},)"
        return "(" + ", ".join(parts) + ")"
    if isinstance(value, Mapping):
        if _depth >= 3:
            return f"{{...({len(value)} keys)}}"
        parts = []
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 4:
                parts.append("...")
                break
            parts.append(
                f"{_safe_repr(k, _depth=_depth + 1)}: {_safe_repr(v, _depth=_depth + 1)}"
            )
        return "{" + ", ".join(parts) + "}"
    if isinstance(value, (set, frozenset)):
        if not value:
            return f"{type(value).__name__}()"
        if _depth >= 3:
            return f"{{{type(value).__name__}({len(value)} items)}}"
        parts = []
        for idx, item in enumerate(value):
            if idx >= 4:
                parts.append("...")
                break
            parts.append(_safe_repr(item, _depth=_depth + 1))
        return "{" + ", ".join(parts) + "}"
    try:
        rendered = repr(value)
    except Exception:
        return f"<{type(value).__name__} object>"
    return rendered if len(rendered) <= 160 else rendered[:157] + "..."


class _JsonCanonicalizer:
    """Hash-consing Draft 2020-12 DAG canonicalizer (`True != 1`, `1 == 1.0`, `-0.0 == 0`).

    Assigns each distinct JSON value an integer canonical ID in O(V + E) time and space
    so shared diamond DAGs never suffer O(2^depth) tuple allocation or hashing blowups.
    """

    __slots__ = ("_intern_table", "_obj_memo", "_pinned_refs", "_active_ids")

    def __init__(self) -> None:
        self._intern_table: dict[tuple[Any, ...], int] = {}
        self._obj_memo: dict[int, int] = {}
        self._pinned_refs: list[Any] = []
        self._active_ids: set[int] = set()

    def _intern(self, descriptor: tuple[Any, ...]) -> int:
        existing = self._intern_table.get(descriptor)
        if existing is not None:
            return existing
        cid = len(self._intern_table)
        self._intern_table[descriptor] = cid
        return cid

    def canonical_id(self, value: Any) -> int:
        if value is None:
            return self._intern(("null",))
        if isinstance(value, bool):
            return self._intern(("bool", value))
        if isinstance(value, int):
            return self._intern(("num_int", value))
        if isinstance(value, float):
            if not math.isfinite(value):
                return self._intern(("nonfinite", repr(value)))
            if value.is_integer():
                return self._intern(("num_int", int(value)))
            return self._intern(("num_float", value))
        if isinstance(value, str):
            return self._intern(("str", value))
        if isinstance(value, list):
            obj_id = id(value)
            cached = self._obj_memo.get(obj_id)
            if cached is not None:
                return cached
            if obj_id in self._active_ids:
                raise ValueError("Circular reference detected in JSON array")
            self._active_ids.add(obj_id)
            try:
                child_ids = tuple(self.canonical_id(item) for item in value)
            finally:
                self._active_ids.remove(obj_id)
            cid = self._intern(("arr", child_ids))
            self._obj_memo[obj_id] = cid
            self._pinned_refs.append(value)
            return cid
        if isinstance(value, Mapping):
            obj_id = id(value)
            cached = self._obj_memo.get(obj_id)
            if cached is not None:
                return cached
            if obj_id in self._active_ids:
                raise ValueError("Circular reference detected in JSON object")
            self._active_ids.add(obj_id)
            try:
                pairs = tuple(
                    sorted(
                        (self.canonical_id(k), self.canonical_id(v))
                        for k, v in value.items()
                    )
                )
            finally:
                self._active_ids.remove(obj_id)
            cid = self._intern(("obj", pairs))
            self._obj_memo[obj_id] = cid
            self._pinned_refs.append(value)
            return cid
        return self._intern(("other", id(type(value)), _safe_repr(value)))


def _matches_single_type(instance: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return instance is None
    if expected_type == "boolean":
        return isinstance(instance, bool)
    if expected_type == "integer":
        return _is_json_integer(instance)
    if expected_type == "number":
        return _is_json_number(instance)
    if expected_type == "string":
        return isinstance(instance, str)
    if expected_type == "array":
        return isinstance(instance, list)
    if expected_type == "object":
        return isinstance(instance, dict)
    return False


def _validate_format(instance: str, fmt: str) -> Optional[str]:
    if fmt == "uuid":
        if not _UUID_FORMAT_RE.match(instance):
            return f"string {_safe_repr(instance)} is not a valid 'uuid'"
        return None
    if fmt == "uri":
        if not instance or any(ch.isspace() or ord(ch) < 0x20 for ch in instance):
            return f"string {_safe_repr(instance)} is not a valid 'uri' (empty or contains whitespace/control chars)"
        try:
            parsed = urllib.parse.urlsplit(instance)
            _ = parsed.port
        except ValueError as exc:
            return f"string {_safe_repr(instance)} is not a valid 'uri' ({exc})"
        if not parsed.scheme or not _URI_SCHEME_RE.match(parsed.scheme):
            return f"string {_safe_repr(instance)} is not a valid 'uri' (missing or invalid scheme)"
        if "://" in instance and not parsed.netloc and parsed.scheme.lower() != "file":
            return f"string {_safe_repr(instance)} is not a valid 'uri' (missing authority/host)"
        if not (parsed.netloc or parsed.path):
            return f"string {_safe_repr(instance)} is not a valid 'uri' (missing netloc and path)"
        return None
    return None


def _resolve_local_ref(
    ref: str, root_schema: Union[Mapping[str, Any], bool]
) -> tuple[bool, Any, Optional[str]]:
    if not isinstance(ref, str) or not ref.startswith("#"):
        return (
            False,
            None,
            f"Unsupported external or malformed $ref {_safe_repr(ref)} (only local '#...' pointers supported)",
        )
    if ref == "#":
        return True, root_schema, None
    if not ref.startswith("#/"):
        return False, None, f"Unsupported local $ref anchor {_safe_repr(ref)}"
    target: Any = root_schema
    for raw_token in ref[2:].split("/"):
        token = urllib.parse.unquote(raw_token).replace("~1", "/").replace("~0", "~")
        if isinstance(target, Mapping) and token in target:
            target = target[token]
        elif isinstance(target, list):
            if not (
                token == "0"
                or (token.isascii() and token.isdigit() and not token.startswith("0"))
            ) or len(token) > 18:
                return (
                    False,
                    None,
                    f"Unresolvable $ref pointer {_safe_repr(ref)} at token {_safe_repr(token)}",
                )
            idx = int(token)
            if idx < 0 or idx >= len(target):
                return (
                    False,
                    None,
                    f"Unresolvable $ref pointer {_safe_repr(ref)} at token {_safe_repr(token)}",
                )
            target = target[idx]
        else:
            return (
                False,
                None,
                f"Unresolvable $ref pointer {_safe_repr(ref)} at token {_safe_repr(token)}",
            )
    return True, target, None


def _check_schema_finite_and_acyclic(
    node: Any,
    path: str,
    active_ids: set[int],
    visited_heights: dict[int, int],
    depth: int = 0,
) -> int:
    """Verify schema container graph has no cycles, excessive depth, non-finite floats, or non-JSON nodes."""
    if depth > _MAX_VALIDATION_DEPTH:
        raise _SchemaError(f"{path}: maximum schema depth exceeded")
    if not isinstance(node, (type(None), bool, int, float, str, list, Mapping)):
        raise _SchemaError(
            f"{path}: unsupported non-JSON value in schema of type {type(node).__name__}"
        )
    if isinstance(node, float) and not math.isfinite(node):
        raise _SchemaError(f"{path}: non-finite float {node!r} in schema")
    if isinstance(node, list):
        obj_id = id(node)
        if obj_id in active_ids:
            raise _SchemaError(f"{path}: circular reference detected in schema")
        if obj_id in visited_heights:
            h = visited_heights[obj_id]
            if depth + h > _MAX_VALIDATION_DEPTH:
                raise _SchemaError(f"{path}: maximum schema depth exceeded")
            return h
        active_ids.add(obj_id)
        max_h = 0
        try:
            for idx, item in enumerate(node):
                child_h = _check_schema_finite_and_acyclic(
                    item, f"{path}[{idx}]", active_ids, visited_heights, depth + 1
                )
                if 1 + child_h > max_h:
                    max_h = 1 + child_h
        finally:
            active_ids.remove(obj_id)
        visited_heights[obj_id] = max_h
        return max_h
    if isinstance(node, Mapping):
        obj_id = id(node)
        if obj_id in active_ids:
            raise _SchemaError(f"{path}: circular reference detected in schema")
        if obj_id in visited_heights:
            h = visited_heights[obj_id]
            if depth + h > _MAX_VALIDATION_DEPTH:
                raise _SchemaError(f"{path}: maximum schema depth exceeded")
            return h
        active_ids.add(obj_id)
        max_h = 0
        try:
            for k, val in node.items():
                if not isinstance(k, str):
                    raise _SchemaError(
                        f"{path}: schema key {_safe_repr(k)} must be a string (got {type(k).__name__})"
                    )
                child_h = _check_schema_finite_and_acyclic(
                    val, f"{path}.{k}", active_ids, visited_heights, depth + 1
                )
                if 1 + child_h > max_h:
                    max_h = 1 + child_h
        finally:
            active_ids.remove(obj_id)
        visited_heights[obj_id] = max_h
        return max_h
    return 0


def _check_unguarded_ref_cycle(
    node: Any,
    s_path: str,
    root_schema: Any,
    active_refs: frozenset[str],
    grey_ids: set[int],
    black_ids: set[int],
    depth: int = 0,
) -> None:
    """Detect unguarded same-location $ref cycles across $ref / allOf / anyOf / oneOf / not / if / then / else."""
    if depth > _MAX_VALIDATION_DEPTH:
        raise _SchemaError(f"{s_path}: maximum schema depth exceeded")
    if not isinstance(node, Mapping):
        return
    node_id = id(node)
    if node_id in black_ids:
        return
    if node_id in grey_ids:
        raise _SchemaError(f"{s_path}: cyclic $ref detected")
    grey_ids.add(node_id)
    try:
        if "$ref" in node:
            ref_str = node["$ref"]
            if not isinstance(ref_str, str):
                raise _SchemaError(f"{s_path}: $ref must be a string")
            if ref_str in active_refs:
                raise _SchemaError(
                    f"{s_path}: cyclic $ref detected for {_safe_repr(ref_str)}"
                )
            ok, resolved, err_msg = _resolve_local_ref(ref_str, root_schema)
            if not ok:
                raise _SchemaError(f"{s_path}: {err_msg}")
            if isinstance(resolved, Mapping) and id(resolved) in grey_ids:
                raise _SchemaError(
                    f"{s_path}: cyclic $ref detected for {_safe_repr(ref_str)}"
                )
            _check_unguarded_ref_cycle(
                resolved,
                s_path,
                root_schema,
                active_refs | {ref_str},
                grey_ids,
                black_ids,
                depth + 1,
            )
        for kw in ("allOf", "anyOf", "oneOf"):
            if kw in node and isinstance(node[kw], list):
                for idx, branch in enumerate(node[kw]):
                    _check_unguarded_ref_cycle(
                        branch,
                        f"{s_path}.{kw}[{idx}]",
                        root_schema,
                        active_refs,
                        grey_ids,
                        black_ids,
                        depth + 1,
                    )
        for cond_kw in ("not", "if", "then", "else"):
            if cond_kw in node:
                _check_unguarded_ref_cycle(
                    node[cond_kw],
                    f"{s_path}.{cond_kw}",
                    root_schema,
                    active_refs,
                    grey_ids,
                    black_ids,
                    depth + 1,
                )
    finally:
        grey_ids.remove(node_id)
    black_ids.add(node_id)


def _validate_schema_node_static(
    subschema: Any,
    s_path: str,
    root_schema: Any,
    seen_subschema_ids: set[int],
    safe_unguarded_ids: set[int],
    depth: int = 0,
) -> None:
    """Validate Draft 2020-12 subschema structure so broken subschemas never fail open in combinators."""
    if depth > _MAX_VALIDATION_DEPTH:
        raise _SchemaError(f"{s_path}: maximum schema depth exceeded")
    if isinstance(subschema, bool):
        return
    if not isinstance(subschema, Mapping):
        raise _SchemaError(
            f"{s_path}: schema must be a dict or bool, got {type(subschema).__name__}"
        )

    sub_id = id(subschema)
    if sub_id in seen_subschema_ids:
        return
    seen_subschema_ids.add(sub_id)

    if "$schema" in subschema and not isinstance(subschema["$schema"], str):
        raise _SchemaError(f"{s_path}: $schema must be a string")

    for defs_kw in ("$defs", "definitions"):
        if defs_kw in subschema:
            defs_map = subschema[defs_kw]
            if not isinstance(defs_map, Mapping):
                raise _SchemaError(f"{s_path}: {defs_kw} must be an object/dict")
            for def_key, def_schema in defs_map.items():
                _validate_schema_node_static(
                    def_schema,
                    f"{s_path}.{defs_kw}.{def_key}",
                    root_schema,
                    seen_subschema_ids,
                    safe_unguarded_ids,
                    depth + 1,
                )

    if "$ref" in subschema:
        ref_str = subschema["$ref"]
        if not isinstance(ref_str, str):
            raise _SchemaError(f"{s_path}: $ref must be a string")
        ok, resolved, err_msg = _resolve_local_ref(ref_str, root_schema)
        if not ok:
            raise _SchemaError(f"{s_path}: {err_msg}")
        _check_unguarded_ref_cycle(
            subschema,
            s_path,
            root_schema,
            frozenset(),
            set(),
            safe_unguarded_ids,
            depth,
        )
        _validate_schema_node_static(
            resolved,
            f"{s_path}.$ref",
            root_schema,
            seen_subschema_ids,
            safe_unguarded_ids,
            depth + 1,
        )

    if "type" in subschema:
        expected_type = subschema["type"]
        if isinstance(expected_type, str):
            if expected_type not in _VALID_JSON_TYPES:
                raise _SchemaError(
                    f"{s_path}: invalid schema 'type' specification {_safe_repr(expected_type)}"
                )
        elif isinstance(expected_type, list):
            if not expected_type or not all(
                isinstance(t, str) and t in _VALID_JSON_TYPES for t in expected_type
            ):
                raise _SchemaError(
                    f"{s_path}: invalid schema 'type' specification {_safe_repr(expected_type)}"
                )
        else:
            raise _SchemaError(
                f"{s_path}: invalid schema 'type' specification {_safe_repr(expected_type)}"
            )

    if "enum" in subschema and not isinstance(subschema["enum"], list):
        raise _SchemaError(f"{s_path}: schema 'enum' must be a list")

    for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if num_kw in subschema and not _is_json_number(subschema[num_kw]):
            raise _SchemaError(
                f"{s_path}: schema '{num_kw}' must be a finite number, got {_safe_repr(subschema[num_kw])}"
            )

    if "multipleOf" in subschema:
        mult = subschema["multipleOf"]
        if not _is_json_number(mult) or mult <= 0:
            raise _SchemaError(
                f"{s_path}: invalid schema 'multipleOf' {_safe_repr(mult)} (must be > 0)"
            )

    for len_kw in (
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
    ):
        if len_kw in subschema:
            bound = subschema[len_kw]
            if not _is_json_integer(bound) or int(bound) < 0:
                raise _SchemaError(
                    f"{s_path}: schema '{len_kw}' must be a non-negative integer, got {_safe_repr(bound)}"
                )

    if "pattern" in subschema:
        pat = subschema["pattern"]
        if not isinstance(pat, str):
            raise _SchemaError(
                f"{s_path}: schema 'pattern' must be a string, got {_safe_repr(pat)}"
            )
        try:
            _compile_regex(pat)
        except re.error as exc:
            raise _SchemaError(
                f"{s_path}: invalid regex pattern {_safe_repr(pat)}: {exc}"
            ) from exc

    if "format" in subschema and not isinstance(subschema["format"], str):
        raise _SchemaError(
            f"{s_path}: schema 'format' must be a string, got {_safe_repr(subschema['format'])}"
        )

    if "uniqueItems" in subschema and not isinstance(subschema["uniqueItems"], bool):
        raise _SchemaError(
            f"{s_path}: schema 'uniqueItems' must be a boolean, got {_safe_repr(subschema['uniqueItems'])}"
        )

    if "prefixItems" in subschema:
        prefix_schemas = subschema["prefixItems"]
        if not isinstance(prefix_schemas, list):
            raise _SchemaError(f"{s_path}: schema 'prefixItems' must be a list")
        for idx, p_sub in enumerate(prefix_schemas):
            _validate_schema_node_static(
                p_sub,
                f"{s_path}.prefixItems[{idx}]",
                root_schema,
                seen_subschema_ids,
                safe_unguarded_ids,
                depth + 1,
            )

    if "items" in subschema:
        items_schema = subschema["items"]
        if not isinstance(items_schema, (Mapping, bool)):
            raise _SchemaError(
                f"{s_path}: schema 'items' must be a dict or bool, got {type(items_schema).__name__}"
            )
        _validate_schema_node_static(
            items_schema,
            f"{s_path}.items",
            root_schema,
            seen_subschema_ids,
            safe_unguarded_ids,
            depth + 1,
        )

    if "required" in subschema:
        req = subschema["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            raise _SchemaError(
                f"{s_path}: schema 'required' must be a list of strings"
            )

    if "propertyNames" in subschema:
        pn_schema = subschema["propertyNames"]
        if not isinstance(pn_schema, (Mapping, bool)):
            raise _SchemaError(
                f"{s_path}: schema 'propertyNames' must be a dict or bool, got {type(pn_schema).__name__}"
            )
        _validate_schema_node_static(
            pn_schema,
            f"{s_path}.propertyNames",
            root_schema,
            seen_subschema_ids,
            safe_unguarded_ids,
            depth + 1,
        )

    if "properties" in subschema:
        props = subschema["properties"]
        if not isinstance(props, Mapping):
            raise _SchemaError(f"{s_path}: schema 'properties' must be an object/dict")
        for prop_key, prop_schema in props.items():
            _validate_schema_node_static(
                prop_schema,
                f"{s_path}.properties.{prop_key}",
                root_schema,
                seen_subschema_ids,
                safe_unguarded_ids,
                depth + 1,
            )

    if "patternProperties" in subschema:
        pat_props = subschema["patternProperties"]
        if not isinstance(pat_props, Mapping):
            raise _SchemaError(
                f"{s_path}: schema 'patternProperties' must be an object/dict"
            )
        for pat_str, pat_schema in pat_props.items():
            if not isinstance(pat_str, str):
                raise _SchemaError(
                    f"{s_path}: patternProperties key {_safe_repr(pat_str)} must be a string"
                )
            try:
                _compile_regex(pat_str)
            except re.error as exc:
                raise _SchemaError(
                    f"{s_path}: invalid patternProperties regex {_safe_repr(pat_str)}: {exc}"
                ) from exc
            _validate_schema_node_static(
                pat_schema,
                f"{s_path}.patternProperties.{pat_str}",
                root_schema,
                seen_subschema_ids,
                safe_unguarded_ids,
                depth + 1,
            )

    if "additionalProperties" in subschema:
        addl = subschema["additionalProperties"]
        if not isinstance(addl, (Mapping, bool)):
            raise _SchemaError(
                f"{s_path}: invalid additionalProperties schema {_safe_repr(addl)}"
            )
        _validate_schema_node_static(
            addl,
            f"{s_path}.additionalProperties",
            root_schema,
            seen_subschema_ids,
            safe_unguarded_ids,
            depth + 1,
        )

    for comb_kw in ("allOf", "anyOf", "oneOf"):
        if comb_kw in subschema:
            branches = subschema[comb_kw]
            if not isinstance(branches, list) or len(branches) == 0:
                raise _SchemaError(
                    f"{s_path}: schema '{comb_kw}' must be a non-empty list"
                )
            for idx, branch in enumerate(branches):
                _validate_schema_node_static(
                    branch,
                    f"{s_path}.{comb_kw}[{idx}]",
                    root_schema,
                    seen_subschema_ids,
                    safe_unguarded_ids,
                    depth + 1,
                )

    for cond_kw in ("not", "if", "then", "else"):
        if cond_kw in subschema:
            _validate_schema_node_static(
                subschema[cond_kw],
                f"{s_path}.{cond_kw}",
                root_schema,
                seen_subschema_ids,
                safe_unguarded_ids,
                depth + 1,
            )


def _check_json_finite(
    instance: Any,
    path: str,
    errors: list[str],
    active_ids: set[int],
    visited_heights: Optional[dict[int, int]] = None,
    visited_bad: Optional[dict[int, str]] = None,
    depth: int = 0,
) -> int:
    """Verify instance adheres strictly to the finite, acyclic JSON data model."""
    if visited_heights is None:
        visited_heights = {}
    if visited_bad is None:
        visited_bad = {}
    if depth > _MAX_VALIDATION_DEPTH:
        errors.append(f"{path}: maximum validation depth exceeded")
        return 0
    if not isinstance(instance, (type(None), bool, int, float, str, list, dict)):
        errors.append(
            f"{path}: unsupported non-JSON value of type {type(instance).__name__}"
        )
        return 0
    if isinstance(instance, float) and not math.isfinite(instance):
        errors.append(f"{path}: non-finite float {instance!r} is not valid JSON")
        return 0
    if isinstance(instance, list):
        obj_id = id(instance)
        if obj_id in active_ids:
            errors.append(f"{path}: circular reference detected in instance")
            return 0
        if obj_id in visited_bad:
            errors.append(f"{path}{visited_bad[obj_id]}")
            return 0
        if obj_id in visited_heights:
            h = visited_heights[obj_id]
            if depth + h > _MAX_VALIDATION_DEPTH:
                errors.append(f"{path}: maximum validation depth exceeded")
            return h
        active_ids.add(obj_id)
        start_errs = len(errors)
        max_h = 0
        try:
            for idx, item in enumerate(instance):
                child_h = _check_json_finite(
                    item,
                    f"{path}[{idx}]",
                    errors,
                    active_ids,
                    visited_heights,
                    visited_bad,
                    depth + 1,
                )
                if 1 + child_h > max_h:
                    max_h = 1 + child_h
        finally:
            active_ids.remove(obj_id)
        if len(errors) == start_errs:
            visited_heights[obj_id] = max_h
        else:
            first_err = errors[start_errs]
            suffix = first_err[len(path) :] if first_err.startswith(path) else f": {first_err}"
            visited_bad[obj_id] = suffix
        return max_h
    if isinstance(instance, dict):
        obj_id = id(instance)
        if obj_id in active_ids:
            errors.append(f"{path}: circular reference detected in instance")
            return 0
        if obj_id in visited_bad:
            errors.append(f"{path}{visited_bad[obj_id]}")
            return 0
        if obj_id in visited_heights:
            h = visited_heights[obj_id]
            if depth + h > _MAX_VALIDATION_DEPTH:
                errors.append(f"{path}: maximum validation depth exceeded")
            return h
        active_ids.add(obj_id)
        start_errs = len(errors)
        max_h = 0
        try:
            for k, val in instance.items():
                if not isinstance(k, str):
                    errors.append(
                        f"{path}: object key {_safe_repr(k)} must be a string (got {type(k).__name__})"
                    )
                key_seg = k if isinstance(k, str) else _safe_repr(k)
                child_h = _check_json_finite(
                    val,
                    f"{path}.{key_seg}",
                    errors,
                    active_ids,
                    visited_heights,
                    visited_bad,
                    depth + 1,
                )
                if 1 + child_h > max_h:
                    max_h = 1 + child_h
        finally:
            active_ids.remove(obj_id)
        if len(errors) == start_errs:
            visited_heights[obj_id] = max_h
        else:
            first_err = errors[start_errs]
            suffix = first_err[len(path) :] if first_err.startswith(path) else f": {first_err}"
            visited_bad[obj_id] = suffix
        return max_h
    return 0


class _ValidateMemo:
    """Per-validation memoization context for (id(instance), id(schema)) DAG pairs."""

    __slots__ = ("memo_ok", "memo_err", "sub_max_depth", "canon")

    def __init__(self) -> None:
        self.memo_ok: dict[tuple[int, int], int] = {}
        self.memo_err: dict[tuple[int, int], tuple[str, int]] = {}
        self.sub_max_depth: int = 0
        self.canon: _JsonCanonicalizer = _JsonCanonicalizer()


def _validate_node(
    instance: Any,
    schema: Any,
    root_schema: Any,
    path: str,
    errors: list[str],
    active_refs_at_path: frozenset[tuple[str, str]] = frozenset(),
    depth: int = 0,
    ctx: Optional[_ValidateMemo] = None,
) -> None:
    if ctx is None:
        ctx = _ValidateMemo()

    if depth > ctx.sub_max_depth:
        ctx.sub_max_depth = depth

    if depth > _MAX_VALIDATION_DEPTH:
        raise _ValidationDepthError(f"{path}: maximum validation depth exceeded")

    memo_key = (id(instance), id(schema))
    if memo_key in ctx.memo_ok:
        cached_rel_h = ctx.memo_ok[memo_key]
        if depth + cached_rel_h > _MAX_VALIDATION_DEPTH:
            raise _ValidationDepthError(f"{path}: maximum validation depth exceeded")
        if depth + cached_rel_h > ctx.sub_max_depth:
            ctx.sub_max_depth = depth + cached_rel_h
        return
    if memo_key in ctx.memo_err:
        err_suffix, err_rel_h = ctx.memo_err[memo_key]
        if depth + err_rel_h > _MAX_VALIDATION_DEPTH:
            raise _ValidationDepthError(f"{path}: maximum validation depth exceeded")
        if depth + err_rel_h > ctx.sub_max_depth:
            ctx.sub_max_depth = depth + err_rel_h
        errors.append(f"{path}{err_suffix}")
        return

    prev_max = ctx.sub_max_depth
    ctx.sub_max_depth = depth
    start_errs = len(errors)
    try:
        _validate_node_body(
            instance,
            schema,
            root_schema,
            path,
            errors,
            active_refs_at_path,
            depth,
            ctx,
        )
    finally:
        local_max = ctx.sub_max_depth
        if prev_max > local_max:
            ctx.sub_max_depth = prev_max

    rel_h = local_max - depth
    if len(errors) == start_errs:
        ctx.memo_ok[memo_key] = rel_h
    else:
        first_err = errors[start_errs]
        suffix = (
            first_err[len(path) :]
            if first_err.startswith(path)
            else f": {first_err}"
        )
        ctx.memo_err[memo_key] = (suffix, rel_h)


def _validate_node_body(
    instance: Any,
    schema: Any,
    root_schema: Any,
    path: str,
    errors: list[str],
    active_refs_at_path: frozenset[tuple[str, str]],
    depth: int,
    ctx: _ValidateMemo,
) -> None:
    if isinstance(instance, float) and not math.isfinite(instance):
        errors.append(f"{path}: non-finite float {instance!r} is not valid JSON")
        return

    if isinstance(schema, bool):
        if schema is False:
            errors.append(f"{path}: value is disallowed by boolean schema 'false'")
        return

    if not isinstance(schema, Mapping):
        raise _SchemaError(
            f"{path}: schema must be a dict or bool, got {type(schema).__name__}"
        )

    # 1. Local $ref resolution (Draft 2020-12 allows sibling keywords alongside $ref)
    if "$ref" in schema:
        ref_str = schema["$ref"]
        if not isinstance(ref_str, str):
            raise _SchemaError(f"{path}: $ref must be a string")
        if (path, ref_str) in active_refs_at_path:
            raise _SchemaError(f"{path}: cyclic $ref detected for {ref_str!r}")
        ok, resolved, err_msg = _resolve_local_ref(ref_str, root_schema)
        if not ok:
            raise _SchemaError(f"{path}: {err_msg}")
        _validate_node(
            instance,
            resolved,
            root_schema,
            path,
            errors,
            active_refs_at_path | {(path, ref_str)},
            depth + 1,
            ctx,
        )

    # 2. Type check (supports single string or union list like ["string", "null"])
    if "type" in schema:
        expected_type = schema["type"]
        if isinstance(expected_type, str):
            if expected_type not in _VALID_JSON_TYPES:
                raise _SchemaError(
                    f"{path}: invalid schema 'type' specification {_safe_repr(expected_type)}"
                )
            if not _matches_single_type(instance, expected_type):
                errors.append(
                    f"{path}: expected type '{expected_type}', got {type(instance).__name__} ({_safe_repr(instance)})"
                )
                return
        elif isinstance(expected_type, list):
            if not expected_type or not all(
                isinstance(t, str) and t in _VALID_JSON_TYPES for t in expected_type
            ):
                raise _SchemaError(
                    f"{path}: invalid schema 'type' specification {_safe_repr(expected_type)}"
                )
            if not any(_matches_single_type(instance, t) for t in expected_type):
                errors.append(
                    f"{path}: expected type in {_safe_repr(expected_type)}, got {type(instance).__name__} ({_safe_repr(instance)})"
                )
                return
        else:
            raise _SchemaError(
                f"{path}: invalid schema 'type' specification {_safe_repr(expected_type)}"
            )

    # 3. const & enum (strictly distinguishing bool vs int/float via hash-consed _JsonCanonicalizer)
    if "const" in schema:
        expected_const = schema["const"]
        if ctx.canon.canonical_id(instance) != ctx.canon.canonical_id(expected_const):
            errors.append(
                f"{path}: expected const {_safe_repr(expected_const)}, got {_safe_repr(instance)}"
            )

    if "enum" in schema:
        enum_opts = schema["enum"]
        if not isinstance(enum_opts, list):
            raise _SchemaError(f"{path}: schema 'enum' must be a list")
        inst_cid = ctx.canon.canonical_id(instance)
        if inst_cid not in {ctx.canon.canonical_id(opt) for opt in enum_opts}:
            errors.append(
                f"{path}: {_safe_repr(instance)} is not one of {_safe_repr(enum_opts)}"
            )

    # 4. Numeric bounds (guarded by _is_json_number so untyped subschemas never crash)
    if _is_json_number(instance):
        if "minimum" in schema:
            min_val = schema["minimum"]
            if _is_json_number(min_val) and instance < min_val:
                errors.append(
                    f"{path}: {_safe_repr(instance)} is less than minimum {_safe_repr(min_val)}"
                )
        if "maximum" in schema:
            max_val = schema["maximum"]
            if _is_json_number(max_val) and instance > max_val:
                errors.append(
                    f"{path}: {_safe_repr(instance)} exceeds maximum {_safe_repr(max_val)}"
                )
        if "exclusiveMinimum" in schema:
            excl_min = schema["exclusiveMinimum"]
            if _is_json_number(excl_min) and instance <= excl_min:
                errors.append(
                    f"{path}: {_safe_repr(instance)} must be strictly greater than exclusiveMinimum {_safe_repr(excl_min)}"
                )
        if "exclusiveMaximum" in schema:
            excl_max = schema["exclusiveMaximum"]
            if _is_json_number(excl_max) and instance >= excl_max:
                errors.append(
                    f"{path}: {_safe_repr(instance)} must be strictly less than exclusiveMaximum {_safe_repr(excl_max)}"
                )
        if "multipleOf" in schema:
            mult = schema["multipleOf"]
            if not _is_json_number(mult) or mult <= 0:
                raise _SchemaError(
                    f"{path}: invalid schema 'multipleOf' {_safe_repr(mult)} (must be > 0)"
                )
            if _is_json_integer(instance) and _is_json_integer(mult):
                if int(instance) % int(mult) != 0:
                    errors.append(
                        f"{path}: {_safe_repr(instance)} is not a multiple of {_safe_repr(mult)}"
                    )
            else:
                try:
                    inst_frac = (
                        Fraction(instance)
                        if isinstance(instance, int)
                        else Fraction(Decimal(str(instance)))
                    )
                    mult_frac = (
                        Fraction(mult)
                        if isinstance(mult, int)
                        else Fraction(Decimal(str(mult)))
                    )
                    if inst_frac % mult_frac != 0:
                        errors.append(
                            f"{path}: {_safe_repr(instance)} is not a multiple of {_safe_repr(mult)}"
                        )
                except (InvalidOperation, ValueError, ZeroDivisionError):
                    errors.append(
                        f"{path}: {_safe_repr(instance)} failed multipleOf {_safe_repr(mult)}"
                    )

    # 5. String constraints (guarded by isinstance(instance, str); unanchored re.search)
    if isinstance(instance, str):
        if "minLength" in schema:
            min_len = schema["minLength"]
            if _is_json_integer(min_len) and len(instance) < int(min_len):
                errors.append(
                    f"{path}: string length {len(instance)} is less than minLength {_safe_repr(min_len)}"
                )
        if "maxLength" in schema:
            max_len = schema["maxLength"]
            if _is_json_integer(max_len) and len(instance) > int(max_len):
                errors.append(
                    f"{path}: string length {len(instance)} exceeds maxLength {_safe_repr(max_len)}"
                )
        if "pattern" in schema:
            pat = schema["pattern"]
            if not isinstance(pat, str):
                raise _SchemaError(
                    f"{path}: schema 'pattern' must be a string, got {_safe_repr(pat)}"
                )
            try:
                regex = _compile_regex(pat)
            except re.error as exc:
                raise _SchemaError(
                    f"{path}: invalid regex pattern {_safe_repr(pat)}: {exc}"
                ) from exc
            if regex.search(instance) is None:
                errors.append(
                    f"{path}: string {_safe_repr(instance)} does not match pattern {_safe_repr(pat)}"
                )
        if "format" in schema and isinstance(schema["format"], str):
            fmt_err = _validate_format(instance, schema["format"])
            if fmt_err is not None:
                errors.append(f"{path}: {fmt_err}")

    # 6. Array constraints (Draft 2020-12 prefixItems + items semantics)
    if isinstance(instance, list):
        if "minItems" in schema:
            min_items = schema["minItems"]
            if _is_json_integer(min_items) and len(instance) < int(min_items):
                errors.append(
                    f"{path}: array length {len(instance)} is less than minItems {_safe_repr(min_items)}"
                )
        if "maxItems" in schema:
            max_items = schema["maxItems"]
            if _is_json_integer(max_items) and len(instance) > int(max_items):
                errors.append(
                    f"{path}: array length {len(instance)} exceeds maxItems {_safe_repr(max_items)}"
                )
        if schema.get("uniqueItems") is True:
            seen_cids: set[int] = set()
            for idx, item in enumerate(instance):
                item_cid = ctx.canon.canonical_id(item)
                if item_cid in seen_cids:
                    errors.append(
                        f"{path}[{idx}]: duplicate array item {_safe_repr(item)} violates uniqueItems"
                    )
                else:
                    seen_cids.add(item_cid)

        prefix_len = 0
        if "prefixItems" in schema and isinstance(schema["prefixItems"], list):
            prefix_schemas = schema["prefixItems"]
            prefix_len = len(prefix_schemas)
            for idx, subschema in enumerate(prefix_schemas):
                if idx < len(instance):
                    _validate_node(
                        instance[idx],
                        subschema,
                        root_schema,
                        f"{path}[{idx}]",
                        errors,
                        frozenset(),
                        depth + 1,
                        ctx,
                    )

        if "items" in schema:
            items_schema = schema["items"]
            for idx in range(prefix_len, len(instance)):
                _validate_node(
                    instance[idx],
                    items_schema,
                    root_schema,
                    f"{path}[{idx}]",
                    errors,
                    frozenset(),
                    depth + 1,
                    ctx,
                )

    # 7. Object constraints (required, min/maxProperties, propertyNames, properties, patternProperties, additionalProperties)
    if isinstance(instance, dict):
        if "required" in schema and isinstance(schema["required"], list):
            for req_key in schema["required"]:
                if req_key not in instance:
                    errors.append(f"{path}: missing required property '{req_key}'")

        if "minProperties" in schema:
            min_props = schema["minProperties"]
            if _is_json_integer(min_props) and len(instance) < int(min_props):
                errors.append(
                    f"{path}: object has {len(instance)} properties, fewer than minProperties {_safe_repr(min_props)}"
                )

        if "maxProperties" in schema:
            max_props = schema["maxProperties"]
            if _is_json_integer(max_props) and len(instance) > int(max_props):
                errors.append(
                    f"{path}: object has {len(instance)} properties, exceeding maxProperties {_safe_repr(max_props)}"
                )

        if "propertyNames" in schema:
            prop_name_schema = schema["propertyNames"]
            for prop_key in instance.keys():
                if not isinstance(prop_key, str):
                    errors.append(
                        f"{path}: object key {_safe_repr(prop_key)} must be a string (got {type(prop_key).__name__})"
                    )
                    continue
                _validate_node(
                    prop_key,
                    prop_name_schema,
                    root_schema,
                    f"{path}.<propertyName:{prop_key}>",
                    errors,
                    frozenset(),
                    depth + 1,
                    ctx,
                )

        evaluated_keys: set[str] = set()
        if "properties" in schema and isinstance(schema["properties"], Mapping):
            for prop_key, prop_schema in schema["properties"].items():
                if prop_key in instance:
                    evaluated_keys.add(prop_key)
                    _validate_node(
                        instance[prop_key],
                        prop_schema,
                        root_schema,
                        f"{path}.{prop_key}",
                        errors,
                        frozenset(),
                        depth + 1,
                        ctx,
                    )

        if "patternProperties" in schema and isinstance(
            schema["patternProperties"], Mapping
        ):
            for pat_str, pat_schema in schema["patternProperties"].items():
                if not isinstance(pat_str, str):
                    raise _SchemaError(
                        f"{path}: patternProperties key {_safe_repr(pat_str)} must be a string"
                    )
                try:
                    pat_re = _compile_regex(pat_str)
                except re.error as exc:
                    raise _SchemaError(
                        f"{path}: invalid patternProperties regex {_safe_repr(pat_str)}: {exc}"
                    ) from exc
                for prop_key, prop_val in instance.items():
                    if not isinstance(prop_key, str):
                        continue
                    if pat_re.search(prop_key) is not None:
                        evaluated_keys.add(prop_key)
                        _validate_node(
                            prop_val,
                            pat_schema,
                            root_schema,
                            f"{path}.{prop_key}",
                            errors,
                            frozenset(),
                            depth + 1,
                            ctx,
                        )

        if "additionalProperties" in schema:
            addl = schema["additionalProperties"]
            for prop_key, prop_val in instance.items():
                if prop_key not in evaluated_keys:
                    prop_label = prop_key if isinstance(prop_key, str) else _safe_repr(prop_key)
                    if addl is False:
                        errors.append(
                            f"{path}: additional property '{prop_label}' is not allowed"
                        )
                    elif addl is True:
                        continue
                    elif isinstance(addl, Mapping):
                        _validate_node(
                            prop_val,
                            addl,
                            root_schema,
                            f"{path}.{prop_label}",
                            errors,
                            frozenset(),
                            depth + 1,
                            ctx,
                        )
                    else:
                        raise _SchemaError(
                            f"{path}: invalid additionalProperties schema {_safe_repr(addl)}"
                        )

    # 8. Boolean logic combinators: allOf, anyOf, oneOf, not
    if "allOf" in schema and isinstance(schema["allOf"], list):
        for idx, subschema in enumerate(schema["allOf"]):
            _validate_node(
                instance,
                subschema,
                root_schema,
                path,
                errors,
                active_refs_at_path,
                depth + 1,
                ctx,
            )

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        branch_errors: list[list[str]] = []
        matched = False
        for subschema in schema["anyOf"]:
            sub_errs: list[str] = []
            _validate_node(
                instance,
                subschema,
                root_schema,
                path,
                sub_errs,
                active_refs_at_path,
                depth + 1,
                ctx,
            )
            if not sub_errs:
                matched = True
                break
            branch_errors.append(sub_errs)
        if not matched:
            detail = "; ".join(errs[0] for errs in branch_errors if errs)[:240]
            errors.append(f"{path}: value did not match any branch in 'anyOf' ({detail})")

    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        match_count = 0
        branch_errors = []
        for subschema in schema["oneOf"]:
            sub_errs = []
            _validate_node(
                instance,
                subschema,
                root_schema,
                path,
                sub_errs,
                active_refs_at_path,
                depth + 1,
                ctx,
            )
            if not sub_errs:
                match_count += 1
            else:
                branch_errors.append(sub_errs)
        if match_count == 0:
            detail = "; ".join(errs[0] for errs in branch_errors if errs)[:240]
            errors.append(
                f"{path}: value matched 0 branches in 'oneOf' (expected exactly 1: {detail})"
            )
        elif match_count > 1:
            errors.append(
                f"{path}: value matched {match_count} branches in 'oneOf' (expected exactly 1)"
            )

    if "not" in schema:
        sub_errs = []
        _validate_node(
            instance,
            schema["not"],
            root_schema,
            path,
            sub_errs,
            active_refs_at_path,
            depth + 1,
            ctx,
        )
        if not sub_errs:
            errors.append(f"{path}: value must NOT match 'not' subschema")

    # 9. Conditional applicators: if / then / else (Draft 2020-12 § 10.2.2.1-3)
    if "if" in schema:
        if_errs: list[str] = []
        _validate_node(
            instance,
            schema["if"],
            root_schema,
            path,
            if_errs,
            active_refs_at_path,
            depth + 1,
            ctx,
        )
        if not if_errs:
            if "then" in schema:
                _validate_node(
                    instance,
                    schema["then"],
                    root_schema,
                    path,
                    errors,
                    active_refs_at_path,
                    depth + 1,
                    ctx,
                )
        elif "else" in schema:
            _validate_node(
                instance,
                schema["else"],
                root_schema,
                path,
                errors,
                active_refs_at_path,
                depth + 1,
                ctx,
            )


def validate_json_schema(
    instance: Any, schema: Union[dict[str, Any], bool]
) -> tuple[bool, list[str]]:
    """Validate an instance against a JSON Schema Draft 2020-12 definition."""
    if not isinstance(schema, (Mapping, bool)):
        return False, [f"$: schema must be a dict or bool, got {type(schema).__name__}"]
    errors: list[str] = []
    try:
        _check_schema_finite_and_acyclic(schema, "$", set(), {}, 0)
        _validate_schema_node_static(schema, "$", schema, set(), set(), 0)
        _check_json_finite(instance, "$", errors, set(), {}, {}, 0)
        if errors:
            return False, errors
        _validate_node(instance, schema, schema, "$", errors)
    except (_SchemaError, _ValidationDepthError) as exc:
        return False, [str(exc)]
    except RecursionError:
        errors.append("$: maximum recursion depth exceeded during schema validation")
    return len(errors) == 0, errors


def validate_retained_evidence_ref(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate Section 6.2 Retained Evidence Reference pointer."""
    if not isinstance(obj, dict):
        return False, ["$: retained-evidence reference must be a dict"]
    return validate_json_schema(obj, RETAINED_EVIDENCE_REF_SCHEMA)


def validate_obligation_record(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate Section 6.3 Obligation Ledger Record including VERIFIED invariants."""
    if not isinstance(obj, dict):
        return False, ["$: obligation record must be a dict"]
    valid, errors = validate_json_schema(obj, OBLIGATION_RECORD_SCHEMA)
    if obj.get("status") == "VERIFIED":
        sup_ev = obj.get("supporting_evidence")
        if not isinstance(sup_ev, list) or len(sup_ev) < 1:
            errors.append(
                "$.supporting_evidence: status 'VERIFIED' requires at least one supporting_evidence ID"
            )
            valid = False
        res_unk = obj.get("residual_unknowns")
        if isinstance(res_unk, list) and len(res_unk) > 0:
            errors.append(
                "$.residual_unknowns: status 'VERIFIED' requires zero residual_unknowns"
            )
            valid = False
    return valid, errors


def validate_residual_unknown(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate Layer 4 ResidualUnknown record including RESOLVED linkage invariant."""
    if not isinstance(obj, dict):
        return False, ["$: residual unknown record must be a dict"]
    valid, errors = validate_json_schema(obj, RESIDUAL_UNKNOWN_SCHEMA)
    if obj.get("status") == "RESOLVED":
        ev = obj.get("resolved_by_evidence")
        if not (isinstance(ev, str) and bool(ev)):
            errors.append(
                "$.resolved_by_evidence: status 'RESOLVED' requires a valid 'resolved_by_evidence' (ev_<64hex>)"
            )
            valid = False
    return valid, errors


def validate_rea_evidence_envelope(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate rea@6.9.0 CLI --json or MCP structuredContent Evidence Envelope."""
    if not isinstance(obj, dict):
        return False, ["$: REA evidence envelope must be a dict"]
    if obj.get("isError") is True:
        return False, ["$: REA MCP response has isError=True"]
    if "isError" in obj and not isinstance(obj["isError"], bool):
        return False, ["$.isError: expected boolean"]
    if "error" in obj:
        return False, ["$: REA response contains an error payload"]
    if "code" in obj and "evidence_id" not in obj:
        return (
            False,
            [
                f"$: REA CLI returned error code {_safe_repr(obj.get('code'))}: {_safe_repr(obj.get('message', ''))}"
            ],
        )

    if "structuredContent" in obj and "evidence_id" not in obj:
        errors: list[str] = []
        _check_json_finite(obj, "$", errors, set(), {}, {}, 0)
        if errors:
            return False, errors
        allowed_outer = {"structuredContent", "content", "_meta", "isError"}
        for key in obj.keys():
            if key not in allowed_outer:
                errors.append(f"$: unexpected outer MCP result key '{key}'")
        if "content" in obj and not isinstance(obj["content"], list):
            errors.append("$.content: expected array in MCP result wrapper")
        if "_meta" in obj and not isinstance(obj["_meta"], dict):
            errors.append("$._meta: expected object in MCP result wrapper")
        sc = obj["structuredContent"]
        if not isinstance(sc, dict):
            errors.append("$.structuredContent: expected object")
            return False, errors
        _, sc_errors = validate_json_schema(sc, REA_EVIDENCE_ENVELOPE_SCHEMA)
        errors.extend(sc_errors)
        return len(errors) == 0, errors

    return validate_json_schema(obj, REA_EVIDENCE_ENVELOPE_SCHEMA)


_IPC_HEADER_RE = re.compile(r"^\s*\*\*(Context|Content|Action)\*\*:\s*(.*)$")


def validate_ipc_message(
    markdown_text: str,
    *,
    allowed_actions: Optional[Collection[str]] = None,
    strict_actions: bool = True,
) -> tuple[bool, dict[str, str], list[str]]:
    """Validate Section 6.1 Subagent File-Mediated IPC Markdown message."""
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        return False, {}, ["IPC message must be a non-empty string"]

    expected_order = ["Context", "Content", "Action"]
    seen_order: list[str] = []
    field_lines: dict[str, list[str]] = {}
    errors: list[str] = []
    current_field: Optional[str] = None

    for raw_line in markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        match = _IPC_HEADER_RE.match(raw_line)
        if match:
            header_name, inline_rest = match.group(1), match.group(2)
            if header_name in field_lines:
                errors.append(f"Duplicate IPC header '**{header_name}**:'")
            else:
                seen_order.append(header_name)
                field_lines[header_name] = [inline_rest]
            current_field = header_name
        else:
            if current_field is None:
                if raw_line.strip():
                    errors.append(
                        f"Unexpected text before '**Context**:' header: {raw_line.strip()!r}"
                    )
            else:
                field_lines[current_field].append(raw_line)

    for req_header in expected_order:
        if req_header not in field_lines:
            errors.append(f"Missing required IPC header '**{req_header}**:'")

    if seen_order and seen_order != [h for h in expected_order if h in seen_order]:
        errors.append(
            f"IPC headers out of order: got {seen_order}, expected {expected_order}"
        )

    parsed: dict[str, str] = {}
    for header_name in expected_order:
        if header_name in field_lines:
            joined = "\n".join(field_lines[header_name]).strip()
            if not joined or joined == "[]":
                errors.append(f"IPC field '{header_name}' must be non-empty")
            parsed[header_name.lower()] = joined

    if "action" in parsed and parsed["action"]:
        raw_action = parsed["action"]
        if "\n" in raw_action:
            errors.append("IPC field 'Action' must be a single-line action token")
        cleaned_action = raw_action.strip()
        if (
            len(cleaned_action) >= 2
            and cleaned_action[0] == cleaned_action[-1]
            and cleaned_action[0] in ("'", '"', "`")
        ):
            cleaned_action = cleaned_action[1:-1].strip()
        parsed["action"] = cleaned_action
        if not cleaned_action or cleaned_action == "[]":
            errors.append("IPC field 'Action' must be non-empty")
        elif allowed_actions is not None:
            valid_set = set(allowed_actions)
            if cleaned_action not in valid_set:
                errors.append(
                    f"Invalid IPC Action {cleaned_action!r}; allowed actions: {sorted(valid_set)}"
                )
        elif strict_actions:
            if cleaned_action not in ALLOWED_IPC_ACTIONS:
                errors.append(
                    f"Invalid IPC Action {cleaned_action!r}; allowed actions: {sorted(ALLOWED_IPC_ACTIONS)}"
                )

    return len(errors) == 0, parsed, errors


# ---------------------------------------------------------------------------
# Pure-Python YAML 1.2 Frontmatter & Mapping Parser
# ---------------------------------------------------------------------------

_YAML_FRONTMATTER_OPEN_RE = re.compile(r"^---[ \t]*$")
_YAML_FRONTMATTER_CLOSE_RE = re.compile(r"^(?:---|\.\.\.)[ \t]*$")
_YAML_UNQUOTED_KEY_RE = re.compile(r"^([A-Za-z0-9_.-]+)[ \t]*:(?:[ \t]+(.*)|[ \t]*)$")
_YAML_BLOCK_HEADER_RE = re.compile(r"^([|>])([+-]?)([1-9]?)[ \t]*$")
_YAML_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_YAML_HEX_OCT_RE = re.compile(r"^[+-]?(?:0x[0-9a-fA-F]+|0o[0-7]+)$")
_YAML_FLOAT_RE = re.compile(
    r"^[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)$"
)


def _strip_yaml_inline_comment(text: str) -> str:
    """Strip an inline `# ...` YAML comment only when `#` is preceded by whitespace outside quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (idx == 0 or text[idx - 1] in (" ", "\t")):
                return text[:idx].rstrip(" \t")
    return text.rstrip(" \t")


def _is_valid_yaml_trailing_comment_or_empty(tail: str) -> bool:
    """Return True iff trailing text after a closed YAML quote or flow bracket is empty or a `#` comment."""
    if tail.strip(" \t") == "":
        return True
    return tail[0] in (" ", "\t") and tail.lstrip(" \t").startswith("#")


def _extract_yaml_space_indent(line: str, line_no: int) -> int:
    """Return space indentation count or raise ValueError if leading whitespace contains tabs."""
    ws_len = len(line) - len(line.lstrip(" \t"))
    if "\t" in line[:ws_len]:
        raise ValueError(f"Tab indentation is invalid in YAML at line {line_no}")
    return ws_len


def _parse_double_quoted(token: str) -> str:
    """Strictly parse a single complete double-quoted YAML scalar, rejecting unclosed or trailing text."""
    if len(token) < 2 or token[0] != '"':
        raise ValueError(f"Unclosed double-quoted YAML scalar: {_safe_repr(token)}")
    out: list[str] = []
    idx = 1
    n = len(token)
    escapes = {
        "\\": "\\",
        '"': '"',
        "/": "/",
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "0": "\0",
        "b": "\b",
        "f": "\f",
    }
    while idx < n:
        ch = token[idx]
        if ch == "\\":
            if idx + 1 >= n:
                raise ValueError(
                    f"Untruncated escape in double-quoted YAML scalar: {_safe_repr(token)}"
                )
            nxt = token[idx + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                idx += 2
            elif nxt == "x":
                if idx + 3 >= n:
                    raise ValueError(
                        f"Truncated \\x escape in double-quoted YAML scalar: {_safe_repr(token)}"
                    )
                out.append(chr(int(token[idx + 2 : idx + 4], 16)))
                idx += 4
            elif nxt == "u":
                if idx + 5 >= n:
                    raise ValueError(
                        f"Truncated \\u escape in double-quoted YAML scalar: {_safe_repr(token)}"
                    )
                out.append(chr(int(token[idx + 2 : idx + 6], 16)))
                idx += 6
            elif nxt == "U":
                if idx + 9 >= n:
                    raise ValueError(
                        f"Truncated \\U escape in double-quoted YAML scalar: {_safe_repr(token)}"
                    )
                out.append(chr(int(token[idx + 2 : idx + 10], 16)))
                idx += 10
            else:
                out.append(nxt)
                idx += 2
        elif ch == '"':
            if idx == n - 1:
                return "".join(out)
            raise ValueError(
                f"Unexpected trailing characters after double-quoted YAML scalar: {_safe_repr(token)}"
            )
        else:
            out.append(ch)
            idx += 1
    raise ValueError(f"Unclosed double-quoted YAML scalar: {_safe_repr(token)}")


def _parse_single_quoted(token: str) -> str:
    """Strictly parse a single complete single-quoted YAML scalar (`''` -> `'`), rejecting trailing text."""
    if len(token) < 2 or token[0] != "'":
        raise ValueError(f"Unclosed single-quoted YAML scalar: {_safe_repr(token)}")
    out: list[str] = []
    idx = 1
    n = len(token)
    while idx < n:
        ch = token[idx]
        if ch == "'":
            if idx + 1 < n and token[idx + 1] == "'":
                out.append("'")
                idx += 2
            elif idx == n - 1:
                return "".join(out)
            else:
                raise ValueError(
                    f"Unexpected trailing characters after single-quoted YAML scalar: {_safe_repr(token)}"
                )
        else:
            out.append(ch)
            idx += 1
    raise ValueError(f"Unclosed single-quoted YAML scalar: {_safe_repr(token)}")


def _split_flow_items(inner: str) -> list[str]:
    """Split top-level comma-separated YAML flow items while respecting quotes and nested brackets."""
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    idx = 0
    n = len(inner)
    while idx < n:
        ch = inner[idx]
        if escaped:
            buf.append(ch)
            escaped = False
            idx += 1
            continue
        if in_double:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            idx += 1
            continue
        if in_single:
            buf.append(ch)
            if ch == "'":
                if idx + 1 < n and inner[idx + 1] == "'":
                    buf.append("'")
                    idx += 2
                    continue
                in_single = False
            idx += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "'":
            in_single = True
            buf.append(ch)
        elif ch in ("[", "{"):
            depth += 1
            buf.append(ch)
        elif ch in ("]", "}"):
            depth -= 1
            if depth < 0:
                raise ValueError(
                    f"Unbalanced closing bracket in YAML flow value: {_safe_repr(inner)}"
                )
            buf.append(ch)
        elif ch == "," and depth == 0:
            items.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        idx += 1
    if in_single or in_double or depth != 0:
        raise ValueError(
            f"Unclosed quote or bracket in YAML flow value: {_safe_repr(inner)}"
        )
    tail = "".join(buf).strip()
    if tail or items:
        if tail:
            items.append(tail)
    return items


def _parse_yaml_inline_value(raw: str) -> Any:
    token = raw.strip()
    if not token:
        return None

    # Quoted strings first (strictly reject any trailing tokens or unclosed quotes)
    if token.startswith('"'):
        return _parse_double_quoted(token)
    if token.startswith("'"):
        return _parse_single_quoted(token)

    # Flow sequence [...]
    if token.startswith("["):
        if _has_unclosed_quote_or_flow(token) is not None or not token.endswith("]"):
            raise ValueError(f"Unclosed YAML flow sequence: {_safe_repr(token)}")
        inner = token[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_inline_value(part) for part in _split_flow_items(inner)]

    # Flow mapping {...}
    if token.startswith("{"):
        if _has_unclosed_quote_or_flow(token) is not None or not token.endswith("}"):
            raise ValueError(f"Unclosed YAML flow mapping: {_safe_repr(token)}")
        inner = token[1:-1].strip()
        if not inner:
            return {}
        out_map: dict[str, Any] = {}
        for entry in _split_flow_items(inner):
            key, val_str = _split_yaml_key_value(entry)
            out_map[key] = _parse_yaml_inline_value(val_str)
        return out_map

    # Plain scalars: null, bool, int, float, or unquoted string
    if token in ("~", "null", "Null", "NULL"):
        return None
    if token in ("true", "True", "TRUE"):
        return True
    if token in ("false", "False", "FALSE"):
        return False
    if _YAML_INT_RE.match(token):
        return int(token, 10)
    if _YAML_HEX_OCT_RE.match(token):
        return int(token, 0)
    if _YAML_FLOAT_RE.match(token):
        fval = float(token)
        if math.isfinite(fval):
            return fval
    return token


def _split_yaml_key_value(stripped_line: str) -> tuple[str, str]:
    """Split a single stripped mapping entry `key: value` into `(key, raw_value)`."""
    if stripped_line.startswith('"') or stripped_line.startswith("'"):
        quote_ch = stripped_line[0]
        idx = 1
        n = len(stripped_line)
        key_chars: list[str] = []
        while idx < n:
            ch = stripped_line[idx]
            if quote_ch == '"' and ch == "\\" and idx + 1 < n:
                key_chars.append(stripped_line[idx + 1])
                idx += 2
            elif quote_ch == "'" and ch == "'" and idx + 1 < n and stripped_line[idx + 1] == "'":
                key_chars.append("'")
                idx += 2
            elif ch == quote_ch:
                idx += 1
                break
            else:
                key_chars.append(ch)
                idx += 1
        else:
            raise ValueError(f"Unclosed quoted key in YAML mapping: {_safe_repr(stripped_line)}")
        rest = stripped_line[idx:].lstrip(" \t")
        if not rest.startswith(":"):
            raise ValueError(f"Expected ':' after quoted YAML key in {_safe_repr(stripped_line)}")
        after_colon = rest[1:]
        if after_colon and after_colon[0] not in (" ", "\t"):
            raise ValueError(f"Expected space after ':' in YAML mapping: {_safe_repr(stripped_line)}")
        return "".join(key_chars), after_colon.lstrip(" \t")

    match = _YAML_UNQUOTED_KEY_RE.match(stripped_line)
    if not match:
        raise ValueError(f"Invalid YAML mapping line: {_safe_repr(stripped_line)}")
    key = match.group(1)
    val_part = match.group(2) or ""
    return key, val_part


def _fold_yaml_lines(content_lines: list[str]) -> str:
    """Apply YAML 1.2 '>' folded block-scalar line folding rules."""
    if not content_lines:
        return ""
    chunks: list[str] = []
    i = 0
    n = len(content_lines)
    while i < n:
        line = content_lines[i]
        if line == "":
            # Count consecutive blank lines
            blanks = 0
            while i < n and content_lines[i] == "":
                blanks += 1
                i += 1
            chunks.append("\n" * blanks)
        elif line.startswith((" ", "\t")):
            if chunks and not chunks[-1].endswith("\n"):
                chunks.append("\n")
            chunks.append(line)
            i += 1
            if i < n:
                chunks.append("\n")
        else:
            if chunks and not chunks[-1].endswith("\n"):
                chunks.append(" ")
            chunks.append(line)
            i += 1
    return "".join(chunks)


def _consume_block_scalar(
    lines: list[str],
    start_idx: int,
    parent_indent: int,
    style: str,
    chomp: str,
    explicit_indent: Optional[int],
) -> tuple[str, int]:
    raw_collected: list[str] = []
    block_indent: Optional[int] = (
        parent_indent + explicit_indent if explicit_indent is not None else None
    )
    idx = start_idx
    n = len(lines)
    while idx < n:
        line = lines[idx]
        if line.strip(" ") == "":
            raw_collected.append(line)
            idx += 1
            continue
        if line.startswith("\t"):
            raise ValueError(f"Tab indentation is invalid in YAML at line {idx + 1}")
        indent = len(line) - len(line.lstrip(" "))
        if indent < len(line) and line[indent] == "\t":
            if block_indent is None or indent < block_indent:
                raise ValueError(f"Tab indentation is invalid in YAML at line {idx + 1}")
        if indent <= parent_indent:
            break
        if block_indent is None:
            block_indent = indent
        elif indent < block_indent:
            break
        raw_collected.append(line)
        idx += 1

    if block_indent is None:
        return ("\n" * len(raw_collected) if chomp == "+" else ""), idx

    stripped_lines = [
        line[block_indent:] if len(line) >= block_indent else ""
        for line in raw_collected
    ]

    trailing_empty = 0
    while stripped_lines and stripped_lines[-1] == "":
        stripped_lines.pop()
        trailing_empty += 1

    if not stripped_lines:
        if chomp == "+":
            return "\n" * trailing_empty, idx
        return "", idx

    body = (
        "\n".join(stripped_lines)
        if style == "|"
        else _fold_yaml_lines(stripped_lines)
    )
    if chomp == "-":
        return body, idx
    if chomp == "+":
        return body + "\n" + ("\n" * trailing_empty), idx
    return body + "\n", idx


def _next_meaningful_line(lines: list[str], start_idx: int) -> int:
    idx = start_idx
    n = len(lines)
    while idx < n:
        stripped = lines[idx].strip(" \t")
        if stripped == "" or stripped.startswith("#"):
            idx += 1
            continue
        break
    return idx


def _has_unclosed_quote_or_flow(raw_val_with_comment: str) -> Optional[str]:
    """Detect if a YAML inline value starts with an unclosed quote or '['/'{' flow bracket.

    Raises ValueError immediately if a quoted scalar or flow collection closes and is
    followed by any trailing non-comment token on the same line.
    """
    s = raw_val_with_comment.lstrip(" \t")
    if not s:
        return None
    if s.startswith('"'):
        escaped = False
        for i in range(1, len(s)):
            ch = s[i]
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
            elif ch == '"':
                tail = s[i + 1 :]
                if not _is_valid_yaml_trailing_comment_or_empty(tail):
                    raise ValueError(
                        f"Unexpected trailing token after double-quoted YAML scalar: {_safe_repr(s)}"
                    )
                return None
        return '"'
    if s.startswith("'"):
        i = 1
        n = len(s)
        while i < n:
            if s[i] == "'":
                if i + 1 < n and s[i + 1] == "'":
                    i += 2
                    continue
                tail = s[i + 1 :]
                if not _is_valid_yaml_trailing_comment_or_empty(tail):
                    raise ValueError(
                        f"Unexpected trailing token after single-quoted YAML scalar: {_safe_repr(s)}"
                    )
                return None
            i += 1
        return "'"
    if s.startswith(("[", "{")):
        in_single = False
        in_double = False
        escaped = False
        stack: list[str] = []
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if escaped:
                escaped = False
                i += 1
                continue
            if in_double:
                if ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_double = False
                i += 1
                continue
            if in_single:
                if ch == "'":
                    if i + 1 < n and s[i + 1] == "'":
                        i += 2
                        continue
                    in_single = False
                i += 1
                continue
            if ch == "#" and (i == 0 or s[i - 1] in (" ", "\t")):
                break
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "[":
                stack.append("]")
            elif ch == "{":
                stack.append("}")
            elif ch in ("]", "}"):
                if not stack or stack[-1] != ch:
                    raise ValueError(
                        f"Mismatched closing bracket {ch!r} in YAML flow value: {_safe_repr(s)}"
                    )
                stack.pop()
                if not stack:
                    tail = s[i + 1 :]
                    if not _is_valid_yaml_trailing_comment_or_empty(tail):
                        raise ValueError(
                            f"Unexpected trailing token after YAML flow collection: {_safe_repr(s)}"
                        )
                    return None
            i += 1
        if in_single or in_double or stack:
            return "flow"
    return None


def _is_quoted_mapping_entry(stripped_entry: str) -> bool:
    """Return True if stripped_entry starts with a quoted key followed by ':' and space/EOL."""
    if not (stripped_entry.startswith('"') or stripped_entry.startswith("'")):
        return False
    quote_ch = stripped_entry[0]
    idx = 1
    n = len(stripped_entry)
    while idx < n:
        ch = stripped_entry[idx]
        if quote_ch == '"' and ch == "\\" and idx + 1 < n:
            idx += 2
        elif (
            quote_ch == "'"
            and ch == "'"
            and idx + 1 < n
            and stripped_entry[idx + 1] == "'"
        ):
            idx += 2
        elif ch == quote_ch:
            idx += 1
            break
        else:
            idx += 1
    else:
        return False
    rest = stripped_entry[idx:].lstrip(" \t")
    if not rest.startswith(":"):
        return False
    after_colon = rest[1:]
    return not after_colon or after_colon[0] in (" ", "\t")


def _is_yaml_structural_line(stripped_rest: str) -> bool:
    """Return True if stripped_rest begins a YAML sequence item or mapping key-value entry."""
    if (
        stripped_rest == "-"
        or stripped_rest.startswith("- ")
        or stripped_rest.startswith("-\t")
    ):
        return True
    if _is_quoted_mapping_entry(stripped_rest):
        return True
    if not stripped_rest.startswith(('"', "'")):
        cleaned = _strip_yaml_inline_comment(stripped_rest)
        if _YAML_UNQUOTED_KEY_RE.match(cleaned):
            return True
    return False


def _parse_sequence(
    lines: list[str], start_idx: int, seq_indent: int
) -> tuple[list[Any], int]:
    items: list[Any] = []
    idx = start_idx
    n = len(lines)
    while idx < n:
        idx = _next_meaningful_line(lines, idx)
        if idx >= n:
            break
        line = lines[idx]
        indent = _extract_yaml_space_indent(line, idx + 1)
        if indent < seq_indent:
            break
        if indent > seq_indent:
            raise ValueError(
                f"Unexpected sequence indentation at line {idx + 1}: {_safe_repr(line)}"
            )
        stripped = line[indent:]
        if not (stripped == "-" or stripped.startswith("- ")):
            break
        raw_after_dash = stripped[1:].lstrip(" \t")
        item_rest = _strip_yaml_inline_comment(raw_after_dash)
        if not item_rest:
            next_idx = _next_meaningful_line(lines, idx + 1)
            if next_idx >= n:
                items.append(None)
                idx = next_idx
                break
            next_line = lines[next_idx]
            if seq_indent == 0 and _YAML_FRONTMATTER_CLOSE_RE.match(next_line):
                items.append(None)
                idx = next_idx
                break
            next_indent = _extract_yaml_space_indent(next_line, next_idx + 1)
            if next_indent <= seq_indent:
                items.append(None)
                idx = next_idx
            elif next_line[next_indent:].startswith("- ") or next_line[next_indent:] == "-":
                sub_seq, idx = _parse_sequence(lines, next_idx, next_indent)
                items.append(sub_seq)
            else:
                sub_map, idx = _parse_mapping(lines, next_idx, seq_indent + 1)
                items.append(sub_map)
        elif _YAML_BLOCK_HEADER_RE.match(item_rest):
            block_match = _YAML_BLOCK_HEADER_RE.match(item_rest)
            assert block_match is not None
            style, chomp, indent_digit = (
                block_match.group(1),
                block_match.group(2),
                block_match.group(3),
            )
            explicit_indent = int(indent_digit) if indent_digit else None
            val_str, idx = _consume_block_scalar(
                lines, idx + 1, seq_indent, style, chomp, explicit_indent
            )
            items.append(val_str)
        elif _is_quoted_mapping_entry(raw_after_dash) or (
            not (raw_after_dash.startswith('"') or raw_after_dash.startswith("'"))
            and bool(_YAML_UNQUOTED_KEY_RE.match(item_rest))
        ):
            # Delegate `- key: ...` directly to `_parse_mapping` using a virtual indented line
            after_dash_spaces = line[indent + 1 :]
            entry_col = len(line) - len(after_dash_spaces.lstrip(" "))
            virtual_lines = list(lines)
            virtual_lines[idx] = (" " * entry_col) + after_dash_spaces.lstrip(" ")
            item_map, idx = _parse_mapping(virtual_lines, idx, seq_indent + 1)
            items.append(item_map)
        else:
            unclosed_kind = _has_unclosed_quote_or_flow(raw_after_dash)
            if unclosed_kind in ('"', "'"):
                q_parts = [raw_after_dash.rstrip(" \t")]
                idx += 1
                closed_ok = False
                while idx < n:
                    cont_line = lines[idx]
                    if cont_line.strip(" ") == "":
                        q_parts.append("")
                        idx += 1
                        continue
                    cont_indent = _extract_yaml_space_indent(cont_line, idx + 1)
                    if cont_indent <= seq_indent:
                        break
                    q_parts.append(cont_line.strip(" \t"))
                    idx += 1
                    joined_q = _fold_yaml_lines(q_parts)
                    if _has_unclosed_quote_or_flow(joined_q) is None:
                        items.append(
                            _parse_yaml_inline_value(
                                _strip_yaml_inline_comment(joined_q)
                            )
                        )
                        closed_ok = True
                        break
                if not closed_ok:
                    raise ValueError("Unclosed quoted YAML scalar in sequence item")
            elif unclosed_kind == "flow":
                flow_parts = [_strip_yaml_inline_comment(raw_after_dash)]
                idx += 1
                closed_ok = False
                while idx < n:
                    cont_line = lines[idx]
                    cont_stripped = cont_line.strip(" \t")
                    if cont_stripped == "" or cont_stripped.startswith("#"):
                        if cont_stripped.startswith("#"):
                            _extract_yaml_space_indent(cont_line, idx + 1)
                        idx += 1
                        continue
                    cont_indent = _extract_yaml_space_indent(cont_line, idx + 1)
                    if cont_indent < seq_indent or (
                        cont_indent == seq_indent
                        and not cont_stripped.startswith(("]", "}"))
                    ):
                        break
                    flow_parts.append(_strip_yaml_inline_comment(cont_stripped))
                    idx += 1
                    joined_flow = " ".join(p for p in flow_parts if p)
                    if _has_unclosed_quote_or_flow(joined_flow) is None:
                        items.append(_parse_yaml_inline_value(joined_flow))
                        closed_ok = True
                        break
                if not closed_ok:
                    raise ValueError(
                        "Unclosed YAML flow collection in sequence item"
                    )
            else:
                idx += 1
                is_non_plain = item_rest.startswith(('"', "'", "[", "{")) or (
                    item_rest == "-" or item_rest.startswith("- ")
                )
                if not is_non_plain:
                    cont_parts = [item_rest]
                    while idx < n:
                        peek_line = lines[idx]
                        peek_stripped = peek_line.strip(" \t")
                        if peek_stripped == "":
                            look = _next_meaningful_line(lines, idx + 1)
                            if look < n:
                                look_line = lines[look]
                                look_ws = look_line[
                                    : len(look_line) - len(look_line.lstrip(" \t"))
                                ]
                                if "\t" not in look_ws and len(look_ws) > seq_indent:
                                    look_rest = look_line[len(look_ws) :]
                                    if not _is_yaml_structural_line(look_rest):
                                        cont_parts.append("")
                                        idx += 1
                                        continue
                            break
                        if peek_stripped.startswith("#"):
                            _extract_yaml_space_indent(peek_line, idx + 1)
                            idx += 1
                            continue
                        peek_indent = _extract_yaml_space_indent(peek_line, idx + 1)
                        if peek_indent <= seq_indent:
                            break
                        peek_rest = peek_line[peek_indent:]
                        if _is_yaml_structural_line(peek_rest):
                            break
                        cont_parts.append(_strip_yaml_inline_comment(peek_rest))
                        idx += 1
                    if len(cont_parts) > 1:
                        items.append(_fold_yaml_lines(cont_parts))
                        continue
                items.append(_parse_yaml_inline_value(item_rest))
    return items, idx


def _parse_mapping(
    lines: list[str], start_idx: int, min_indent: int
) -> tuple[dict[str, Any], int]:
    idx = _next_meaningful_line(lines, start_idx)
    n = len(lines)
    if idx >= n:
        return {}, idx
    first_line = lines[idx]
    if min_indent == 0 and _YAML_FRONTMATTER_CLOSE_RE.match(first_line):
        return {}, idx
    map_indent = _extract_yaml_space_indent(first_line, idx + 1)
    if map_indent < min_indent:
        return {}, idx

    result: dict[str, Any] = {}
    while idx < n:
        idx = _next_meaningful_line(lines, idx)
        if idx >= n:
            break
        line = lines[idx]
        if min_indent == 0 and _YAML_FRONTMATTER_CLOSE_RE.match(line):
            break
        indent = _extract_yaml_space_indent(line, idx + 1)
        if indent < map_indent:
            break
        if indent > map_indent:
            raise ValueError(
                f"Unexpected mapping indentation at line {idx + 1}: {_safe_repr(line)}"
            )

        stripped = line[indent:]
        key, raw_val_with_comment = _split_yaml_key_value(stripped)
        unclosed_kind = _has_unclosed_quote_or_flow(raw_val_with_comment)

        if unclosed_kind in ('"', "'"):
            q_parts = [raw_val_with_comment.rstrip(" \t")]
            idx += 1
            closed_ok = False
            while idx < n:
                cont_line = lines[idx]
                if cont_line.strip(" ") == "":
                    q_parts.append("")
                    idx += 1
                    continue
                cont_indent = _extract_yaml_space_indent(cont_line, idx + 1)
                if cont_indent <= map_indent:
                    break
                q_parts.append(cont_line.strip(" \t"))
                idx += 1
                joined_q = _fold_yaml_lines(q_parts)
                if _has_unclosed_quote_or_flow(joined_q) is None:
                    result[key] = _parse_yaml_inline_value(
                        _strip_yaml_inline_comment(joined_q)
                    )
                    closed_ok = True
                    break
            if not closed_ok:
                raise ValueError(
                    f"Unclosed quoted YAML scalar for key {key!r}"
                )
            continue

        if unclosed_kind == "flow":
            flow_parts = [_strip_yaml_inline_comment(raw_val_with_comment)]
            idx += 1
            closed_ok = False
            while idx < n:
                cont_line = lines[idx]
                cont_stripped = cont_line.strip(" \t")
                if cont_stripped == "" or cont_stripped.startswith("#"):
                    if cont_stripped.startswith("#"):
                        _extract_yaml_space_indent(cont_line, idx + 1)
                    idx += 1
                    continue
                cont_indent = _extract_yaml_space_indent(cont_line, idx + 1)
                if cont_indent < map_indent or (
                    cont_indent == map_indent
                    and not cont_stripped.startswith(("]", "}"))
                ):
                    break
                flow_parts.append(_strip_yaml_inline_comment(cont_stripped))
                idx += 1
                joined_flow = " ".join(p for p in flow_parts if p)
                if _has_unclosed_quote_or_flow(joined_flow) is None:
                    result[key] = _parse_yaml_inline_value(joined_flow)
                    closed_ok = True
                    break
            if not closed_ok:
                raise ValueError(
                    f"Unclosed YAML flow collection for key {key!r}"
                )
            continue

        raw_val = _strip_yaml_inline_comment(raw_val_with_comment)

        block_match = _YAML_BLOCK_HEADER_RE.match(raw_val)
        if block_match:
            style, chomp, indent_digit = (
                block_match.group(1),
                block_match.group(2),
                block_match.group(3),
            )
            explicit_indent = int(indent_digit) if indent_digit else None
            val_str, idx = _consume_block_scalar(
                lines, idx + 1, map_indent, style, chomp, explicit_indent
            )
            result[key] = val_str
            continue

        if raw_val == "":
            next_idx = _next_meaningful_line(lines, idx + 1)
            if next_idx >= n:
                result[key] = None
                idx = next_idx
                break
            next_line = lines[next_idx]
            if min_indent == 0 and _YAML_FRONTMATTER_CLOSE_RE.match(next_line):
                result[key] = None
                idx = next_idx
                break
            next_indent = _extract_yaml_space_indent(next_line, next_idx + 1)
            next_stripped = next_line[next_indent:]
            if next_indent < map_indent:
                result[key] = None
                idx = next_idx
            elif next_indent >= map_indent and (
                next_stripped == "-" or next_stripped.startswith("- ")
            ):
                seq_val, idx = _parse_sequence(lines, next_idx, next_indent)
                result[key] = seq_val
            elif next_indent > map_indent:
                nested_map, idx = _parse_mapping(lines, next_idx, map_indent + 1)
                result[key] = nested_map
            else:
                result[key] = None
                idx = next_idx
            continue

        # Check for multiline plain scalar continuations (indented strictly > map_indent)
        idx += 1
        is_non_plain = raw_val.startswith(('"', "'", "[", "{"))

        if not is_non_plain:
            cont_parts = [raw_val]
            while idx < n:
                peek_line = lines[idx]
                if min_indent == 0 and _YAML_FRONTMATTER_CLOSE_RE.match(peek_line):
                    break
                peek_stripped = peek_line.strip(" \t")
                if peek_stripped == "":
                    # Look ahead to see if plain continuation resumes after blank line
                    look = _next_meaningful_line(lines, idx + 1)
                    if look < n and not (
                        min_indent == 0 and _YAML_FRONTMATTER_CLOSE_RE.match(lines[look])
                    ):
                        look_line = lines[look]
                        look_ws = look_line[
                            : len(look_line) - len(look_line.lstrip(" \t"))
                        ]
                        if "\t" not in look_ws and len(look_ws) > map_indent:
                            look_rest = look_line[len(look_ws) :]
                            if not _is_yaml_structural_line(look_rest):
                                cont_parts.append("")
                                idx += 1
                                continue
                    break
                if peek_stripped.startswith("#"):
                    _extract_yaml_space_indent(peek_line, idx + 1)
                    idx += 1
                    continue
                peek_indent = _extract_yaml_space_indent(peek_line, idx + 1)
                if peek_indent <= map_indent:
                    break
                peek_rest = peek_line[peek_indent:]
                if _is_yaml_structural_line(peek_rest):
                    raise ValueError(
                        f"Unexpected YAML structural entry in plain scalar continuation at line {idx + 1}: {_safe_repr(peek_line)}"
                    )
                cont_parts.append(_strip_yaml_inline_comment(peek_rest))
                idx += 1
            if len(cont_parts) > 1:
                result[key] = _fold_yaml_lines(cont_parts)
                continue

        result[key] = _parse_yaml_inline_value(raw_val)

    return result, idx


def parse_yaml_mapping(yaml_text: str) -> dict[str, Any]:
    """Parse a standalone YAML 1.2 mapping document (e.g., agents/openai.yaml)."""
    if not isinstance(yaml_text, str):
        raise ValueError("yaml_text must be a string")
    normalized = yaml_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    idx = _next_meaningful_line(lines, 0)
    if idx >= len(lines):
        return {}
    if _YAML_FRONTMATTER_OPEN_RE.match(lines[idx]):
        idx += 1
    mapping, end_idx = _parse_mapping(lines, idx, 0)
    end_idx = _next_meaningful_line(lines, end_idx)
    if end_idx < len(lines):
        if _YAML_FRONTMATTER_CLOSE_RE.match(lines[end_idx]):
            after_close = _next_meaningful_line(lines, end_idx + 1)
            if after_close < len(lines):
                raise ValueError(
                    f"Trailing unparsed YAML content after document end at line {after_close + 1}: {_safe_repr(lines[after_close])}"
                )
        else:
            raise ValueError(
                f"Trailing unparsed YAML content at line {end_idx + 1}: {_safe_repr(lines[end_idx])}"
            )
    return mapping


def parse_yaml_frontmatter(markdown_text: str) -> tuple[dict[str, Any], str]:
    """Extract and parse YAML frontmatter (`--- ... ---`) from Markdown text."""
    if not isinstance(markdown_text, str):
        raise ValueError("markdown_text must be a string")
    normalized = markdown_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or not _YAML_FRONTMATTER_OPEN_RE.match(lines[0]):
        return {}, normalized

    close_idx: Optional[int] = None
    for idx in range(1, len(lines)):
        if _YAML_FRONTMATTER_CLOSE_RE.match(lines[idx]):
            close_idx = idx
            break

    if close_idx is None:
        raise ValueError("Unclosed YAML frontmatter delimiter '---'")

    yaml_block = "\n".join(lines[1:close_idx])
    markdown_body = "\n".join(lines[close_idx + 1 :])
    frontmatter = parse_yaml_mapping(yaml_block) if yaml_block.strip() else {}
    return frontmatter, markdown_body
