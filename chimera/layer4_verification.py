"""Layer 4 REA Evidence Store, Deterministic Obligation Ledger, Taint Quarantine & Merkle Audit Chain."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import sqlite3
import stat
import weakref
from collections import deque
from collections.abc import Iterator, Mapping, Sequence, Set as AbstractSet
from pathlib import Path
from typing import Any, Optional, Union

from .gates import QualityGateController
from .schemas import (
    validate_obligation_record,
    validate_residual_unknown,
    validate_retained_evidence_ref,
)
from .types import (
    AUTHORITY_RANK,
    CONFIDENCE_RANK,
    EVIDENCE_ID_PATTERN,
    EVIDENCE_ID_RE,
    OBLIGATION_ID_PATTERN,
    OBLIGATION_ID_RE,
    SHA256_HEX_RE,
    UNKNOWN_ID_PATTERN,
    UNKNOWN_ID_RE,
    VALID_AUTHORITIES,
    VALID_CONFIDENCES,
    VALID_OBLIGATION_STATUSES,
    VALID_UNKNOWN_STATUSES,
    EvidenceRecord,
    GateVerdict,
    ObligationRecord,
    ProvenanceLevel,
    ResidualUnknown,
    mint_obligation_id,
    mint_unknown_id,
    utc_now_iso,
)

__all__ = [
    "EvidenceIntegrityError",
    "EvidenceStore",
    "ResidualUnknownMachine",
    "ObligationLedger",
    "AuditChainLogger",
    "FactExtractor",
]

_GENESIS_HASH: str = "0" * 64
_MAX_JSON_DEPTH: int = 200
_MAX_JSON_EXPANDED_BYTES: int = 8_388_608
_MAX_INT_BIT_LENGTH: int = 131_072
_BIGINT_DIRECT_BITS: int = 2_000
_BIGINT_CHUNK_BASE: int = 10**600
_MAX_VIEW_OFFSET: int = 1 << 62
_MAX_VIEW_LIMIT: int = 500
_MAX_FTS_LIMIT: int = 1000
_MAX_FTS_QUERY_TOKENS: int = 256
_MAX_LIST_LIMIT: int = 10_000
_FILE_HASH_CHUNK_BYTES: int = 65_536
_SUBJECT_RESERVED_KEYS: tuple[str, ...] = (
    "tracked_abspath",
    "subject_realpath",
    "subject_kind",
    "subject_sha256",
)
_RETAINED_REF_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "evidence_id",
        "authority",
        "confidence",
        "view_offset",
        "view_limit",
    }
)
_MAX_RETAINED_REF_STR_LEN: int = 256


class EvidenceIntegrityError(ValueError):
    """Raised when stored cryptographic evidence or metadata fails SHA-256 verification."""


def _raw_int(value: int) -> int:
    """Extract underlying PyLongObject value in O(1) without invoking subclass dunders."""
    return value if type(value) is int else int.__add__(value, 0)


def _raw_float(value: float) -> float:
    """Extract underlying PyFloatObject value in O(1) without invoking subclass dunders."""
    return value if type(value) is float else float.__mul__(value, 1.0)


def _raw_str(value: str) -> str:
    """Extract underlying PyUnicodeObject value without invoking subclass dunders."""
    return value if type(value) is str else str.__str__(value)


def _cap_preview(rendered: str) -> str:
    """Bound any rendered preview string to at most 160 characters."""
    return rendered if len(rendered) <= 160 else rendered[:157] + "..."


def _safe_value_preview(value: Any) -> str:
    """Format an arbitrary value in O(1) without huge-int or recursive container/DAG repr blowups."""
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        iv = _raw_int(value)
        bits = iv.bit_length()
        if bits > 256:
            sign = "-" if iv < 0 else ""
            return _cap_preview(f"<{sign}int bits={bits}>")
        return int.__str__(iv)
    if isinstance(value, float):
        return _cap_preview(float.__repr__(_raw_float(value)))
    if isinstance(value, str):
        s_len = str.__len__(value)
        if s_len > 120:
            rendered = str.__repr__(str.__getitem__(value, slice(0, 117))) + "..."
        else:
            rendered = str.__repr__(_raw_str(value))
        return _cap_preview(rendered)
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            with memoryview(value) as mv:
                b_len = mv.nbytes
                if b_len > 64:
                    return _cap_preview(f"<{type(value).__name__} len={b_len}>")
                rendered_b = bytes.__repr__(mv.tobytes())
        except TimeoutError:
            raise
        except (TypeError, ValueError, BufferError, OverflowError, RuntimeError):
            return _cap_preview(f"<{type(value).__name__} released/unreadable>")
        return _cap_preview(rendered_b)
    if isinstance(value, (Sequence, Mapping, AbstractSet, deque)):
        try:
            n = _raw_int(len(value))
        except TimeoutError:
            raise
        except (
            TypeError,
            ValueError,
            OverflowError,
            LookupError,
            AttributeError,
            ArithmeticError,
            RuntimeError,
        ):
            return _cap_preview(f"<{type(value).__name__} unmeasurable>")
        if n.bit_length() > 256:
            return _cap_preview(f"<{type(value).__name__} len=<huge>>")
        return _cap_preview(f"<{type(value).__name__} len={int.__str__(n)}>")
    return _cap_preview(f"<{type(value).__name__} object>")


def _os_error_label(exc: OSError) -> str:
    """Return a bounded, path-free diagnostic string for an OSError."""
    err_text = exc.strerror
    if isinstance(err_text, str) and str.__len__(err_text) > 0:
        return _cap_preview(_raw_str(err_text))
    return type(exc).__name__


def _is_clean_bound_path_str(val: Any, *, require_abs: bool = True) -> bool:
    """Return True iff val is a genuine NUL-free, non-blank UTF-8 str (and absolute when required)."""
    if type(val) is not str:
        return False
    if not val.strip() or "\x00" in val:
        return False
    try:
        val.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if require_abs and not os.path.isabs(val):
        return False
    return True


def _parse_id_list_json(
    raw_json: Any, id_regex: Any
) -> tuple[list[str], bool]:
    """Safely decode a SQLite JSON array of regex-validated ID strings without crashing on OOB corruption."""
    if type(raw_json) is not str or "\x00" in raw_json:
        return [], True
    try:
        raw_json.encode("utf-8")
        _enforce_raw_json_depth(raw_json, _MAX_JSON_DEPTH)
        parsed = json.loads(raw_json)
        _enforce_json_depth(parsed, _MAX_JSON_DEPTH)
    except TimeoutError:
        raise
    except (ValueError, TypeError, RecursionError, EvidenceIntegrityError):
        return [], True
    if type(parsed) is not list:
        return [], True
    clean_ids: list[str] = []
    corrupt = False
    for item in parsed:
        if type(item) is str and id_regex.match(item):
            if item not in clean_ids:
                clean_ids.append(item)
        else:
            corrupt = True
    return clean_ids, corrupt


def _anchor_unnormalized_path(fsp: str) -> str:
    """Anchor relative paths to cwd without lexically collapsing symlink/.. segments."""
    return fsp if os.path.isabs(fsp) else os.path.join(os.getcwd(), fsp)


def _require_strict_int(value: Any, field_name: str) -> int:
    """Require a genuine Python int, strictly rejecting bool and float, normalized to plain int."""
    if isinstance(value, (bool, float)) or not isinstance(value, int):
        raise ValueError(
            f"{field_name} must be an integer (not bool or float), got {_safe_value_preview(value)}"
        )
    return _raw_int(value)


def _ensure_utf8_str(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = False,
    reject_nul: bool = True,
) -> str:
    """Validate that value is a UTF-8 encodable str (no lone surrogates) and normalize to plain str."""
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be a string, got {_safe_value_preview(value)}"
        )
    plain = _raw_str(value)
    try:
        plain.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"{field_name} contains invalid UTF-8 lone surrogate characters"
        ) from exc
    if reject_nul and "\x00" in plain:
        raise ValueError(f"{field_name} must not contain NUL bytes")
    if not allow_empty and not plain.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return plain


def _validate_evidence_id(value: Any, field_name: str = "evidence_id") -> str:
    """Validate and C-slot normalize an evidence_id in O(1) with bounded error preview."""
    if not isinstance(value, str) or str.__len__(value) != 67:
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected {EVIDENCE_ID_PATTERN}"
        )
    plain = _raw_str(value)
    if not EVIDENCE_ID_RE.match(plain):
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected {EVIDENCE_ID_PATTERN}"
        )
    return plain


def _validate_obligation_id(value: Any, field_name: str = "obligation_id") -> str:
    """Validate and C-slot normalize an obligation_id in O(1) with bounded error preview."""
    if not isinstance(value, str) or not (12 <= str.__len__(value) <= 68):
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected {OBLIGATION_ID_PATTERN}"
        )
    plain = _raw_str(value)
    if not OBLIGATION_ID_RE.match(plain):
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected {OBLIGATION_ID_PATTERN}"
        )
    return plain


def _validate_unknown_id(value: Any, field_name: str = "unknown_id") -> str:
    """Validate and C-slot normalize an unknown_id in O(1) with bounded error preview."""
    if not isinstance(value, str) or str.__len__(value) != 68:
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected {UNKNOWN_ID_PATTERN}"
        )
    plain = _raw_str(value)
    if not UNKNOWN_ID_RE.match(plain):
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected {UNKNOWN_ID_PATTERN}"
        )
    return plain


def _validate_authority(value: Any, field_name: str = "authority") -> str:
    """Validate and C-slot normalize an authority tier in O(1) with bounded error preview."""
    if not isinstance(value, str) or str.__len__(value) > 64:
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected one of {VALID_AUTHORITIES}"
        )
    plain = _raw_str(value)
    if plain not in AUTHORITY_RANK:
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected one of {VALID_AUTHORITIES}"
        )
    return plain


def _validate_confidence(value: Any, field_name: str = "confidence") -> str:
    """Validate and C-slot normalize a confidence tier in O(1) with bounded error preview."""
    if not isinstance(value, str) or str.__len__(value) > 64:
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected one of {VALID_CONFIDENCES}"
        )
    plain = _raw_str(value)
    if plain not in CONFIDENCE_RANK:
        raise ValueError(
            f"Invalid {field_name} {_safe_value_preview(value)}; expected one of {VALID_CONFIDENCES}"
        )
    return plain


def _validate_fs_path_arg(raw_path: Any, field_name: str) -> str:
    """Validate a filesystem path argument against None, bool, bytes, blank, surrogates, and NUL."""
    if raw_path is None or isinstance(
        raw_path, (bool, bytes, bytearray, memoryview)
    ):
        raise ValueError(
            f"{field_name} must be a non-empty str or Path, got {type(raw_path).__name__}"
        )
    if not isinstance(raw_path, (str, os.PathLike)):
        raise ValueError(
            f"{field_name} must be a str or PathLike, got {type(raw_path).__name__}"
        )
    if isinstance(raw_path, str):
        fsp: Union[str, bytes] = _raw_str(raw_path)
    else:
        try:
            fsp = os.fspath(raw_path)
        except TimeoutError:
            raise
        except TypeError as exc:
            raise ValueError(
                f"{field_name} PathLike.__fspath__() must return str"
            ) from exc
    if isinstance(fsp, bytes):
        raise ValueError(f"{field_name} must not be bytes")
    return _ensure_utf8_str(fsp, field_name, allow_empty=False, reject_nul=True)


def _sha256_file(path: str) -> str:
    """Compute SHA-256 hex digest of a regular file in bounded 64KB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_FILE_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _format_canonical_int(value: int) -> bytes:
    """Serialize arbitrarily large Python ints (up to _MAX_INT_BIT_LENGTH) without set_int_max_str_digits."""
    iv = _raw_int(value)
    if iv.bit_length() <= _BIGINT_DIRECT_BITS:
        return int.__str__(iv).encode("ascii")
    neg = iv < 0
    mag = -iv if neg else iv
    chunks: list[str] = []
    while mag >= _BIGINT_CHUNK_BASE:
        mag, rem = divmod(mag, _BIGINT_CHUNK_BASE)
        chunks.append(f"{rem:0600d}")
    chunks.append(int.__str__(mag))
    chunks.reverse()
    prefix = "-" if neg else ""
    return (prefix + "".join(chunks)).encode("ascii")


def _parse_canonical_int(num_str: str) -> int:
    """Parse JSON integer strings (up to _MAX_INT_BIT_LENGTH bits) without set_int_max_str_digits."""
    if len(num_str) <= 600:
        return int(num_str)
    neg = num_str.startswith("-")
    digits = num_str[1:] if neg else num_str
    max_decimal_digits = int(_MAX_INT_BIT_LENGTH * 0.30103) + 4
    if not digits or len(digits) > max_decimal_digits or not digits.isascii() or not digits.isdigit():
        raise ValueError("JSON integer exceeds canonical bit-length limit")
    acc = 0
    step = 600
    rem = len(digits) % step
    idx = 0
    if rem:
        acc = int(digits[:rem])
        idx = rem
    while idx < len(digits):
        acc = acc * _BIGINT_CHUNK_BASE + int(digits[idx : idx + step])
        idx += step
    result = -acc if neg else acc
    if result.bit_length() > _MAX_INT_BIT_LENGTH:
        raise ValueError("JSON integer exceeds canonical bit-length limit")
    return result


def _enforce_raw_json_depth(
    raw_json: str, max_depth: int = _MAX_JSON_DEPTH
) -> None:
    """Iteratively scan raw JSON text nesting depth before json.loads to prevent C-stack RecursionError."""
    limit = max_depth + 1
    depth = 0
    in_str = False
    escaped = False
    for ch in raw_json:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "[" or ch == "{":
                depth += 1
                if depth > limit:
                    raise ValueError(
                        f"Maximum JSON nesting depth ({max_depth}) exceeded"
                    )
            elif ch == "]" or ch == "}":
                if depth > 0:
                    depth -= 1


def _enforce_json_depth(root: Any, max_depth: int = _MAX_JSON_DEPTH) -> None:
    """Iteratively enforce canonical JSON nesting depth without Python call-stack recursion."""
    stack: list[tuple[Any, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(
                f"Maximum JSON nesting depth ({max_depth}) exceeded"
            )
        if isinstance(node, dict):
            next_depth = depth + 1
            if next_depth > max_depth and node:
                raise ValueError(
                    f"Maximum JSON nesting depth ({max_depth}) exceeded"
                )
            for child in node.values():
                if isinstance(child, (dict, list)):
                    stack.append((child, next_depth))
        elif isinstance(node, list):
            next_depth = depth + 1
            if next_depth > max_depth and node:
                raise ValueError(
                    f"Maximum JSON nesting depth ({max_depth}) exceeded"
                )
            for child in node:
                if isinstance(child, (dict, list)):
                    stack.append((child, next_depth))


def _loads_canonical_json(raw_json: str) -> Any:
    """Deserialize JSON text while enforcing bounded nesting depth and >4300-digit canonical integers."""
    _enforce_raw_json_depth(raw_json, _MAX_JSON_DEPTH)
    parsed = json.loads(raw_json, parse_int=_parse_canonical_int)
    _enforce_json_depth(parsed, _MAX_JSON_DEPTH)
    return parsed


def canonical_json_bytes(obj: Any) -> bytes:
    """Two-pass O(V + E) DAG-safe and >4300-digit-int-safe RFC 8259 canonical JSON encoder."""
    pinned: list[Any] = []
    active: set[int] = set()
    memo_size: dict[int, tuple[int, int]] = {}
    memo_seq: dict[int, tuple[Any, ...]] = {}
    memo_map: dict[int, tuple[tuple[str, Any], ...]] = {}
    str_cache: dict[str, bytes] = {}

    def _encode_str(text: str) -> bytes:
        plain = _raw_str(text)
        cached = str_cache.get(plain)
        if cached is not None:
            return cached
        try:
            raw = json.dumps(plain, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(
                "JSON string contains invalid UTF-8 lone surrogate"
            ) from exc
        if len(raw) > _MAX_JSON_EXPANDED_BYTES:
            raise ValueError(
                f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
            )
        if len(str_cache) < 4096:
            str_cache[plain] = raw
        return raw

    def _measure(node: Any, depth: int) -> tuple[int, int]:
        if depth > _MAX_JSON_DEPTH:
            raise ValueError(
                f"Maximum JSON nesting depth ({_MAX_JSON_DEPTH}) exceeded"
            )
        if node is None:
            return 4, 0
        if isinstance(node, bool):
            return (4 if node else 5), 0
        if isinstance(node, int):
            iv = _raw_int(node)
            bits = iv.bit_length()
            if bits > _MAX_INT_BIT_LENGTH:
                raise ValueError(
                    f"Integer exceeds {_MAX_INT_BIT_LENGTH}-bit canonical JSON limit: "
                    f"{_safe_value_preview(iv)}"
                )
            est = max(1, int(bits * 0.30103) + 2) + (1 if iv < 0 else 0)
            if est > _MAX_JSON_EXPANDED_BYTES:
                raise ValueError(
                    f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
                )
            return est, 0
        if isinstance(node, float):
            fval = _raw_float(node)
            if not math.isfinite(fval):
                raise ValueError(
                    f"Non-finite float {_safe_value_preview(fval)} is not allowed in canonical JSON"
                )
            norm = 0.0 if fval == 0.0 else fval
            return len(float.__repr__(norm)), 0
        if isinstance(node, str):
            return len(_encode_str(node)), 0

        if isinstance(node, Mapping):
            oid = id(node)
            if oid in active:
                raise ValueError("Circular reference detected in JSON payload")
            hit = memo_size.get(oid)
            if hit is not None:
                sz, sub_h = hit
                if depth + sub_h > _MAX_JSON_DEPTH:
                    raise ValueError(
                        f"Maximum JSON nesting depth ({_MAX_JSON_DEPTH}) exceeded"
                    )
                return sz, sub_h
            pinned.append(node)
            validated_pairs: list[tuple[str, Any]] = []
            pinned.append(validated_pairs)
            active.add(oid)
            total = 2
            max_h = 0
            seen_keys: set[str] = set()
            for idx, (k, v) in enumerate(node.items()):
                if not isinstance(k, str):
                    raise ValueError(
                        f"Canonical JSON object keys must be strings, got {_safe_value_preview(k)}"
                    )
                k_plain = _raw_str(k)
                if k_plain in seen_keys:
                    raise ValueError(
                        f"Duplicate key {_safe_value_preview(k_plain)} detected in Mapping payload"
                    )
                seen_keys.add(k_plain)
                if idx > 0:
                    total += 1
                ksz = len(_encode_str(k_plain))
                if total + ksz + 1 > _MAX_JSON_EXPANDED_BYTES:
                    raise ValueError(
                        f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
                    )
                validated_pairs.append((k_plain, v))
                vsz, vh = _measure(v, depth + 1)
                total += ksz + 1 + vsz
                if total > _MAX_JSON_EXPANDED_BYTES:
                    raise ValueError(
                        f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
                    )
                if vh + 1 > max_h:
                    max_h = vh + 1
            map_snap = tuple(sorted(validated_pairs, key=lambda kv: kv[0]))
            pinned.append(map_snap)
            active.remove(oid)
            memo_map[oid] = map_snap
            memo_size[oid] = (total, max_h)
            return total, max_h

        if isinstance(node, Sequence) and not isinstance(
            node, (str, bytes, bytearray, memoryview, range, Mapping)
        ):
            oid = id(node)
            if oid in active:
                raise ValueError("Circular reference detected in JSON payload")
            hit = memo_size.get(oid)
            if hit is not None:
                sz, sub_h = hit
                if depth + sub_h > _MAX_JSON_DEPTH:
                    raise ValueError(
                        f"Maximum JSON nesting depth ({_MAX_JSON_DEPTH}) exceeded"
                    )
                return sz, sub_h
            pinned.append(node)
            seq_items: list[Any] = []
            pinned.append(seq_items)
            active.add(oid)
            total = 2
            max_h = 0
            for idx, item in enumerate(node):
                if idx > 0:
                    total += 1
                if total > _MAX_JSON_EXPANDED_BYTES:
                    raise ValueError(
                        f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
                    )
                seq_items.append(item)
                csz, ch = _measure(item, depth + 1)
                total += csz
                if total > _MAX_JSON_EXPANDED_BYTES:
                    raise ValueError(
                        f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
                    )
                if ch + 1 > max_h:
                    max_h = ch + 1
            seq_snap = tuple(seq_items)
            pinned.append(seq_snap)
            active.remove(oid)
            memo_seq[oid] = seq_snap
            memo_size[oid] = (total, max_h)
            return total, max_h

        raise TypeError(
            f"Object of type {type(node).__name__} is not canonical JSON serializable"
        )

    _measure(obj, 0)

    memo_bytes: dict[int, bytes] = {}

    def _encode(node: Any) -> bytes:
        if node is None:
            return b"null"
        if isinstance(node, bool):
            return b"true" if node else b"false"
        if isinstance(node, int):
            return _format_canonical_int(node)
        if isinstance(node, float):
            fval = _raw_float(node)
            if fval == 0.0:
                return b"0.0"
            return json.dumps(fval, allow_nan=False).encode("ascii")
        if isinstance(node, str):
            return _encode_str(node)
        if isinstance(node, Mapping):
            oid = id(node)
            cached = memo_bytes.get(oid)
            if cached is not None:
                return cached
            map_snap = memo_map[oid]
            parts: list[bytes] = []
            for k, v in map_snap:
                parts.append(_encode_str(k) + b":" + _encode(v))
            encoded = b"{" + b",".join(parts) + b"}"
            if len(encoded) > _MAX_JSON_EXPANDED_BYTES:
                raise ValueError(
                    f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
                )
            memo_bytes[oid] = encoded
            return encoded
        if isinstance(node, Sequence) and not isinstance(
            node, (str, bytes, bytearray, memoryview, range, Mapping)
        ):
            oid = id(node)
            cached = memo_bytes.get(oid)
            if cached is not None:
                return cached
            seq_snap = memo_seq[oid]
            encoded = b"[" + b",".join(_encode(item) for item in seq_snap) + b"]"
            if len(encoded) > _MAX_JSON_EXPANDED_BYTES:
                raise ValueError(
                    f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
                )
            memo_bytes[oid] = encoded
            return encoded
        raise TypeError(
            f"Object of type {type(node).__name__} is not canonical JSON serializable"
        )

    result = _encode(obj)
    if len(result) > _MAX_JSON_EXPANDED_BYTES:
        raise ValueError(
            f"Canonical JSON expansion exceeds {_MAX_JSON_EXPANDED_BYTES}-byte limit"
        )
    if pinned:
        pinned.clear()
    return result


def _close_sqlite_quietly(conn: sqlite3.Connection) -> None:
    """Close a SQLite connection safely during finalization without raising."""
    try:
        conn.close()
    except Exception:
        pass


class _SQLiteDatabase:
    """Managed SQLite handle supporting WAL file-backed paths and persistent :memory: stores."""

    def __init__(self, db_path: Union[str, Path]) -> None:
        fsp = _validate_fs_path_arg(db_path, "db_path")
        self._closed = False
        if fsp == ":memory:":
            self.is_memory = True
            self.db_path: Union[str, Path] = ":memory:"
            conn = sqlite3.connect(":memory:", isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA synchronous = NORMAL")
            self._mem_conn: Optional[sqlite3.Connection] = conn
            self._finalizer: Optional[weakref.finalize] = weakref.finalize(
                self, _close_sqlite_quietly, conn
            )
        else:
            self.is_memory = False
            self._mem_conn = None
            self._finalizer = None
            try:
                st_exists = os.path.exists(fsp)
                if st_exists and os.path.isdir(fsp):
                    raise ValueError(
                        f"db_path must point to a SQLite file, not a directory: {_safe_value_preview(fsp)}"
                    )
                abs_p = Path(os.path.abspath(fsp))
                abs_p.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ValueError(
                    f"Invalid SQLite db_path {_safe_value_preview(fsp)}: {_os_error_label(exc)}"
                ) from exc
            self.db_path = abs_p
            with self.connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.execute("PRAGMA foreign_keys = ON")

    @contextlib.contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise ValueError("SQLite database handle is closed")
        if self.is_memory:
            assert self._mem_conn is not None
            yield self._mem_conn
            return
        with contextlib.closing(
            sqlite3.connect(
                str(self.db_path), timeout=30.0, isolation_level=None
            )
        ) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn

    @contextlib.contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        with self.connect() as conn:
            started_here = not conn.in_transaction
            if started_here:
                conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                if started_here and conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            else:
                if started_here and conn.in_transaction:
                    conn.execute("COMMIT")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        elif self._mem_conn is not None:
            _close_sqlite_quietly(self._mem_conn)
        self._mem_conn = None


def _compile_fts5_match_query(query: str) -> Optional[str]:
    """Compile arbitrary search text into deduplicated, bounded double-quoted FTS5 phrase tokens."""
    if not isinstance(query, str):
        raise ValueError(
            f"FTS query must be a string, got {_safe_value_preview(query)}"
        )
    plain_query = _raw_str(query)
    cleaned = (
        plain_query.replace("\x00", " ")
        .encode("utf-8", errors="replace")
        .decode("utf-8")
    )
    raw_tokens = list(dict.fromkeys(cleaned.split()))
    if not raw_tokens:
        return None
    if len(raw_tokens) > _MAX_FTS_QUERY_TOKENS:
        raw_tokens = raw_tokens[:_MAX_FTS_QUERY_TOKENS]
    tokens = [
        f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in raw_tokens
    ]
    return " ".join(tokens)


def _is_evidence_subject_fresh(rec: EvidenceRecord) -> bool:
    """Verify on-disk realpath, regular-file mode, and SHA-256 freshness for an EvidenceRecord."""
    has_subject = rec.subject_path is not None or any(
        rk in rec.metadata for rk in _SUBJECT_RESERVED_KEYS
    )
    if not has_subject:
        return True
    if not _is_clean_bound_path_str(rec.subject_path, require_abs=True):
        return False
    raw_tracked = rec.metadata.get("tracked_abspath")
    if not _is_clean_bound_path_str(raw_tracked, require_abs=True):
        return False
    raw_real = rec.metadata.get("subject_realpath")
    if (
        not _is_clean_bound_path_str(raw_real, require_abs=True)
        or raw_real != rec.subject_path
    ):
        return False
    assert isinstance(raw_tracked, str)
    assert isinstance(raw_real, str)
    kind = rec.metadata.get("subject_kind")
    if kind not in ("file", "dir"):
        return False
    if kind == "dir":
        if "subject_sha256" in rec.metadata:
            return False
        try:
            current_real = os.path.realpath(raw_tracked, strict=True)
            st = os.stat(current_real)
            if not stat.S_ISDIR(st.st_mode):
                return False
            return current_real == raw_real
        except (OSError, ValueError):
            return False
    expected_sha = rec.metadata.get("subject_sha256")
    if not isinstance(expected_sha, str) or not SHA256_HEX_RE.match(expected_sha):
        return False
    try:
        current_real = os.path.realpath(raw_tracked, strict=True)
        st = os.stat(current_real)
        if not stat.S_ISREG(st.st_mode):
            return False
        if current_real != raw_real:
            return False
        return _sha256_file(current_real) == expected_sha
    except (OSError, ValueError):
        return False


class EvidenceStore:
    """SQLite WAL + FTS5 cryptographic Evidence Bundle store and Section 6.2 paged reader (F12)."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._db = _SQLiteDatabase(db_path)
        self.db_path: Union[str, Path] = self._db.db_path
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._db.write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_bundles (
                    evidence_id TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    self_addressed INTEGER NOT NULL DEFAULT 1,
                    payload_kind TEXT NOT NULL,
                    payload_blob BLOB NOT NULL,
                    payload_text TEXT NOT NULL,
                    byte_length INTEGER NOT NULL,
                    authority TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    subject_path TEXT,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
                    evidence_id UNINDEXED,
                    payload_text,
                    operation,
                    subject_path,
                    tokenize = 'unicode61'
                )
                """
            )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._db.close()

    def __enter__(self) -> "EvidenceStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("EvidenceStore is closed")

    @staticmethod
    def _row_to_verified_record(row: sqlite3.Row) -> EvidenceRecord:
        ev_preview = _safe_value_preview(row["evidence_id"])
        raw_blob = row["payload_blob"]
        if not isinstance(raw_blob, (bytes, bytearray, memoryview)):
            raise EvidenceIntegrityError(
                f"Corrupted payload_blob type for {ev_preview}"
            )
        with memoryview(raw_blob) as mv_blob:
            blob = mv_blob.tobytes()
        stored_sha = row["sha256"]
        if not isinstance(stored_sha, str) or not SHA256_HEX_RE.match(stored_sha):
            raise EvidenceIntegrityError(
                f"Corrupted sha256 digest column for {ev_preview}"
            )
        actual_sha = hashlib.sha256(blob).hexdigest()
        if actual_sha != stored_sha:
            raise EvidenceIntegrityError(
                f"Evidence bundle SHA-256 mismatch for {ev_preview}: "
                f"expected {stored_sha}, computed {actual_sha}"
            )
        stored_len = row["byte_length"]
        if (
            isinstance(stored_len, bool)
            or not isinstance(stored_len, int)
            or stored_len != len(blob)
        ):
            raise EvidenceIntegrityError(
                f"Evidence bundle byte_length mismatch for {ev_preview}: "
                f"stored {_safe_value_preview(stored_len)}, actual {len(blob)}"
            )

        kind = row["payload_kind"]
        if kind in ("str", "dict"):
            try:
                expected_text = blob.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise EvidenceIntegrityError(
                    f"Corrupted UTF-8 payload_blob for {ev_preview}"
                ) from exc
            if kind == "dict":
                try:
                    parsed_payload = _loads_canonical_json(expected_text)
                except TimeoutError:
                    raise
                except (ValueError, TypeError, RecursionError) as exc:
                    raise EvidenceIntegrityError(
                        f"Invalid dict JSON payload_blob for {ev_preview}: {exc}"
                    ) from exc
                if not isinstance(parsed_payload, dict):
                    raise EvidenceIntegrityError(
                        f"payload_kind='dict' payload_blob must decode to an object for {ev_preview}"
                    )
        elif kind == "bytes":
            expected_text = blob.decode("utf-8", errors="replace")
        else:
            raise EvidenceIntegrityError(
                f"Unknown payload_kind {_safe_value_preview(kind)} for {ev_preview}"
            )

        if not isinstance(row["payload_text"], str) or row["payload_text"] != expected_text:
            raise EvidenceIntegrityError(
                f"Tampered payload_text column detected for {ev_preview}"
            )

        self_addr = row["self_addressed"]
        if (
            isinstance(self_addr, bool)
            or not isinstance(self_addr, int)
            or self_addr not in (0, 1)
        ):
            raise EvidenceIntegrityError(
                f"Invalid self_addressed flag {_safe_value_preview(self_addr)} for {ev_preview}"
            )
        if self_addr == 1 and row["evidence_id"] != f"ev_{actual_sha}":
            raise EvidenceIntegrityError(
                f"Self-addressed evidence_id mismatch: {ev_preview} != 'ev_{actual_sha}'"
            )

        raw_op = row["operation"]
        if not isinstance(raw_op, str) or not raw_op.strip() or "\x00" in raw_op:
            raise EvidenceIntegrityError(
                f"Corrupted operation column for {ev_preview}"
            )
        raw_subj = row["subject_path"]
        if raw_subj is not None and not _is_clean_bound_path_str(
            raw_subj, require_abs=True
        ):
            raise EvidenceIntegrityError(
                f"Corrupted subject_path column for {ev_preview}"
            )
        raw_ts = row["created_at"]
        if not isinstance(raw_ts, str) or not raw_ts.strip() or "\x00" in raw_ts:
            raise EvidenceIntegrityError(
                f"Corrupted created_at column for {ev_preview}"
            )

        raw_meta_json = row["metadata_json"]
        if not isinstance(raw_meta_json, str):
            raise EvidenceIntegrityError(
                f"Corrupted metadata_json for {ev_preview}"
            )
        try:
            parsed_meta = _loads_canonical_json(raw_meta_json)
        except TimeoutError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceIntegrityError(
                f"Invalid JSON in metadata_json for {ev_preview}: {exc}"
            ) from exc
        if not isinstance(parsed_meta, dict):
            raise EvidenceIntegrityError(
                f"metadata_json must decode to an object for {ev_preview}"
            )
        for rk in ("tracked_abspath", "subject_realpath"):
            if rk in parsed_meta:
                rv = parsed_meta[rk]
                if (
                    isinstance(rv, str)
                    and rv != ""
                    and not _is_clean_bound_path_str(rv, require_abs=True)
                ):
                    raise EvidenceIntegrityError(
                        f"Corrupted metadata {rk} for {ev_preview}"
                    )

        try:
            return EvidenceRecord(
                evidence_id=row["evidence_id"],
                sha256=actual_sha,
                authority=row["authority"],
                confidence=row["confidence"],
                operation=row["operation"],
                subject_path=row["subject_path"],
                payload_text=expected_text,
                byte_length=len(blob),
                created_at=row["created_at"],
                metadata=parsed_meta,
            )
        except TimeoutError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceIntegrityError(
                f"Tampered EvidenceRecord fields for {ev_preview}: {exc}"
            ) from exc

    def record_evidence(
        self,
        payload: Union[bytes, bytearray, memoryview, str, Mapping[str, Any]],
        authority: str = "shipped-artifact",
        confidence: str = "observed",
        evidence_id: Optional[str] = None,
        subject_path: Optional[Union[str, Path]] = None,
        operation: str = "generic",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> EvidenceRecord:
        self._ensure_open()

        authority = _validate_authority(authority, "authority")
        confidence = _validate_confidence(confidence, "confidence")
        clean_op = _ensure_utf8_str(
            operation, "operation", allow_empty=False, reject_nul=True
        )

        if metadata is None:
            meta_dict: dict[str, Any] = {}
        elif not isinstance(metadata, Mapping):
            raise ValueError(
                f"metadata must be a mapping, got {type(metadata).__name__}"
            )
        else:
            canonical_meta_probe = canonical_json_bytes(metadata)
            meta_dict = _loads_canonical_json(canonical_meta_probe.decode("utf-8"))

        envelope_ev_id: Optional[str] = None
        if isinstance(payload, (bytes, bytearray, memoryview)):
            with memoryview(payload) as mv_payload:
                payload_blob = mv_payload.tobytes()
            payload_text = payload_blob.decode("utf-8", errors="replace")
            payload_kind = "bytes"
        elif isinstance(payload, str):
            plain_payload = _ensure_utf8_str(
                payload, "payload", allow_empty=True, reject_nul=False
            )
            payload_blob = plain_payload.encode("utf-8")
            payload_text = plain_payload
            payload_kind = "str"
        elif isinstance(payload, Mapping):
            payload_blob = canonical_json_bytes(payload)
            payload_text = payload_blob.decode("utf-8")
            payload_kind = "dict"
            if '"evidence_id"' in payload_text:
                parsed_payload = _loads_canonical_json(payload_text)
                if isinstance(parsed_payload, dict):
                    cand = parsed_payload.get("evidence_id")
                    if cand is None and isinstance(
                        parsed_payload.get("structuredContent"), dict
                    ):
                        cand = parsed_payload["structuredContent"].get(
                            "evidence_id"
                        )
                    if isinstance(cand, str) and EVIDENCE_ID_RE.match(cand):
                        envelope_ev_id = cand
        else:
            raise TypeError(
                f"payload must be bytes, str, or Mapping, got {type(payload).__name__}"
            )

        sha256 = hashlib.sha256(payload_blob).hexdigest()

        if evidence_id is not None:
            resolved_ev_id = _validate_evidence_id(evidence_id, "evidence_id")
            self_addressed = 1 if resolved_ev_id == f"ev_{sha256}" else 0
        elif envelope_ev_id is not None:
            resolved_ev_id = envelope_ev_id
            self_addressed = 1 if resolved_ev_id == f"ev_{sha256}" else 0
        else:
            resolved_ev_id = f"ev_{sha256}"
            self_addressed = 1

        for reserved_key in _SUBJECT_RESERVED_KEYS:
            meta_dict.pop(reserved_key, None)
        caller_non_reserved_meta: dict[str, Any] = dict(meta_dict)
        computed_subject_meta: dict[str, Any] = {}
        resolved_subject_path: Optional[str] = None
        if subject_path is not None:
            fsp = _validate_fs_path_arg(subject_path, "subject_path")
            tracked_abspath = _anchor_unnormalized_path(fsp)
            try:
                st = os.stat(tracked_abspath)
            except FileNotFoundError:
                resolved_subject_path = os.path.realpath(tracked_abspath)
                computed_subject_meta["tracked_abspath"] = tracked_abspath
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError(
                        f"Symlink loop detected in subject_path: {_safe_value_preview(fsp)}"
                    ) from exc
                if isinstance(exc, PermissionError):
                    resolved_subject_path = os.path.realpath(tracked_abspath)
                    computed_subject_meta["tracked_abspath"] = tracked_abspath
                else:
                    raise ValueError(
                        f"Invalid subject_path {_safe_value_preview(fsp)}: {_os_error_label(exc)}"
                    ) from exc
            else:
                real_p = os.path.realpath(tracked_abspath, strict=True)
                resolved_subject_path = real_p
                computed_subject_meta["tracked_abspath"] = tracked_abspath
                computed_subject_meta["subject_realpath"] = real_p
                if stat.S_ISREG(st.st_mode):
                    computed_subject_meta["subject_kind"] = "file"
                    try:
                        computed_subject_meta["subject_sha256"] = _sha256_file(
                            real_p
                        )
                    except PermissionError:
                        pass
                elif stat.S_ISDIR(st.st_mode):
                    computed_subject_meta["subject_kind"] = "dir"
            meta_dict.update(computed_subject_meta)

        meta_json = canonical_json_bytes(meta_dict).decode("utf-8")
        created_at = utc_now_iso()

        with self._db.write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM evidence_bundles WHERE evidence_id = ?",
                (resolved_ev_id,),
            ).fetchone()
            if existing is not None:
                verified_existing = self._row_to_verified_record(existing)
                with memoryview(existing["payload_blob"]) as mv_existing:
                    existing_blob = mv_existing.tobytes()
                if (
                    existing_blob != payload_blob
                    or existing["sha256"] != sha256
                    or existing["authority"] != authority
                    or existing["confidence"] != confidence
                ):
                    raise ValueError(
                        f"Conflicting payload or authority for existing evidence_id {_safe_value_preview(resolved_ev_id)}"
                    )

                existing_meta = verified_existing.metadata
                merged_meta: dict[str, Any] = {
                    k: v
                    for k, v in existing_meta.items()
                    if k not in _SUBJECT_RESERVED_KEYS
                }
                merged_meta.update(caller_non_reserved_meta)

                if (
                    existing_meta.get("contradiction") is True
                    or caller_non_reserved_meta.get("contradiction") is True
                ):
                    merged_meta["contradiction"] = True
                if (
                    existing_meta.get("tool_failure") is True
                    or caller_non_reserved_meta.get("tool_failure") is True
                ):
                    merged_meta["tool_failure"] = True

                if subject_path is not None:
                    next_subject_path = resolved_subject_path
                    merged_meta.update(computed_subject_meta)
                elif verified_existing.subject_path is not None:
                    next_subject_path = verified_existing.subject_path
                    for rk in _SUBJECT_RESERVED_KEYS:
                        if rk in existing_meta:
                            merged_meta[rk] = existing_meta[rk]
                else:
                    next_subject_path = None

                if clean_op == "generic" and verified_existing.operation != "generic":
                    next_op = verified_existing.operation
                else:
                    next_op = clean_op

                next_meta_json = canonical_json_bytes(merged_meta).decode(
                    "utf-8"
                )
                if (
                    existing["subject_path"] != next_subject_path
                    or existing["operation"] != next_op
                    or existing["metadata_json"] != next_meta_json
                ):
                    conn.execute(
                        """
                        UPDATE evidence_bundles
                        SET operation = ?, subject_path = ?, metadata_json = ?
                        WHERE evidence_id = ?
                        """,
                        (
                            next_op,
                            next_subject_path,
                            next_meta_json,
                            resolved_ev_id,
                        ),
                    )
                    fts_rows = conn.execute(
                        "SELECT rowid FROM evidence_fts WHERE evidence_id = ?",
                        (resolved_ev_id,),
                    ).fetchall()
                    for fts_row in fts_rows:
                        conn.execute(
                            "DELETE FROM evidence_fts WHERE rowid = ?",
                            (fts_row["rowid"],),
                        )
                    conn.execute(
                        """
                        INSERT INTO evidence_fts (evidence_id, payload_text, operation, subject_path)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            resolved_ev_id,
                            verified_existing.payload_text,
                            next_op,
                            next_subject_path or "",
                        ),
                    )
                    updated_row = conn.execute(
                        "SELECT * FROM evidence_bundles WHERE evidence_id = ?",
                        (resolved_ev_id,),
                    ).fetchone()
                    assert updated_row is not None
                    return self._row_to_verified_record(updated_row)
                return verified_existing

            conn.execute(
                """
                INSERT INTO evidence_bundles (
                    evidence_id, sha256, self_addressed, payload_kind,
                    payload_blob, payload_text, byte_length, authority,
                    confidence, operation, subject_path, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_ev_id,
                    sha256,
                    self_addressed,
                    payload_kind,
                    sqlite3.Binary(payload_blob),
                    payload_text,
                    len(payload_blob),
                    authority,
                    confidence,
                    clean_op,
                    resolved_subject_path,
                    created_at,
                    meta_json,
                ),
            )
            conn.execute(
                """
                INSERT INTO evidence_fts (evidence_id, payload_text, operation, subject_path)
                VALUES (?, ?, ?, ?)
                """,
                (
                    resolved_ev_id,
                    payload_text,
                    clean_op,
                    resolved_subject_path or "",
                ),
            )

        return EvidenceRecord(
            evidence_id=resolved_ev_id,
            sha256=sha256,
            authority=authority,
            confidence=confidence,
            operation=clean_op,
            subject_path=resolved_subject_path,
            payload_text=payload_text,
            byte_length=len(payload_blob),
            created_at=created_at,
            metadata=meta_dict,
        )

    def get_evidence(self, evidence_id: str) -> Optional[EvidenceRecord]:
        self._ensure_open()
        clean_ev_id = _validate_evidence_id(evidence_id, "evidence_id")
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM evidence_bundles WHERE evidence_id = ?",
                (clean_ev_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_verified_record(row)

    def list_evidence(self, limit: int = 100) -> list[EvidenceRecord]:
        self._ensure_open()
        clean_limit = _require_strict_int(limit, "limit")
        if clean_limit < 1 or clean_limit > _MAX_LIST_LIMIT:
            raise ValueError(
                f"limit must be in 1..{_MAX_LIST_LIMIT}, got {_safe_value_preview(clean_limit)}"
            )
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evidence_bundles ORDER BY rowid ASC LIMIT ?",
                (clean_limit,),
            ).fetchall()
        return [self._row_to_verified_record(row) for row in rows]

    def read_retained_view(self, ref: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_open()
        if not isinstance(ref, Mapping):
            raise ValueError(
                f"Invalid retained-evidence reference: expected Mapping, got {_safe_value_preview(ref)}"
            )

        clean_ref: dict[str, Any] = {}
        for idx, (k, v) in enumerate(ref.items()):
            if idx >= 32:
                raise ValueError(
                    "Invalid retained-evidence reference: too many properties"
                )
            if not isinstance(k, str):
                raise ValueError(
                    f"Invalid retained-evidence reference: object key {_safe_value_preview(k)} must be a string"
                )
            if str.__len__(k) > 128:
                raise ValueError(
                    f"Invalid retained-evidence reference: unexpected property {_safe_value_preview(k)}"
                )
            k_plain = _raw_str(k)
            if k_plain in clean_ref:
                raise ValueError(
                    f"Invalid retained-evidence reference: duplicate key {_safe_value_preview(k_plain)}"
                )
            if k_plain not in _RETAINED_REF_ALLOWED_KEYS:
                raise ValueError(
                    f"Invalid retained-evidence reference: unexpected property {_safe_value_preview(k_plain)}"
                )
            if isinstance(v, bool):
                raise ValueError(
                    f"Invalid retained-evidence reference field {k_plain}: "
                    f"boolean value {_safe_value_preview(v)} is not allowed"
                )
            elif isinstance(v, int):
                iv = _raw_int(v)
                if iv.bit_length() > 256:
                    raise ValueError(
                        f"Invalid retained-evidence reference field {k_plain}: "
                        f"integer out of range ({_safe_value_preview(iv)})"
                    )
                clean_ref[k_plain] = iv
            elif isinstance(v, float):
                fv = _raw_float(v)
                if not math.isfinite(fv):
                    raise ValueError(
                        f"Invalid retained-evidence reference field {k_plain}: "
                        f"non-finite float {_safe_value_preview(fv)}"
                    )
                clean_ref[k_plain] = fv
            elif isinstance(v, str):
                if str.__len__(v) > _MAX_RETAINED_REF_STR_LEN:
                    raise ValueError(
                        f"Invalid retained-evidence reference field {k_plain}: "
                        f"string value too long ({_safe_value_preview(v)})"
                    )
                clean_ref[k_plain] = _raw_str(v)
            else:
                raise ValueError(
                    f"Invalid retained-evidence reference field {k_plain}: "
                    f"unsupported value {_safe_value_preview(v)}"
                )

        if "view_offset" in clean_ref:
            _require_strict_int(clean_ref["view_offset"], "view_offset")
        if "view_limit" in clean_ref:
            _require_strict_int(clean_ref["view_limit"], "view_limit")

        valid, errors = validate_retained_evidence_ref(clean_ref)
        if not valid:
            raise ValueError(
                f"Invalid retained-evidence reference: {'; '.join(errors)}"
            )

        view_offset = _require_strict_int(
            clean_ref.get("view_offset", 0), "view_offset"
        )
        view_limit = _require_strict_int(
            clean_ref.get("view_limit", 200), "view_limit"
        )
        if view_offset < 0 or view_offset > _MAX_VIEW_OFFSET:
            raise ValueError(
                f"view_offset must be in 0..{_MAX_VIEW_OFFSET}, got {_safe_value_preview(view_offset)}"
            )
        if view_limit < 1 or view_limit > _MAX_VIEW_LIMIT:
            raise ValueError(
                f"view_limit must be in 1..{_MAX_VIEW_LIMIT}, got {_safe_value_preview(view_limit)}"
            )

        ev_id = clean_ref["evidence_id"]
        rec = self.get_evidence(ev_id)
        if rec is None:
            raise ValueError(
                f"Evidence bundle not found in EvidenceStore: {_safe_value_preview(ev_id)}"
            )
        if clean_ref["authority"] != rec.authority:
            raise ValueError(
                f"Retained-evidence authority spoofing mismatch: "
                f"pointer has {_safe_value_preview(clean_ref['authority'])}, "
                f"stored bundle has {_safe_value_preview(rec.authority)}"
            )
        if clean_ref["confidence"] != rec.confidence:
            raise ValueError(
                f"Retained-evidence confidence spoofing mismatch: "
                f"pointer has {_safe_value_preview(clean_ref['confidence'])}, "
                f"stored bundle has {_safe_value_preview(rec.confidence)}"
            )

        all_lines = rec.payload_text.splitlines()
        total_lines = len(all_lines)
        if view_offset >= total_lines:
            sliced: list[str] = []
        else:
            sliced = all_lines[view_offset : view_offset + view_limit]
        joined_text = "\n".join(sliced)
        has_more = (view_offset + len(sliced)) < total_lines

        return {
            "kind": "retained-evidence",
            "evidence_id": rec.evidence_id,
            "sha256": rec.sha256,
            "authority": rec.authority,
            "confidence": rec.confidence,
            "lines": sliced,
            "text": joined_text,
            "content": joined_text,
            "view_offset": view_offset,
            "view_limit": view_limit,
            "line_count": len(sliced),
            "total_lines": total_lines,
            "has_more": has_more,
        }

    def search_fts(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        self._ensure_open()
        if not isinstance(query, str):
            raise ValueError(
                f"query must be a string, got {_safe_value_preview(query)}"
            )
        clean_limit = _require_strict_int(limit, "limit")
        if clean_limit < 1 or clean_limit > _MAX_FTS_LIMIT:
            raise ValueError(
                f"limit must be in 1..{_MAX_FTS_LIMIT}, got {_safe_value_preview(clean_limit)}"
            )

        compiled = _compile_fts5_match_query(_raw_str(query))
        if compiled is None:
            return []

        with self._db.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    b.*,
                    snippet(evidence_fts, 1, '[', ']', '...', 16) AS fts_snippet,
                    bm25(evidence_fts) AS fts_rank
                FROM evidence_fts
                JOIN evidence_bundles AS b ON b.evidence_id = evidence_fts.evidence_id
                WHERE evidence_fts MATCH ?
                ORDER BY fts_rank ASC, b.evidence_id ASC
                LIMIT ?
                """,
                (compiled, clean_limit),
            ).fetchall()

        hits: list[dict[str, Any]] = []
        for row in rows:
            rec = self._row_to_verified_record(row)
            hits.append(
                {
                    "evidence_id": rec.evidence_id,
                    "sha256": rec.sha256,
                    "authority": rec.authority,
                    "confidence": rec.confidence,
                    "operation": rec.operation,
                    "subject_path": rec.subject_path,
                    "byte_length": rec.byte_length,
                    "created_at": rec.created_at,
                    "snippet": str(row["fts_snippet"] or ""),
                    "rank": float(row["fts_rank"]),
                }
            )
        return hits


class ResidualUnknownMachine:
    """Explicit fail-closed Residual Unknown state machine (`unk_[a-f0-9]{64}`, F14)."""

    def __init__(
        self,
        db_path: Union[str, Path] = ":memory:",
        evidence_store: Optional[EvidenceStore] = None,
        *,
        _shared_db: Optional[_SQLiteDatabase] = None,
    ) -> None:
        if evidence_store is not None and not isinstance(
            evidence_store, EvidenceStore
        ):
            raise TypeError(
                f"evidence_store must be an EvidenceStore or None, got {type(evidence_store).__name__}"
            )
        self.evidence_store = evidence_store
        if _shared_db is not None:
            self._db = _shared_db
            self._owns_db = False
        else:
            self._db = _SQLiteDatabase(db_path)
            self._owns_db = True
        self.db_path: Union[str, Path] = self._db.db_path
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._db.write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS residual_unknowns (
                    unknown_id TEXT PRIMARY KEY,
                    obligation_id TEXT NOT NULL,
                    boundary TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    recommended_probe TEXT NOT NULL,
                    status TEXT NOT NULL,
                    resolved_by_evidence TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_residual_unknowns_obligation
                ON residual_unknowns(obligation_id)
                """
            )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._owns_db:
                self._db.close()

    def __enter__(self) -> "ResidualUnknownMachine":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("ResidualUnknownMachine is closed")

    @staticmethod
    def _emit_verified_dict(unk: ResidualUnknown) -> dict[str, Any]:
        payload = unk.to_dict()
        valid, errors = validate_residual_unknown(payload)
        if not valid:
            raise ValueError(
                f"ResidualUnknown failed Section 6.3 schema validation: {'; '.join(errors)}"
            )
        return payload

    @classmethod
    def _validate_unknown_row(cls, row: sqlite3.Row) -> dict[str, Any]:
        unk_preview = _safe_value_preview(row["unknown_id"])
        for str_col in (
            "unknown_id",
            "obligation_id",
            "boundary",
            "reason",
            "recommended_probe",
            "status",
            "created_at",
            "updated_at",
        ):
            col_val = row[str_col]
            if (
                type(col_val) is not str
                or not col_val.strip()
                or "\x00" in col_val
            ):
                raise EvidenceIntegrityError(
                    f"Corrupted {str_col} in residual_unknowns for {unk_preview}"
                )
            try:
                col_val.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise EvidenceIntegrityError(
                    f"Invalid UTF-8 in {str_col} for {unk_preview}"
                ) from exc

        uid_val = row["unknown_id"]
        if not UNKNOWN_ID_RE.match(uid_val):
            raise EvidenceIntegrityError(
                f"Corrupted unknown_id {unk_preview} in residual_unknowns"
            )
        oid_val = row["obligation_id"]
        if not OBLIGATION_ID_RE.match(oid_val):
            raise EvidenceIntegrityError(
                f"Corrupted obligation_id {_safe_value_preview(oid_val)} for {unk_preview}"
            )
        st_val = row["status"]
        if st_val not in VALID_UNKNOWN_STATUSES:
            raise EvidenceIntegrityError(
                f"Corrupted status {_safe_value_preview(st_val)} for {unk_preview}"
            )
        rbe_val = row["resolved_by_evidence"]
        if st_val != "RESOLVED":
            if rbe_val is not None:
                raise EvidenceIntegrityError(
                    f"Unexpected resolved_by_evidence on {st_val} unknown {unk_preview}"
                )
        else:
            if (
                type(rbe_val) is not str
                or "\x00" in rbe_val
                or not EVIDENCE_ID_RE.match(rbe_val)
            ):
                raise EvidenceIntegrityError(
                    f"Corrupted resolved_by_evidence {_safe_value_preview(rbe_val)} for {unk_preview}"
                )
            try:
                rbe_val.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise EvidenceIntegrityError(
                    f"Invalid UTF-8 in resolved_by_evidence for {unk_preview}"
                ) from exc

        try:
            unk = ResidualUnknown(
                unknown_id=uid_val,
                obligation_id=oid_val,
                boundary=row["boundary"],
                reason=row["reason"],
                recommended_probe=row["recommended_probe"],
                status=st_val,
                resolved_by_evidence=rbe_val,
            )
            return cls._emit_verified_dict(unk)
        except TimeoutError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceIntegrityError(
                f"Tampered ResidualUnknown row for {unk_preview}: {exc}"
            ) from exc

    @classmethod
    def _row_to_dict(cls, row: sqlite3.Row) -> dict[str, Any]:
        return cls._validate_unknown_row(row)

    def record_unknown(
        self,
        obligation_id: str,
        boundary: str,
        reason: str = "missing_evidence",
        recommended_probe: str = "ExplorerSubagent",
        unknown_id: Optional[str] = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        obligation_id = _validate_obligation_id(obligation_id, "obligation_id")
        clean_boundary = _ensure_utf8_str(
            boundary, "boundary", allow_empty=False, reject_nul=True
        ).strip()
        clean_reason = _ensure_utf8_str(
            reason, "reason", allow_empty=False, reject_nul=True
        ).strip()
        clean_probe = _ensure_utf8_str(
            recommended_probe,
            "recommended_probe",
            allow_empty=False,
            reject_nul=True,
        ).strip()

        if unknown_id is None:
            unk_id = mint_unknown_id(obligation_id, clean_boundary, clean_reason)
        else:
            unk_id = _validate_unknown_id(unknown_id, "unknown_id")

        now = utc_now_iso()
        with self._db.write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM residual_unknowns WHERE unknown_id = ?",
                (unk_id,),
            ).fetchone()
            if existing is not None:
                self._validate_unknown_row(existing)
                if (
                    existing["obligation_id"] != obligation_id
                    or existing["boundary"] != clean_boundary
                    or existing["reason"] != clean_reason
                ):
                    raise ValueError(
                        f"Conflicting ResidualUnknown definition for {_safe_value_preview(unk_id)}"
                    )
                next_status = (
                    "PROBING" if existing["status"] == "PROBING" else "OPEN"
                )
                unk = ResidualUnknown(
                    unknown_id=unk_id,
                    obligation_id=obligation_id,
                    boundary=clean_boundary,
                    reason=clean_reason,
                    recommended_probe=clean_probe,
                    status=next_status,
                    resolved_by_evidence=None,
                )
                verified_dict = self._emit_verified_dict(unk)
                conn.execute(
                    """
                    UPDATE residual_unknowns
                    SET recommended_probe = ?, status = ?, resolved_by_evidence = NULL, updated_at = ?
                    WHERE unknown_id = ?
                    """,
                    (clean_probe, next_status, now, unk_id),
                )
                return verified_dict

            unk = ResidualUnknown(
                unknown_id=unk_id,
                obligation_id=obligation_id,
                boundary=clean_boundary,
                reason=clean_reason,
                recommended_probe=clean_probe,
                status="OPEN",
                resolved_by_evidence=None,
            )
            verified_dict = self._emit_verified_dict(unk)
            conn.execute(
                """
                INSERT INTO residual_unknowns (
                    unknown_id, obligation_id, boundary, reason,
                    recommended_probe, status, resolved_by_evidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    unk_id,
                    obligation_id,
                    clean_boundary,
                    clean_reason,
                    clean_probe,
                    "OPEN",
                    now,
                    now,
                ),
            )
            return verified_dict

    def get_unknown(self, unknown_id: str) -> Optional[dict[str, Any]]:
        self._ensure_open()
        clean_unk_id = _validate_unknown_id(unknown_id, "unknown_id")
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM residual_unknowns WHERE unknown_id = ?",
                (clean_unk_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def list_unknowns(
        self,
        status: Optional[str] = None,
        obligation_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            if not isinstance(status, str):
                raise ValueError(
                    f"status filter must be a string, got {_safe_value_preview(status)}"
                )
            if str.__len__(status) > 64:
                raise ValueError(
                    f"Invalid status filter {_safe_value_preview(status)}; expected one of {VALID_UNKNOWN_STATUSES}"
                )
            norm_st = _raw_str(status).strip().upper()
            if norm_st not in VALID_UNKNOWN_STATUSES:
                raise ValueError(
                    f"Invalid status filter {_safe_value_preview(status)}; expected one of {VALID_UNKNOWN_STATUSES}"
                )
            clauses.append("status = ?")
            params.append(norm_st)
        if obligation_id is not None:
            clean_obl_id = _validate_obligation_id(
                obligation_id, "obligation_id filter"
            )
            clauses.append("obligation_id = ?")
            params.append(clean_obl_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM residual_unknowns {where_sql} ORDER BY created_at ASC, unknown_id ASC",
                tuple(params),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def mark_probing(
        self, unknown_id: str, recommended_probe: Optional[str] = None
    ) -> dict[str, Any]:
        self._ensure_open()
        unknown_id = _validate_unknown_id(unknown_id, "unknown_id")
        clean_probe: Optional[str] = None
        if recommended_probe is not None:
            clean_probe = _ensure_utf8_str(
                recommended_probe,
                "recommended_probe",
                allow_empty=False,
                reject_nul=True,
            ).strip()

        now = utc_now_iso()
        with self._db.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM residual_unknowns WHERE unknown_id = ?",
                (unknown_id,),
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"Unknown unknown_id {_safe_value_preview(unknown_id)}"
                )
            self._validate_unknown_row(row)
            if row["status"] == "RESOLVED":
                raise ValueError(
                    f"Cannot mark RESOLVED ResidualUnknown {_safe_value_preview(unknown_id)} as PROBING"
                )
            probe_val = (
                clean_probe
                if clean_probe is not None
                else row["recommended_probe"]
            )
            unk = ResidualUnknown(
                unknown_id=unknown_id,
                obligation_id=row["obligation_id"],
                boundary=row["boundary"],
                reason=row["reason"],
                recommended_probe=probe_val,
                status="PROBING",
                resolved_by_evidence=None,
            )
            verified_dict = self._emit_verified_dict(unk)
            conn.execute(
                """
                UPDATE residual_unknowns
                SET status = 'PROBING', recommended_probe = ?, resolved_by_evidence = NULL, updated_at = ?
                WHERE unknown_id = ?
                """,
                (probe_val, now, unknown_id),
            )
            return verified_dict

    def _force_resolve_for_verified_obligation(
        self, obligation_id: str, evidence_id: str, preferred_unknown_id: Optional[str] = None, preferred_ev_id: Optional[str] = None
    ) -> None:
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            rows = conn.execute(
                "SELECT * FROM residual_unknowns WHERE obligation_id = ?",
                (obligation_id,),
            ).fetchall()
            for row in rows:
                self._validate_unknown_row(row)
            for row in rows:
                uid = row["unknown_id"]
                ev_used = (
                    preferred_ev_id
                    if (preferred_unknown_id == uid and preferred_ev_id is not None)
                    else evidence_id
                )
                if row["status"] != "RESOLVED":
                    unk = ResidualUnknown(
                        unknown_id=uid,
                        obligation_id=row["obligation_id"],
                        boundary=row["boundary"],
                        reason=row["reason"],
                        recommended_probe=row["recommended_probe"],
                        status="RESOLVED",
                        resolved_by_evidence=ev_used,
                    )
                    self._emit_verified_dict(unk)
                    conn.execute(
                        """
                        UPDATE residual_unknowns
                        SET status = 'RESOLVED', resolved_by_evidence = ?, updated_at = ?
                        WHERE unknown_id = ?
                        """,
                        (ev_used, now, uid),
                    )
                elif (
                    row["reason"] == "contradiction"
                    and row["resolved_by_evidence"] != ev_used
                ):
                    unk_refresh = ResidualUnknown(
                        unknown_id=uid,
                        obligation_id=row["obligation_id"],
                        boundary=row["boundary"],
                        reason=row["reason"],
                        recommended_probe=row["recommended_probe"],
                        status="RESOLVED",
                        resolved_by_evidence=ev_used,
                    )
                    self._emit_verified_dict(unk_refresh)
                    conn.execute(
                        """
                        UPDATE residual_unknowns
                        SET resolved_by_evidence = ?, updated_at = ?
                        WHERE unknown_id = ?
                        """,
                        (ev_used, now, uid),
                    )

    def resolve_unknown(
        self, unknown_id: str, evidence_id: str
    ) -> dict[str, Any]:
        self._ensure_open()
        unknown_id = _validate_unknown_id(unknown_id, "unknown_id")
        evidence_id = _validate_evidence_id(evidence_id, "evidence_id")

        with self._db.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM residual_unknowns WHERE unknown_id = ?",
                (unknown_id,),
            ).fetchone()
        if existing is None:
            raise ValueError(
                f"Unknown unknown_id {_safe_value_preview(unknown_id)}"
            )
        self._validate_unknown_row(existing)
        if existing["status"] == "RESOLVED":
            raise ValueError(
                f"ResidualUnknown {_safe_value_preview(unknown_id)} is already RESOLVED"
            )

        if self.evidence_store is not None:
            try:
                rec = self.evidence_store.get_evidence(evidence_id)
            except EvidenceIntegrityError:
                return self._row_to_dict(existing)
            if rec is None:
                raise ValueError(
                    f"Evidence bundle {_safe_value_preview(evidence_id)} not found in EvidenceStore"
                )
            if (
                not _is_evidence_subject_fresh(rec)
                or rec.metadata.get("contradiction") is True
                or rec.metadata.get("tool_failure") is True
                or AUTHORITY_RANK[rec.authority]
                <= AUTHORITY_RANK["analyst-inference"]
            ):
                return self._row_to_dict(existing)

        now = utc_now_iso()
        with self._db.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM residual_unknowns WHERE unknown_id = ?",
                (unknown_id,),
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"Unknown unknown_id {_safe_value_preview(unknown_id)}"
                )
            self._validate_unknown_row(row)
            if row["status"] == "RESOLVED":
                raise ValueError(
                    f"ResidualUnknown {_safe_value_preview(unknown_id)} is already RESOLVED"
                )
            unk = ResidualUnknown(
                unknown_id=unknown_id,
                obligation_id=row["obligation_id"],
                boundary=row["boundary"],
                reason=row["reason"],
                recommended_probe=row["recommended_probe"],
                status="RESOLVED",
                resolved_by_evidence=evidence_id,
            )
            verified_dict = self._emit_verified_dict(unk)
            conn.execute(
                """
                UPDATE residual_unknowns
                SET status = 'RESOLVED', resolved_by_evidence = ?, updated_at = ?
                WHERE unknown_id = ?
                """,
                (evidence_id, now, unknown_id),
            )
            return verified_dict


class ObligationLedger:
    """Deterministic Reconstruction Obligation Ledger & Stale-Hash Gate G3 Evaluator (F13, F14)."""

    def __init__(
        self,
        evidence_store: EvidenceStore,
        db_path: Optional[Union[str, Path]] = None,
        unknown_machine: Optional[ResidualUnknownMachine] = None,
        gate_controller: Optional[QualityGateController] = None,
    ) -> None:
        if not isinstance(evidence_store, EvidenceStore):
            raise TypeError(
                f"evidence_store must be an EvidenceStore, got {type(evidence_store).__name__}"
            )
        if gate_controller is not None and not isinstance(
            gate_controller, QualityGateController
        ):
            raise TypeError(
                f"gate_controller must be a QualityGateController, got {type(gate_controller).__name__}"
            )
        self.evidence_store = evidence_store
        self._gate = (
            gate_controller
            if gate_controller is not None
            else QualityGateController()
        )

        if db_path is None:
            if evidence_store._db.is_memory:
                self._db = evidence_store._db
                self._owns_db = False
            else:
                self._db = _SQLiteDatabase(evidence_store.db_path)
                self._owns_db = True
        else:
            self._db = _SQLiteDatabase(db_path)
            self._owns_db = True

        self.db_path: Union[str, Path] = self._db.db_path
        if unknown_machine is not None:
            if not isinstance(unknown_machine, ResidualUnknownMachine):
                raise TypeError(
                    f"unknown_machine must be a ResidualUnknownMachine, got {type(unknown_machine).__name__}"
                )
            self.unknown_machine = unknown_machine
            self._owns_unknown_machine = False
        else:
            self.unknown_machine = ResidualUnknownMachine(
                db_path=self.db_path,
                evidence_store=evidence_store,
                _shared_db=self._db,
            )
            self._owns_unknown_machine = True

        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._db.write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS obligations (
                    obligation_id TEXT PRIMARY KEY,
                    boundary TEXT NOT NULL,
                    claim TEXT NOT NULL,
                    required_authority TEXT NOT NULL,
                    supporting_evidence_json TEXT NOT NULL,
                    residual_unknowns_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    artifact_path TEXT,
                    artifact_sha256 TEXT,
                    tracked_abspath TEXT,
                    baseline_realpath TEXT,
                    empirical INTEGER NOT NULL DEFAULT 1,
                    attach_epoch INTEGER NOT NULL DEFAULT 0,
                    slot_epochs_json TEXT NOT NULL DEFAULT '{}',
                    last_verified_epoch INTEGER NOT NULL DEFAULT -1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                str(col_row["name"])
                for col_row in conn.execute(
                    "PRAGMA table_info(obligations)"
                ).fetchall()
            }
            migrated_epochs = False
            if "attach_epoch" not in existing_cols:
                conn.execute(
                    "ALTER TABLE obligations ADD COLUMN attach_epoch INTEGER NOT NULL DEFAULT 0"
                )
                migrated_epochs = True
            if "slot_epochs_json" not in existing_cols:
                conn.execute(
                    "ALTER TABLE obligations ADD COLUMN slot_epochs_json TEXT NOT NULL DEFAULT '{}'"
                )
                migrated_epochs = True
            if "last_verified_epoch" not in existing_cols:
                conn.execute(
                    "ALTER TABLE obligations ADD COLUMN last_verified_epoch INTEGER NOT NULL DEFAULT -1"
                )
                migrated_epochs = True
            if migrated_epochs:
                has_unknowns_tbl = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'residual_unknowns'"
                    ).fetchone()
                    is not None
                )
                legacy_rows = conn.execute(
                    """
                    SELECT obligation_id,
                           supporting_evidence_json,
                           residual_unknowns_json,
                           status,
                           attach_epoch,
                           slot_epochs_json,
                           last_verified_epoch
                    FROM obligations
                    """
                ).fetchall()
                for r in legacy_rows:
                    if (
                        r["attach_epoch"] == 0
                        and r["slot_epochs_json"] == "{}"
                        and r["last_verified_epoch"] == -1
                    ):
                        _, bad_sup = _parse_id_list_json(
                            r["supporting_evidence_json"], EVIDENCE_ID_RE
                        )
                        raw_unks, bad_unks = _parse_id_list_json(
                            r["residual_unknowns_json"], UNKNOWN_ID_RE
                        )
                        if not bad_sup:
                            raw_sup_text = r["supporting_evidence_json"]
                            _enforce_raw_json_depth(
                                raw_sup_text, _MAX_JSON_DEPTH
                            )
                            parsed_sup_seq = json.loads(raw_sup_text)
                            _enforce_json_depth(
                                parsed_sup_seq, _MAX_JSON_DEPTH
                            )
                            dedup_rev: list[str] = []
                            seen_mig: set[str] = set()
                            for eid in reversed(parsed_sup_seq):
                                if eid not in seen_mig:
                                    seen_mig.add(eid)
                                    dedup_rev.append(eid)
                            dedup_rev.reverse()
                            dedup_ids = dedup_rev
                            slot_map = {
                                eid: idx + 1
                                for idx, eid in enumerate(dedup_ids)
                            }
                            ep_cnt = len(dedup_ids)
                            slot_json = json.dumps(
                                slot_map,
                                separators=(",", ":"),
                                sort_keys=True,
                            )
                            if (
                                r["status"] == "VERIFIED"
                                and ep_cnt > 0
                                and not bad_unks
                                and len(raw_unks) == 0
                            ):
                                last_ver = ep_cnt
                            elif r["status"] == "UNKNOWN" and has_unknowns_tbl:
                                contra_rows = conn.execute(
                                    """
                                    SELECT status, resolved_by_evidence
                                    FROM residual_unknowns
                                    WHERE obligation_id = ? AND reason = 'contradiction'
                                    """,
                                    (r["obligation_id"],),
                                ).fetchall()
                                if contra_rows and all(
                                    cr["status"] == "RESOLVED"
                                    and type(cr["resolved_by_evidence"]) is str
                                    and cr["resolved_by_evidence"] in slot_map
                                    for cr in contra_rows
                                ):
                                    last_ver = max(
                                        slot_map[cr["resolved_by_evidence"]]
                                        for cr in contra_rows
                                    )
                                else:
                                    last_ver = -1
                            else:
                                last_ver = -1
                            conn.execute(
                                """
                                UPDATE obligations
                                SET attach_epoch = ?,
                                    slot_epochs_json = ?,
                                    last_verified_epoch = ?
                                WHERE obligation_id = ?
                                """,
                                (
                                    ep_cnt,
                                    slot_json,
                                    last_ver,
                                    r["obligation_id"],
                                ),
                            )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._owns_unknown_machine:
                self.unknown_machine.close()
            if self._owns_db:
                self._db.close()

    def __enter__(self) -> "ObligationLedger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("ObligationLedger is closed")

    @staticmethod
    def _emit_verified_obligation_dict(obl: ObligationRecord) -> dict[str, Any]:
        payload = obl.to_dict()
        valid, errors = validate_obligation_record(payload)
        if not valid:
            raise ValueError(
                f"ObligationRecord failed Section 6.3 schema validation: {'; '.join(errors)}"
            )
        return payload

    @staticmethod
    def _validate_obligation_row_columns(
        row: sqlite3.Row,
    ) -> tuple[
        str,
        str,
        str,
        str,
        str,
        Optional[str],
        Optional[str],
        bool,
        int,
        dict[str, int],
        int,
        bool,
    ]:
        """Validate core obligations SQLite columns and sanitize bound artifact & epoch columns."""
        obl_id = row["obligation_id"]
        obl_preview = _safe_value_preview(obl_id)
        if type(obl_id) is not str or not OBLIGATION_ID_RE.match(obl_id):
            raise EvidenceIntegrityError(
                f"Corrupted obligation_id {obl_preview} in obligations table"
            )
        boundary = row["boundary"]
        claim = row["claim"]
        for col_name, col_val in (("boundary", boundary), ("claim", claim)):
            if (
                type(col_val) is not str
                or not col_val.strip()
                or "\x00" in col_val
            ):
                raise EvidenceIntegrityError(
                    f"Corrupted {col_name} in obligations for {obl_preview}"
                )
            try:
                col_val.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise EvidenceIntegrityError(
                    f"Invalid UTF-8 in {col_name} for {obl_preview}"
                ) from exc

        req_auth = row["required_authority"]
        if type(req_auth) is not str or req_auth not in AUTHORITY_RANK:
            raise EvidenceIntegrityError(
                f"Corrupted required_authority {_safe_value_preview(req_auth)} for {obl_preview}"
            )
        raw_status = row["status"]
        if (
            type(raw_status) is not str
            or raw_status not in VALID_OBLIGATION_STATUSES
        ):
            raise EvidenceIntegrityError(
                f"Corrupted status {_safe_value_preview(raw_status)} for {obl_preview}"
            )
        raw_emp = row["empirical"]
        if type(raw_emp) is not int or raw_emp not in (0, 1):
            raise EvidenceIntegrityError(
                f"Corrupted empirical flag {_safe_value_preview(raw_emp)} for {obl_preview}"
            )
        for ts_col in ("created_at", "updated_at"):
            ts_val = row[ts_col]
            if (
                type(ts_val) is not str
                or not ts_val.strip()
                or "\x00" in ts_val
            ):
                raise EvidenceIntegrityError(
                    f"Corrupted {ts_col} in obligations for {obl_preview}"
                )
            try:
                ts_val.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise EvidenceIntegrityError(
                    f"Invalid UTF-8 in {ts_col} for {obl_preview}"
                ) from exc

        art_path = row["artifact_path"]
        if art_path is not None:
            if not _is_clean_bound_path_str(art_path, require_abs=False):
                raise EvidenceIntegrityError(
                    f"Corrupted artifact_path in obligations for {obl_preview}"
                )

        raw_tracked = row["tracked_abspath"]
        raw_base = row["baseline_realpath"]
        raw_sha = row["artifact_sha256"]

        art_abs_valid = art_path is None or _is_clean_bound_path_str(
            art_path, require_abs=True
        )
        sha_valid = raw_sha is None or (
            type(raw_sha) is str and bool(SHA256_HEX_RE.match(raw_sha))
        )
        tracked_valid = raw_tracked is None or _is_clean_bound_path_str(
            raw_tracked, require_abs=True
        )
        base_valid = raw_base is None or _is_clean_bound_path_str(
            raw_base, require_abs=True
        )

        bound_cols_tampered = False
        if not (art_abs_valid and sha_valid and tracked_valid and base_valid):
            bound_cols_tampered = True
        elif art_path is None:
            if (
                raw_tracked is not None
                or raw_base is not None
                or raw_sha is not None
            ):
                bound_cols_tampered = True
        else:
            if raw_tracked is None:
                bound_cols_tampered = True
            elif raw_base is not None and raw_base != art_path:
                bound_cols_tampered = True
            elif raw_sha is not None and raw_base is None:
                bound_cols_tampered = True

        raw_attach_epoch = row["attach_epoch"]
        raw_slot_epochs_json = row["slot_epochs_json"]
        raw_last_ver_epoch = row["last_verified_epoch"]

        epoch_cols_tampered = False
        parsed_slot_epochs: dict[str, int] = {}
        if (
            type(raw_attach_epoch) is not int
            or raw_attach_epoch < 0
            or raw_attach_epoch > (1 << 62)
        ):
            epoch_cols_tampered = True
        elif (
            type(raw_last_ver_epoch) is not int
            or raw_last_ver_epoch < -1
            or raw_last_ver_epoch > raw_attach_epoch
            or (raw_status == "PENDING" and raw_last_ver_epoch != -1)
        ):
            epoch_cols_tampered = True
        elif (
            type(raw_slot_epochs_json) is not str
            or "\x00" in raw_slot_epochs_json
        ):
            epoch_cols_tampered = True
        else:
            try:
                raw_slot_epochs_json.encode("utf-8")
                _enforce_raw_json_depth(raw_slot_epochs_json, _MAX_JSON_DEPTH)
                loaded_epochs = json.loads(
                    raw_slot_epochs_json, parse_int=_parse_canonical_int
                )
                _enforce_json_depth(loaded_epochs, _MAX_JSON_DEPTH)
            except TimeoutError:
                raise
            except (
                ValueError,
                TypeError,
                RecursionError,
                EvidenceIntegrityError,
            ):
                epoch_cols_tampered = True
                loaded_epochs = None
            if not epoch_cols_tampered:
                if type(loaded_epochs) is not dict:
                    epoch_cols_tampered = True
                else:
                    for ek, ev_ep in loaded_epochs.items():
                        if (
                            type(ek) is not str
                            or not EVIDENCE_ID_RE.match(ek)
                            or type(ev_ep) is not int
                            or ev_ep < 1
                            or ev_ep > raw_attach_epoch
                        ):
                            epoch_cols_tampered = True
                            break
                        parsed_slot_epochs[ek] = ev_ep

        if not epoch_cols_tampered:
            if raw_status == "VERIFIED" and raw_last_ver_epoch < 1:
                epoch_cols_tampered = True
            else:
                sup_for_ep, sup_bad_for_ep = _parse_id_list_json(
                    row["supporting_evidence_json"], EVIDENCE_ID_RE
                )
                if not sup_bad_for_ep:
                    sup_set = set(sup_for_ep)
                    if set(parsed_slot_epochs.keys()) != sup_set:
                        epoch_cols_tampered = True
                    elif not sup_set and raw_attach_epoch != 0:
                        epoch_cols_tampered = True

        if epoch_cols_tampered:
            bound_cols_tampered = True
            sanitized_attach_epoch = (
                raw_attach_epoch
                if (
                    type(raw_attach_epoch) is int
                    and 0 <= raw_attach_epoch <= (1 << 62)
                )
                else 0
            )
            sanitized_slot_epochs: dict[str, int] = {}
            sanitized_last_verified_epoch = -1
        else:
            sanitized_attach_epoch = raw_attach_epoch
            sanitized_slot_epochs = parsed_slot_epochs
            sanitized_last_verified_epoch = raw_last_ver_epoch

        sanitized_sha: Optional[str] = (
            raw_sha
            if (type(raw_sha) is str and bool(SHA256_HEX_RE.match(raw_sha)))
            else None
        )
        return (
            obl_id,
            boundary,
            claim,
            req_auth,
            raw_status,
            art_path if type(art_path) is str else None,
            sanitized_sha,
            bound_cols_tampered,
            sanitized_attach_epoch,
            sanitized_slot_epochs,
            sanitized_last_verified_epoch,
            epoch_cols_tampered,
        )

    @staticmethod
    def _is_verified_bound_cols_valid(row: sqlite3.Row) -> bool:
        art_path = row["artifact_path"]
        raw_tracked = row["tracked_abspath"]
        baseline_real = row["baseline_realpath"]
        expected_sha = row["artifact_sha256"]
        if (
            art_path is None
            and raw_tracked is None
            and baseline_real is None
            and expected_sha is None
        ):
            return True
        return (
            _is_clean_bound_path_str(art_path, require_abs=True)
            and _is_clean_bound_path_str(raw_tracked, require_abs=True)
            and _is_clean_bound_path_str(baseline_real, require_abs=True)
            and baseline_real == art_path
            and type(expected_sha) is str
            and bool(SHA256_HEX_RE.match(expected_sha))
        )

    @classmethod
    def _row_to_record(cls, row: sqlite3.Row) -> ObligationRecord:
        (
            obl_id,
            boundary,
            claim,
            req_auth,
            raw_status,
            art_path,
            sanitized_sha,
            bound_cols_tampered,
            _,
            _,
            _,
            _,
        ) = cls._validate_obligation_row_columns(row)
        sup_ev, sup_bad = _parse_id_list_json(
            row["supporting_evidence_json"], EVIDENCE_ID_RE
        )
        res_unk, unk_bad = _parse_id_list_json(
            row["residual_unknowns_json"], UNKNOWN_ID_RE
        )
        if raw_status == "VERIFIED" and (
            sup_bad
            or not sup_ev
            or unk_bad
            or bool(res_unk)
            or bound_cols_tampered
            or not cls._is_verified_bound_cols_valid(row)
        ):
            eff_status = "UNKNOWN"
        elif raw_status == "PENDING" and (
            sup_bad or unk_bad or bound_cols_tampered
        ):
            eff_status = "UNKNOWN"
        else:
            eff_status = raw_status
        try:
            return ObligationRecord(
                obligation_id=obl_id,
                boundary=boundary,
                claim=claim,
                required_authority=req_auth,
                supporting_evidence=sup_ev,
                residual_unknowns=res_unk,
                status=eff_status,
                artifact_path=art_path,
                artifact_sha256=sanitized_sha,
            )
        except TimeoutError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceIntegrityError(
                f"Tampered ObligationRecord fields for {_safe_value_preview(obl_id)}: {exc}"
            ) from exc

    def build_obligation(
        self,
        boundary: str,
        claim: str,
        required_authority: str = "shipped-artifact",
        obligation_id: Optional[str] = None,
        artifact_path: Optional[Union[str, Path]] = None,
        *,
        empirical: bool = True,
    ) -> dict[str, Any]:
        self._ensure_open()
        if not isinstance(empirical, bool):
            raise ValueError(
                f"empirical must be a bool, got {type(empirical).__name__}"
            )
        clean_boundary = _ensure_utf8_str(
            boundary, "boundary", allow_empty=False, reject_nul=True
        ).strip()
        clean_claim = _ensure_utf8_str(
            claim, "claim", allow_empty=False, reject_nul=True
        ).strip()
        required_authority = _validate_authority(
            required_authority, "required_authority"
        )

        if obligation_id is None:
            obl_id = mint_obligation_id(clean_boundary, clean_claim)
        else:
            obl_id = _validate_obligation_id(obligation_id, "obligation_id")

        stored_art_path: Optional[str] = None
        art_sha256: Optional[str] = None
        tracked_abspath: Optional[str] = None
        baseline_realpath: Optional[str] = None

        if artifact_path is not None:
            fsp = _validate_fs_path_arg(artifact_path, "artifact_path")
            tracked_abspath = _anchor_unnormalized_path(fsp)
            try:
                real_p = os.path.realpath(tracked_abspath, strict=True)
                st = os.stat(real_p)
            except FileNotFoundError:
                stored_art_path = os.path.realpath(tracked_abspath)
                baseline_realpath = None
                art_sha256 = None
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError(
                        f"Symlink loop detected in artifact_path: {_safe_value_preview(fsp)}"
                    ) from exc
                if isinstance(exc, PermissionError):
                    stored_art_path = os.path.realpath(tracked_abspath)
                    baseline_realpath = None
                    art_sha256 = None
                else:
                    raise ValueError(
                        f"Invalid artifact_path {_safe_value_preview(fsp)}: {_os_error_label(exc)}"
                    ) from exc
            else:
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(
                        f"artifact_path must reference a regular file, got {_safe_value_preview(fsp)}"
                    )
                stored_art_path = real_p
                baseline_realpath = real_p
                try:
                    art_sha256 = _sha256_file(real_p)
                except PermissionError:
                    art_sha256 = None

        obl = ObligationRecord(
            obligation_id=obl_id,
            boundary=clean_boundary,
            claim=clean_claim,
            required_authority=required_authority,
            supporting_evidence=[],
            residual_unknowns=[],
            status="PENDING",
            artifact_path=stored_art_path,
            artifact_sha256=art_sha256,
        )
        verified_dict = self._emit_verified_obligation_dict(obl)
        now = utc_now_iso()

        with self._db.write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM obligations WHERE obligation_id = ?",
                (obl_id,),
            ).fetchone()
            if existing is not None:
                existing_rec = self._row_to_record(existing)
                if (
                    existing["boundary"] != clean_boundary
                    or existing["claim"] != clean_claim
                    or existing["required_authority"] != required_authority
                    or existing["artifact_path"] != stored_art_path
                    or existing["tracked_abspath"] != tracked_abspath
                    or bool(existing["empirical"]) != empirical
                ):
                    raise ValueError(
                        f"Conflicting ObligationRecord definition for {_safe_value_preview(obl_id)}"
                    )
                return self._emit_verified_obligation_dict(existing_rec)

            conn.execute(
                """
                INSERT INTO obligations (
                    obligation_id, boundary, claim, required_authority,
                    supporting_evidence_json, residual_unknowns_json, status,
                    artifact_path, artifact_sha256, tracked_abspath,
                    baseline_realpath, empirical, attach_epoch,
                    slot_epochs_json, last_verified_epoch, created_at, updated_at
                ) VALUES (?, ?, ?, ?, '[]', '[]', 'PENDING', ?, ?, ?, ?, ?, 0, '{}', -1, ?, ?)
                """,
                (
                    obl_id,
                    clean_boundary,
                    clean_claim,
                    required_authority,
                    stored_art_path,
                    art_sha256,
                    tracked_abspath,
                    baseline_realpath,
                    1 if empirical else 0,
                    now,
                    now,
                ),
            )
        return verified_dict

    def get_obligation(self, obligation_id: str) -> Optional[dict[str, Any]]:
        self._ensure_open()
        clean_obl_id = _validate_obligation_id(obligation_id, "obligation_id")
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM obligations WHERE obligation_id = ?",
                (clean_obl_id,),
            ).fetchone()
        if row is None:
            return None
        return self._emit_verified_obligation_dict(self._row_to_record(row))

    def list_obligations(
        self, status: Optional[str] = None
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        norm_st: Optional[str] = None
        if status is not None:
            if not isinstance(status, str):
                raise ValueError(
                    f"status filter must be a string, got {_safe_value_preview(status)}"
                )
            if str.__len__(status) > 64:
                raise ValueError(
                    f"Invalid status filter {_safe_value_preview(status)}; expected one of {VALID_OBLIGATION_STATUSES}"
                )
            norm_st = _raw_str(status).strip().upper()
            if norm_st not in VALID_OBLIGATION_STATUSES:
                raise ValueError(
                    f"Invalid status filter {_safe_value_preview(status)}; expected one of {VALID_OBLIGATION_STATUSES}"
                )
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM obligations ORDER BY created_at ASC, obligation_id ASC"
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            rec = self._row_to_record(r)
            if norm_st is None or rec.status == norm_st:
                results.append(self._emit_verified_obligation_dict(rec))
        return results

    def attach_evidence(
        self, obligation_id: str, evidence_ids: Sequence[str]
    ) -> None:
        self._ensure_open()
        obligation_id = _validate_obligation_id(obligation_id, "obligation_id")
        if (
            evidence_ids is None
            or isinstance(
                evidence_ids, (str, bytes, bytearray, memoryview, Mapping)
            )
            or not isinstance(evidence_ids, Sequence)
        ):
            raise ValueError(
                f"evidence_ids must be a sequence of evidence ID strings, got {type(evidence_ids).__name__}"
            )

        validated_new = [
            _validate_evidence_id(ev_id, "evidence_id")
            for ev_id in evidence_ids
        ]
        dedup_new: list[str] = []
        seen_new: set[str] = set()
        for clean_ev_id in reversed(validated_new):
            if clean_ev_id not in seen_new:
                seen_new.add(clean_ev_id)
                dedup_new.append(clean_ev_id)
        dedup_new.reverse()

        now = utc_now_iso()
        with self._db.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM obligations WHERE obligation_id = ?",
                (obligation_id,),
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"Unknown obligation_id {_safe_value_preview(obligation_id)}"
                )
            (
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                sanitized_attach_epoch,
                sanitized_slot_epochs,
                sanitized_last_verified_epoch,
                epoch_cols_tampered,
            ) = self._validate_obligation_row_columns(row)
            existing_ids, _ = _parse_id_list_json(
                row["supporting_evidence_json"], EVIDENCE_ID_RE
            )
            dedup_existing: list[str] = []
            seen_existing: set[str] = set()
            for eid in reversed(existing_ids):
                if eid not in seen_new and eid not in seen_existing:
                    seen_existing.add(eid)
                    dedup_existing.append(eid)
            dedup_existing.reverse()
            merged = dedup_existing + dedup_new

            if not merged:
                cur_epoch = 0
                next_slot_epochs: dict[str, int] = {}
                next_last_ver_epoch = -1
            else:
                cur_epoch = sanitized_attach_epoch
                next_slot_epochs = {
                    eid: sanitized_slot_epochs[eid]
                    for eid in dedup_existing
                    if eid in sanitized_slot_epochs
                }
                if (
                    dedup_new
                    or epoch_cols_tampered
                    or set(next_slot_epochs.keys()) != set(merged)
                ):
                    for eid in dedup_existing:
                        if eid not in next_slot_epochs:
                            cur_epoch += 1
                            next_slot_epochs[eid] = cur_epoch
                    for eid in dedup_new:
                        cur_epoch += 1
                        next_slot_epochs[eid] = cur_epoch
                next_last_ver_epoch = (
                    -1 if epoch_cols_tampered else sanitized_last_verified_epoch
                )
            slot_epochs_json = canonical_json_bytes(next_slot_epochs).decode(
                "utf-8"
            )
            conn.execute(
                """
                UPDATE obligations
                SET supporting_evidence_json = ?,
                    attach_epoch = ?,
                    slot_epochs_json = ?,
                    last_verified_epoch = ?,
                    updated_at = ?
                WHERE obligation_id = ?
                """,
                (
                    canonical_json_bytes(merged).decode("utf-8"),
                    cur_epoch,
                    slot_epochs_json,
                    next_last_ver_epoch,
                    now,
                    obligation_id,
                ),
            )

    def _is_bound_obligation_artifact_fresh(self, row: sqlite3.Row) -> bool:
        art_path = row["artifact_path"]
        raw_tracked = row["tracked_abspath"]
        baseline_real = row["baseline_realpath"]
        expected_sha = row["artifact_sha256"]
        if (
            art_path is None
            and raw_tracked is None
            and baseline_real is None
            and expected_sha is None
        ):
            return True
        if not self._is_verified_bound_cols_valid(row):
            return False
        assert isinstance(raw_tracked, str)
        assert isinstance(baseline_real, str)
        assert isinstance(expected_sha, str)
        try:
            cur_real = os.path.realpath(raw_tracked, strict=True)
            st = os.stat(cur_real)
            if not stat.S_ISREG(st.st_mode):
                return False
            if cur_real != baseline_real:
                return False
            return _sha256_file(cur_real) == expected_sha
        except OSError:
            return False

    def verify_reconstruction(
        self,
        obligation_id: str,
        *,
        _preferred_unknown_id: Optional[str] = None,
        _preferred_evidence_id: Optional[str] = None,
    ) -> tuple[dict[str, Any], Optional[dict[str, Any]], GateVerdict]:
        self._ensure_open()
        obligation_id = _validate_obligation_id(obligation_id, "obligation_id")

        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM obligations WHERE obligation_id = ?",
                (obligation_id,),
            ).fetchone()
        if row is None:
            raise ValueError(
                f"Unknown obligation_id {_safe_value_preview(obligation_id)}"
            )

        (
            _,
            boundary,
            claim,
            req_auth,
            _,
            art_path,
            sanitized_art_sha,
            _,
            cur_attach_epoch,
            sanitized_slot_epochs,
            sanitized_last_verified_epoch,
            epoch_cols_tampered,
        ) = self._validate_obligation_row_columns(row)
        pre_linked_unks = self.unknown_machine.list_unknowns(
            obligation_id=obligation_id
        )

        raw_sup_ev_ids, sup_json_corrupt = _parse_id_list_json(
            row["supporting_evidence_json"], EVIDENCE_ID_RE
        )
        dedup_sup: list[str] = []
        seen_sup: set[str] = set()
        for eid in reversed(raw_sup_ev_ids):
            if eid not in seen_sup:
                seen_sup.add(eid)
                dedup_sup.append(eid)
        dedup_sup.reverse()
        clean_sup_ev_ids = dedup_sup

        # Pre-validate ObligationRecord construction before any unknown/ledger mutation
        try:
            self._emit_verified_obligation_dict(
                ObligationRecord(
                    obligation_id=obligation_id,
                    boundary=boundary,
                    claim=claim,
                    required_authority=req_auth,
                    supporting_evidence=clean_sup_ev_ids,
                    residual_unknowns=[],
                    status="UNKNOWN",
                    artifact_path=art_path,
                    artifact_sha256=sanitized_art_sha,
                )
            )
        except TimeoutError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceIntegrityError(
                f"Tampered ObligationRecord fields for {_safe_value_preview(obligation_id)}: {exc}"
            ) from exc

        has_bound_obl_cols = any(
            row[col] is not None
            for col in (
                "artifact_path",
                "tracked_abspath",
                "baseline_realpath",
                "artifact_sha256",
            )
        )

        slot_records: list[Optional[EvidenceRecord]] = []
        loaded_records: list[EvidenceRecord] = []
        had_missing_or_corrupt = sup_json_corrupt or (
            len(clean_sup_ev_ids) == 0
        )
        for ev_id in clean_sup_ev_ids:
            try:
                rec = self.evidence_store.get_evidence(ev_id)
            except EvidenceIntegrityError:
                had_missing_or_corrupt = True
                slot_records.append(None)
                continue
            if rec is None:
                had_missing_or_corrupt = True
                slot_records.append(None)
                continue
            slot_records.append(rec)
            loaded_records.append(rec)

        has_any_subject_bound = any(
            (r.subject_path is not None)
            or any(rk in r.metadata for rk in _SUBJECT_RESERVED_KEYS)
            for r in loaded_records
        )
        is_empirical = (
            bool(row["empirical"])
            or has_bound_obl_cols
            or has_any_subject_bound
            or (req_auth != "analyst-inference")
        )

        latest_contra_pos = -1
        contra_positions: list[int] = []
        had_tool_failure = False
        had_stale_subject = False
        slot_freshness: list[bool] = []
        for pos, r in enumerate(slot_records):
            if r is None:
                slot_freshness.append(False)
                continue
            is_fresh = _is_evidence_subject_fresh(r)
            slot_freshness.append(is_fresh)
            if not is_fresh:
                had_stale_subject = True
            if r.metadata.get("contradiction") is True:
                latest_contra_pos = pos
                contra_positions.append(pos)
            if r.metadata.get("tool_failure") is True:
                had_tool_failure = True

        bound_fresh = self._is_bound_obligation_artifact_fresh(row)
        req_rank = AUTHORITY_RANK[req_auth]
        qualifying_records: list[EvidenceRecord] = []
        failure_reason: Optional[str] = None
        recommended_probe = "REAToolBridge"
        stale_detected = False
        contradiction_detected = False

        if not loaded_records:
            failure_reason = "missing_evidence"
            recommended_probe = "REAToolBridge"
        elif not bound_fresh:
            failure_reason = "stale_artifact"
            stale_detected = True
            recommended_probe = "REAToolBridge"
        else:
            post_contra_count = (
                (len(slot_records) - 1 - latest_contra_pos)
                if latest_contra_pos >= 0
                else 0
            )
            post_contra_missing_or_corrupt = False
            post_contra_stale = False
            post_contra_tool_failure = False
            baseline_real = row["baseline_realpath"]
            for pos, r in enumerate(slot_records):
                if pos <= latest_contra_pos:
                    continue
                if r is None:
                    post_contra_missing_or_corrupt = True
                    continue
                if r.metadata.get("tool_failure") is True:
                    post_contra_tool_failure = True
                    continue
                if r.metadata.get("contradiction") is True:
                    continue
                if not slot_freshness[pos]:
                    post_contra_stale = True
                    continue
                rank = AUTHORITY_RANK[r.authority]
                if rank < req_rank:
                    continue
                if is_empirical and (
                    rank <= AUTHORITY_RANK["analyst-inference"]
                    or req_auth == "analyst-inference"
                ):
                    continue
                if has_bound_obl_cols:
                    if (
                        r.subject_path is None
                        or r.subject_path != baseline_real
                        or r.metadata.get("subject_kind") != "file"
                    ):
                        if (
                            r.subject_path is not None
                            and r.subject_path != baseline_real
                        ):
                            had_stale_subject = True
                            post_contra_stale = True
                        continue
                elif has_any_subject_bound and r.subject_path is None:
                    continue
                qualifying_records.append(r)

            if not qualifying_records:
                if latest_contra_pos >= 0:
                    contra_unks = [
                        u
                        for u in pre_linked_unks
                        if u["reason"] == "contradiction"
                    ]
                    has_unresolved_contra = any(
                        u["status"] != "RESOLVED" for u in contra_unks
                    )
                    contra_epoch = max(
                        sanitized_slot_epochs.get(
                            clean_sup_ev_ids[p], cur_attach_epoch + 1
                        )
                        for p in contra_positions
                    )
                    contra_superseded = (
                        (post_contra_count > 0)
                        and (not has_unresolved_contra)
                        and (not epoch_cols_tampered)
                        and (sanitized_last_verified_epoch >= 0)
                        and (contra_epoch <= sanitized_last_verified_epoch)
                    )

                    if not contra_superseded:
                        failure_reason = "contradiction"
                        contradiction_detected = True
                        recommended_probe = "AuditorSubagent"
                    elif post_contra_stale:
                        failure_reason = "stale_artifact"
                        stale_detected = True
                        recommended_probe = "REAToolBridge"
                    elif post_contra_tool_failure:
                        failure_reason = "tool_failure"
                        recommended_probe = "ExplorerSubagent"
                    elif post_contra_missing_or_corrupt:
                        failure_reason = "missing_evidence"
                        recommended_probe = "REAToolBridge"
                    else:
                        failure_reason = "insufficient_authority"
                        recommended_probe = "REAToolBridge"
                elif had_stale_subject:
                    failure_reason = "stale_artifact"
                    stale_detected = True
                    recommended_probe = "REAToolBridge"
                elif had_tool_failure:
                    failure_reason = "tool_failure"
                    recommended_probe = "ExplorerSubagent"
                elif had_missing_or_corrupt:
                    failure_reason = "missing_evidence"
                    recommended_probe = "REAToolBridge"
                else:
                    failure_reason = "insufficient_authority"
                    recommended_probe = "REAToolBridge"

        now = utc_now_iso()
        sup_json_out = canonical_json_bytes(clean_sup_ev_ids).decode("utf-8")
        if not clean_sup_ev_ids:
            out_attach_epoch = 0
            out_slot_epochs: dict[str, int] = {}
            preserved_last_ver_epoch = -1
        else:
            out_attach_epoch = cur_attach_epoch
            out_slot_epochs = {
                eid: sanitized_slot_epochs[eid]
                for eid in clean_sup_ev_ids
                if eid in sanitized_slot_epochs
            }
            if (
                epoch_cols_tampered
                or set(out_slot_epochs.keys()) != set(clean_sup_ev_ids)
            ):
                for eid in clean_sup_ev_ids:
                    if eid not in out_slot_epochs:
                        out_attach_epoch += 1
                        out_slot_epochs[eid] = out_attach_epoch
            preserved_last_ver_epoch = (
                -1 if epoch_cols_tampered else sanitized_last_verified_epoch
            )
        out_slot_epochs_json = canonical_json_bytes(out_slot_epochs).decode(
            "utf-8"
        )

        if failure_reason is not None:
            unk_dict = self.unknown_machine.record_unknown(
                obligation_id=obligation_id,
                boundary=boundary,
                reason=failure_reason,
                recommended_probe=recommended_probe,
            )
            all_linked_unks = self.unknown_machine.list_unknowns(
                obligation_id=obligation_id
            )
            active_unks = [
                u for u in all_linked_unks if u["status"] != "RESOLVED"
            ]
            active_unk_ids = [u["unknown_id"] for u in active_unks]
            if unk_dict["unknown_id"] not in active_unk_ids:
                active_unk_ids.append(unk_dict["unknown_id"])
                active_unks.append(unk_dict)

            failed_obl = ObligationRecord(
                obligation_id=obligation_id,
                boundary=boundary,
                claim=claim,
                required_authority=req_auth,
                supporting_evidence=clean_sup_ev_ids,
                residual_unknowns=active_unk_ids,
                status="UNKNOWN",
                artifact_path=art_path,
                artifact_sha256=sanitized_art_sha,
            )
            obl_dict = self._emit_verified_obligation_dict(failed_obl)
            verdict = self._gate.evaluate_g3(
                evidence_records=[],
                obligations=[failed_obl],
                residual_unknowns=active_unks,
                required_authority=req_auth,
                empirical_claim=is_empirical,
                stale_artifact_detected=stale_detected,
                contradiction_detected=contradiction_detected,
            )
            with self._db.write_tx() as conn:
                conn.execute(
                    """
                    UPDATE obligations
                    SET status = 'UNKNOWN',
                        supporting_evidence_json = ?,
                        residual_unknowns_json = ?,
                        attach_epoch = ?,
                        slot_epochs_json = ?,
                        last_verified_epoch = ?,
                        updated_at = ?
                    WHERE obligation_id = ?
                    """,
                    (
                        sup_json_out,
                        canonical_json_bytes(active_unk_ids).decode("utf-8"),
                        out_attach_epoch,
                        out_slot_epochs_json,
                        preserved_last_ver_epoch,
                        now,
                        obligation_id,
                    ),
                )
            return obl_dict, unk_dict, verdict

        best_ev_id = max(
            qualifying_records,
            key=lambda r: (r.authority_rank, r.confidence_rank),
        ).evidence_id

        effective_preferred_ev_id: Optional[str] = None
        if _preferred_evidence_id is not None:
            for r in qualifying_records:
                if r.evidence_id == _preferred_evidence_id:
                    effective_preferred_ev_id = _preferred_evidence_id
                    break

        candidate_obl = ObligationRecord(
            obligation_id=obligation_id,
            boundary=boundary,
            claim=claim,
            required_authority=req_auth,
            supporting_evidence=clean_sup_ev_ids,
            residual_unknowns=[],
            status="VERIFIED",
            artifact_path=art_path,
            artifact_sha256=sanitized_art_sha,
        )
        verdict = self._gate.evaluate_g3(
            evidence_records=qualifying_records,
            obligations=[candidate_obl],
            required_authority=req_auth,
            empirical_claim=is_empirical,
            stale_artifact_detected=False,
            contradiction_detected=False,
        )
        if not verdict.passed:
            unk_dict = self.unknown_machine.record_unknown(
                obligation_id=obligation_id,
                boundary=boundary,
                reason="insufficient_authority",
                recommended_probe="REAToolBridge",
            )
            active_unks = [
                u
                for u in self.unknown_machine.list_unknowns(
                    obligation_id=obligation_id
                )
                if u["status"] != "RESOLVED"
            ]
            active_unk_ids = [u["unknown_id"] for u in active_unks]
            fallback_obl = ObligationRecord(
                obligation_id=obligation_id,
                boundary=boundary,
                claim=claim,
                required_authority=req_auth,
                supporting_evidence=clean_sup_ev_ids,
                residual_unknowns=active_unk_ids,
                status="UNKNOWN",
                artifact_path=art_path,
                artifact_sha256=sanitized_art_sha,
            )
            obl_dict = self._emit_verified_obligation_dict(fallback_obl)
            with self._db.write_tx() as conn:
                conn.execute(
                    """
                    UPDATE obligations
                    SET status = 'UNKNOWN',
                        supporting_evidence_json = ?,
                        residual_unknowns_json = ?,
                        attach_epoch = ?,
                        slot_epochs_json = ?,
                        last_verified_epoch = ?,
                        updated_at = ?
                    WHERE obligation_id = ?
                    """,
                    (
                        sup_json_out,
                        canonical_json_bytes(active_unk_ids).decode("utf-8"),
                        out_attach_epoch,
                        out_slot_epochs_json,
                        preserved_last_ver_epoch,
                        now,
                        obligation_id,
                    ),
                )
            return obl_dict, unk_dict, verdict

        self.unknown_machine._force_resolve_for_verified_obligation(
            obligation_id=obligation_id,
            evidence_id=best_ev_id,
            preferred_unknown_id=_preferred_unknown_id,
            preferred_ev_id=effective_preferred_ev_id,
        )
        obl_dict = self._emit_verified_obligation_dict(candidate_obl)
        with self._db.write_tx() as conn:
            conn.execute(
                """
                UPDATE obligations
                SET status = 'VERIFIED',
                    supporting_evidence_json = ?,
                    residual_unknowns_json = '[]',
                    attach_epoch = ?,
                    slot_epochs_json = ?,
                    last_verified_epoch = ?,
                    updated_at = ?
                WHERE obligation_id = ?
                """,
                (
                    sup_json_out,
                    out_attach_epoch,
                    out_slot_epochs_json,
                    out_attach_epoch,
                    now,
                    obligation_id,
                ),
            )
        return obl_dict, None, verdict

    def get_unknown(self, unknown_id: str) -> Optional[dict[str, Any]]:
        self._ensure_open()
        return self.unknown_machine.get_unknown(unknown_id)

    def list_unknowns(
        self,
        status: Optional[str] = None,
        obligation_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return self.unknown_machine.list_unknowns(
            status=status, obligation_id=obligation_id
        )

    def mark_probing(
        self, unknown_id: str, recommended_probe: Optional[str] = None
    ) -> dict[str, Any]:
        self._ensure_open()
        return self.unknown_machine.mark_probing(
            unknown_id=unknown_id, recommended_probe=recommended_probe
        )

    def resolve_unknown(
        self, unknown_id: str, evidence_id: str
    ) -> dict[str, Any]:
        self._ensure_open()
        unknown_id = _validate_unknown_id(unknown_id, "unknown_id")
        evidence_id = _validate_evidence_id(evidence_id, "evidence_id")

        unk = self.unknown_machine.get_unknown(unknown_id)
        if unk is None:
            raise ValueError(
                f"Unknown unknown_id {_safe_value_preview(unknown_id)}"
            )
        if unk["status"] == "RESOLVED":
            raise ValueError(
                f"ResidualUnknown {_safe_value_preview(unknown_id)} is already RESOLVED"
            )

        try:
            rec: Optional[EvidenceRecord] = self.evidence_store.get_evidence(
                evidence_id
            )
            ev_corrupted = False
        except EvidenceIntegrityError:
            rec = None
            ev_corrupted = True
        if rec is None and not ev_corrupted:
            raise ValueError(
                f"Evidence bundle {_safe_value_preview(evidence_id)} does not exist in EvidenceStore"
            )

        obl_id = unk["obligation_id"]
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            obl_row = conn.execute(
                "SELECT * FROM obligations WHERE obligation_id = ?",
                (obl_id,),
            ).fetchone()
            if obl_row is None:
                raise ValueError(
                    f"Linked obligation {_safe_value_preview(obl_id)} not found in ObligationLedger"
                )
            (
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                bound_cols_tampered,
                sanitized_attach_epoch,
                sanitized_slot_epochs,
                sanitized_last_verified_epoch,
                epoch_cols_tampered,
            ) = self._validate_obligation_row_columns(obl_row)
            existing_sup, _ = _parse_id_list_json(
                obl_row["supporting_evidence_json"], EVIDENCE_ID_RE
            )
            dedup_prefix: list[str] = []
            seen_prefix: set[str] = set()
            for eid in reversed(existing_sup):
                if eid != evidence_id and eid not in seen_prefix:
                    seen_prefix.add(eid)
                    dedup_prefix.append(eid)
            dedup_prefix.reverse()
            tail_sup = dedup_prefix + [evidence_id]
            sup_json = canonical_json_bytes(tail_sup).decode("utf-8")

            cur_epoch = sanitized_attach_epoch
            next_slot_epochs: dict[str, int] = {
                eid: sanitized_slot_epochs[eid]
                for eid in dedup_prefix
                if eid in sanitized_slot_epochs
            }
            for eid in dedup_prefix:
                if eid not in next_slot_epochs:
                    cur_epoch += 1
                    next_slot_epochs[eid] = cur_epoch
            cur_epoch += 1
            next_slot_epochs[evidence_id] = cur_epoch
            slot_epochs_json = canonical_json_bytes(next_slot_epochs).decode(
                "utf-8"
            )
            next_last_ver_epoch = (
                -1 if epoch_cols_tampered else sanitized_last_verified_epoch
            )

            rebaseline_real: Optional[str] = None
            rebaseline_sha: Optional[str] = None
            raw_art = obl_row["artifact_path"]
            raw_tracked = obl_row["tracked_abspath"]
            req_auth = obl_row["required_authority"]
            if (
                rec is not None
                and not bound_cols_tampered
                and _is_clean_bound_path_str(raw_art, require_abs=True)
                and _is_clean_bound_path_str(raw_tracked, require_abs=True)
                and req_auth in AUTHORITY_RANK
                and req_auth != "analyst-inference"
                and AUTHORITY_RANK[rec.authority] >= AUTHORITY_RANK[req_auth]
                and AUTHORITY_RANK[rec.authority]
                > AUTHORITY_RANK["analyst-inference"]
                and rec.metadata.get("contradiction") is not True
                and rec.metadata.get("tool_failure") is not True
                and _is_evidence_subject_fresh(rec)
                and rec.metadata.get("subject_kind") == "file"
            ):
                rec_sha = rec.metadata.get("subject_sha256")
                if isinstance(rec_sha, str) and SHA256_HEX_RE.match(rec_sha):
                    assert isinstance(raw_tracked, str)
                    try:
                        cur_real = os.path.realpath(raw_tracked, strict=True)
                        st_cur = os.stat(cur_real)
                    except OSError:
                        cur_real = ""
                        st_cur = None
                    if (
                        st_cur is not None
                        and stat.S_ISREG(st_cur.st_mode)
                        and rec.subject_path == cur_real
                    ):
                        rebaseline_real = cur_real
                        rebaseline_sha = rec_sha

            if rebaseline_real is not None and rebaseline_sha is not None:
                conn.execute(
                    """
                    UPDATE obligations
                    SET supporting_evidence_json = ?,
                        artifact_path = ?,
                        baseline_realpath = ?,
                        artifact_sha256 = ?,
                        attach_epoch = ?,
                        slot_epochs_json = ?,
                        last_verified_epoch = ?,
                        updated_at = ?
                    WHERE obligation_id = ?
                    """,
                    (
                        sup_json,
                        rebaseline_real,
                        rebaseline_real,
                        rebaseline_sha,
                        cur_epoch,
                        slot_epochs_json,
                        next_last_ver_epoch,
                        now,
                        obl_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE obligations
                    SET supporting_evidence_json = ?,
                        attach_epoch = ?,
                        slot_epochs_json = ?,
                        last_verified_epoch = ?,
                        updated_at = ?
                    WHERE obligation_id = ?
                    """,
                    (
                        sup_json,
                        cur_epoch,
                        slot_epochs_json,
                        next_last_ver_epoch,
                        now,
                        obl_id,
                    ),
                )

        self.verify_reconstruction(
            obl_id,
            _preferred_unknown_id=unknown_id,
            _preferred_evidence_id=evidence_id,
        )
        refreshed = self.unknown_machine.get_unknown(unknown_id)
        assert refreshed is not None
        return refreshed

    def evaluate_reconstruction_coverage(self) -> dict[str, Any]:
        self._ensure_open()
        with self._db.connect() as conn:
            obl_rows = conn.execute("SELECT * FROM obligations").fetchall()
        total = len(obl_rows)
        verified = 0
        pending = 0
        unknown = 0
        for r in obl_rows:
            rec = self._row_to_record(r)
            if rec.status == "VERIFIED":
                verified += 1
            elif rec.status == "PENDING":
                pending += 1
            else:
                unknown += 1

        all_unks = self.unknown_machine.list_unknowns()
        open_unk = sum(1 for u in all_unks if u["status"] != "RESOLVED")
        resolved_unk = sum(1 for u in all_unks if u["status"] == "RESOLVED")

        coverage_ratio = float(verified / total) if total > 0 else 0.0
        complete = bool(
            total > 0
            and verified == total
            and pending == 0
            and unknown == 0
            and open_unk == 0
        )
        return {
            "total": total,
            "verified": verified,
            "pending": pending,
            "unknown": unknown,
            "open_unknowns": open_unk,
            "resolved_unknowns": resolved_unk,
            "coverage_ratio": coverage_ratio,
            "complete": complete,
        }


class AuditChainLogger:
    """Dual-anchored tamper-evident Merkle SHA-256 audit log (`audit.db`, F15)."""

    def __init__(self, audit_db_path: Union[str, Path] = ":memory:") -> None:
        self._db = _SQLiteDatabase(audit_db_path)
        self.db_path: Union[str, Path] = self._db.db_path
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._db.write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS security_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    content_preview TEXT NOT NULL,
                    action_taken TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_chain_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    total_events INTEGER NOT NULL,
                    head_seq INTEGER NOT NULL,
                    head_hash TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO audit_chain_meta (id, total_events, head_seq, head_hash)
                VALUES (1, 0, 0, ?)
                """,
                (_GENESIS_HASH,),
            )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._db.close()

    def __enter__(self) -> "AuditChainLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("AuditChainLogger is closed")

    @staticmethod
    def _compute_entry_hash(
        *,
        seq: int,
        timestamp: str,
        event_type: str,
        findings_json: str,
        content_preview: str,
        action_taken: str,
        prev_hash: str,
    ) -> str:
        material = canonical_json_bytes(
            {
                "action_taken": action_taken,
                "content_preview": content_preview,
                "event_type": event_type,
                "findings_json": findings_json,
                "prev_hash": prev_hash,
                "seq": seq,
                "timestamp": timestamp,
            }
        )
        return hashlib.sha256(material).hexdigest()

    def log_event(
        self,
        event_type: str,
        findings: Mapping[str, Any],
        content_preview: str,
        action_taken: str,
    ) -> str:
        self._ensure_open()
        clean_type = _ensure_utf8_str(
            event_type, "event_type", allow_empty=False, reject_nul=True
        ).strip()
        clean_action = _ensure_utf8_str(
            action_taken, "action_taken", allow_empty=False, reject_nul=True
        ).strip()
        clean_preview = _ensure_utf8_str(
            content_preview,
            "content_preview",
            allow_empty=True,
            reject_nul=False,
        )
        if not isinstance(findings, Mapping):
            raise ValueError(
                f"findings must be a mapping, got {type(findings).__name__}"
            )
        findings_json = canonical_json_bytes(findings).decode("utf-8")
        timestamp = utc_now_iso()

        with self._db.write_tx() as conn:
            tail = conn.execute(
                "SELECT seq, entry_hash FROM security_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = (
                str(tail["entry_hash"]) if tail is not None else _GENESIS_HASH
            )
            cur = conn.execute(
                """
                INSERT INTO security_events (
                    timestamp, event_type, findings_json,
                    content_preview, action_taken, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, '')
                """,
                (
                    timestamp,
                    clean_type,
                    findings_json,
                    clean_preview,
                    clean_action,
                    prev_hash,
                ),
            )
            seq = int(cur.lastrowid)  # type: ignore[arg-type]
            entry_hash = self._compute_entry_hash(
                seq=seq,
                timestamp=timestamp,
                event_type=clean_type,
                findings_json=findings_json,
                content_preview=clean_preview,
                action_taken=clean_action,
                prev_hash=prev_hash,
            )
            conn.execute(
                "UPDATE security_events SET entry_hash = ? WHERE seq = ?",
                (entry_hash, seq),
            )
            conn.execute(
                """
                UPDATE audit_chain_meta
                SET total_events = total_events + 1, head_seq = ?, head_hash = ?
                WHERE id = 1
                """,
                (seq, entry_hash),
            )
        return entry_hash

    def verify_chain(self) -> tuple[bool, int, Optional[str]]:
        self._ensure_open()
        with self._db.connect() as conn:
            meta = conn.execute(
                "SELECT total_events, head_seq, head_hash FROM audit_chain_meta WHERE id = 1"
            ).fetchone()
            seq_row = conn.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'security_events'"
            ).fetchone()
            rows = conn.execute(
                """
                SELECT seq, timestamp, event_type, findings_json,
                       content_preview, action_taken, prev_hash, entry_hash
                FROM security_events
                ORDER BY seq ASC
                """
            ).fetchall()

        if meta is None:
            return False, 0, "Missing audit_chain_meta anchor row"

        meta_total = meta["total_events"]
        meta_head_seq = meta["head_seq"]
        meta_head_hash = meta["head_hash"]
        if (
            isinstance(meta_total, bool)
            or not isinstance(meta_total, int)
            or meta_total < 0
            or isinstance(meta_head_seq, bool)
            or not isinstance(meta_head_seq, int)
            or meta_head_seq < 0
            or not isinstance(meta_head_hash, str)
            or not SHA256_HEX_RE.match(meta_head_hash)
        ):
            return False, 0, "Corrupted audit_chain_meta anchor values"

        sqlite_auto_seq = 0
        if seq_row is not None and seq_row["seq"] is not None:
            if isinstance(seq_row["seq"], bool) or not isinstance(
                seq_row["seq"], int
            ):
                return False, 0, "Corrupted sqlite_sequence anchor"
            sqlite_auto_seq = int(seq_row["seq"])

        expected_seq = 1
        expected_prev = _GENESIS_HASH
        valid_count = 0

        for row in rows:
            r_seq = row["seq"]
            if isinstance(r_seq, bool) or not isinstance(r_seq, int):
                return (
                    False,
                    valid_count,
                    f"Non-integer seq at position {expected_seq}",
                )
            if r_seq != expected_seq:
                return (
                    False,
                    valid_count,
                    f"Audit sequence gap: expected seq {expected_seq}, got {r_seq}",
                )

            r_ts = row["timestamp"]
            r_type = row["event_type"]
            r_findings = row["findings_json"]
            r_preview = row["content_preview"]
            r_action = row["action_taken"]
            r_prev = row["prev_hash"]
            r_hash = row["entry_hash"]

            if not all(
                isinstance(col, str)
                for col in (
                    r_ts,
                    r_type,
                    r_findings,
                    r_preview,
                    r_action,
                    r_prev,
                    r_hash,
                )
            ):
                return (
                    False,
                    valid_count,
                    f"Corrupted column types at seq {r_seq}",
                )

            if not SHA256_HEX_RE.match(r_prev):
                return (
                    False,
                    valid_count,
                    f"Malformed prev_hash at seq {r_seq}",
                )
            if not SHA256_HEX_RE.match(r_hash):
                return (
                    False,
                    valid_count,
                    f"Malformed or empty entry_hash at seq {r_seq}",
                )
            if r_prev != expected_prev:
                return (
                    False,
                    valid_count,
                    f"Broken prev_hash link at seq {r_seq}: expected {expected_prev}, got {r_prev}",
                )

            try:
                parsed_findings = _loads_canonical_json(r_findings)
                if not isinstance(parsed_findings, dict):
                    return (
                        False,
                        valid_count,
                        f"findings_json is not a JSON object at seq {r_seq}",
                    )
                if (
                    canonical_json_bytes(parsed_findings).decode("utf-8")
                    != r_findings
                ):
                    return (
                        False,
                        valid_count,
                        f"Non-canonical tampered findings_json at seq {r_seq}",
                    )
            except TimeoutError:
                raise
            except Exception:
                return (
                    False,
                    valid_count,
                    f"Invalid JSON in findings_json at seq {r_seq}",
                )

            recomputed = self._compute_entry_hash(
                seq=r_seq,
                timestamp=r_ts,
                event_type=r_type,
                findings_json=r_findings,
                content_preview=r_preview,
                action_taken=r_action,
                prev_hash=r_prev,
            )
            if r_hash != recomputed:
                return (
                    False,
                    valid_count,
                    f"Audit entry_hash mismatch at seq {r_seq}",
                )

            expected_prev = recomputed
            valid_count += 1
            expected_seq += 1

        if valid_count != meta_total:
            return (
                False,
                valid_count,
                f"Audit row count {valid_count} does not match anchored total_events {meta_total}",
            )

        if valid_count == 0:
            if (
                sqlite_auto_seq != 0
                or meta_head_seq != 0
                or meta_head_hash != _GENESIS_HASH
            ):
                return (
                    False,
                    0,
                    "Audit table wipe detected via sequence/head anchor mismatch",
                )
            return True, 0, None

        last_seq = int(rows[-1]["seq"])
        if last_seq != sqlite_auto_seq:
            return (
                False,
                valid_count,
                f"Audit tail deletion detected: max seq {last_seq} != sqlite_sequence {sqlite_auto_seq}",
            )
        if last_seq != meta_head_seq or expected_prev != meta_head_hash:
            return (
                False,
                valid_count,
                "Audit tail hash/seq does not match anchored audit_chain_meta",
            )

        return True, valid_count, None

    def tail_hash(self) -> str:
        self._ensure_open()
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT entry_hash FROM security_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
        return str(row["entry_hash"]) if row is not None else _GENESIS_HASH

    def count(self) -> int:
        self._ensure_open()
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM security_events"
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def _row_to_event_dict(self, r: sqlite3.Row) -> dict[str, Any]:
        r_seq = r["seq"]
        if isinstance(r_seq, bool) or not isinstance(r_seq, int) or r_seq < 1:
            raise EvidenceIntegrityError(
                f"Corrupted seq {_safe_value_preview(r_seq)} in security_events"
            )
        r_ts = r["timestamp"]
        r_type = r["event_type"]
        r_findings = r["findings_json"]
        r_preview = r["content_preview"]
        r_action = r["action_taken"]
        r_prev = r["prev_hash"]
        r_hash = r["entry_hash"]
        if not all(
            isinstance(col, str)
            for col in (
                r_ts,
                r_type,
                r_findings,
                r_preview,
                r_action,
                r_prev,
                r_hash,
            )
        ):
            raise EvidenceIntegrityError(
                f"Corrupted column types in security_events at seq {r_seq}"
            )
        for col_name, col_val, req_non_empty in (
            ("timestamp", r_ts, True),
            ("event_type", r_type, True),
            ("findings_json", r_findings, True),
            ("content_preview", r_preview, False),
            ("action_taken", r_action, True),
        ):
            if req_non_empty and not col_val.strip():
                raise EvidenceIntegrityError(
                    f"Empty {col_name} in security_events at seq {r_seq}"
                )
            try:
                _raw_str(col_val).encode("utf-8")
            except UnicodeEncodeError as exc:
                raise EvidenceIntegrityError(
                    f"Invalid UTF-8 in {col_name} at seq {r_seq}"
                ) from exc
        if not SHA256_HEX_RE.match(r_prev) or not SHA256_HEX_RE.match(r_hash):
            raise EvidenceIntegrityError(
                f"Malformed hash column in security_events at seq {r_seq}"
            )
        try:
            parsed_findings = _loads_canonical_json(r_findings)
        except TimeoutError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceIntegrityError(
                f"Invalid findings_json in security_events at seq {r_seq}: {exc}"
            ) from exc
        if not isinstance(parsed_findings, dict):
            raise EvidenceIntegrityError(
                f"findings_json must decode to an object at seq {r_seq}"
            )
        try:
            canonical_str = canonical_json_bytes(parsed_findings).decode(
                "utf-8"
            )
        except TimeoutError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceIntegrityError(
                f"Non-canonical findings_json at seq {r_seq}: {exc}"
            ) from exc
        if canonical_str != r_findings:
            raise EvidenceIntegrityError(
                f"Non-canonical tampered findings_json at seq {r_seq}"
            )
        recomputed = self._compute_entry_hash(
            seq=r_seq,
            timestamp=r_ts,
            event_type=r_type,
            findings_json=r_findings,
            content_preview=r_preview,
            action_taken=r_action,
            prev_hash=r_prev,
        )
        if r_hash != recomputed:
            raise EvidenceIntegrityError(
                f"Tampered security_events entry_hash at seq {r_seq}"
            )
        return {
            "seq": int(r_seq),
            "timestamp": _raw_str(r_ts),
            "event_type": _raw_str(r_type),
            "findings": parsed_findings,
            "content_preview": _raw_str(r_preview),
            "action_taken": _raw_str(r_action),
            "prev_hash": _raw_str(r_prev),
            "entry_hash": _raw_str(r_hash),
        }

    def list_events(
        self,
        limit: Optional[int] = None,
        event_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if event_type is not None:
            clean_et = _ensure_utf8_str(
                event_type, "event_type", allow_empty=False, reject_nul=True
            ).strip()
            clauses.append("event_type = ?")
            params.append(clean_et)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        limit_sql = ""
        if limit is not None:
            clean_lim = _require_strict_int(limit, "limit")
            if clean_lim < 1 or clean_lim > _MAX_LIST_LIMIT:
                raise ValueError(
                    f"limit must be in 1..{_MAX_LIST_LIMIT}, got {_safe_value_preview(clean_lim)}"
                )
            limit_sql = "LIMIT ?"
            params.append(clean_lim)

        ok, _, reason = self.verify_chain()
        if not ok:
            raise EvidenceIntegrityError(
                f"Audit chain integrity check failed: {reason}"
            )

        with self._db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT seq, timestamp, event_type, findings_json,
                       content_preview, action_taken, prev_hash, entry_hash
                FROM security_events
                {where_sql}
                ORDER BY seq ASC
                {limit_sql}
                """,
                tuple(params),
            ).fetchall()

        return [self._row_to_event_dict(r) for r in rows]


class FactExtractor:
    """Provenance taint quarantine and verified persistent fact store (`memory.db`, F15)."""

    def __init__(
        self,
        memory_db_path: Union[str, Path],
        audit_logger: AuditChainLogger,
        evidence_store: Optional[EvidenceStore] = None,
        gate_controller: Optional[QualityGateController] = None,
    ) -> None:
        if not isinstance(audit_logger, AuditChainLogger):
            raise TypeError(
                f"audit_logger must be an AuditChainLogger, got {type(audit_logger).__name__}"
            )
        if evidence_store is not None and not isinstance(
            evidence_store, EvidenceStore
        ):
            raise TypeError(
                f"evidence_store must be an EvidenceStore or None, got {type(evidence_store).__name__}"
            )
        if gate_controller is not None and not isinstance(
            gate_controller, QualityGateController
        ):
            raise TypeError(
                f"gate_controller must be a QualityGateController, got {type(gate_controller).__name__}"
            )
        self._db = _SQLiteDatabase(memory_db_path)
        self.db_path: Union[str, Path] = self._db.db_path
        self.audit_logger = audit_logger
        self.evidence_store = evidence_store
        self._gate = (
            gate_controller
            if gate_controller is not None
            else QualityGateController()
        )
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._db.write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS extracted_facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    user_confirmed INTEGER NOT NULL,
                    promoted_by_rea INTEGER NOT NULL,
                    evidence_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._db.close()

    def __enter__(self) -> "FactExtractor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("FactExtractor is closed")

    def _verify_promotion_evidence(
        self, evidence_id: str
    ) -> tuple[bool, Optional[EvidenceRecord], bool, str]:
        """Return (ok, record, stale_detected, failure_reason)."""
        ev_preview = _safe_value_preview(evidence_id)
        if self.evidence_store is None:
            return (
                False,
                None,
                False,
                "Cannot promote via evidence_id without an attached EvidenceStore.",
            )
        try:
            rec = self.evidence_store.get_evidence(evidence_id)
        except EvidenceIntegrityError as exc:
            return (
                False,
                None,
                False,
                f"Evidence bundle integrity check failed for {ev_preview}: {exc}",
            )
        if rec is None:
            return (
                False,
                None,
                False,
                f"Evidence bundle {ev_preview} not found in EvidenceStore.",
            )
        if not _is_evidence_subject_fresh(rec):
            return (
                False,
                rec,
                True,
                f"Evidence bundle {ev_preview} references a stale or missing artifact.",
            )
        if (
            rec.metadata.get("contradiction") is True
            or rec.metadata.get("tool_failure") is True
        ):
            return (
                False,
                rec,
                False,
                f"Evidence bundle {ev_preview} carries contradiction or tool_failure flag.",
            )
        if AUTHORITY_RANK[rec.authority] <= AUTHORITY_RANK["analyst-inference"]:
            return (
                False,
                rec,
                False,
                "Authority 'analyst-inference' cannot promote facts into persistent memory.",
            )
        return True, rec, False, ""

    def ingest_fact(
        self,
        key: str,
        value: str,
        provenance: Union[ProvenanceLevel, str],
        user_confirmed: bool = False,
        evidence_id: Optional[str] = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        clean_key = _ensure_utf8_str(
            key, "key", allow_empty=False, reject_nul=True
        ).strip()
        clean_val = _ensure_utf8_str(
            value, "value", allow_empty=True, reject_nul=True
        )

        if isinstance(provenance, ProvenanceLevel):
            prov = provenance
        elif isinstance(provenance, str):
            if str.__len__(provenance) > 64:
                raise ValueError(
                    f"Invalid provenance {_safe_value_preview(provenance)}; "
                    "expected 'user_direct', 'rea_verified', or 'untrusted_tainted'"
                )
            prov_norm = _raw_str(provenance).strip().lower()
            if prov_norm not in (
                "user_direct",
                "rea_verified",
                "untrusted_tainted",
            ):
                raise ValueError(
                    f"Invalid provenance {_safe_value_preview(provenance)}; "
                    "expected 'user_direct', 'rea_verified', or 'untrusted_tainted'"
                )
            prov = ProvenanceLevel(prov_norm)
        else:
            raise ValueError(
                f"provenance must be a ProvenanceLevel or non-empty string, got {_safe_value_preview(provenance)}"
            )

        if not isinstance(user_confirmed, bool):
            raise ValueError(
                f"user_confirmed must be a bool, got {type(user_confirmed).__name__}"
            )

        if evidence_id is not None:
            evidence_id = _validate_evidence_id(evidence_id, "evidence_id")

        promoted_by_rea = False
        allowed = False
        taint_violated = False
        stale_detected = False
        ev_records_for_g3: Optional[list[EvidenceRecord]] = None
        block_reason: Optional[str] = None

        if prov == ProvenanceLevel.UNTRUSTED_TAINTED:
            if evidence_id is not None:
                ev_ok, ev_rec, is_stale, err_msg = (
                    self._verify_promotion_evidence(evidence_id)
                )
                stale_detected = is_stale
                if ev_rec is not None:
                    ev_records_for_g3 = [ev_rec]
                if ev_ok:
                    promoted_by_rea = True
                    allowed = True
                elif user_confirmed is True and (
                    self.evidence_store is None
                    or (
                        ev_rec is not None
                        and not is_stale
                        and ev_rec.metadata.get("contradiction") is not True
                        and ev_rec.metadata.get("tool_failure") is not True
                    )
                ):
                    allowed = True
                else:
                    allowed = False
                    taint_violated = True
                    block_reason = err_msg
            elif user_confirmed is True:
                allowed = True
            else:
                allowed = False
                block_reason = (
                    "Provenance taint quarantine block: untrusted_tainted content "
                    "cannot write to memory.db without user confirmation or verified "
                    "REA promotion."
                )
        elif prov == ProvenanceLevel.REA_VERIFIED:
            if evidence_id is not None:
                ev_ok, ev_rec, is_stale, err_msg = (
                    self._verify_promotion_evidence(evidence_id)
                )
                stale_detected = is_stale
                if ev_rec is not None:
                    ev_records_for_g3 = [ev_rec]
                if ev_ok:
                    promoted_by_rea = True
                    allowed = True
                else:
                    allowed = False
                    taint_violated = True
                    block_reason = err_msg
            else:
                allowed = False
                taint_violated = True
                block_reason = (
                    "Provenance 'rea_verified' requires a verified "
                    "cryptographic evidence_id (ev_<sha256>)."
                )
        else:
            # ProvenanceLevel.USER_DIRECT
            if evidence_id is not None and self.evidence_store is not None:
                ev_ok, ev_rec, is_stale, err_msg = (
                    self._verify_promotion_evidence(evidence_id)
                )
                stale_detected = is_stale
                if ev_rec is not None:
                    ev_records_for_g3 = [ev_rec]
                if ev_ok:
                    promoted_by_rea = True
                    allowed = True
                else:
                    allowed = False
                    taint_violated = True
                    block_reason = err_msg
            else:
                allowed = True

        g3_verdict = self._gate.evaluate_g3(
            evidence_id=(
                evidence_id
                if (
                    evidence_id is not None
                    and (promoted_by_rea or ev_records_for_g3 is not None)
                )
                else None
            ),
            evidence_records=ev_records_for_g3,
            require_evidence=bool(
                promoted_by_rea or prov == ProvenanceLevel.REA_VERIFIED
            ),
            empirical_claim=bool(
                promoted_by_rea
                or (ev_records_for_g3 is not None and not user_confirmed)
            ),
            stale_artifact_detected=stale_detected,
            taint_quarantine_violated=taint_violated,
            candidate_memory_provenance=prov,
            memory_user_confirmed=user_confirmed,
            memory_promoted_by_rea=promoted_by_rea,
        )

        if not g3_verdict.passed:
            allowed = False
            if block_reason is None and g3_verdict.reasons:
                block_reason = g3_verdict.reasons[0]

        preview = f"{clean_key}={clean_val[:120]}"
        if not allowed:
            audit_hash = self.audit_logger.log_event(
                event_type="TAINT_QUARANTINE_BLOCK",
                findings={
                    "evidence_id": evidence_id,
                    "key": clean_key,
                    "provenance": prov.value,
                    "reason": block_reason or "quarantined",
                    "user_confirmed": user_confirmed,
                },
                content_preview=preview,
                action_taken="QUARANTINE_BLOCKED",
            )
            return {
                "stored": False,
                "accepted": False,
                "quarantined": True,
                "key": clean_key,
                "value": clean_val,
                "provenance": prov.value,
                "user_confirmed": user_confirmed,
                "evidence_id": evidence_id,
                "promoted_by_rea": False,
                "audit_entry_hash": audit_hash,
                "reason": block_reason,
                "gate_g3": g3_verdict.to_dict(),
            }

        stored_evidence_id: Optional[str] = (
            evidence_id if promoted_by_rea else None
        )
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM extracted_facts WHERE key = ?",
                (clean_key,),
            ).fetchone()
            if existing is not None:
                self._row_to_fact_dict(existing)
                created_at = _raw_str(existing["created_at"])
            else:
                created_at = now
            conn.execute(
                """
                INSERT INTO extracted_facts (
                    key, value, provenance, user_confirmed,
                    promoted_by_rea, evidence_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    provenance = excluded.provenance,
                    user_confirmed = excluded.user_confirmed,
                    promoted_by_rea = excluded.promoted_by_rea,
                    evidence_id = excluded.evidence_id,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_key,
                    clean_val,
                    prov.value,
                    1 if user_confirmed else 0,
                    1 if promoted_by_rea else 0,
                    stored_evidence_id,
                    created_at,
                    now,
                ),
            )

        audit_hash = self.audit_logger.log_event(
            event_type="FACT_INGESTED",
            findings={
                "evidence_id": stored_evidence_id,
                "key": clean_key,
                "promoted_by_rea": promoted_by_rea,
                "provenance": prov.value,
                "user_confirmed": user_confirmed,
            },
            content_preview=preview,
            action_taken="STORED_IN_MEMORY_DB",
        )
        return {
            "stored": True,
            "accepted": True,
            "quarantined": False,
            "key": clean_key,
            "value": clean_val,
            "provenance": prov.value,
            "user_confirmed": user_confirmed,
            "evidence_id": stored_evidence_id,
            "promoted_by_rea": promoted_by_rea,
            "audit_entry_hash": audit_hash,
            "reason": None,
            "gate_g3": g3_verdict.to_dict(),
        }

    @staticmethod
    def _row_to_fact_dict(row: sqlite3.Row) -> dict[str, Any]:
        raw_key = row["key"]
        key_preview = _safe_value_preview(raw_key)
        if (
            not isinstance(raw_key, str)
            or not raw_key.strip()
            or "\x00" in raw_key
        ):
            raise EvidenceIntegrityError(
                f"Corrupted key {key_preview} in extracted_facts"
            )
        raw_val = row["value"]
        if not isinstance(raw_val, str) or "\x00" in raw_val:
            raise EvidenceIntegrityError(
                f"Corrupted value in extracted_facts for {key_preview}"
            )
        for col_name, col_val in (("key", raw_key), ("value", raw_val)):
            try:
                _raw_str(col_val).encode("utf-8")
            except UnicodeEncodeError as exc:
                raise EvidenceIntegrityError(
                    f"Invalid UTF-8 in {col_name} for {key_preview}"
                ) from exc
        raw_prov = row["provenance"]
        if not isinstance(raw_prov, str) or raw_prov not in (
            "user_direct",
            "rea_verified",
            "untrusted_tainted",
        ):
            raise EvidenceIntegrityError(
                f"Corrupted provenance {_safe_value_preview(raw_prov)} for {key_preview}"
            )
        raw_uc = row["user_confirmed"]
        if (
            isinstance(raw_uc, bool)
            or not isinstance(raw_uc, int)
            or raw_uc not in (0, 1)
        ):
            raise EvidenceIntegrityError(
                f"Corrupted user_confirmed {_safe_value_preview(raw_uc)} for {key_preview}"
            )
        raw_prom = row["promoted_by_rea"]
        if (
            isinstance(raw_prom, bool)
            or not isinstance(raw_prom, int)
            or raw_prom not in (0, 1)
        ):
            raise EvidenceIntegrityError(
                f"Corrupted promoted_by_rea {_safe_value_preview(raw_prom)} for {key_preview}"
            )
        raw_ev = row["evidence_id"]
        if raw_ev is not None and (
            not isinstance(raw_ev, str) or not EVIDENCE_ID_RE.match(raw_ev)
        ):
            raise EvidenceIntegrityError(
                f"Corrupted evidence_id {_safe_value_preview(raw_ev)} for {key_preview}"
            )
        for ts_col in ("created_at", "updated_at"):
            ts_val = row[ts_col]
            if (
                not isinstance(ts_val, str)
                or not ts_val.strip()
                or "\x00" in ts_val
            ):
                raise EvidenceIntegrityError(
                    f"Corrupted {ts_col} in extracted_facts for {key_preview}"
                )
            try:
                _raw_str(ts_val).encode("utf-8")
            except UnicodeEncodeError as exc:
                raise EvidenceIntegrityError(
                    f"Invalid UTF-8 in {ts_col} for {key_preview}"
                ) from exc

        if raw_prov == "untrusted_tainted" and raw_uc == 0 and raw_prom == 0:
            raise EvidenceIntegrityError(
                f"Quarantine bypass detected in extracted_facts for {key_preview}"
            )
        if raw_prov == "rea_verified" and (raw_prom == 0 or raw_ev is None):
            raise EvidenceIntegrityError(
                f"Unverified rea_verified row in extracted_facts for {key_preview}"
            )
        if raw_prom == 1 and raw_ev is None:
            raise EvidenceIntegrityError(
                f"promoted_by_rea=1 without evidence_id in extracted_facts for {key_preview}"
            )
        if raw_prom == 0 and raw_ev is not None:
            raise EvidenceIntegrityError(
                f"Unverified evidence_id persisted with promoted_by_rea=0 for {key_preview}"
            )

        return {
            "key": _raw_str(raw_key),
            "value": _raw_str(raw_val),
            "provenance": _raw_str(raw_prov),
            "user_confirmed": bool(raw_uc),
            "promoted_by_rea": bool(raw_prom),
            "evidence_id": _raw_str(raw_ev) if isinstance(raw_ev, str) else None,
            "created_at": _raw_str(row["created_at"]),
            "updated_at": _raw_str(row["updated_at"]),
        }

    def get_fact(self, key: str) -> Optional[dict[str, Any]]:
        self._ensure_open()
        clean_key = _ensure_utf8_str(
            key, "key", allow_empty=False, reject_nul=True
        ).strip()
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM extracted_facts WHERE key = ?",
                (clean_key,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_fact_dict(row)

    def list_facts(self) -> list[dict[str, Any]]:
        self._ensure_open()
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM extracted_facts ORDER BY created_at ASC, key ASC"
            ).fetchall()
        return [self._row_to_fact_dict(r) for r in rows]

    def count_facts(self) -> int:
        self._ensure_open()
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM extracted_facts"
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0
