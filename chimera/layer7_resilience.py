"""Layer 7 LoopGuard, Error Classifier, AST Traceback Diagnostics & Git Micro-Commit Manager."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

from chimera.gates import QualityGateController
from chimera.layer5_tools import ProcessIsolatedToolRunner
from chimera.types import EVIDENCE_ID_RE, _require_non_bool_int

__all__ = [
    "ResilienceError",
    "GitTransactionError",
    "FatalError",
    "RetryableError",
    "EscalateError",
    "LoopVerdict",
    "LoopGuard",
    "classify_error",
    "ASTTracebackDiagnostics",
    "GitMicroCommitManager",
]

_MODULE_NAME_RE: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_.-]+\Z")
_TRACEBACK_FRAME_RE: re.Pattern[str] = re.compile(
    r'^\s*File\s+"(?P<file>[^"]+)",\s+line\s+(?P<lineno>\d+)(?:,\s+in\s+(?P<func>.+?))?\s*$'
)
_CARET_LINE_RE: re.Pattern[str] = re.compile(r"^[\s~^]+$")
_EXC_LINE_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"(?P<etype>[A-Za-z_][A-Za-z0-9_.]*):\s*(?P<emsg>.*)"
    r"|(?P<etype_bare>[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Exit|Interrupt))"
    r")\Z"
)
_SHELL_META_RE: re.Pattern[str] = re.compile(r"[|&;<>()$`\\\"'\n*?\[\]{}~]")

_FATAL_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 405, 410, 413, 422})
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset(
    {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
)

_ESCALATE_CLASS_NAMES: frozenset[str] = frozenset(
    {"escalateerror", "escalate", "humanapprovalrequired"}
)
_RETRYABLE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "retryableerror",
        "timeouterror",
        "timeoutexpired",
        "connectionerror",
        "connectionreseterror",
        "connectionrefusederror",
        "connectionabortederror",
        "brokenpipeerror",
        "ratelimiterror",
        "temporaryerror",
    }
)
_FATAL_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "fatalerror",
        "syntaxerror",
        "indentationerror",
        "valueerror",
        "typeerror",
        "keyerror",
        "attributeerror",
        "importerror",
        "modulenotfounderror",
        "zerodivisionerror",
        "permissionerror",
        "filenotfounderror",
        "indexerror",
        "nameerror",
    }
)

_ESCALATE_PHRASES: tuple[str, ...] = (
    "escalate",
    "human approval",
    "requires human",
    "needs_human",
    "manual intervention",
    "approval required",
    "production credential",
)
_FATAL_PHRASES: tuple[str, ...] = (
    "401",
    "unauthorized",
    "invalid api key",
    "403",
    "forbidden",
    "context length",
    "maximum context",
    "context_length_exceeded",
    "token limit",
    "syntaxerror",
    "fatal",
    "authentication failed",
    "invalid_request_error",
)
_RETRYABLE_PHRASES: tuple[str, ...] = (
    "429",
    "rate limit",
    "too many requests",
    "503",
    "service unavailable",
    "502",
    "bad gateway",
    "504",
    "gateway timeout",
    "500",
    "internal server error",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "connection reset",
    "try again",
    "transient",
)


_NEGATED_ESCALATE_RE: re.Pattern[str] = re.compile(
    r"\b(?:do\s+not|don['’]?t|should\s+not|shouldn['’]?t|never|not|no(?:\s+need\s+to)?)\s+escalate\b"
)
_NEGATED_FATAL_RE: re.Pattern[str] = re.compile(
    r"\b(?:non[-\s]+fatal|not\s+fatal)\b"
)


def _phrase_matches(phrase: str, haystack: str) -> bool:
    if phrase.isdigit():
        return (
            re.search(
                rf"(?<![\w.])(?<!\d-){re.escape(phrase)}(?!\w)(?!\.\d)(?!-\d)",
                haystack,
            )
            is not None
        )
    return phrase in haystack


class ResilienceError(ValueError):
    """Raised on invalid resilience inputs or configuration."""


class GitTransactionError(ResilienceError):
    """Raised on GitMicroCommitManager pre-flight or repository validation errors."""


class FatalError(RuntimeError):
    """Non-retryable deterministic error."""


class RetryableError(RuntimeError):
    """Transient error eligible for exponential backoff retry."""


class EscalateError(RuntimeError):
    """Error requiring human escalation or approval."""


@dataclass
class LoopVerdict:
    """Outcome of a LoopGuard call evaluation."""

    blocked: bool
    trigger_type: str
    reason: Optional[str] = None
    call_hash: str = ""
    identical_count: int = 0
    poll_count: int = 0
    period_detected: Optional[int] = None
    max_identical_calls: int = 3
    ping_pong_window: int = 6
    poll_tool_budget: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocked": self.blocked,
            "trigger_type": self.trigger_type,
            "reason": self.reason,
            "call_hash": self.call_hash,
            "identical_count": self.identical_count,
            "poll_count": self.poll_count,
            "period_detected": self.period_detected,
            "max_identical_calls": self.max_identical_calls,
            "ping_pong_window": self.ping_pong_window,
            "poll_tool_budget": self.poll_tool_budget,
        }


class LoopGuard:
    """Tracks canonical SHA-256 tool calls to block repeats, Period-2/3 ping-pong, and polling abuse."""

    def __init__(
        self,
        max_identical_calls: int = 3,
        ping_pong_window: int = 6,
        poll_tool_budget: int = 5,
    ) -> None:
        self.max_identical_calls = _require_non_bool_int(
            max_identical_calls, "max_identical_calls"
        )
        self.ping_pong_window = _require_non_bool_int(
            ping_pong_window, "ping_pong_window"
        )
        self.poll_tool_budget = _require_non_bool_int(
            poll_tool_budget, "poll_tool_budget"
        )
        if self.max_identical_calls < 1:
            raise ValueError("max_identical_calls must be >= 1")
        if self.ping_pong_window < 2:
            raise ValueError("ping_pong_window must be >= 2")
        if self.poll_tool_budget < 1:
            raise ValueError("poll_tool_budget must be >= 1")

        self._counts: dict[str, int] = {}
        self._history: deque[str] = deque(maxlen=max(64, self.ping_pong_window * 4))
        self._poll_count: int = 0

    def reset(self) -> None:
        self._counts.clear()
        self._history.clear()
        self._poll_count = 0

    @staticmethod
    def _normalize_mapping_for_json(
        value: Any, _active_ids: Optional[set[int]] = None
    ) -> Any:
        active = _active_ids if _active_ids is not None else set()
        if isinstance(value, Mapping):
            oid = id(value)
            if oid in active:
                raise ValueError("Circular reference detected in args")
            active.add(oid)
            try:
                for k in value.keys():
                    if isinstance(k, float) and not math.isfinite(k):
                        raise ValueError("Out of range float values are not JSON compliant")

                str_keys = {k for k in value.keys() if isinstance(k, str)}
                non_str_items = [
                    (k, v) for k, v in value.items() if not isinstance(k, str)
                ]
                non_str_raw = [str(k) for k, _ in non_str_items]
                used_keys: set[str] = set(str_keys)
                out: dict[str, Any] = {}

                for k, v in value.items():
                    if isinstance(k, str):
                        out[k] = LoopGuard._normalize_mapping_for_json(v, active)

                remaining: list[tuple[Any, Any]] = []
                for k, v in non_str_items:
                    cand = str(k)
                    if (
                        cand not in str_keys
                        and non_str_raw.count(cand) == 1
                        and cand not in used_keys
                    ):
                        used_keys.add(cand)
                        out[cand] = LoopGuard._normalize_mapping_for_json(v, active)
                    else:
                        remaining.append((k, v))

                remaining.sort(key=lambda kv: (type(kv[0]).__name__, repr(kv[0])))
                for k, v in remaining:
                    base = f"__key_{type(k).__name__}_{k!r}"
                    nk = base
                    suffix = 1
                    while nk in used_keys:
                        nk = f"{base}#{suffix}"
                        suffix += 1
                    used_keys.add(nk)
                    out[nk] = LoopGuard._normalize_mapping_for_json(v, active)
                return out
            finally:
                active.discard(oid)
        if isinstance(value, (list, tuple)):
            oid = id(value)
            if oid in active:
                raise ValueError("Circular reference detected in args")
            active.add(oid)
            try:
                return [
                    LoopGuard._normalize_mapping_for_json(item, active)
                    for item in value
                ]
            finally:
                active.discard(oid)
        return value

    @staticmethod
    def canonicalize_call(
        tool_name: str, args: Optional[Mapping[str, Any]] = None
    ) -> tuple[str, str, str]:
        if not isinstance(tool_name, str) or not tool_name.strip() or "\x00" in tool_name:
            raise ValueError("tool_name must be a non-empty string without NUL bytes")
        clean_tool = tool_name.strip()
        if args is None:
            norm_args: dict[str, Any] = {}
        elif isinstance(args, Mapping):
            norm_args = LoopGuard._normalize_mapping_for_json(args)
        else:
            raise ValueError(f"args must be a mapping or None, got {type(args).__name__}")
        try:
            canon_args = json.dumps(
                norm_args,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except TypeError:
            canon_args = json.dumps(
                norm_args,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
                default=repr,
            )
        call_hash = hashlib.sha256(
            f"{clean_tool}:{canon_args}".encode("utf-8")
        ).hexdigest()
        return clean_tool, canon_args, call_hash

    def record_and_check(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]] = None,
        is_polling: bool = False,
    ) -> LoopVerdict:
        if not isinstance(is_polling, bool):
            raise ValueError(f"is_polling must be a bool, got {is_polling!r}")
        clean_tool, _, call_hash = self.canonicalize_call(tool_name, args)

        self._counts[call_hash] = self._counts.get(call_hash, 0) + 1
        identical_count = self._counts[call_hash]
        self._history.append(call_hash)
        if is_polling:
            self._poll_count += 1

        if is_polling and self._poll_count > self.poll_tool_budget:
            return LoopVerdict(
                blocked=True,
                trigger_type="poll_budget_exceeded",
                reason=(
                    f"Polling budget exceeded ({self._poll_count} > {self.poll_tool_budget}) "
                    f"for tool {clean_tool!r}"
                ),
                call_hash=call_hash,
                identical_count=identical_count,
                poll_count=self._poll_count,
                period_detected=None,
                max_identical_calls=self.max_identical_calls,
                ping_pong_window=self.ping_pong_window,
                poll_tool_budget=self.poll_tool_budget,
            )

        if identical_count > self.max_identical_calls:
            return LoopVerdict(
                blocked=True,
                trigger_type="identical_call",
                reason=(
                    f"Identical sha256 tool call repeated {identical_count} times "
                    f"(limit {self.max_identical_calls}) for {clean_tool!r}"
                ),
                call_hash=call_hash,
                identical_count=identical_count,
                poll_count=self._poll_count,
                period_detected=None,
                max_identical_calls=self.max_identical_calls,
                ping_pong_window=self.ping_pong_window,
                poll_tool_budget=self.poll_tool_budget,
            )

        window = list(self._history)[-self.ping_pong_window :]
        if (
            len(window) >= 4
            and window[-4:-2] == window[-2:]
            and window[-4] != window[-3]
        ):
            return LoopVerdict(
                blocked=True,
                trigger_type="ping_pong_period_2",
                reason=f"Period-2 ping-pong loop detected ending at {clean_tool!r}",
                call_hash=call_hash,
                identical_count=identical_count,
                poll_count=self._poll_count,
                period_detected=2,
                max_identical_calls=self.max_identical_calls,
                ping_pong_window=self.ping_pong_window,
                poll_tool_budget=self.poll_tool_budget,
            )

        if (
            len(window) >= 6
            and window[-6:-3] == window[-3:]
            and len(set(window[-6:-3])) > 1
        ):
            return LoopVerdict(
                blocked=True,
                trigger_type="ping_pong_period_3",
                reason=f"Period-3 ping-pong loop detected ending at {clean_tool!r}",
                call_hash=call_hash,
                identical_count=identical_count,
                poll_count=self._poll_count,
                period_detected=3,
                max_identical_calls=self.max_identical_calls,
                ping_pong_window=self.ping_pong_window,
                poll_tool_budget=self.poll_tool_budget,
            )

        return LoopVerdict(
            blocked=False,
            trigger_type="ok",
            reason=None,
            call_hash=call_hash,
            identical_count=identical_count,
            poll_count=self._poll_count,
            period_detected=None,
            max_identical_calls=self.max_identical_calls,
            ping_pong_window=self.ping_pong_window,
            poll_tool_budget=self.poll_tool_budget,
        )

    def check_sequence(
        self,
        calls: Sequence[Mapping[str, Any]],
        *,
        default_is_polling: bool = False,
    ) -> LoopVerdict:
        if not isinstance(default_is_polling, bool):
            raise ValueError(
                f"default_is_polling must be bool, got {default_is_polling!r}"
            )
        if isinstance(calls, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
            calls, Sequence
        ):
            raise ValueError(f"calls must be a sequence of mappings, got {type(calls).__name__}")

        last_verdict = LoopVerdict(
            blocked=False,
            trigger_type="ok",
            max_identical_calls=self.max_identical_calls,
            ping_pong_window=self.ping_pong_window,
            poll_tool_budget=self.poll_tool_budget,
        )
        for idx, item in enumerate(calls):
            if not isinstance(item, Mapping):
                raise ValueError(f"calls[{idx}] must be a mapping, got {type(item).__name__}")
            tname = item.get("tool_name") if item.get("tool_name") is not None else item.get("tool")
            if not isinstance(tname, str) or not tname.strip():
                raise ValueError(f"calls[{idx}] missing valid 'tool_name' or 'tool'")
            cargs = item.get("args")
            raw_poll = item.get("is_polling", default_is_polling)
            if not isinstance(raw_poll, bool):
                raise ValueError(f"calls[{idx}].is_polling must be bool, got {raw_poll!r}")
            verdict = self.record_and_check(tname, cargs, is_polling=raw_poll)
            last_verdict = verdict
            if verdict.blocked:
                return verdict
        return last_verdict


def classify_error(
    err: Union[BaseException, str],
    status_code: Optional[int] = None,
    attempt: int = 0,
    *,
    error_type: Optional[str] = None,
) -> dict[str, Any]:
    """Deterministically classify errors into fatal/retryable/escalate with capped exponential backoff."""
    eff_attempt = _require_non_bool_int(attempt, "attempt")
    if eff_attempt < 0:
        raise ValueError(f"attempt must be >= 0, got {eff_attempt}")

    eff_status: Optional[int] = None
    if status_code is not None:
        eff_status = _require_non_bool_int(status_code, "status_code")
        if eff_status < 100 or eff_status > 599:
            raise ValueError(f"status_code must be in 100..599, got {eff_status}")

    if isinstance(err, BaseException):
        exc_name = error_type.strip() if isinstance(error_type, str) and error_type.strip() else type(err).__name__
        err_text = str(err)
    elif isinstance(err, str):
        if "\x00" in err:
            raise ValueError("err string must not contain NUL bytes")
        exc_name = error_type.strip() if isinstance(error_type, str) and error_type.strip() else ""
        err_text = err
    else:
        raise ValueError(f"err must be an Exception or str, got {type(err).__name__}")

    exc_lower = exc_name.rsplit(".", 1)[-1].lower() if exc_name else ""
    combined_lower = f"{exc_name} {err_text}".lower()
    phrase_haystack = _NEGATED_FATAL_RE.sub(
        " ", _NEGATED_ESCALATE_RE.sub(" ", combined_lower)
    )
    raw_backoff = 300 if eff_attempt >= 5 else min(10 * (2**eff_attempt), 300)

    def _result(
        category: str, retryable: bool, needs_human: bool, backoff_sec: int, reason: str
    ) -> dict[str, Any]:
        return {
            "category": category,
            "retryable": retryable,
            "needs_human": needs_human,
            "backoff_sec": backoff_sec,
            "attempt": eff_attempt,
            "status_code": eff_status,
            "error_type": exc_name or None,
            "reason": reason,
        }

    # 1. Escalate precedence
    if (
        isinstance(err, EscalateError)
        or exc_lower in _ESCALATE_CLASS_NAMES
        or any(_phrase_matches(phrase, phrase_haystack) for phrase in _ESCALATE_PHRASES)
    ):
        return _result("escalate", False, True, 0, "Requires human escalation or approval")

    # 2. HTTP / status code precedence
    if eff_status is not None:
        if eff_status in _FATAL_STATUS_CODES:
            return _result("fatal", False, False, 0, f"Fatal HTTP status {eff_status}")
        if eff_status in _RETRYABLE_STATUS_CODES:
            return _result(
                "retryable", True, False, raw_backoff, f"Retryable HTTP status {eff_status}"
            )

    # 3. Exception class precedence
    if (
        isinstance(err, (RetryableError, TimeoutError, ConnectionError))
        or exc_lower in _RETRYABLE_CLASS_NAMES
    ):
        return _result(
            "retryable",
            True,
            False,
            raw_backoff,
            f"Retryable exception class {exc_name or type(err).__name__}",
        )

    if (
        isinstance(
            err,
            (
                FatalError,
                SyntaxError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                ImportError,
                ZeroDivisionError,
                PermissionError,
                FileNotFoundError,
            ),
        )
        or exc_lower in _FATAL_CLASS_NAMES
    ):
        return _result(
            "fatal",
            False,
            False,
            0,
            f"Fatal exception class {exc_name or type(err).__name__}",
        )

    # 4. Deterministic keyword rules (fatal before retryable)
    for phrase in _FATAL_PHRASES:
        if _phrase_matches(phrase, phrase_haystack):
            return _result("fatal", False, False, 0, f"Fatal pattern matched: {phrase}")

    for phrase in _RETRYABLE_PHRASES:
        if _phrase_matches(phrase, phrase_haystack):
            return _result(
                "retryable",
                True,
                False,
                raw_backoff,
                f"Retryable pattern matched: {phrase}",
            )

    # 5. Conservative fail-closed default
    return _result("fatal", False, False, 0, "Unclassified error treated as fatal")


class ASTTracebackDiagnostics:
    """Parse Python tracebacks and extract AST enclosing class/function and source snippets."""

    @classmethod
    def analyze(cls, traceback_text: str) -> dict[str, Any]:
        if not isinstance(traceback_text, str):
            raise ValueError(
                f"traceback_text must be a str, got {type(traceback_text).__name__}"
            )
        if "\x00" in traceback_text or not traceback_text.strip():
            raise ValueError("traceback_text must be a non-empty string without NUL bytes")

        lines = traceback_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        frames: list[dict[str, Any]] = []
        last_frame_idx = -1
        idx = 0
        while idx < len(lines):
            m = _TRACEBACK_FRAME_RE.match(lines[idx])
            if m is not None:
                last_frame_idx = idx
                fpath = m.group("file")
                lineno = int(m.group("lineno"))
                func_name = m.group("func").strip() if m.group("func") else None
                captured_line = ""
                if idx + 1 < len(lines):
                    nxt = lines[idx + 1]
                    if (
                        _TRACEBACK_FRAME_RE.match(nxt) is None
                        and _CARET_LINE_RE.match(nxt) is None
                        and (
                            nxt.startswith(("    ", "\t"))
                            or _EXC_LINE_RE.match(nxt.strip()) is None
                        )
                    ):
                        captured_line = nxt.strip()
                frames.append(
                    {
                        "file_path": fpath,
                        "lineno": lineno,
                        "function": func_name,
                        "captured_line": captured_line,
                    }
                )
            idx += 1

        if not frames:
            raise ValueError("Could not locate Python traceback frame in input")

        # Parse exception header forward from after the last frame, skipping source/caret lines
        exception_type = "UnknownError"
        exception_message = ""
        header_idx: Optional[int] = None
        for scan_idx in range(last_frame_idx + 1, len(lines)):
            raw_line = lines[scan_idx]
            stripped = raw_line.strip()
            if not stripped or _CARET_LINE_RE.match(raw_line) is not None:
                continue
            if raw_line.startswith(("    ", "\t")):
                continue
            if stripped.startswith(
                (
                    "Traceback ",
                    "During handling of the above exception",
                    "The above exception was the direct cause",
                )
            ):
                continue
            m_exc = _EXC_LINE_RE.match(stripped)
            if m_exc is not None:
                raw_etype = m_exc.group("etype") or m_exc.group("etype_bare")
                exception_type = raw_etype.rsplit(".", 1)[-1]
                first_msg = (m_exc.group("emsg") or "").strip()
                msg_parts: list[str] = [first_msg] if first_msg else []
                header_idx = scan_idx
                for cont_line in lines[scan_idx + 1 :]:
                    cont_stripped = cont_line.strip()
                    if not cont_stripped:
                        break
                    if cont_stripped.startswith(
                        (
                            "Traceback ",
                            "During handling of the above exception",
                            "The above exception was the direct cause",
                        )
                    ):
                        break
                    msg_parts.append(cont_line.rstrip())
                exception_message = "\n".join(msg_parts)
                break
        if header_idx is None:
            for raw_line in reversed(lines):
                stripped = raw_line.strip()
                if not stripped or _CARET_LINE_RE.match(raw_line) is not None:
                    continue
                if _TRACEBACK_FRAME_RE.match(raw_line) is not None:
                    break
                m_exc = _EXC_LINE_RE.match(stripped)
                if m_exc is not None:
                    raw_etype = m_exc.group("etype") or m_exc.group("etype_bare")
                    exception_type = raw_etype.rsplit(".", 1)[-1]
                    exception_message = (m_exc.group("emsg") or "").strip()
                    break

        target = frames[-1]
        file_path = target["file_path"]
        lineno = target["lineno"]
        frame_func = target["function"]
        fallback_func = (
            frame_func if frame_func and frame_func != "<module>" else None
        )

        enclosing_class: Optional[str] = None
        enclosing_function: Optional[str] = fallback_func
        source_snippet = target["captured_line"]
        ast_parsed = False

        p = Path(file_path)
        if p.is_file():
            try:
                src_text = p.read_text(encoding="utf-8", errors="replace")
                src_lines = src_text.splitlines()
                if 1 <= lineno <= len(src_lines):
                    lo = max(1, lineno - 1)
                    hi = min(len(src_lines), lineno + 1)
                    snippet_lines = [
                        f"{ln}: {src_lines[ln - 1]}" for ln in range(lo, hi + 1)
                    ]
                    source_snippet = "\n".join(snippet_lines)
                tree = ast.parse(src_text, filename=file_path)
                ast_parsed = True

                best_class: Optional[str] = None
                best_func: Optional[str] = None

                def _walk(
                    node: ast.AST,
                    cur_cls: Optional[str],
                    cur_fn: Optional[str],
                ) -> None:
                    nonlocal best_class, best_func
                    n_start = getattr(node, "lineno", None)
                    n_end = getattr(node, "end_lineno", n_start)
                    next_cls = cur_cls
                    next_fn = cur_fn

                    if isinstance(node, ast.ClassDef) and n_start is not None:
                        if n_start <= lineno <= (n_end or n_start):
                            next_cls = node.name
                            best_class = node.name
                    elif (
                        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and n_start is not None
                    ):
                        if n_start <= lineno <= (n_end or n_start):
                            next_fn = node.name
                            best_class = cur_cls
                            best_func = node.name

                    for child in ast.iter_child_nodes(node):
                        _walk(child, next_cls, next_fn)

                _walk(tree, None, None)
                enclosing_class = best_class
                if best_func is not None:
                    enclosing_function = best_func
                elif best_class is not None and fallback_func == best_class:
                    enclosing_function = None
                else:
                    enclosing_function = fallback_func
            except (SyntaxError, OSError, UnicodeError):
                ast_parsed = False
                enclosing_class = None
                enclosing_function = fallback_func

        return {
            "exception_type": exception_type,
            "exception_message": exception_message,
            "file_path": file_path,
            "lineno": lineno,
            "enclosing_class": enclosing_class,
            "enclosing_function": enclosing_function,
            "source_snippet": source_snippet,
            "ast_parsed": ast_parsed,
            "frames": frames,
        }


class GitMicroCommitManager:
    """Aider-style atomic Git Micro-Commit transaction manager with Gate G4 & clean rollback."""

    def __init__(
        self,
        repo_dir: Union[str, os.PathLike[str]],
        runner: Optional[ProcessIsolatedToolRunner] = None,
        *,
        gate_controller: Optional[QualityGateController] = None,
    ) -> None:
        if not isinstance(repo_dir, (str, os.PathLike)):
            raise GitTransactionError(
                f"repo_dir must be a path, got {type(repo_dir).__name__}"
            )
        raw_dir = os.fspath(repo_dir)
        if not raw_dir or "\x00" in raw_dir:
            raise GitTransactionError("repo_dir must be non-empty without NUL bytes")
        if not os.path.isdir(raw_dir):
            raise GitTransactionError(f"repo_dir does not exist: {raw_dir!r}")

        self.repo_dir = Path(os.path.realpath(raw_dir))
        self.runner = runner
        self.gate_controller = gate_controller or QualityGateController()

    def _run_git(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        return subprocess.run(
            ["git", *args],
            cwd=str(self.repo_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def _ensure_git_repo(self) -> None:
        inside = self._run_git("rev-parse", "--is-inside-work-tree")
        if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
            raise GitTransactionError(
                f"Directory is not a valid git working tree: {str(self.repo_dir)!r}"
            )
        top = self._run_git("rev-parse", "--show-toplevel")
        if top.returncode != 0 or not top.stdout.strip():
            raise GitTransactionError(
                f"Unable to resolve git top-level for {str(self.repo_dir)!r}"
            )
        top_real = Path(os.path.realpath(top.stdout.strip()))
        if not self.repo_dir.is_relative_to(top_real):
            raise GitTransactionError(
                f"repo_dir {str(self.repo_dir)!r} is outside git top-level {str(top_real)!r}"
            )

    def _ensure_local_author_if_unset(self) -> None:
        name_res = self._run_git("config", "--get", "user.name")
        if name_res.returncode != 0 or not name_res.stdout.strip():
            set_name = self._run_git("config", "--local", "user.name", "Chimera Harness")
            if set_name.returncode != 0:
                raise GitTransactionError(
                    f"Failed to configure local git user.name: {set_name.stderr.strip()}"
                )
        email_res = self._run_git("config", "--get", "user.email")
        if email_res.returncode != 0 or not email_res.stdout.strip():
            set_email = self._run_git(
                "config", "--local", "user.email", "chimera@local.termux"
            )
            if set_email.returncode != 0:
                raise GitTransactionError(
                    f"Failed to configure local git user.email: {set_email.stderr.strip()}"
                )

    def _validate_edit_path(self, rel_path: str) -> tuple[str, Path]:
        if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
            raise GitTransactionError(f"Invalid edit relative path: {rel_path!r}")
        if os.path.isabs(rel_path):
            raise GitTransactionError(
                f"Absolute paths are forbidden in edits: {rel_path!r}"
            )
        raw_parts = Path(rel_path).parts
        if not raw_parts or any(part in ("..", ".", "") for part in raw_parts) or ".git" in raw_parts:
            raise GitTransactionError(
                f"Path traversal or .git modification is forbidden: {rel_path!r}"
            )

        candidate = self.repo_dir.joinpath(*raw_parts)
        # Walk existing segments to prevent symlink escapes
        cur = self.repo_dir
        for part in raw_parts[:-1]:
            cur = cur / part
            if cur.exists() or cur.is_symlink():
                if not Path(os.path.realpath(cur)).is_relative_to(self.repo_dir):
                    raise GitTransactionError(
                        f"Symlink escape detected in parent directory for {rel_path!r}"
                    )
        if candidate.exists() or candidate.is_symlink():
            resolved = Path(os.path.realpath(candidate))
            if not resolved.is_relative_to(self.repo_dir) or resolved == self.repo_dir:
                raise GitTransactionError(
                    f"Symlink escape or directory target detected for {rel_path!r}"
                )
            if candidate.is_dir():
                raise GitTransactionError(f"Target path is a directory: {rel_path!r}")
        return "/".join(raw_parts), candidate

    @staticmethod
    def _atomic_write_text(target: Path, content: str) -> None:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".chimera_tx_", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, str(target))
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @staticmethod
    def _rollback_changes(
        snapshots: dict[str, tuple[Path, Optional[bytes]]],
        created_dirs: list[Path],
    ) -> None:
        for _, (target, orig_bytes) in snapshots.items():
            if orig_bytes is None:
                if target.is_symlink() or target.is_file():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".chimera_rb_", suffix=".tmp", dir=str(target.parent)
                )
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(orig_bytes)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp_name, str(target))
                except Exception:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                    raise
        for created_dir in reversed(created_dirs):
            if created_dir.is_dir():
                try:
                    created_dir.rmdir()
                except OSError:
                    pass

    def execute_transaction(
        self,
        *,
        module: str,
        intent: str,
        evidence_id: str,
        edits: Mapping[str, str],
        test_cmd: Union[str, Sequence[str]],
        allow_dirty: bool = False,
        timeout_sec: float = 60.0,
        obligations: Optional[Sequence[Mapping[str, Any]]] = None,
        coverage: Optional[Mapping[str, Any]] = None,
        open_unknowns_count: int = 0,
    ) -> dict[str, Any]:
        """Apply edits atomically, run py_compile + test_cmd via ProcessIsolatedToolRunner, commit or roll back."""
        self._ensure_git_repo()

        if not isinstance(module, str) or not _MODULE_NAME_RE.match(module):
            raise GitTransactionError(
                f"module must match ^[a-zA-Z0-9_.-]+\\Z, got {module!r}"
            )
        if (
            not isinstance(intent, str)
            or not intent.strip()
            or "\n" in intent
            or "\r" in intent
            or "\x00" in intent
        ):
            raise GitTransactionError(
                f"intent must be a non-empty single-line string, got {intent!r}"
            )
        clean_intent = intent.strip()
        if not isinstance(evidence_id, str) or not EVIDENCE_ID_RE.match(evidence_id):
            raise GitTransactionError(
                f"evidence_id must match ^ev_[a-f0-9]{{64}}\\Z, got {evidence_id!r}"
            )
        if not isinstance(allow_dirty, bool):
            raise GitTransactionError(f"allow_dirty must be bool, got {allow_dirty!r}")
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
            raise GitTransactionError(
                f"timeout_sec must be a finite number > 0 (not bool), got {timeout_sec!r}"
            )
        try:
            eff_timeout = float(timeout_sec)
        except OverflowError as exc:
            raise GitTransactionError(
                f"timeout_sec is too large to convert to finite float: {timeout_sec!r}"
            ) from exc
        if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
            raise GitTransactionError(
                f"timeout_sec must be a finite number > 0, got {timeout_sec!r}"
            )
        if not isinstance(edits, Mapping) or len(edits) == 0:
            raise GitTransactionError("edits must be a non-empty mapping of path -> content")

        if isinstance(test_cmd, str):
            if not test_cmd.strip() or "\x00" in test_cmd:
                raise GitTransactionError("test_cmd must be a non-empty string without NUL")
        elif (
            isinstance(test_cmd, Sequence)
            and not isinstance(test_cmd, (bytes, bytearray, memoryview))
            and len(test_cmd) > 0
        ):
            for el in test_cmd:
                if not isinstance(el, str) or not el or "\x00" in el:
                    raise GitTransactionError(f"Invalid test_cmd element: {el!r}")
        else:
            raise GitTransactionError("test_cmd must be a non-empty str or sequence of str")

        validated_edits: list[tuple[str, Path, str]] = []
        for rel_path, new_content in edits.items():
            if not isinstance(new_content, str) or "\x00" in new_content:
                raise GitTransactionError(
                    f"Edit content for {rel_path!r} must be str without NUL bytes"
                )
            rel_posix, target = self._validate_edit_path(rel_path)
            validated_edits.append((rel_posix, target, new_content))

        seen_rel_paths: set[str] = set()
        all_rel_parts: list[tuple[str, tuple[str, ...]]] = []
        for rel_posix, _, _ in validated_edits:
            if rel_posix in seen_rel_paths:
                raise GitTransactionError(
                    f"Duplicate normalized edit path detected: {rel_posix!r}"
                )
            seen_rel_paths.add(rel_posix)
            all_rel_parts.append((rel_posix, tuple(rel_posix.split("/"))))

        for i, (rel_a, parts_a) in enumerate(all_rel_parts):
            for j, (rel_b, parts_b) in enumerate(all_rel_parts):
                if i == j:
                    continue
                if len(parts_a) < len(parts_b) and parts_b[: len(parts_a)] == parts_a:
                    raise GitTransactionError(
                        f"Colliding file/directory edit paths: {rel_a!r} is an ancestor of {rel_b!r}"
                    )

        status_res = self._run_git("status", "--porcelain")
        if status_res.returncode != 0:
            raise GitTransactionError(
                f"git status failed: {status_res.stderr.strip()}"
            )
        if status_res.stdout.strip() and not allow_dirty:
            raise GitTransactionError(
                "Git working tree is dirty prior to transaction (pass allow_dirty=True to override)"
            )

        self._ensure_local_author_if_unset()

        # Snapshot existing bytes and track newly created dirs before writing
        snapshots: dict[str, tuple[Path, Optional[bytes]]] = {}
        created_dirs: list[Path] = []
        created_dir_set: set[Path] = set()

        for rel_posix, target, _ in validated_edits:
            if target.exists():
                snapshots[rel_posix] = (target, target.read_bytes())
            else:
                snapshots[rel_posix] = (target, None)
                # Record missing parent directories in top-down order
                missing: list[Path] = []
                cur = target.parent
                while cur != self.repo_dir and not cur.exists():
                    missing.append(cur)
                    cur = cur.parent
                for d in reversed(missing):
                    if d not in created_dir_set:
                        created_dir_set.add(d)
                        created_dirs.append(d)

        try:
            for _, target, new_content in validated_edits:
                target.parent.mkdir(parents=True, exist_ok=True)
                self._atomic_write_text(target, new_content)
        except Exception:
            self._rollback_changes(snapshots, created_dirs)
            raise

        owned_runner = self.runner is None
        runner: Optional[ProcessIsolatedToolRunner] = None
        touched_rel = [rel_posix for rel_posix, _, _ in validated_edits]
        py_files = [rel_posix for rel_posix, _, _ in validated_edits if rel_posix.endswith(".py")]

        failure_stage: Optional[str] = None
        fail_rc = 0
        fail_stderr = ""
        fail_stdout = ""
        diagnostics: Optional[dict[str, Any]] = None

        try:
            try:
                runner = (
                    self.runner
                    if self.runner is not None
                    else ProcessIsolatedToolRunner(default_timeout_sec=eff_timeout)
                )
                with tempfile.TemporaryDirectory(prefix="chimera_pycache_") as pycache_dir:
                    gate_env = {"PYTHONPYCACHEPREFIX": pycache_dir}

                    if py_files:
                        comp_res = runner.execute_command(
                            [sys.executable, "-m", "py_compile", *py_files],
                            timeout=eff_timeout,
                            cwd=str(self.repo_dir),
                            env=gate_env,
                            shell=False,
                            tool_name="git_tx_py_compile",
                            record_evidence=False,
                        )
                        if not comp_res.success or comp_res.exit_code != 0:
                            failure_stage = "py_compile"
                            fail_rc = comp_res.exit_code if comp_res.exit_code != 0 else 1
                            fail_stderr = comp_res.stderr
                            fail_stdout = comp_res.stdout

                    if failure_stage is None:
                        use_shell = (
                            isinstance(test_cmd, str)
                            and _SHELL_META_RE.search(test_cmd) is not None
                        )
                        test_res = runner.execute_command(
                            test_cmd,
                            timeout=eff_timeout,
                            cwd=str(self.repo_dir),
                            env=gate_env,
                            shell=use_shell,
                            tool_name="git_tx_tests",
                            record_evidence=False,
                        )
                        if not test_res.success or test_res.exit_code != 0:
                            failure_stage = "test_cmd"
                            fail_rc = test_res.exit_code if test_res.exit_code != 0 else 1
                            fail_stderr = test_res.stderr
                            fail_stdout = test_res.stdout
            finally:
                if owned_runner and runner is not None:
                    close_fn = getattr(runner, "close", None)
                    if callable(close_fn):
                        close_fn()
        except Exception:
            self._rollback_changes(snapshots, created_dirs)
            raise

        if failure_stage is not None:
            self._rollback_changes(snapshots, created_dirs)
            for candidate_tb in (fail_stderr, fail_stdout):
                if candidate_tb and 'File "' in candidate_tb:
                    try:
                        diagnostics = ASTTracebackDiagnostics.analyze(candidate_tb)
                        break
                    except ValueError:
                        continue
            verdict = self.gate_controller.evaluate_g4(
                obligations=obligations,
                coverage=coverage,
                open_unknowns_count=open_unknowns_count,
                tests_passed=False,
                test_exit_code=fail_rc,
                git_clean=True,
                commit_message=None,
                handoff_complete=True,
                zero_filler_passed=True,
            )
            return {
                "committed": False,
                "rolled_back": True,
                "commit_message": None,
                "commit_sha": None,
                "evidence_id": evidence_id,
                "touched_files": touched_rel,
                "tests_passed": False,
                "test_exit_code": fail_rc,
                "failure_stage": failure_stage,
                "stderr": fail_stderr,
                "stdout": fail_stdout,
                "diagnostics": diagnostics,
                "gate_g4": verdict.to_dict(),
            }

        # Stage and commit explicitly touched files only
        commit_msg = f"feat({module}): {clean_intent} [ev:{evidence_id}]"
        try:
            add_res = self._run_git("add", "--", *touched_rel)
            if add_res.returncode != 0:
                self._rollback_changes(snapshots, created_dirs)
                raise GitTransactionError(
                    f"git add failed: {add_res.stderr.strip()}"
                )

            diff_cached = self._run_git("diff", "--cached", "--quiet")
            commit_args = ["commit", "-m", commit_msg]
            if diff_cached.returncode == 0:
                commit_args.insert(1, "--allow-empty")
            commit_res = self._run_git(*commit_args)
            if commit_res.returncode != 0:
                self._run_git("reset", "HEAD", "--", *touched_rel)
                self._rollback_changes(snapshots, created_dirs)
                raise GitTransactionError(
                    f"git commit failed: {commit_res.stderr.strip()}"
                )
        except GitTransactionError:
            raise
        except Exception:
            self._run_git("reset", "HEAD", "--", *touched_rel)
            self._rollback_changes(snapshots, created_dirs)
            raise

        head_res = self._run_git("rev-parse", "HEAD")
        head_sha = head_res.stdout.strip() if head_res.returncode == 0 else None
        post_status = self._run_git("status", "--porcelain")
        git_clean = post_status.returncode == 0 and post_status.stdout.strip() == ""

        verdict = self.gate_controller.evaluate_g4(
            obligations=obligations,
            coverage=coverage,
            open_unknowns_count=open_unknowns_count,
            tests_passed=True,
            test_exit_code=0,
            git_clean=git_clean if not allow_dirty else True,
            commit_message=commit_msg,
            handoff_complete=True,
            zero_filler_passed=True,
        )
        return {
            "committed": True,
            "rolled_back": False,
            "commit_message": commit_msg,
            "commit_sha": head_sha,
            "evidence_id": evidence_id,
            "touched_files": touched_rel,
            "tests_passed": True,
            "test_exit_code": 0,
            "failure_stage": None,
            "diagnostics": None,
            "gate_g4": verdict.to_dict(),
        }
