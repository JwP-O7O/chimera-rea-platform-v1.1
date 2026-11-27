"""Layer 5: Process-Isolated Tool Execution, Hermes Interceptor, Allowlist Realpath, & Live REA/MCP Hub."""

from __future__ import annotations

import collections
import copy
import errno
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import queue
import re
import shlex
import shutil
import signal
import stat
import subprocess
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Collection, Literal, Mapping, Optional, Sequence, Union

from .gates import QualityGateController
from .layer2_context import (
    DEFAULT_REA_MCP_DIR,
    STANDALONE_REA_STATIC_TOOLS,
    resolve_default_rea_mcp_dir,
    truncate_tool_output,
)
from .layer4_verification import EvidenceStore, ObligationLedger
from .schemas import validate_json_schema, validate_rea_evidence_envelope
from .types import (
    MAX_TOOL_RESULT_BYTES,
    OBLIGATION_ID_RE,
    TERMUX_MAX_WORKERS,
    GateVerdict,
    ProvenanceLevel,
    ToolResult,
    ToolSpec,
    mint_evidence_id,
)

__all__ = [
    "ToolHubError",
    "GateRejectedError",
    "REABridgeError",
    "MCPTransportError",
    "HOST_PATH_STRING_FIELDS",
    "NON_HOST_TOOL_FIELDS",
    "HermesToolEnforcementInterceptor",
    "ProcessIsolatedToolRunner",
    "is_symlink_path",
    "resolve_and_check_rea_path",
    "canonicalize_rea_arguments",
    "resolve_rea_bin",
    "resolve_rea_mcp_command",
    "load_rea_mcp_schemas",
    "StdioMCPClient",
    "InProcessTransport",
    "StdioTransport",
    "StreamableHTTPTransport",
    "MCPRouter",
    "REAToolBridge",
]


class ToolHubError(ValueError):
    """Base validation/execution error for Layer 5 tool and MCP hub."""


class GateRejectedError(ToolHubError):
    """Raised when Gate G2 rejects a tool call, promise turn, or target path."""


class REABridgeError(ToolHubError):
    """Raised when REA CLI/MCP pre-flight validation or execution fails."""


class MCPTransportError(RuntimeError):
    """Raised when an MCP transport fails at JSON-RPC or process/HTTP layer."""


HOST_PATH_STRING_FIELDS: frozenset[str] = frozenset(
    {
        "path",
        "input_path",
        "apk_path",
        "application_path",
        "application_root",
        "binary_path",
        "bundle",
        "capture_path",
        "directory",
        "executable_path",
        "expected_server_path",
        "join_path",
        "journal_path",
        "left_bundle_path",
        "left_module_path",
        "local_path",
        "manifest_path",
        "mapping_path",
        "mft_path",
        "operations_path",
        "output_directory",
        "output_root",
        "package_tarball",
        "right_bundle_path",
        "right_module_path",
        "save_path",
        "snapshot_path",
        "working_directory",
    }
)

NON_HOST_TOOL_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("act_on_build_computer", "path"),
        ("inspect_keyed_archive", "root"),
    }
)

_UNSET: Any = object()


def resolve_rea_bin() -> str:
    """Resolve the REA CLI executable path via CHIMERA_REA_BIN, PATH, or 'rea'."""
    override = os.environ.get("CHIMERA_REA_BIN", "").strip()
    if override:
        return override
    found = shutil.which("rea")
    return found if found else "rea"


def resolve_rea_mcp_command(rea_bin: Optional[str] = None) -> tuple[str, ...]:
    """Resolve the stdio MCP launch command for REA dynamically across platforms."""
    raw_rea = rea_bin.strip() if isinstance(rea_bin, str) and rea_bin.strip() else resolve_rea_bin()
    rea_path = shutil.which(raw_rea) or raw_rea
    node_bin = shutil.which("node")
    if node_bin and os.path.isfile(rea_path):
        try:
            with open(rea_path, "rb") as fh:
                head = fh.read(160)
            first_line = head.splitlines()[0] if head else b""
            if head.startswith(b"\x7fELF"):
                return (rea_path, "mcp")
            if head.startswith(b"#!") and b"node" not in first_line.lower():
                return (rea_path, "mcp")
            return (node_bin, rea_path, "mcp")
        except OSError:
            pass
    if node_bin and shutil.which(raw_rea):
        return (node_bin, rea_path, "mcp")
    return (rea_path, "mcp")


_DEFAULT_REA_MCP_COMMAND: tuple[str, ...] = resolve_rea_mcp_command()

_FENCED_CODE_RE: re.Pattern[str] = re.compile(
    r"(```[^\n]*\n[\s\S]*?```|~~~[^\n]*\n[\s\S]*?~~~)", re.MULTILINE
)
_INLINE_CODE_RE: re.Pattern[str] = re.compile(r"`[^`\n]+`")

_EN_ACTION_PROMISE_RE: re.Pattern[str] = re.compile(
    r"(?<!not\s)\b(?:"
    r"(?:i(?:'ll|\s+will|\s+shall|'m\s+going\s+to|\s+am\s+going\s+to)"
    r"|we(?:'ll|\s+will|\s+shall|'re\s+going\s+to|\s+are\s+going\s+to))\s+"
    r"(?:(?:now|immediately|currently|presently|quickly|just|first|next|then|right\s+away)\s+)*"
    r"|let(?:'s|\s+me|\s+us)\s+(?:(?:now|first|just|quickly|currently|right\s+away)\s+)*"
    r"|going\s+to\s+(?:(?:now|first|just|quickly|currently|right\s+away)\s+)*"
    r")"
    r"(?:"
    r"(?:(?:proceed\s+to|go\s+ahead\s+and)\s+)?"
    r"(?:inspect|analy[sz]e|examine|run|execute|read|edit|write|modify|update|"
    r"check|verify|scan|decompile|open|search|list|probe|audit|extract|test|"
    r"compile|commit|patch|fix|debug|trace|disassemble|view|investigate|"
    r"calculate|build|create)\b"
    r"|(?:start|begin)\s+by\s+"
    r"(?:inspecting|analy[sz]ing|examining|running|executing|reading|editing|"
    r"writing|modifying|updating|checking|verifying|scanning|decompiling|opening|"
    r"searching|listing|probing|auditing|extracting|testing|compiling|committing|"
    r"patching|fixing|debugging|tracing|disassembling|viewing|investigating|"
    r"calculating|building|creating)\b"
    r")",
    re.IGNORECASE,
)

_EN_PRESENT_ACTION_RE: re.Pattern[str] = re.compile(
    r"\b(?:i\s+am|i'm|we\s+are|we're)\s+"
    r"(?:(?:now|currently|presently|just|first|quickly)\s+)*"
    r"(?:inspecting|analy[sz]ing|examining|running|"
    r"executing|reading|editing|writing|checking|verifying|scanning|"
    r"decompiling|probing|auditing|extracting|testing)\b",
    re.IGNORECASE,
)

_NL_ACTION_PROMISE_RE: re.Pattern[str] = re.compile(
    r"\b(?:"
    r"ik\s+(?:ga|zal)\s+(?:(?:nu|direct|meteen|eerst|even|straks)\s+)*"
    r"|laat\s+(?:me|mij)\s+(?:(?:nu|even|eerst|direct|meteen)\s+)*"
    r"|laten\s+we\s+(?:(?:nu|even|eerst|direct|meteen)\s+)*"
    r")"
    r"(?!niet\b|nooit\b|geen\b)"
    r"(?:(?!(?:niet|nooit|geen)\b)[^\s.,!?;:\n]+(?:\s+(?!niet\b|nooit\b|geen\b)[^\s.,!?;:\n]+){0,4}\s+)?"
    r"(?:(?:nu|direct|meteen|eerst|even|straks)\s+)*"
    r"(?:bekijken|inspecteren|analyseren|uitvoeren|lezen|schrijven|bewerken|"
    r"controleren|verifi[eë]ren|scannen|decompileren|zoeken|testen|draaien|"
    r"kijken|openen|checken|onderzoeken|aanpassen|compileren|extracten|"
    r"starten|oplossen|[a-z\u00e0-\u00ff]{4,}(?:eren|iseren))\b",
    re.IGNORECASE,
)

_NL_PRESENT_ACTION_RE: re.Pattern[str] = re.compile(
    r"\bik\s+(?:inspecteer|analyseer|voer|lees|bekijk|controleer|test|open|"
    r"scan|onderzoek)\s+(?:nu|direct|meteen)\b",
    re.IGNORECASE,
)

_NEGATED_WINDOW_RE: re.Pattern[str] = re.compile(
    r"\b(?:not|never|won't|cannot|can't|niet|nooit|geen)\b", re.IGNORECASE
)

_CLAUSE_NEGATION_RE: re.Pattern[str] = re.compile(
    r"\b(?:not|never|no|neither|won't|wouldn't|shouldn't|couldn't|can't|"
    r"cannot|don't|doesn't|didn't|isn't|aren't|niet|nooit|geen)\b",
    re.IGNORECASE,
)

_PRIMARY_HOST_PATH_CANDIDATES: tuple[str, ...] = (
    "path",
    "input_path",
    "binary_path",
    "apk_path",
    "application_path",
    "application_root",
    "executable_path",
    "capture_path",
    "directory",
    "journal_path",
    "mft_path",
    "manifest_path",
    "mapping_path",
    "operations_path",
    "package_tarball",
    "snapshot_path",
    "save_path",
    "bundle",
)


def _require_strict_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool), got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


def _require_positive_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name} is too large to convert to finite float"
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return val


def _validate_fs_path_str(raw_path: Any, field_name: str = "path") -> str:
    if isinstance(raw_path, bool) or not isinstance(raw_path, (str, os.PathLike)):
        raise ValueError(f"{field_name} must be a string or PathLike, got {type(raw_path).__name__}")
    try:
        fsp = os.fspath(raw_path)
    except (TypeError, ValueError, OSError) as exc:
        raise ValueError(f"Invalid {field_name} {raw_path!r}: {exc}") from exc
    if not isinstance(fsp, str):
        raise ValueError(f"{field_name} must resolve to str, got {type(fsp).__name__}")
    if "\x00" in fsp:
        raise ValueError(f"{field_name} must not contain NUL bytes")
    if not fsp.strip():
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    return fsp


def is_symlink_path(raw_path: Union[str, os.PathLike[str]]) -> bool:
    """Return True if raw_path or any existing path ancestor/segment is a symlink."""
    fsp = _validate_fs_path_str(raw_path, "path")
    abs_p = os.path.abspath(fsp)
    try:
        real_p = os.path.realpath(fsp)
    except OSError:
        return os.path.islink(fsp)
    if os.path.islink(fsp) or os.path.islink(abs_p) or (real_p != abs_p):
        return True
    cur = "/" if os.path.isabs(fsp) else os.getcwd()
    for seg in fsp.split("/"):
        if not seg or seg == ".":
            continue
        cur = "/" + seg if cur == "/" else cur.rstrip("/") + "/" + seg
        try:
            st = os.lstat(cur)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            return True
    return False


def resolve_and_check_rea_path(
    raw_path: Union[str, os.PathLike[str]],
    *,
    gate_controller: Optional[QualityGateController] = None,
    must_exist: bool = False,
) -> tuple[str, GateVerdict]:
    """Canonicalize a host filesystem path via os.path.realpath and verify Gate G2."""
    fsp = _validate_fs_path_str(raw_path, "rea_target_path")
    abs_p = os.path.abspath(fsp)

    # Detect symlink loops (ELOOP) or missing targets cleanly before Gate G2.
    try:
        os.stat(abs_p)
    except FileNotFoundError as exc:
        if must_exist or os.path.islink(fsp) or os.path.islink(abs_p):
            raise FileNotFoundError(
                f"REA target path does not exist or is a dangling symlink: {fsp!r}"
            ) from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Circular symlink loop detected at {fsp!r}") from exc
        if must_exist:
            raise ValueError(f"Cannot access REA target path {fsp!r}: {exc}") from exc

    try:
        real_p = os.path.realpath(fsp, strict=must_exist)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"REA target path does not exist or is a dangling symlink: {fsp!r}"
        ) from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Circular symlink loop detected at {fsp!r}") from exc
        raise ValueError(f"Failed to canonicalize REA target path {fsp!r}: {exc}") from exc

    # Guard against unresolved symlink loops even when must_exist=False.
    try:
        lst = os.lstat(real_p)
        if stat.S_ISLNK(lst.st_mode):
            raise ValueError(f"Unresolved symlink loop at {fsp!r}")
    except FileNotFoundError:
        if must_exist:
            raise FileNotFoundError(f"REA target path does not exist: {real_p!r}")
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Circular symlink loop detected at {fsp!r}") from exc

    ctrl = gate_controller if gate_controller is not None else QualityGateController()
    verdict = ctrl.evaluate_g2(tool_name="rea_path_check", rea_target_path=real_p)
    if not verdict.passed:
        raise GateRejectedError("; ".join(verdict.reasons))
    return real_p, verdict


def canonicalize_rea_arguments(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    must_exist_fields: Collection[str] = (),
) -> tuple[dict[str, Any], dict[str, str]]:
    """Allowlist-gated os.path.realpath() canonicalizer for REA & MCP tool arguments."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if not isinstance(arguments, Mapping):
        raise ValueError(f"arguments must be a mapping, got {type(arguments).__name__}")

    op_snake = tool_name.strip().replace("-", "_")
    out = copy.deepcopy(dict(arguments))
    resolved_map: dict[str, str] = {}

    for key, val in list(out.items()):
        if not isinstance(val, str):
            continue
        if (op_snake, key) in NON_HOST_TOOL_FIELDS:
            continue
        is_host_path_field = key in HOST_PATH_STRING_FIELDS or (
            key == "executable" and ("/" in val or os.path.isabs(val))
        )
        if not is_host_path_field:
            continue

        fsp = _validate_fs_path_str(val, key)
        abs_p = os.path.abspath(fsp)
        strict_flag = key in must_exist_fields
        try:
            os.stat(abs_p)
        except FileNotFoundError as exc:
            if strict_flag or os.path.islink(fsp) or os.path.islink(abs_p):
                raise FileNotFoundError(
                    f"Target path for {key!r} does not exist or is a dangling symlink: {fsp!r}"
                ) from exc
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"Circular symlink loop detected in {key!r}: {fsp!r}") from exc
            if strict_flag:
                raise ValueError(f"Cannot access {key!r} path {fsp!r}: {exc}") from exc

        try:
            resolved = os.path.realpath(fsp, strict=strict_flag)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Target path for {key!r} does not exist or is a dangling symlink: {fsp!r}"
            ) from exc
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"Circular symlink loop detected in {key!r}: {fsp!r}") from exc
            raise ValueError(f"Failed to canonicalize {key!r} ({fsp!r}): {exc}") from exc

        try:
            if stat.S_ISLNK(os.lstat(resolved).st_mode):
                raise ValueError(f"Unresolved symlink loop in {key!r}: {fsp!r}")
        except FileNotFoundError:
            if strict_flag:
                raise FileNotFoundError(f"Target path for {key!r} does not exist: {resolved!r}")
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"Circular symlink loop detected in {key!r}: {fsp!r}") from exc

        out[key] = resolved
        resolved_map[key] = resolved

    return out, resolved_map


class HermesToolEnforcementInterceptor:
    """Detects NL/EN operational action promises made without accompanying tool calls (F16, Gate G2)."""

    def __init__(self, gate_controller: Optional[QualityGateController] = None) -> None:
        self._gate_controller = gate_controller

    @staticmethod
    def mask_code_spans(text: str) -> str:
        """Mask fenced and inline markdown code spans so prose examples do not trigger."""
        masked = _FENCED_CODE_RE.sub(lambda m: " " * len(m.group(0)), text)
        masked = _INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), masked)
        return masked

    @classmethod
    def find_action_promises(cls, assistant_text: str) -> list[str]:
        if not isinstance(assistant_text, str):
            raise ValueError(
                f"assistant_text must be a string, got {type(assistant_text).__name__}"
            )
        if not assistant_text.strip():
            return []
        masked = cls.mask_code_spans(assistant_text)
        matches: list[tuple[int, str]] = []
        for pattern in (
            _EN_ACTION_PROMISE_RE,
            _EN_PRESENT_ACTION_RE,
            _NL_ACTION_PROMISE_RE,
            _NL_PRESENT_ACTION_RE,
        ):
            for m in pattern.finditer(masked):
                phrase = m.group(0).strip()
                clause_start = (
                    max(
                        masked.rfind(sep, 0, m.start())
                        for sep in (".", "!", "?", "\n", ";", ",")
                    )
                    + 1
                )
                clause_ctx = masked[clause_start : m.start()]
                if _NEGATED_WINDOW_RE.search(phrase) or _CLAUSE_NEGATION_RE.search(
                    clause_ctx
                ):
                    continue
                matches.append((m.start(), phrase))
        matches.sort(key=lambda item: item[0])
        seen: set[str] = set()
        ordered: list[str] = []
        for _, phrase in matches:
            key = phrase.lower()
            if key not in seen:
                seen.add(key)
                ordered.append(phrase)
        return ordered

    def evaluate_turn(
        self,
        assistant_text: str,
        tool_calls: Optional[Sequence[Mapping[str, Any]]] = None,
        *,
        gate_controller: Optional[QualityGateController] = None,
    ) -> dict[str, Any]:
        if not isinstance(assistant_text, str):
            raise ValueError(
                f"assistant_text must be a string, got {type(assistant_text).__name__}"
            )
        if tool_calls is not None:
            if isinstance(tool_calls, (str, bytes, bytearray)) or not isinstance(
                tool_calls, Sequence
            ):
                raise ValueError(
                    f"tool_calls must be a sequence or None, got {type(tool_calls).__name__}"
                )
            tc_count = len(tool_calls)
        else:
            tc_count = 0

        ctrl = (
            gate_controller
            if gate_controller is not None
            else (
                self._gate_controller
                if self._gate_controller is not None
                else QualityGateController()
            )
        )

        if tc_count > 0:
            verdict = ctrl.evaluate_g2(
                tool_name="__turn__",
                tool_registered=True,
                action_promise_without_tool=False,
            )
            return {
                "passed": True,
                "rejected": False,
                "blocked": False,
                "reason": None,
                "matched_phrases": [],
                "tool_calls_count": tc_count,
                "gate_g2": verdict.to_dict(),
            }

        phrases = self.find_action_promises(assistant_text)
        if not phrases:
            verdict = ctrl.evaluate_g2(
                tool_name="__turn__",
                tool_registered=True,
                action_promise_without_tool=False,
            )
            return {
                "passed": True,
                "rejected": False,
                "blocked": False,
                "reason": None,
                "matched_phrases": [],
                "tool_calls_count": 0,
                "gate_g2": verdict.to_dict(),
            }

        verdict = ctrl.evaluate_g2(
            tool_name="__turn__",
            tool_registered=True,
            action_promise_without_tool=True,
        )
        reason = (
            f"Hermes tool-enforcement violation: action promise {phrases[0]!r} "
            "emitted with zero tool calls."
        )
        return {
            "passed": False,
            "rejected": True,
            "blocked": True,
            "reason": reason,
            "matched_phrases": phrases,
            "tool_calls_count": 0,
            "gate_g2": verdict.to_dict(),
        }

    def check_turn(
        self,
        assistant_text: str,
        tool_calls: Optional[Sequence[Mapping[str, Any]]] = None,
        *,
        gate_controller: Optional[QualityGateController] = None,
    ) -> tuple[bool, Optional[str]]:
        report = self.evaluate_turn(
            assistant_text, tool_calls, gate_controller=gate_controller
        )
        return bool(report["passed"]), report["reason"]


def _callable_worker_entry(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    res_w: int,
    out_w: int,
    err_w: int,
    res_r: int,
    out_r: int,
    err_r: int,
) -> None:
    """Child process entrypoint for ProcessIsolatedToolRunner.execute_callable."""
    import sys

    os.close(res_r)
    os.close(out_r)
    os.close(err_r)
    os.setsid()

    os.dup2(out_w, 1)
    os.dup2(err_w, 2)
    if out_w > 2:
        os.close(out_w)
    if err_w > 2:
        os.close(err_w)

    payload: dict[str, Any]
    try:
        result = func(*args, **kwargs)
        payload = {"ok": True, "result": result}
    except BaseException as exc:
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    try:
        sys.stdout.flush()
    except Exception:
        pass
    try:
        sys.stderr.flush()
    except Exception:
        pass

    try:
        blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        blob = pickle.dumps(
            {
                "ok": False,
                "error": f"PickleError: {exc}",
                "traceback": traceback.format_exc(),
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    view = memoryview(blob)
    written = 0
    while written < len(view):
        try:
            n = os.write(res_w, view[written:])
            if n <= 0:
                break
            written += n
        except InterruptedError:
            continue
        except OSError:
            break
    try:
        os.close(res_w)
    except OSError:
        pass
    os._exit(0 if payload.get("ok") else 1)


def _drain_fd_into(fd: int, chunks: list[bytes]) -> None:
    try:
        while True:
            try:
                data = os.read(fd, 65536)
            except InterruptedError:
                continue
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


class ProcessIsolatedToolRunner:
    """Bounded-concurrency process-group isolated tool runner with PGID SIGKILL & reaping (F17)."""

    def __init__(
        self,
        max_workers: int = TERMUX_MAX_WORKERS,
        max_pending: int = 8,
        default_timeout_sec: float = 60.0,
        evidence_store: Optional[EvidenceStore] = None,
        gate_controller: Optional[QualityGateController] = None,
    ) -> None:
        self.max_workers = _require_strict_int(max_workers, "max_workers", minimum=1)
        self.max_pending = _require_strict_int(max_pending, "max_pending", minimum=0)
        self.default_timeout_sec = _require_positive_finite_float(
            default_timeout_sec, "default_timeout_sec"
        )
        self.evidence_store = evidence_store
        self.gate_controller = gate_controller
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active_workers = 0
        self._pending_count = 0

    @property
    def active_workers(self) -> int:
        with self._lock:
            return self._active_workers

    @property
    def pending_count(self) -> int:
        with self._lock:
            return self._pending_count

    def _acquire_slot(self, tool_name: str) -> Optional[ToolResult]:
        with self._cond:
            if self._active_workers < self.max_workers:
                self._active_workers += 1
                return None
            if self._pending_count >= self.max_pending:
                if self.gate_controller is not None:
                    self.gate_controller.evaluate_g2(
                        tool_name=tool_name,
                        tool_registered=True,
                        worker_available=False,
                    )
                return ToolResult(
                    tool_name=tool_name,
                    success=False,
                    stdout="",
                    stderr="",
                    exit_code=-1,
                    timed_out=False,
                    killed_pgid=None,
                    retryable=True,
                    truncated=False,
                    byte_length=0,
                    evidence_id=None,
                    provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
                    error=(
                        f"Worker/pending capacity saturated "
                        f"(active={self._active_workers}/{self.max_workers}, "
                        f"pending={self._pending_count}/{self.max_pending})"
                    ),
                )
            self._pending_count += 1
            try:
                while self._active_workers >= self.max_workers:
                    self._cond.wait()
                self._active_workers += 1
                return None
            finally:
                self._pending_count -= 1

    def _release_slot(self) -> None:
        with self._cond:
            if self._active_workers > 0:
                self._active_workers -= 1
            self._cond.notify()

    @staticmethod
    def _validate_cwd(cwd: Optional[Union[str, os.PathLike[str]]]) -> Optional[str]:
        if cwd is None:
            return None
        cwd_str = _validate_fs_path_str(cwd, "cwd")
        if not os.path.isdir(cwd_str):
            raise ValueError(f"cwd does not exist or is not a directory: {cwd_str!r}")
        return cwd_str

    @staticmethod
    def _validate_env(env: Optional[Mapping[str, str]]) -> Optional[dict[str, str]]:
        if env is None:
            return None
        if not isinstance(env, Mapping):
            raise ValueError(f"env must be a mapping, got {type(env).__name__}")
        merged = os.environ.copy()
        for k, v in env.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("env keys and values must be strings")
            if "\x00" in k or "\x00" in v or not k:
                raise ValueError(f"Invalid env entry {k!r}")
            merged[k] = v
        return merged

    @staticmethod
    def _validate_cmd(
        cmd: Union[str, Sequence[str]], shell: bool
    ) -> Union[str, list[str]]:
        if isinstance(cmd, str):
            if "\x00" in cmd or not cmd.strip():
                raise ValueError("cmd must be a non-empty string without NUL bytes")
            if shell:
                return cmd
            parts = shlex.split(cmd)
            if not parts:
                raise ValueError("cmd must not be empty after splitting")
            return parts
        if isinstance(cmd, (bytes, bytearray, memoryview)) or not isinstance(
            cmd, Sequence
        ):
            raise ValueError(f"cmd must be str or sequence of str, got {type(cmd).__name__}")
        parts_list = list(cmd)
        if not parts_list:
            raise ValueError("cmd sequence must not be empty")
        cleaned: list[str] = []
        for idx, item in enumerate(parts_list):
            if not isinstance(item, str) or not item or "\x00" in item:
                raise ValueError(f"Invalid cmd element at index {idx}: {item!r}")
            cleaned.append(item)
        if shell:
            return " ".join(shlex.quote(p) for p in cleaned)
        return cleaned

    def _finalize_result(
        self,
        *,
        tool_name: str,
        raw_stdout_bytes: bytes,
        raw_stderr_bytes: bytes,
        exit_code: int,
        timed_out: bool,
        killed_pgid: Optional[int],
        record_evidence: bool,
        max_output_bytes: int,
        structured_data: Any = None,
        error: Optional[str] = None,
    ) -> ToolResult:
        raw_len = len(raw_stdout_bytes)
        stderr_text = raw_stderr_bytes.decode("utf-8", errors="replace")
        display_stdout, ev_id, truncated = truncate_tool_output(
            raw_stdout_bytes, max_bytes=max_output_bytes
        )
        if raw_stdout_bytes:
            evidence_payload = raw_stdout_bytes
            target_ev_id: Optional[str] = ev_id
        elif raw_stderr_bytes:
            evidence_payload = raw_stderr_bytes
            target_ev_id = None
            ev_id = f"ev_{hashlib.sha256(raw_stderr_bytes).hexdigest()}"
        else:
            evidence_payload = b""
            target_ev_id = ev_id

        if self.evidence_store is not None and record_evidence:
            rec = self.evidence_store.record_evidence(
                evidence_payload,
                authority="external-service",
                confidence="observed",
                evidence_id=target_ev_id,
                operation=tool_name,
                metadata={
                    "exit_code": exit_code,
                    "timed_out": timed_out,
                    "killed_pgid": killed_pgid,
                    "stderr_preview": stderr_text[:512],
                },
            )
            ev_id = rec.evidence_id

        success = (not timed_out) and (exit_code == 0) and (error is None)
        return ToolResult(
            tool_name=tool_name,
            success=success,
            stdout=display_stdout,
            stderr=stderr_text,
            exit_code=exit_code,
            timed_out=timed_out,
            killed_pgid=killed_pgid,
            retryable=timed_out,
            truncated=truncated,
            byte_length=raw_len,
            evidence_id=ev_id,
            provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
            structured_data=structured_data,
            error=error,
        )

    def _execute_command_raw(
        self,
        cmd: Union[str, Sequence[str]],
        timeout: Optional[float] = None,
        cwd: Optional[Union[str, os.PathLike[str]]] = None,
        env: Optional[Mapping[str, str]] = None,
        shell: bool = False,
        stdin_data: Optional[Union[str, bytes, bytearray, memoryview]] = None,
        tool_name: str = "exec_cmd",
        record_evidence: bool = True,
        max_output_bytes: int = MAX_TOOL_RESULT_BYTES,
    ) -> tuple[ToolResult, bytes, bytes]:
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(shell, bool):
            raise ValueError(f"shell must be a bool, got {shell!r}")
        eff_timeout = (
            self.default_timeout_sec
            if timeout is None
            else _require_positive_finite_float(timeout, "timeout")
        )
        eff_max_bytes = _require_strict_int(
            max_output_bytes, "max_output_bytes", minimum=1
        )
        spawn_cmd = self._validate_cmd(cmd, shell)
        cwd_str = self._validate_cwd(cwd)
        merged_env = self._validate_env(env)

        stdin_bytes: Optional[bytes]
        if stdin_data is None:
            stdin_bytes = None
        elif isinstance(stdin_data, str):
            stdin_bytes = stdin_data.encode("utf-8")
        elif isinstance(stdin_data, (bytes, bytearray, memoryview)):
            stdin_bytes = bytes(stdin_data)
        else:
            raise ValueError(
                f"stdin_data must be str, bytes, or None, got {type(stdin_data).__name__}"
            )

        rejected = self._acquire_slot(tool_name)
        if rejected is not None:
            return rejected, b"", b""

        proc: Optional[subprocess.Popen[bytes]] = None
        raw_stdout_bytes = b""
        raw_stderr_bytes = b""
        timed_out = False
        killed_pgid: Optional[int] = None
        rc = -1
        err_msg: Optional[str] = None

        try:
            proc = subprocess.Popen(
                spawn_cmd,
                shell=shell,
                cwd=cwd_str,
                env=merged_env,
                stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                close_fds=True,
            )
            pgid = proc.pid
            try:
                pgid = os.getpgid(proc.pid)
            except OSError:
                pgid = proc.pid

            try:
                raw_stdout_bytes, raw_stderr_bytes = proc.communicate(
                    input=stdin_bytes, timeout=eff_timeout
                )
                rc = proc.returncode if proc.returncode is not None else 0
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                killed_pgid = pgid
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    rem_out, rem_err = proc.communicate(timeout=3.0)
                except subprocess.TimeoutExpired:
                    rem_out = exc.stdout if isinstance(exc.stdout, bytes) else b""
                    rem_err = exc.stderr if isinstance(exc.stderr, bytes) else b""
                    try:
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                raw_stdout_bytes = rem_out or (
                    exc.stdout if isinstance(exc.stdout, bytes) else b""
                )
                raw_stderr_bytes = rem_err or (
                    exc.stderr if isinstance(exc.stderr, bytes) else b""
                )
                rc = -signal.SIGKILL
                err_msg = f"Command timed out after {eff_timeout}s; killed PGID {killed_pgid}"
        except OSError as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            raw_stderr_bytes = err_msg.encode("utf-8", errors="replace")
            rc = 127 if getattr(exc, "errno", None) == errno.ENOENT else -1
        finally:
            if proc is not None:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            self._release_slot()

        result = self._finalize_result(
            tool_name=tool_name,
            raw_stdout_bytes=raw_stdout_bytes,
            raw_stderr_bytes=raw_stderr_bytes,
            exit_code=rc,
            timed_out=timed_out,
            killed_pgid=killed_pgid,
            record_evidence=record_evidence,
            max_output_bytes=eff_max_bytes,
            error=err_msg,
        )
        return result, raw_stdout_bytes, raw_stderr_bytes

    def execute_command(
        self,
        cmd: Union[str, Sequence[str]],
        timeout: Optional[float] = None,
        cwd: Optional[Union[str, os.PathLike[str]]] = None,
        env: Optional[Mapping[str, str]] = None,
        shell: bool = False,
        stdin_data: Optional[Union[str, bytes, bytearray, memoryview]] = None,
        tool_name: str = "exec_cmd",
        record_evidence: bool = True,
        max_output_bytes: int = MAX_TOOL_RESULT_BYTES,
    ) -> ToolResult:
        """Execute a subprocess inside an isolated session/PGID with SIGKILL tree reaping."""
        result, _, _ = self._execute_command_raw(
            cmd=cmd,
            timeout=timeout,
            cwd=cwd,
            env=env,
            shell=shell,
            stdin_data=stdin_data,
            tool_name=tool_name,
            record_evidence=record_evidence,
            max_output_bytes=max_output_bytes,
        )
        return result

    def execute_callable(
        self,
        func: Callable[..., Any],
        *args: Any,
        timeout: Optional[float] = None,
        tool_name: Optional[str] = None,
        record_evidence: bool = True,
        max_output_bytes: int = MAX_TOOL_RESULT_BYTES,
        **kwargs: Any,
    ) -> ToolResult:
        """Execute a Python callable inside a forked setsid() process group with SIGKILL reaping."""
        result, _, _ = self._execute_callable_raw(
            func,
            *args,
            timeout=timeout,
            tool_name=tool_name,
            record_evidence=record_evidence,
            max_output_bytes=max_output_bytes,
            **kwargs,
        )
        return result

    def _execute_callable_raw(
        self,
        func: Callable[..., Any],
        *args: Any,
        timeout: Optional[float] = None,
        tool_name: Optional[str] = None,
        record_evidence: bool = True,
        max_output_bytes: int = MAX_TOOL_RESULT_BYTES,
        **kwargs: Any,
    ) -> tuple[ToolResult, bytes, bytes]:
        if not callable(func):
            raise ValueError(f"func must be callable, got {type(func).__name__}")
        eff_name = tool_name or getattr(func, "__name__", "callable_tool")
        eff_timeout = (
            self.default_timeout_sec
            if timeout is None
            else _require_positive_finite_float(timeout, "timeout")
        )
        eff_max_bytes = _require_strict_int(
            max_output_bytes, "max_output_bytes", minimum=1
        )

        rejected = self._acquire_slot(eff_name)
        if rejected is not None:
            return rejected, b"", b""

        ctx = multiprocessing.get_context("fork")
        res_r, res_w = os.pipe()
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()

        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        res_chunks: list[bytes] = []
        proc = None
        timed_out = False
        killed_pgid: Optional[int] = None
        rc = -1
        structured_data: Any = None
        err_msg: Optional[str] = None
        threads: list[threading.Thread] = []

        try:
            proc = ctx.Process(
                target=_callable_worker_entry,
                args=(
                    func,
                    args,
                    kwargs,
                    res_w,
                    out_w,
                    err_w,
                    res_r,
                    out_r,
                    err_r,
                ),
            )
            proc.start()

            for wfd in (res_w, out_w, err_w):
                try:
                    os.close(wfd)
                except OSError:
                    pass
            res_w = out_w = err_w = -1

            t_out = threading.Thread(
                target=_drain_fd_into, args=(out_r, out_chunks), daemon=True
            )
            t_err = threading.Thread(
                target=_drain_fd_into, args=(err_r, err_chunks), daemon=True
            )
            t_res = threading.Thread(
                target=_drain_fd_into, args=(res_r, res_chunks), daemon=True
            )
            threads = [t_out, t_err, t_res]
            for t in threads:
                t.start()
            res_r = out_r = err_r = -1

            proc.join(timeout=eff_timeout)
            if proc.is_alive():
                timed_out = True
                pid = proc.pid
                killed_pgid = pid
                if pid is not None:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
                    try:
                        proc.kill()
                    except OSError:
                        pass
                proc.join(timeout=5.0)
                rc = -signal.SIGKILL
                err_msg = f"Callable timed out after {eff_timeout}s; killed PGID {killed_pgid}"
            else:
                rc = proc.exitcode if proc.exitcode is not None else 0

            for t in threads:
                t.join(timeout=2.0)

            res_blob = b"".join(res_chunks)
            if not timed_out and res_blob:
                try:
                    payload = pickle.loads(res_blob)
                except Exception as exc:
                    err_msg = f"Corrupt callable result payload: {exc}"
                    rc = 1 if rc == 0 else rc
                else:
                    if isinstance(payload, dict) and payload.get("ok"):
                        structured_data = payload.get("result")
                    elif isinstance(payload, dict):
                        err_msg = str(payload.get("error") or "Callable failed")
                        tb_text = str(payload.get("traceback") or "")
                        if tb_text:
                            err_chunks.append(tb_text.encode("utf-8", errors="replace"))
                        if rc == 0:
                            rc = 1
        finally:
            for fd in (res_w, out_w, err_w, res_r, out_r, err_r):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            if proc is not None:
                if proc.is_alive() and proc.pid is not None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    proc.join(timeout=2.0)
                try:
                    proc.close()
                except Exception:
                    pass
            self._release_slot()

        raw_stdout_bytes = b"".join(out_chunks)
        if not raw_stdout_bytes and structured_data is not None and not timed_out:
            try:
                raw_stdout_bytes = json.dumps(
                    structured_data, ensure_ascii=False, allow_nan=False
                ).encode("utf-8")
            except (TypeError, ValueError):
                raw_stdout_bytes = repr(structured_data).encode("utf-8", errors="replace")

        raw_stderr_bytes = b"".join(err_chunks)
        result = self._finalize_result(
            tool_name=eff_name,
            raw_stdout_bytes=raw_stdout_bytes,
            raw_stderr_bytes=raw_stderr_bytes,
            exit_code=rc,
            timed_out=timed_out,
            killed_pgid=killed_pgid,
            record_evidence=record_evidence,
            max_output_bytes=eff_max_bytes,
            structured_data=structured_data,
            error=err_msg,
        )
        return result, raw_stdout_bytes, raw_stderr_bytes


def load_rea_mcp_schemas(
    schema_dir: Optional[Union[str, os.PathLike[str]]] = None,
    *,
    strict: bool = False,
) -> dict[str, ToolSpec]:
    """Load and normalize all REA MCP JSON schemas from schema_dir into ToolSpec records."""
    sdir = Path(resolve_default_rea_mcp_dir() if schema_dir is None else schema_dir)
    if not sdir.is_dir():
        if strict:
            raise FileNotFoundError(f"REA MCP schema directory not found: {sdir}")
        return {}
    specs: dict[str, ToolSpec] = {}
    for json_file in sorted(sdir.glob("*.json")):
        raw = json_file.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, Mapping):
            raise ValueError(f"Schema file {json_file} must contain a JSON object")
        spec_dict = dict(data)
        spec_dict.setdefault("source", "rea_mcp")
        spec_dict.setdefault("transport", "mcp")
        spec = ToolSpec.from_dict(spec_dict)
        specs[spec.name] = spec
    return specs


class StdioMCPClient:
    """Persistent newline-delimited JSON-RPC 2.0 client for `node ... rea mcp`."""

    def __init__(
        self,
        command: Sequence[str] = _UNSET,
        *,
        cwd: Optional[Union[str, os.PathLike[str]]] = None,
        env: Optional[Mapping[str, str]] = None,
        default_timeout_sec: float = 60.0,
    ) -> None:
        resolved_command = resolve_rea_mcp_command() if command is _UNSET else command
        if not resolved_command or any(not isinstance(c, str) or not c for c in resolved_command):
            raise ValueError("command must be a non-empty sequence of non-empty strings")
        self._command = tuple(resolved_command)
        self._cwd = str(cwd) if cwd is not None else None
        self._env = dict(env) if env is not None else None
        self._default_timeout = _require_positive_finite_float(
            default_timeout_sec, "default_timeout_sec"
        )
        self._proc: Optional[subprocess.Popen[str]] = None
        self._pgid: Optional[int] = None
        self._stderr_ring: collections.deque[str] = collections.deque(maxlen=256)
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 1
        self._initialized = False
        self._closed = False

    @property
    def stderr_lines(self) -> list[str]:
        return list(self._stderr_ring)

    def __enter__(self) -> "StdioMCPClient":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        if self._closed:
            raise MCPTransportError("StdioMCPClient is already closed")
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            self._kill_process_group()
        merged_env = os.environ.copy()
        if self._env:
            merged_env.update(self._env)
        proc = subprocess.Popen(
            list(self._command),
            cwd=self._cwd,
            env=merged_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
            close_fds=True,
        )
        self._proc = proc
        self._pgid = proc.pid
        try:
            self._pgid = os.getpgid(proc.pid)
        except OSError:
            self._pgid = proc.pid
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr_loop, args=(proc,), daemon=True
        )
        self._stdout_thread = threading.Thread(
            target=self._read_stdout_loop, args=(proc,), daemon=True
        )
        self._stderr_thread.start()
        self._stdout_thread.start()

    def _drain_stderr_loop(self, proc: Optional[subprocess.Popen[str]] = None) -> None:
        target = proc if proc is not None else self._proc
        if target is None or target.stderr is None:
            return
        try:
            for line in target.stderr:
                self._stderr_ring.append(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass

    def _read_stdout_loop(self, proc: Optional[subprocess.Popen[str]] = None) -> None:
        target = proc if proc is not None else self._proc
        if target is None or target.stdout is None:
            return
        try:
            for line in target.stdout:
                text = line.strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and "id" in msg and msg["id"] is not None:
                    req_id = msg["id"]
                    with self._pending_lock:
                        q = self._pending.pop(req_id, None)
                    if q is not None:
                        q.put(msg)
        except (OSError, ValueError):
            pass
        finally:
            with self._pending_lock:
                remaining = list(self._pending.values())
                self._pending.clear()
            for q in remaining:
                q.put({"error": {"code": -32000, "message": "MCP server closed stdout"}})

    def _send_json(self, payload: Mapping[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise MCPTransportError("MCP stdio server process is not running")
        try:
            line = (
                json.dumps(
                    payload,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
        except (TypeError, ValueError) as exc:
            raise MCPTransportError(
                f"Non-serializable MCP JSON-RPC request: {exc}"
            ) from exc
        with self._write_lock:
            try:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except OSError as exc:
                raise MCPTransportError(f"Failed to write to MCP stdin: {exc}") from exc

    def request(
        self,
        method: str,
        params: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        self.start()
        eff_timeout = (
            self._default_timeout
            if timeout is None
            else _require_positive_finite_float(timeout, "timeout")
        )
        wait_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._pending_lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = wait_q

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = dict(params)

        try:
            self._send_json(payload)
        except Exception:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise

        try:
            resp = wait_q.get(timeout=eff_timeout)
        except queue.Empty as exc:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            self._kill_process_group()
            raise MCPTransportError(
                f"MCP JSON-RPC request {method!r} timed out after {eff_timeout}s"
            ) from exc

        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            if isinstance(err, Mapping):
                raise MCPTransportError(
                    f"MCP error ({err.get('code')}): {err.get('message', err)}"
                )
            raise MCPTransportError(f"MCP error: {err}")
        result = resp.get("result")
        return result if isinstance(result, dict) else {"result": result}

    def notify(self, method: str, params: Optional[Mapping[str, Any]] = None) -> None:
        self.start()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = dict(params)
        self._send_json(payload)

    def initialize(self, timeout: Optional[float] = None) -> dict[str, Any]:
        if self._initialized and self._proc is not None and self._proc.poll() is None:
            return {"already_initialized": True}
        res = self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "chimera", "version": "1.0.0"},
            },
            timeout=timeout,
        )
        self.notify("notifications/initialized", {})
        self._initialized = True
        return res

    def list_tools(self, timeout: Optional[float] = None) -> list[ToolSpec]:
        if not self._initialized or self._proc is None or self._proc.poll() is not None:
            self.initialize(timeout=timeout)
        tools: list[ToolSpec] = []
        cursor: Optional[str] = None
        while True:
            params: dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor
            res = self.request("tools/list", params, timeout=timeout)
            batch = res.get("tools", [])
            if isinstance(batch, list):
                for item in batch:
                    if isinstance(item, Mapping):
                        spec_dict = dict(item)
                        spec_dict.setdefault("source", "rea_mcp")
                        spec_dict.setdefault("transport", "mcp")
                        tools.append(ToolSpec.from_dict(spec_dict))
            next_cursor = res.get("nextCursor")
            if not next_cursor or not isinstance(next_cursor, str):
                break
            cursor = next_cursor
        return tools

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        if not self._initialized or self._proc is None or self._proc.poll() is not None:
            self.initialize(timeout=timeout)
        return self.request(
            "tools/call",
            {"name": name, "arguments": dict(arguments)},
            timeout=timeout,
        )

    def _kill_process_group(self) -> None:
        proc = self._proc
        pgid = self._pgid
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
            for t in (self._stdout_thread, self._stderr_thread):
                if t is not None and t.is_alive() and t is not threading.current_thread():
                    t.join(timeout=1.0)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self._proc = None
        self._pgid = None
        self._stdout_thread = None
        self._stderr_thread = None
        self._initialized = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._initialized = False
        proc = self._proc
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._kill_process_group()
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            for t in (self._stdout_thread, self._stderr_thread):
                if t is not None and t.is_alive():
                    t.join(timeout=1.5)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self._proc = None


class InProcessTransport:
    """In-process Python callable MCP transport routed through ProcessIsolatedToolRunner."""

    def __init__(
        self,
        handlers: Optional[Mapping[str, Callable[..., Any]]] = None,
        *,
        runner: Optional[ProcessIsolatedToolRunner] = None,
    ) -> None:
        self._handlers: dict[str, Callable[..., Any]] = dict(handlers or {})
        self._runner = runner

    def register_handler(self, name: str, handler: Callable[..., Any]) -> None:
        if not callable(handler):
            raise ValueError("handler must be callable")
        self._handlers[name] = handler

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        spec: Optional[ToolSpec] = None,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        result, _, _ = self._call_tool_raw(
            name, arguments, spec=spec, timeout=timeout
        )
        return result

    def _call_tool_raw(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        spec: Optional[ToolSpec] = None,
        timeout: Optional[float] = None,
    ) -> tuple[ToolResult, Optional[bytes], Optional[bytes]]:
        handler = self._handlers.get(name) or (spec.handler if spec is not None else None)
        if not callable(handler):
            raise MCPTransportError(f"No in-process handler registered for tool {name!r}")
        if timeout is not None:
            _require_positive_finite_float(timeout, "timeout")
        if self._runner is not None:
            res, raw_out, raw_err = self._runner._execute_callable_raw(
                handler, dict(arguments), timeout=timeout, tool_name=name
            )
            return res, raw_out, raw_err
        raw_ret = handler(dict(arguments))
        try:
            raw_str = (
                json.dumps(raw_ret, ensure_ascii=False, allow_nan=False)
                if not isinstance(raw_ret, str)
                else raw_ret
            )
        except (TypeError, ValueError) as exc:
            raise MCPTransportError(
                f"InProcess tool {name!r} returned non-JSON-serializable value: {exc}"
            ) from exc
        display, ev_id, truncated = truncate_tool_output(raw_str)
        return (
            ToolResult(
                tool_name=name,
                success=True,
                stdout=display,
                exit_code=0,
                truncated=truncated,
                byte_length=len(raw_str.encode("utf-8")),
                evidence_id=ev_id,
                provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
                structured_data=raw_ret,
            ),
            None,
            None,
        )


class StdioTransport:
    """Stdio MCP transport wrapping a persistent StdioMCPClient."""

    def __init__(self, client: Optional[StdioMCPClient] = None) -> None:
        self._owns_client = client is None
        self._client = client if client is not None else StdioMCPClient()

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        spec: Optional[ToolSpec] = None,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        res = self._client.call_tool(name, arguments, timeout=timeout)
        is_err = bool(res.get("isError") is True)
        try:
            serialized = json.dumps(res, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise MCPTransportError(
                f"Non-serializable stdio MCP response: {exc}"
            ) from exc
        display, ev_id, truncated = truncate_tool_output(serialized)
        return ToolResult(
            tool_name=name,
            success=not is_err,
            stdout=display,
            exit_code=1 if is_err else 0,
            truncated=truncated,
            byte_length=len(serialized.encode("utf-8")),
            evidence_id=ev_id,
            provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
            structured_data=res,
            error=(str(res) if is_err else None),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class StreamableHTTPTransport:
    """Stdlib urllib Streamable HTTP JSON-RPC 2.0 MCP transport."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        timeout: float = 30.0,
    ) -> None:
        if not isinstance(endpoint_url, str) or not endpoint_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                f"endpoint_url must start with http:// or https://, got {endpoint_url!r}"
            )
        self.endpoint_url = endpoint_url
        self._headers = dict(headers or {})
        self._timeout = _require_positive_finite_float(timeout, "timeout")
        self._session_id: Optional[str] = None
        self._req_id = 0

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        spec: Optional[ToolSpec] = None,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        eff_timeout = (
            self._timeout
            if timeout is None
            else _require_positive_finite_float(timeout, "timeout")
        )
        self._req_id += 1
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": dict(arguments)},
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

        req_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self._headers,
        }
        if self._session_id:
            req_headers["Mcp-Session-Id"] = self._session_id

        req = urllib.request.Request(
            self.endpoint_url, data=payload, headers=req_headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                body_bytes = resp.read()
        except urllib.error.URLError as exc:
            raise MCPTransportError(f"HTTP MCP transport failed: {exc}") from exc

        body_text = body_bytes.decode("utf-8", errors="replace").strip()
        parsed: dict[str, Any]
        try:
            if body_text.startswith("data:") or "\ndata:" in body_text:
                data_lines = [
                    ln[5:].strip()
                    for ln in body_text.splitlines()
                    if ln.startswith("data:")
                    and ln[5:].strip()
                    and ln[5:].strip() != "[DONE]"
                ]
                parsed = json.loads(data_lines[-1]) if data_lines else {}
            else:
                parsed = json.loads(body_text) if body_text else {}
        except json.JSONDecodeError as exc:
            raise MCPTransportError(
                f"Invalid JSON from HTTP MCP endpoint: {exc}"
            ) from exc

        if isinstance(parsed, dict) and parsed.get("error"):
            raise MCPTransportError(f"HTTP MCP error: {parsed['error']}")
        result_obj = parsed.get("result", parsed) if isinstance(parsed, dict) else parsed
        is_err = isinstance(result_obj, Mapping) and result_obj.get("isError") is True
        try:
            serialized = json.dumps(result_obj, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise MCPTransportError(
                f"Non-serializable HTTP MCP response: {exc}"
            ) from exc
        display, ev_id, truncated = truncate_tool_output(serialized)
        return ToolResult(
            tool_name=name,
            success=not is_err,
            stdout=display,
            exit_code=1 if is_err else 0,
            truncated=truncated,
            byte_length=len(serialized.encode("utf-8")),
            evidence_id=ev_id,
            provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
            structured_data=result_obj,
            error=(serialized if is_err else None),
        )


class MCPRouter:
    """Unified tool/MCP router enforcing canonicalization, JSON Schema, and Gate G2."""

    def __init__(
        self,
        runner: Optional[ProcessIsolatedToolRunner] = None,
        gate_controller: Optional[QualityGateController] = None,
        evidence_store: Optional[EvidenceStore] = None,
    ) -> None:
        self.runner = runner if runner is not None else ProcessIsolatedToolRunner(
            evidence_store=evidence_store, gate_controller=gate_controller
        )
        self.gate_controller = (
            gate_controller if gate_controller is not None else QualityGateController()
        )
        self.evidence_store = evidence_store
        self._specs: dict[str, ToolSpec] = {}
        self._transports: dict[str, Any] = {}
        self._inprocess = InProcessTransport(runner=self.runner)

    def register_tool(self, spec: ToolSpec, transport: Optional[Any] = None) -> None:
        if not isinstance(spec, ToolSpec):
            raise ValueError(f"spec must be ToolSpec, got {type(spec).__name__}")
        self._specs[spec.name] = spec
        if transport is not None:
            self._transports[spec.name] = transport
        elif spec.transport == "inprocess" and callable(spec.handler):
            self._inprocess.register_handler(spec.name, spec.handler)
            self._transports[spec.name] = self._inprocess

    def register_rea_schemas(
        self,
        schema_dir: Optional[Union[str, os.PathLike[str]]] = None,
        transport: Optional[Any] = None,
    ) -> int:
        specs = load_rea_mcp_schemas(schema_dir)
        for spec in specs.values():
            self.register_tool(spec, transport=transport)
        return len(specs)

    def get_tool(self, name: str) -> Optional[ToolSpec]:
        return self._specs.get(name)

    def list_tools(self) -> list[ToolSpec]:
        return [self._specs[k] for k in sorted(self._specs)]

    def dispatch(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        spec = self._specs.get(tool_name)
        if spec is None:
            verdict = self.gate_controller.evaluate_g2(
                tool_name=tool_name, tool_registered=False
            )
            raise GateRejectedError("; ".join(verdict.reasons))

        canon_args, resolved_map = canonicalize_rea_arguments(tool_name, arguments)
        primary_path: Optional[str] = None
        for cand in _PRIMARY_HOST_PATH_CANDIDATES:
            if cand in resolved_map:
                primary_path = resolved_map[cand]
                break
        if primary_path is None and resolved_map:
            primary_path = next(iter(resolved_map.values()))

        valid, errs = validate_json_schema(canon_args, spec.parameters)
        verdict = self.gate_controller.evaluate_g2(
            tool_name=spec.name,
            arguments=canon_args,
            tool_spec=spec,
            tool_registered=True,
            schema_valid=valid,
            schema_errors=errs,
            rea_target_path=primary_path,
        )
        if not verdict.passed:
            raise GateRejectedError("; ".join(verdict.reasons))

        transport = self._transports.get(spec.name)
        if transport is None:
            if spec.transport == "inprocess":
                transport = self._inprocess
            else:
                raise MCPTransportError(
                    f"No transport bound for tool {spec.name!r} (transport={spec.transport!r})"
                )

        eff_timeout = (
            spec.timeout_sec
            if timeout is None
            else _require_positive_finite_float(timeout, "timeout")
        )
        raw_out_bytes: Optional[bytes] = None
        raw_err_bytes: Optional[bytes] = None
        if (
            isinstance(transport, InProcessTransport)
            and type(transport).call_tool is InProcessTransport.call_tool
            and self.evidence_store is not None
            and transport._runner is not None
            and transport._runner.evidence_store is not self.evidence_store
        ):
            result, raw_out_bytes, raw_err_bytes = transport._call_tool_raw(
                spec.name, canon_args, spec=spec, timeout=eff_timeout
            )
        else:
            result = transport.call_tool(
                spec.name, canon_args, spec=spec, timeout=eff_timeout
            )
        if self.evidence_store is not None:
            if result.evidence_id is None:
                if raw_out_bytes or raw_err_bytes:
                    payload_bytes = raw_out_bytes if raw_out_bytes else (raw_err_bytes or b"")
                    rec = self.evidence_store.record_evidence(
                        payload_bytes,
                        authority="external-service",
                        confidence="observed",
                        operation=spec.name,
                    )
                    result.evidence_id = rec.evidence_id
                elif result.stdout or result.stderr:
                    payload_str = result.stdout if result.stdout else result.stderr
                    rec = self.evidence_store.record_evidence(
                        payload_str,
                        authority="external-service",
                        confidence="observed",
                        operation=spec.name,
                    )
                    result.evidence_id = rec.evidence_id
            elif self.evidence_store.get_evidence(result.evidence_id) is None:
                if raw_out_bytes is not None or raw_err_bytes is not None:
                    payload_bytes = (
                        raw_out_bytes
                        if raw_out_bytes
                        else (raw_err_bytes if raw_err_bytes else b"")
                    )
                    expected_ev_id = (
                        f"ev_{hashlib.sha256(payload_bytes).hexdigest()}"
                    )
                    target_ev_id = (
                        result.evidence_id
                        if expected_ev_id == result.evidence_id
                        else None
                    )
                    rec = self.evidence_store.record_evidence(
                        payload_bytes,
                        authority="external-service",
                        confidence="observed",
                        evidence_id=target_ev_id,
                        operation=spec.name,
                    )
                    result.evidence_id = rec.evidence_id
                else:
                    full_payload: Optional[str] = None
                    if not result.truncated:
                        full_payload = result.stdout if result.stdout else result.stderr
                    elif isinstance(result.structured_data, str):
                        full_payload = result.structured_data
                    elif result.structured_data is not None:
                        try:
                            full_payload = json.dumps(
                                result.structured_data,
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                        except (TypeError, ValueError):
                            full_payload = (
                                result.stdout if result.stdout else result.stderr
                            )
                    else:
                        full_payload = result.stdout if result.stdout else result.stderr
                    if full_payload is not None:
                        expected_ev_id = (
                            f"ev_{hashlib.sha256(full_payload.encode('utf-8')).hexdigest()}"
                        )
                        if expected_ev_id != result.evidence_id:
                            full_payload = (
                                result.stdout if result.stdout else result.stderr
                            )
                            target_ev_id = None
                        else:
                            target_ev_id = result.evidence_id
                        rec = self.evidence_store.record_evidence(
                            full_payload,
                            authority="external-service",
                            confidence="observed",
                            evidence_id=target_ev_id,
                            operation=spec.name,
                        )
                        result.evidence_id = rec.evidence_id
        return result


class REAToolBridge:
    """Dual CLI/MCP bridge over all 255 REA schemas with EvidenceStore + ObligationLedger integration (F18)."""

    def __init__(
        self,
        runner: ProcessIsolatedToolRunner,
        evidence_store: EvidenceStore,
        schema_dir: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        obligation_ledger: Optional[ObligationLedger] = None,
        gate_controller: Optional[QualityGateController] = None,
        mcp_client: Optional[StdioMCPClient] = None,
        rea_bin: Optional[str] = None,
        mcp_command: Optional[Sequence[str]] = None,
    ) -> None:
        self.runner = runner
        self.evidence_store = evidence_store
        self.schema_dir = Path(
            resolve_default_rea_mcp_dir() if schema_dir is None else schema_dir
        )
        self.obligation_ledger = obligation_ledger
        self.gate_controller = (
            gate_controller if gate_controller is not None else QualityGateController()
        )
        self._external_mcp_client = mcp_client
        self._owned_mcp_client: Optional[StdioMCPClient] = None
        self._rea_bin = (
            rea_bin.strip()
            if isinstance(rea_bin, str) and rea_bin.strip()
            else resolve_rea_bin()
        )
        self._mcp_command = (
            tuple(mcp_command)
            if mcp_command is not None
            else resolve_rea_mcp_command(self._rea_bin)
        )
        self.schemas: dict[str, ToolSpec] = load_rea_mcp_schemas(self.schema_dir)
        self.schemas_available: bool = bool(self.schemas)

    def __enter__(self) -> "REAToolBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owned_mcp_client is not None:
            self._owned_mcp_client.close()
            self._owned_mcp_client = None

    def _get_mcp_client(self) -> StdioMCPClient:
        if self._external_mcp_client is not None:
            return self._external_mcp_client
        if self._owned_mcp_client is None:
            self._owned_mcp_client = StdioMCPClient(command=self._mcp_command)
        return self._owned_mcp_client

    def list_tools(self) -> list[ToolSpec]:
        return [self.schemas[k] for k in sorted(self.schemas)]

    def get_tool(self, operation: str) -> Optional[ToolSpec]:
        if not isinstance(operation, str) or not operation.strip():
            return None
        op_snake = operation.strip().replace("-", "_")
        return self.schemas.get(op_snake)

    @staticmethod
    def _cli_args_from_mapping(
        op_kebab: str, target_path: Optional[str], args_dict: Mapping[str, Any]
    ) -> list[str]:
        cmd: list[str] = [op_kebab]
        consumed_keys: set[str] = set()
        if target_path is not None:
            cmd.append(target_path)
            for k in ("path", "input_path"):
                if k in args_dict:
                    consumed_keys.add(k)
        for key, val in args_dict.items():
            if key in consumed_keys or val is None:
                continue
            flag = "--" + key.replace("_", "-")
            if isinstance(val, bool):
                if val:
                    cmd.append(flag)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    cmd.extend([flag, str(item)])
            elif isinstance(val, Mapping):
                cmd.extend([flag, json.dumps(val, separators=(",", ":"))])
            else:
                cmd.extend([flag, str(val)])
        cmd.append("--json")
        return cmd

    def invoke(
        self,
        operation: str,
        arguments: Mapping[str, Any],
        *,
        transport: Literal["cli", "mcp", "auto"] = "auto",
        obligation_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        if transport not in ("cli", "mcp", "auto"):
            raise REABridgeError(
                f"Invalid transport {transport!r}; expected 'cli', 'mcp', or 'auto'"
            )
        if not isinstance(operation, str) or not operation.strip():
            raise REABridgeError("operation must be a non-empty string")
        if not isinstance(arguments, Mapping):
            raise REABridgeError(
                f"arguments must be a mapping, got {type(arguments).__name__}"
            )
        if timeout is not None:
            _require_positive_finite_float(timeout, "timeout")

        op_snake = operation.strip().replace("-", "_")
        op_kebab = op_snake.replace("_", "-")
        spec = self.schemas.get(op_snake)
        if spec is None:
            if op_kebab in STANDALONE_REA_STATIC_TOOLS:
                spec = ToolSpec(
                    name=op_snake,
                    description=f"Standalone REA static tool {op_kebab}",
                    parameters={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "input_path": {"type": "string"},
                        },
                        "additionalProperties": True,
                    },
                    source="rea_cli",
                    transport="cli",
                    timeout_sec=60.0,
                )
            else:
                raise REABridgeError(
                    f"Unknown REA operation: {operation!r} (no schema loaded from {self.schema_dir})"
                )

        if obligation_id is not None:
            if not isinstance(obligation_id, str) or not OBLIGATION_ID_RE.match(
                obligation_id
            ):
                raise REABridgeError(
                    f"Malformed obligation_id {obligation_id!r}; expected ^obl_[a-f0-9]{{8,64}}$"
                )
            if self.obligation_ledger is None:
                raise REABridgeError(
                    "ObligationLedger must be configured when obligation_id is specified"
                )
            if self.obligation_ledger.get_obligation(obligation_id) is None:
                raise REABridgeError(
                    f"Obligation {obligation_id!r} is not registered in ObligationLedger"
                )

        # Inspect raw symlink status before canonicalization
        raw_target_candidate: Optional[str] = None
        for key in _PRIMARY_HOST_PATH_CANDIDATES:
            val = arguments.get(key)
            if isinstance(val, str):
                raw_target_candidate = val
                break

        was_symlink = (
            is_symlink_path(raw_target_candidate)
            if raw_target_candidate is not None
            else False
        )

        # Canonicalize allowlisted host string fields (existence enforced on path fields)
        must_exist_set = {
            k
            for k in _PRIMARY_HOST_PATH_CANDIDATES
            if k in arguments and isinstance(arguments.get(k), str)
        }
        canon_args, resolved_map = canonicalize_rea_arguments(
            op_snake, arguments, must_exist_fields=must_exist_set
        )

        primary_host_path: Optional[str] = None
        for cand in _PRIMARY_HOST_PATH_CANDIDATES:
            if cand in resolved_map:
                primary_host_path = resolved_map[cand]
                break
        if primary_host_path is None and resolved_map:
            primary_host_path = next(iter(resolved_map.values()))

        if primary_host_path is not None:
            primary_host_path, path_verdict = resolve_and_check_rea_path(
                primary_host_path,
                gate_controller=self.gate_controller,
                must_exist=True,
            )
        else:
            path_verdict = None

        if transport == "auto":
            chosen_transport = (
                "cli" if op_kebab in STANDALONE_REA_STATIC_TOOLS else "mcp"
            )
        else:
            chosen_transport = transport

        # Transport-aware argument mapping & pre-flight JSON schema check
        schema_args = copy.deepcopy(canon_args)
        if op_snake == "analyze_javascript_application":
            if "path" in schema_args and "input_path" not in schema_args:
                schema_args["input_path"] = schema_args.pop("path")
        elif op_snake == "inspect_artifact":
            # inspect_artifact MCP schema takes no `path` (additionalProperties: false)
            schema_args.pop("path", None)

        schema_valid, schema_errors = validate_json_schema(schema_args, spec.parameters)
        g2_verdict = self.gate_controller.evaluate_g2(
            tool_name=spec.name,
            arguments=schema_args,
            tool_spec=spec,
            tool_registered=True,
            schema_valid=schema_valid,
            schema_errors=schema_errors,
            rea_target_path=primary_host_path,
        )
        if not g2_verdict.passed:
            raise GateRejectedError("; ".join(g2_verdict.reasons))

        raw_stdout_str = ""
        stderr_text = ""
        envelope_obj: dict[str, Any]

        eff_timeout = (
            spec.timeout_sec
            if timeout is None
            else _require_positive_finite_float(timeout, "timeout")
        )
        if chosen_transport == "cli":
            rea_exe = shutil.which(self._rea_bin) or self._rea_bin
            cli_tail = self._cli_args_from_mapping(
                op_kebab, primary_host_path, schema_args
            )
            res, raw_out, raw_err = self.runner._execute_command_raw(
                [rea_exe, *cli_tail],
                timeout=eff_timeout,
                shell=False,
                tool_name=f"rea:{op_kebab}",
                record_evidence=False,
            )
            stderr_text = raw_err.decode("utf-8", errors="replace")
            raw_stdout_str = raw_out.decode("utf-8", errors="replace")
            if res.timed_out:
                raise REABridgeError(
                    f"REA CLI {op_kebab} timed out: {res.error or 'timeout'}"
                )
            parsed_cli: Optional[dict[str, Any]] = None
            if raw_stdout_str.strip():
                try:
                    candidate = json.loads(raw_stdout_str)
                    if isinstance(candidate, dict):
                        parsed_cli = candidate
                except json.JSONDecodeError:
                    parsed_cli = None
            if res.exit_code != 0:
                detail = (
                    parsed_cli.get("message")
                    if parsed_cli and parsed_cli.get("message")
                    else (stderr_text.strip() or raw_stdout_str.strip() or f"rc={res.exit_code}")
                )
                raise REABridgeError(f"REA CLI {op_kebab} failed (rc={res.exit_code}): {detail}")
            if parsed_cli is None:
                raise REABridgeError(
                    f"REA CLI {op_kebab} returned non-JSON stdout: {raw_stdout_str[:240]!r}"
                )
            envelope_obj = parsed_cli
        else:
            client = self._get_mcp_client()
            try:
                if op_snake == "inspect_artifact" and primary_host_path is not None:
                    if os.path.isdir(primary_host_path):
                        open_res = client.call_tool(
                            "open_bundle_resources",
                            {"path": primary_host_path},
                            timeout=eff_timeout,
                        )
                    else:
                        open_res = client.call_tool(
                            "open_binary",
                            {"path": primary_host_path},
                            timeout=eff_timeout,
                        )
                    if open_res.get("isError") is True:
                        raise REABridgeError(
                            f"MCP pre-open failed for inspect_artifact: {open_res}"
                        )
                mcp_res = client.call_tool(op_snake, schema_args, timeout=eff_timeout)
            except MCPTransportError as exc:
                raise REABridgeError(f"REA MCP {op_snake} failed: {exc}") from exc

            if mcp_res.get("isError") is True:
                raise REABridgeError(f"REA MCP {op_snake} returned error: {mcp_res}")
            envelope_obj = mcp_res
            try:
                raw_stdout_str = json.dumps(
                    mcp_res, ensure_ascii=False, allow_nan=False
                )
            except (TypeError, ValueError) as exc:
                raise REABridgeError(
                    f"REA MCP {op_snake} returned non-JSON-serializable payload: {exc}"
                ) from exc
            stderr_text = "\n".join(client.stderr_lines[-20:])

        env_valid, env_errs = validate_rea_evidence_envelope(envelope_obj)
        if not env_valid:
            raise REABridgeError(
                f"REA response failed envelope validation: {'; '.join(env_errs)}"
            )

        rea_bundle = (
            envelope_obj["structuredContent"]
            if isinstance(envelope_obj.get("structuredContent"), dict)
            else envelope_obj
        )
        authority = str(rea_bundle.get("authority") or "shipped-artifact")
        confidence = str(rea_bundle.get("confidence") or "observed")
        rea_ev_id = rea_bundle.get("evidence_id")
        if not isinstance(rea_ev_id, str):
            rea_ev_id, _ = mint_evidence_id(raw_stdout_str)

        rec = self.evidence_store.record_evidence(
            rea_bundle,
            authority=authority,
            confidence=confidence,
            evidence_id=rea_ev_id,
            subject_path=primary_host_path,
            operation=op_snake,
            metadata={
                "transport": chosen_transport,
                "was_symlink": was_symlink,
                "stderr_preview": stderr_text[:512],
            },
        )

        obl_status: Optional[str] = None
        gate_g3_dict: Optional[dict[str, Any]] = None
        if obligation_id is not None and self.obligation_ledger is not None:
            self.obligation_ledger.attach_evidence(obligation_id, [rec.evidence_id])
            obl_rec, _, g3_verdict = self.obligation_ledger.verify_reconstruction(
                obligation_id
            )
            obl_status = str(obl_rec.get("status"))
            gate_g3_dict = g3_verdict.to_dict()
            if obl_status != "VERIFIED" or not g3_verdict.passed:
                raise REABridgeError(
                    f"Obligation {obligation_id!r} failed verification (status={obl_status}): "
                    f"{'; '.join(g3_verdict.reasons)}"
                )

        display_stdout, _, truncated = truncate_tool_output(
            raw_stdout_str, evidence_id=rec.evidence_id
        )
        subject_sha256 = rec.metadata.get("subject_sha256")
        structured_payload = {
            "operation": op_kebab,
            "mcp_operation": op_snake,
            "transport_used": chosen_transport,
            "was_symlink": was_symlink,
            "resolved_path": primary_host_path,
            "resolved_paths": resolved_map,
            "subject_sha256": subject_sha256,
            "evidence_id": rec.evidence_id,
            "authority": rec.authority,
            "confidence": rec.confidence,
            "provenance": ProvenanceLevel.UNTRUSTED_TAINTED.value,
            "rea_bundle": rea_bundle,
            "obligation_id": obligation_id,
            "obligation_status": obl_status,
            "gate_g2": g2_verdict.to_dict(),
            "gate_g3": gate_g3_dict,
            "path_gate": path_verdict.to_dict() if path_verdict is not None else None,
        }
        return ToolResult(
            tool_name=f"rea:{op_kebab}",
            success=True,
            stdout=display_stdout,
            stderr=stderr_text,
            exit_code=0,
            timed_out=False,
            killed_pgid=None,
            retryable=False,
            truncated=truncated,
            byte_length=len(raw_stdout_str.encode("utf-8")),
            evidence_id=rec.evidence_id,
            provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
            structured_data=structured_payload,
        )
