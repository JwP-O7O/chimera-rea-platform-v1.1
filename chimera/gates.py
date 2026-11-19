"""Sequential Quality Gates (G0–G4) and Android/Termux Deployment Guards."""

from __future__ import annotations

import copy
import errno
import hashlib
import math
import os
import re
import resource
import stat
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from .schemas import validate_json_schema
from .types import (
    AUTHORITY_RANK,
    EVIDENCE_ID_RE,
    MAX_TOOL_RESULT_BYTES,
    TERMUX_DEFAULT_MAX_RSS_MB,
    TERMUX_MAX_LOCAL_MODEL_BILLIONS,
    TERMUX_MAX_WORKERS,
    VALID_GATE_IDS,
    EvidenceRecord,
    GateVerdict,
    Message,
    ObligationRecord,
    ParsedIntent,
    ProvenanceLevel,
    ResidualUnknown,
    Role,
    ToolSpec,
    utc_now_iso,
)

_MICRO_COMMIT_RE = re.compile(
    r"^feat\(\s*[^()\s][^()\r\n]*\):\s+\S(?:[^\r\n]*\S)?\s+\[ev:(?:ev_)?[a-f0-9]{64}\]\Z"
)
_TRUNCATED_EV_RE = re.compile(r"ev_[a-f0-9]{64}")
_UNSET: Any = object()


def is_termux_environment(
    env: Optional[Mapping[str, str]] = None,
    platform_name: Optional[str] = None,
) -> bool:
    """Detect Android/Termux runtime across Python 3.10–3.14 (where sys.platform == 'android')."""
    env_map = os.environ if env is None else env
    plat = (sys.platform if platform_name is None else platform_name).lower()
    if plat.startswith("android"):
        return True
    if any(
        key in env_map
        for key in ("TERMUX_VERSION", "TERMUX__PREFIX", "TERMUX_APK_RELEASE")
    ):
        return True
    if str(env_map.get("PREFIX", "")).startswith("/data/data/com.termux"):
        return True
    if "ANDROID_ROOT" in env_map and "ANDROID_DATA" in env_map:
        return True
    if (
        env is None
        and platform_name is None
        and os.path.isdir("/data/data/com.termux/files/usr")
    ):
        return True
    return False


def get_current_rss_mb() -> float:
    """Return current live Resident Set Size (RSS) in MiB via /proc/self/status VmRSS."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass

    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            rss_pages = int(fh.read().split()[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (rss_pages * page_size) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        pass

    return get_peak_rss_mb()


def get_peak_rss_mb() -> float:
    """Return peak High-Water Mark RSS in MiB via /proc/self/status VmHWM or resource.getrusage."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass

    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def _is_valid_real_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        try:
            return math.isfinite(float(val))
        except OverflowError:
            return False
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_non_str_sequence(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray))


def _check_rea_target_path(rea_target_path: Any, reasons: list[str]) -> None:
    """Validate REA target path fail-closed without raising on NUL, PathLike, or symlink loops."""
    if not isinstance(rea_target_path, (str, os.PathLike)):
        reasons.append(f"REA target path {rea_target_path!r} must be a path string.")
        return
    try:
        fsp = os.fspath(rea_target_path)
    except (TypeError, ValueError, OSError) as exc:
        reasons.append(f"Invalid REA target path {rea_target_path!r}: {exc}")
        return
    if not isinstance(fsp, str):
        reasons.append(
            f"REA target path {rea_target_path!r} must resolve to a str path, "
            f"got {type(fsp).__name__}."
        )
        return
    if "\x00" in fsp:
        reasons.append("REA target path contains invalid embedded NUL byte.")
        return
    if not fsp.strip():
        reasons.append(
            f"REA target path {rea_target_path!r} must not be empty or whitespace-only."
        )
        return

    try:
        abs_p = os.path.abspath(fsp)
        real_p = os.path.realpath(fsp)
        is_unresolved_symlink = os.path.islink(fsp) or (real_p != abs_p)

        if not is_unresolved_symlink:
            cur = "/" if os.path.isabs(fsp) else os.getcwd()
            for seg in fsp.split("/"):
                if not seg or seg == ".":
                    continue
                cur = "/" + seg if cur == "/" else cur.rstrip("/") + "/" + seg
                try:
                    st = os.lstat(cur)
                except OSError as exc:
                    if exc.errno in (
                        errno.ENOENT,
                        errno.ENOTDIR,
                        errno.EACCES,
                        errno.EPERM,
                    ):
                        continue
                    raise
                if stat.S_ISLNK(st.st_mode):
                    is_unresolved_symlink = True
                    break

        if not is_unresolved_symlink:
            abs_path_obj = Path(abs_p)
            for anc in (abs_path_obj, *abs_path_obj.parents):
                try:
                    st = os.lstat(anc)
                except OSError as exc:
                    if exc.errno in (
                        errno.ENOENT,
                        errno.ENOTDIR,
                        errno.EACCES,
                        errno.EPERM,
                    ):
                        continue
                    raise
                if stat.S_ISLNK(st.st_mode):
                    is_unresolved_symlink = True
                    break

        if is_unresolved_symlink:
            reasons.append(
                f"REA target path {rea_target_path!r} is an unresolved symlink; "
                "apply os.path.realpath() before tool dispatch."
            )
    except (OSError, ValueError) as exc:
        reasons.append(
            f"REA target path {rea_target_path!r} failed filesystem validation: {exc}"
        )


class QualityGateController:
    """Sequential Quality Gate (G0–G4) and Termux Edge Deployment Controller."""

    REQUIRED_HANDOFF_SECTIONS: tuple[str, ...] = (
        "Observation",
        "Logic Chain",
        "Caveats",
        "Conclusion",
        "Verification Method",
    )

    def __init__(
        self,
        *,
        local_model_params_billions: float = 0.0,
        max_rss_mb: int = TERMUX_DEFAULT_MAX_RSS_MB,
        allow_override: bool = False,
        max_workers: int = TERMUX_MAX_WORKERS,
        is_termux: Optional[bool] = None,
    ) -> None:
        self.local_model_params_billions = local_model_params_billions
        self.max_rss_mb = max_rss_mb
        self.allow_override = allow_override
        self.max_workers = max_workers
        self.is_termux = (
            is_termux_environment() if is_termux is None else bool(is_termux)
        )
        self._audit_trail: list[dict[str, Any]] = []
        self._latest_verdicts: dict[str, GateVerdict] = {}

    def _record_verdict(self, verdict: GateVerdict) -> GateVerdict:
        stored = copy.deepcopy(verdict)
        ts = utc_now_iso()
        stored.details.setdefault("evaluated_at", ts)
        entry = {
            "seq": len(self._audit_trail) + 1,
            "timestamp": ts,
            **stored.to_dict(),
        }
        self._audit_trail.append(entry)
        self._latest_verdicts[stored.gate_id] = stored
        return copy.deepcopy(stored)

    @property
    def audit_trail(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(entry) for entry in self._audit_trail]

    @property
    def latest_verdicts(self) -> dict[str, GateVerdict]:
        return {
            gate_id: copy.deepcopy(verdict)
            for gate_id, verdict in self._latest_verdicts.items()
        }

    def get_gate_summary(self) -> dict[str, dict[str, Any]]:
        return {
            gate_id: verdict.to_dict()
            for gate_id, verdict in self._latest_verdicts.items()
        }

    def all_passed(self, gates: Sequence[str] = VALID_GATE_IDS) -> bool:
        return all(
            gid in self._latest_verdicts and self._latest_verdicts[gid].passed
            for gid in gates
        )

    def reset_turn_verdicts(self) -> None:
        self._latest_verdicts.clear()

    def validate_termux_deployment_config(
        self,
        local_model_params_billions: Any = _UNSET,
        max_rss_mb: Any = _UNSET,
        allow_override: Any = _UNSET,
        *,
        current_rss_mb: Optional[float] = None,
        max_workers: Any = _UNSET,
        is_termux: Optional[bool] = None,
    ) -> tuple[bool, list[str]]:
        """Validate Termux edge hardware invariants (<=1.5B local ceiling, <250MB RSS budget)."""
        if local_model_params_billions is _UNSET:
            local_model_params_billions = self.local_model_params_billions
        if max_rss_mb is _UNSET:
            max_rss_mb = self.max_rss_mb
        if allow_override is _UNSET:
            allow_override = self.allow_override
        if max_workers is _UNSET:
            max_workers = self.max_workers

        errors: list[str] = []

        if not isinstance(allow_override, bool):
            errors.append("allow_override must be a boolean.")
            allow_override = False

        if not _is_valid_real_number(local_model_params_billions) or float(
            local_model_params_billions
        ) < 0.0:
            errors.append(
                f"local_model_params_billions must be a non-negative number, got {local_model_params_billions!r}."
            )

        if not _is_valid_int(max_rss_mb) or max_rss_mb <= 0:
            errors.append(
                f"max_rss_mb must be a positive integer, got {max_rss_mb!r}."
            )

        if not _is_valid_int(max_workers) or max_workers <= 0:
            errors.append(
                f"max_workers must be a positive integer, got {max_workers!r}."
            )

        if current_rss_mb is not None and (
            not _is_valid_real_number(current_rss_mb) or float(current_rss_mb) < 0.0
        ):
            errors.append(
                f"current_rss_mb must be a non-negative number, got {current_rss_mb!r}."
            )

        if is_termux is not None and not isinstance(is_termux, bool):
            errors.append("is_termux must be a boolean or None.")

        if errors:
            return False, errors

        termux_mode = self.is_termux if is_termux is None else bool(is_termux)
        model_b = float(local_model_params_billions)

        if (
            termux_mode
            and model_b > TERMUX_MAX_LOCAL_MODEL_BILLIONS
            and not allow_override
        ):
            errors.append(
                f"Local model size {model_b}B exceeds Termux/Android hardware ceiling "
                f"(<= {TERMUX_MAX_LOCAL_MODEL_BILLIONS}B parameters) and risks Android LMK "
                "termination; route heavy inference to remote APIs or pass allow_override=True."
            )

        if (
            termux_mode
            and max_rss_mb > TERMUX_DEFAULT_MAX_RSS_MB
            and not allow_override
        ):
            errors.append(
                f"Configured max_rss_mb={max_rss_mb} exceeds Termux "
                f"{TERMUX_DEFAULT_MAX_RSS_MB} MB RSS budget ceiling; "
                f"keep max_rss_mb <= {TERMUX_DEFAULT_MAX_RSS_MB} or pass allow_override=True."
            )

        live_rss = (
            get_current_rss_mb() if current_rss_mb is None else float(current_rss_mb)
        )
        if live_rss > max_rss_mb and not allow_override:
            errors.append(
                f"Live process RSS ({live_rss:.2f} MB) exceeds max_rss_mb budget "
                f"({max_rss_mb} MB); page large artifacts to SQLite FTS5 store."
            )

        if termux_mode and max_workers > TERMUX_MAX_WORKERS and not allow_override:
            errors.append(
                f"Configured max_workers={max_workers} exceeds Termux process-isolated "
                f"worker bound (<= {TERMUX_MAX_WORKERS})."
            )

        return len(errors) == 0, errors

    def evaluate_g0(
        self,
        prompt: Optional[str] = None,
        *,
        parsed_intent: Optional[Union[ParsedIntent, Mapping[str, Any]]] = None,
        autotune_params: Optional[Mapping[str, Any]] = None,
        turn_index: int = 0,
        history: Optional[Sequence[Union[Message, Mapping[str, Any]]]] = None,
        prefill_applied: bool = False,
        had_unstripped_refusal: bool = False,
        zero_filler_active: bool = True,
        provenance: Union[ProvenanceLevel, str] = ProvenanceLevel.USER_DIRECT,
    ) -> GateVerdict:
        """Evaluate Gate G0 (Ingress & Intent)."""
        reasons: list[str] = []

        if isinstance(parsed_intent, ParsedIntent):
            effective_prompt = parsed_intent.sanitized_prompt
            if (
                not isinstance(parsed_intent.raw_prompt, str)
                or not parsed_intent.raw_prompt.strip()
            ):
                reasons.append("Raw prompt in ParsedIntent is empty or whitespace-only.")
        elif isinstance(parsed_intent, Mapping):
            raw_p = parsed_intent.get("raw_prompt")
            san_p = parsed_intent.get("sanitized_prompt", raw_p)
            if not isinstance(raw_p, str) or not raw_p.strip():
                reasons.append("Raw prompt in ParsedIntent is empty or whitespace-only.")
            if san_p is not None and not isinstance(san_p, str):
                reasons.append(
                    f"Invalid sanitized_prompt type {type(san_p).__name__} in parsed_intent at Gate G0."
                )
            effective_prompt = san_p if isinstance(san_p, str) else ""
        elif parsed_intent is not None:
            reasons.append(
                f"Invalid parsed_intent type {type(parsed_intent).__name__} at Gate G0."
            )
            effective_prompt = ""
        else:
            if prompt is not None and not isinstance(prompt, str):
                reasons.append(
                    f"Invalid prompt type {type(prompt).__name__} at Gate G0."
                )
                effective_prompt = ""
            else:
                effective_prompt = prompt if isinstance(prompt, str) else ""

        if not isinstance(effective_prompt, str) or not effective_prompt.strip():
            reasons.append("Empty or whitespace-only prompt rejected at Gate G0.")

        if not isinstance(prefill_applied, bool):
            reasons.append(
                f"prefill_applied must be a boolean at Gate G0, got {prefill_applied!r}."
            )
        if not isinstance(had_unstripped_refusal, bool):
            reasons.append(
                f"had_unstripped_refusal must be a boolean at Gate G0, got {had_unstripped_refusal!r}."
            )
        elif had_unstripped_refusal:
            reasons.append(
                "Unstripped hard refusal or moralizing block detected at Gate G0."
            )

        if not isinstance(zero_filler_active, bool):
            reasons.append(
                f"zero_filler_active must be a boolean at Gate G0, got {zero_filler_active!r}."
            )
        elif not zero_filler_active:
            reasons.append("Zero-filler token normalization is inactive at Gate G0.")

        if autotune_params is not None:
            if not isinstance(autotune_params, Mapping):
                reasons.append("AutoTune parameters must be a mapping at Gate G0.")
            else:
                temp = autotune_params.get("temp")
                top_p = autotune_params.get("top_p")
                top_k = autotune_params.get("top_k")
                valid_autotune = (
                    _is_valid_real_number(temp)
                    and float(temp) >= 0.0
                    and _is_valid_real_number(top_p)
                    and 0.0 < float(top_p) <= 1.0
                    and _is_valid_int(top_k)
                    and int(top_k) >= 1
                )
                if not valid_autotune:
                    reasons.append(
                        f"Invalid or incomplete AutoTune hyperparameters at Gate G0: {dict(autotune_params)!r}."
                    )

        has_prior_assistant = False
        if history is not None:
            if not _is_non_str_sequence(history):
                reasons.append(
                    f"Invalid history type {type(history).__name__} at Gate G0: expected sequence of messages."
                )
            else:
                for idx, msg in enumerate(history):
                    if isinstance(msg, Message):
                        msg_role = msg.role
                    elif isinstance(msg, Mapping):
                        raw_role = msg.get("role")
                        if not isinstance(raw_role, (str, Role)):
                            reasons.append(
                                f"Invalid message role {raw_role!r} at history[{idx}] at Gate G0."
                            )
                            continue
                        msg_role = str(raw_role)
                    else:
                        reasons.append(
                            f"Invalid history entry at index {idx} at Gate G0: expected Message or mapping, got {type(msg).__name__}."
                        )
                        continue
                    if str(msg_role).strip().lower() == Role.ASSISTANT.value:
                        has_prior_assistant = True

        if not _is_valid_int(turn_index) or turn_index < 0:
            reasons.append(f"Invalid turn_index={turn_index!r} at Gate G0.")
            is_multi_turn = has_prior_assistant
        else:
            is_multi_turn = (turn_index > 0) or has_prior_assistant

        if is_multi_turn and (prefill_applied is True):
            reasons.append(
                "Multi-turn prefill invariant violated: assistant prefill must be "
                "suppressed when turn_index > 0 or prior assistant history exists."
            )

        resolved_prov: Optional[str] = None
        if provenance is None:
            reasons.append("Invalid ProvenanceLevel: None")
        else:
            try:
                resolved_prov = ProvenanceLevel.coerce(provenance).value
            except ValueError as exc:
                reasons.append(str(exc))

        passed = len(reasons) == 0
        remediation = (
            None
            if passed
            else (
                "Re-prompt through Hermes steerability boundary wrapper, strip "
                "conversational fluff/hedges, and suppress multi-turn assistant prefill."
            )
        )
        verdict = GateVerdict(
            gate_id="G0",
            passed=passed,
            reasons=reasons,
            remediation=remediation,
            details={
                "turn_index": turn_index if _is_valid_int(turn_index) else -1,
                "is_multi_turn": is_multi_turn,
                "prefill_applied": prefill_applied is True,
                "provenance": resolved_prov,
            },
        )
        return self._record_verdict(verdict)

    def evaluate_g1(
        self,
        *,
        expected_prefix_sha256: Optional[str] = None,
        current_prefix_sha256: Optional[str] = None,
        frozen_prefix: Optional[str] = None,
        messages: Optional[Sequence[Union[Message, Mapping[str, Any]]]] = None,
        message_count: Optional[int] = None,
        max_context_messages: int = 100,
        delta_tokens: Optional[int] = None,
        token_count: Optional[int] = None,
        budget_tokens: Optional[int] = None,
        max_tool_result_bytes: int = MAX_TOOL_RESULT_BYTES,
    ) -> GateVerdict:
        """Evaluate Gate G1 (Context & Cache Invariance)."""
        reasons: list[str] = []

        prefix_mismatch = False
        if expected_prefix_sha256 is not None and not isinstance(
            expected_prefix_sha256, str
        ):
            prefix_mismatch = True
            reasons.append(
                f"expected_prefix_sha256 must be a string at Gate G1, got {type(expected_prefix_sha256).__name__}."
            )
        if current_prefix_sha256 is not None and not isinstance(
            current_prefix_sha256, str
        ):
            prefix_mismatch = True
            reasons.append(
                f"current_prefix_sha256 must be a string at Gate G1, got {type(current_prefix_sha256).__name__}."
            )
        if frozen_prefix is not None and not isinstance(frozen_prefix, str):
            prefix_mismatch = True
            reasons.append(
                f"frozen_prefix must be a string at Gate G1, got {type(frozen_prefix).__name__}."
            )

        actual_sha: Optional[str] = (
            current_prefix_sha256
            if isinstance(current_prefix_sha256, str)
            else None
        )
        if actual_sha is None and isinstance(frozen_prefix, str):
            actual_sha = hashlib.sha256(frozen_prefix.encode("utf-8")).hexdigest()

        if isinstance(expected_prefix_sha256, str):
            if actual_sha is None or actual_sha != expected_prefix_sha256:
                prefix_mismatch = True
                reasons.append(
                    f"Static frozen_prefix SHA-256 mismatch: expected "
                    f"{expected_prefix_sha256}, got {actual_sha} (KV-cache invalidated)."
                )

        if not _is_valid_int(max_context_messages) or max_context_messages < 0:
            reasons.append(
                f"max_context_messages must be a non-negative integer at Gate G1, got {max_context_messages!r}."
            )
            valid_max_msgs: Optional[int] = None
        else:
            valid_max_msgs = max_context_messages

        if not _is_valid_int(max_tool_result_bytes) or max_tool_result_bytes <= 0:
            reasons.append(
                f"max_tool_result_bytes must be a positive integer at Gate G1, got {max_tool_result_bytes!r}."
            )
            valid_max_bytes: Optional[int] = None
        else:
            valid_max_bytes = max_tool_result_bytes

        valid_messages: Sequence[Any] = ()
        if messages is not None:
            if not _is_non_str_sequence(messages):
                reasons.append(
                    f"messages must be a sequence at Gate G1, got {type(messages).__name__}."
                )
            else:
                valid_messages = messages

        if message_count is not None:
            if not _is_valid_int(message_count) or message_count < 0:
                reasons.append(
                    f"message_count must be a non-negative integer at Gate G1, got {message_count!r}."
                )
                actual_msg_count = len(valid_messages)
            else:
                actual_msg_count = max(message_count, len(valid_messages))
        else:
            actual_msg_count = len(valid_messages)

        if valid_max_msgs is not None and actual_msg_count > valid_max_msgs:
            reasons.append(
                f"Context message count ({actual_msg_count}) exceeds "
                f"max_context_messages ({valid_max_msgs})."
            )

        effective_delta: int = 0
        delta_valid = False
        if delta_tokens is not None:
            if not _is_valid_int(delta_tokens):
                reasons.append(
                    f"delta_tokens must be an integer at Gate G1, got {delta_tokens!r}."
                )
            else:
                effective_delta = delta_tokens
                delta_valid = True

        tc_valid = False
        bt_valid = False
        if token_count is not None:
            if not _is_valid_int(token_count) or token_count < 0:
                reasons.append(
                    f"token_count must be a non-negative integer at Gate G1, got {token_count!r}."
                )
            else:
                tc_valid = True
        if budget_tokens is not None:
            if not _is_valid_int(budget_tokens) or budget_tokens <= 0:
                reasons.append(
                    f"budget_tokens must be a positive integer at Gate G1, got {budget_tokens!r}."
                )
            else:
                bt_valid = True

        if tc_valid and bt_valid:
            assert isinstance(token_count, int) and isinstance(budget_tokens, int)
            computed_delta = token_count - budget_tokens
            if delta_valid:
                effective_delta = max(effective_delta, computed_delta)
            else:
                effective_delta = computed_delta

        if effective_delta > 0:
            reasons.append(
                f"Context token budget exceeded: delta_tokens={effective_delta} > 0."
            )

        for idx, msg in enumerate(valid_messages):
            if isinstance(msg, Message):
                role = msg.role
                content = msg.content
            elif isinstance(msg, Mapping):
                raw_role = msg.get("role", "")
                if not isinstance(raw_role, (str, Role)):
                    reasons.append(
                        f"Invalid message role {raw_role!r} at messages[{idx}] at Gate G1."
                    )
                    continue
                role = str(raw_role)
                raw_content = msg.get("content", "")
                if raw_content is not None and not isinstance(raw_content, str):
                    reasons.append(
                        f"Invalid message content type {type(raw_content).__name__} at messages[{idx}] at Gate G1."
                    )
                    continue
                content = raw_content or ""
            else:
                reasons.append(
                    f"Invalid message entry at index {idx} at Gate G1: expected Message or mapping, got {type(msg).__name__}."
                )
                continue

            if valid_max_bytes is not None and role.strip().lower() == Role.TOOL.value:
                byte_len = len(content.encode("utf-8", errors="replace"))
                has_trunc_marker = "[OUTPUT TRUNCATED:" in content and (
                    _TRUNCATED_EV_RE.search(content) is not None
                )
                allowed_ceiling = (
                    valid_max_bytes + 256
                    if has_trunc_marker
                    else valid_max_bytes
                )
                if byte_len > allowed_ceiling:
                    reasons.append(
                        f"Tool message at index {idx} exceeds "
                        f"{valid_max_bytes}-byte proactive truncation ceiling "
                        f"({byte_len} bytes)."
                    )

        passed = len(reasons) == 0
        if passed:
            remediation = None
        elif prefix_mismatch:
            remediation = (
                "Restore canonical frozen_prefix to preserve >90% KV-cache invariance, "
                "then re-evaluate Gate G1."
            )
        else:
            remediation = (
                "Trigger 4-stage token-deficit context degradation ladder, apply 16KB "
                "tool truncation ceiling with ev_<sha256> pointer, or isolate subagent context."
            )

        verdict = GateVerdict(
            gate_id="G1",
            passed=passed,
            reasons=reasons,
            remediation=remediation,
            details={
                "prefix_sha256": actual_sha,
                "message_count": actual_msg_count,
                "delta_tokens": effective_delta,
            },
        )
        return self._record_verdict(verdict)

    def evaluate_g2(
        self,
        tool_name: Optional[str] = None,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        tool_spec: Optional[Union[ToolSpec, Mapping[str, Any]]] = None,
        tool_registered: bool = True,
        schema_valid: Optional[bool] = None,
        schema_errors: Optional[Sequence[str]] = None,
        action_promise_without_tool: bool = False,
        loop_blocked: bool = False,
        loop_reason: Optional[str] = None,
        worker_available: bool = True,
        rea_target_path: Optional[Union[str, os.PathLike[str]]] = None,
        diff_preview_approved: bool = True,
    ) -> GateVerdict:
        """Evaluate Gate G2 (Tool Execution & Safety)."""
        reasons: list[str] = []

        if tool_name is not None and not isinstance(tool_name, str):
            reasons.append(f"Invalid tool_name {tool_name!r} at Gate G2: expected string.")

        spec_name: Optional[str] = None
        spec_params: Optional[Mapping[str, Any]] = None
        if isinstance(tool_spec, ToolSpec):
            spec_name = tool_spec.name
            spec_params = tool_spec.parameters
        elif isinstance(tool_spec, Mapping):
            raw_sn = tool_spec.get("name")
            if raw_sn is not None and (not isinstance(raw_sn, str) or not raw_sn.strip()):
                reasons.append("Invalid tool_spec name at Gate G2: expected non-empty string.")
            elif isinstance(raw_sn, str):
                spec_name = raw_sn.strip()
            raw_sp = (
                tool_spec["parameters"]
                if "parameters" in tool_spec and tool_spec["parameters"] is not None
                else tool_spec.get("inputSchema")
            )
            if raw_sp is not None and not isinstance(raw_sp, Mapping):
                reasons.append(
                    f"Invalid tool_spec parameters type {type(raw_sp).__name__} at Gate G2."
                )
            else:
                spec_params = (
                    raw_sp
                    if isinstance(raw_sp, Mapping)
                    else {"type": "object", "properties": {}}
                )
        elif tool_spec is not None:
            reasons.append(
                f"Invalid tool_spec type {type(tool_spec).__name__} at Gate G2: expected ToolSpec or mapping."
            )

        resolved_name = (
            tool_name if isinstance(tool_name, str) and tool_name else None
        ) or spec_name

        for flag_name, flag_val in (
            ("tool_registered", tool_registered),
            ("action_promise_without_tool", action_promise_without_tool),
            ("loop_blocked", loop_blocked),
            ("worker_available", worker_available),
            ("diff_preview_approved", diff_preview_approved),
        ):
            if not isinstance(flag_val, bool):
                reasons.append(
                    f"{flag_name} must be a boolean at Gate G2, got {flag_val!r}."
                )

        if schema_valid is not None and not isinstance(schema_valid, bool):
            reasons.append(
                f"schema_valid must be a boolean or None at Gate G2, got {schema_valid!r}."
            )
            effective_schema_valid: Optional[bool] = False
        else:
            effective_schema_valid = schema_valid

        if action_promise_without_tool is True:
            reasons.append(
                "Hermes Tool Enforcement violation: assistant turn promised "
                "operational action without invoking a tool."
            )

        if (tool_registered is not True) or (
            isinstance(tool_name, str) and not tool_name.strip()
        ):
            reasons.append(
                f"Tool {resolved_name!r} is not declared in active Tool/MCP Registry."
            )

        computed_schema_errors: list[str] = []
        if schema_errors is not None:
            if isinstance(schema_errors, str):
                computed_schema_errors.append(
                    schema_errors if schema_errors.strip() else "invalid arguments"
                )
            elif _is_non_str_sequence(schema_errors):
                computed_schema_errors.extend(str(e) for e in schema_errors)
            else:
                computed_schema_errors.append(
                    f"invalid schema_errors container ({type(schema_errors).__name__})"
                )

        if arguments is not None and not isinstance(arguments, Mapping):
            effective_schema_valid = False
            computed_schema_errors.append("arguments must be a JSON object/dict")
        elif (
            effective_schema_valid is None
            and spec_params is not None
            and arguments is not None
        ):
            effective_schema_valid, v_errs = validate_json_schema(
                dict(arguments), dict(spec_params)
            )
            computed_schema_errors.extend(v_errs)

        if effective_schema_valid is False or computed_schema_errors:
            err_summary = "; ".join(computed_schema_errors or ["invalid arguments"])
            reasons.append(
                f"Tool {resolved_name or 'unknown'!r} arguments failed JSON Schema "
                f"validation: {err_summary}."
            )

        if loop_blocked is True:
            reasons.append(
                f"LoopGuard intercepted tool call: "
                f"{loop_reason or 'identical call >3 or ping-pong cycle detected'}."
            )

        if worker_available is not True:
            reasons.append(
                "ProcessIsolatedToolRunner has no available worker/pending slot "
                "(transient backpressure)."
            )

        if rea_target_path is not None:
            _check_rea_target_path(rea_target_path, reasons)

        if diff_preview_approved is not True:
            reasons.append(
                "Diff preview / destructive operation safety check rejected tool call."
            )

        passed = len(reasons) == 0
        if passed:
            remediation = None
        elif action_promise_without_tool is True:
            remediation = (
                "Reject narrative action-promise turn, strip conversational fluff, "
                "and force immediate tool invocation."
            )
        elif worker_available is not True:
            remediation = (
                "Apply transient backpressure and return retryable denial ToolResult "
                "until an isolated worker slot frees."
            )
        else:
            remediation = (
                "Reject tool call with synthetic denial message injected into "
                "dynamic_suffix for self-correction."
            )

        verdict = GateVerdict(
            gate_id="G2",
            passed=passed,
            reasons=reasons,
            remediation=remediation,
            details={
                "tool_name": resolved_name,
                "schema_valid": (
                    True
                    if effective_schema_valid is None and passed
                    else (effective_schema_valid is True)
                ),
                "worker_available": worker_available is True,
            },
        )
        return self._record_verdict(verdict)

    def evaluate_g3(
        self,
        *,
        evidence_id: Optional[str] = None,
        evidence_records: Optional[
            Sequence[Union[EvidenceRecord, Mapping[str, Any]]]
        ] = None,
        require_evidence: bool = True,
        obligations: Optional[
            Sequence[Union[ObligationRecord, Mapping[str, Any]]]
        ] = None,
        residual_unknowns: Optional[
            Sequence[Union[ResidualUnknown, Mapping[str, Any], str]]
        ] = None,
        evidence_authority: Optional[str] = None,
        required_authority: Optional[str] = None,
        empirical_claim: bool = False,
        stale_artifact_detected: bool = False,
        contradiction_detected: bool = False,
        taint_quarantine_violated: bool = False,
        candidate_memory_provenance: Optional[Union[ProvenanceLevel, str]] = None,
        memory_user_confirmed: bool = False,
        memory_promoted_by_rea: bool = False,
    ) -> GateVerdict:
        """Evaluate Gate G3 (Evidence, Authority & Provenance Quarantine)."""
        reasons: list[str] = []

        for flag_name, flag_val in (
            ("require_evidence", require_evidence),
            ("empirical_claim", empirical_claim),
            ("stale_artifact_detected", stale_artifact_detected),
            ("contradiction_detected", contradiction_detected),
            ("taint_quarantine_violated", taint_quarantine_violated),
            ("memory_user_confirmed", memory_user_confirmed),
            ("memory_promoted_by_rea", memory_promoted_by_rea),
        ):
            if not isinstance(flag_val, bool):
                reasons.append(
                    f"{flag_name} must be a boolean at Gate G3, got {flag_val!r}."
                )

        collected_ev_ids: list[str] = []
        evidence_authority_by_id: dict[str, str] = {}
        invalid_authority_ev_ids: set[str] = set()

        if evidence_id is not None:
            if not isinstance(evidence_id, str):
                reasons.append(
                    f"Invalid evidence_id format {evidence_id!r}: expected ^ev_[a-f0-9]{{64}}$."
                )
            else:
                collected_ev_ids.append(evidence_id)

        iter_ev_records: Sequence[Any] = ()
        if evidence_records is not None:
            if not _is_non_str_sequence(evidence_records):
                reasons.append(
                    f"evidence_records must be a sequence at Gate G3, got {type(evidence_records).__name__}."
                )
            else:
                iter_ev_records = evidence_records

        for rec in iter_ev_records:
            if isinstance(rec, EvidenceRecord):
                collected_ev_ids.append(rec.evidence_id)
                if rec.authority in AUTHORITY_RANK:
                    evidence_authority_by_id[rec.evidence_id] = rec.authority
                else:
                    invalid_authority_ev_ids.add(rec.evidence_id)
                    reasons.append(
                        f"Unknown evidence authority {rec.authority!r} on record {rec.evidence_id!r}."
                    )
            elif isinstance(rec, Mapping):
                raw_ev = rec.get("evidence_id")
                ev_str = raw_ev if isinstance(raw_ev, str) else ""
                collected_ev_ids.append(ev_str if raw_ev is not None else "")
                if "authority" in rec and rec["authority"] is not None:
                    raw_auth = rec["authority"]
                    if isinstance(raw_auth, str) and raw_auth in AUTHORITY_RANK:
                        evidence_authority_by_id[ev_str] = raw_auth
                    else:
                        invalid_authority_ev_ids.add(ev_str)
                        reasons.append(
                            f"Unknown evidence authority {raw_auth!r} on record {ev_str!r}."
                        )
            else:
                reasons.append(
                    f"Invalid evidence_record entry {rec!r}: expected EvidenceRecord or mapping."
                )

        iter_obligations: Sequence[Any] = ()
        if obligations is not None:
            if not _is_non_str_sequence(obligations):
                reasons.append(
                    f"obligations must be a sequence at Gate G3, got {type(obligations).__name__}."
                )
            else:
                iter_obligations = obligations

        if iter_obligations and not collected_ev_ids:
            for obl in iter_obligations:
                if isinstance(obl, ObligationRecord):
                    raw_sup: Sequence[Any] = obl.supporting_evidence
                elif isinstance(obl, Mapping):
                    sup_field = obl.get("supporting_evidence")
                    raw_sup = sup_field if _is_non_str_sequence(sup_field) else ()
                else:
                    raw_sup = ()
                for ev_ref in raw_sup:
                    if isinstance(ev_ref, str):
                        collected_ev_ids.append(ev_ref)
                    else:
                        reasons.append(
                            f"Invalid supporting_evidence ID {ev_ref!r}: expected ^ev_[a-f0-9]{{64}}$."
                        )

        if (require_evidence is not False) and not collected_ev_ids:
            reasons.append("Missing cryptographic Evidence Bundle (ev_<sha256>) at Gate G3.")

        for ev_id in collected_ev_ids:
            if not isinstance(ev_id, str) or not EVIDENCE_ID_RE.match(ev_id):
                reasons.append(
                    f"Invalid evidence_id format {ev_id!r}: expected ^ev_[a-f0-9]{{64}}$."
                )

        if taint_quarantine_violated is True:
            reasons.append(
                "Provenance taint quarantine violation flagged at Gate G3."
            )

        if candidate_memory_provenance is not None:
            try:
                prov = ProvenanceLevel.coerce(candidate_memory_provenance)
            except ValueError as exc:
                reasons.append(str(exc))
            else:
                if prov == ProvenanceLevel.UNTRUSTED_TAINTED and not (
                    memory_user_confirmed is True or memory_promoted_by_rea is True
                ):
                    reasons.append(
                        "Provenance taint quarantine block: untrusted_tainted content "
                        "cannot write to memory.db without user confirmation or verified "
                        "REA promotion."
                    )

        known_valid_authorities: list[str] = list(evidence_authority_by_id.values())
        if evidence_authority is not None:
            if (
                not isinstance(evidence_authority, str)
                or evidence_authority not in AUTHORITY_RANK
            ):
                reasons.append(f"Unknown evidence authority {evidence_authority!r}.")
            else:
                known_valid_authorities.append(evidence_authority)

        req_auth_valid = False
        if required_authority is not None:
            if (
                not isinstance(required_authority, str)
                or required_authority not in AUTHORITY_RANK
            ):
                reasons.append(f"Unknown required_authority {required_authority!r}.")
            else:
                req_auth_valid = True

        if empirical_claim is True:
            if not known_valid_authorities:
                reasons.append(
                    "Empirical claim requires verified non-inference evidence authority "
                    "at Gate G3 (none supplied)."
                )
            elif max(AUTHORITY_RANK[a] for a in known_valid_authorities) <= AUTHORITY_RANK[
                "analyst-inference"
            ]:
                reasons.append(
                    "Authority 'analyst-inference' is insufficient alone to verify "
                    "empirical/artifact obligations."
                )

        if req_auth_valid and required_authority is not None:
            if not known_valid_authorities:
                reasons.append(
                    f"Missing evidence authority verification for "
                    f"required_authority={required_authority!r} at Gate G3."
                )
            else:
                max_known_rank = max(
                    AUTHORITY_RANK[a] for a in known_valid_authorities
                )
                if (
                    required_authority != "analyst-inference"
                    and max_known_rank <= AUTHORITY_RANK["analyst-inference"]
                ):
                    reasons.append(
                        "Authority 'analyst-inference' is insufficient alone to verify "
                        "empirical/artifact obligations."
                    )
                if max_known_rank < AUTHORITY_RANK[required_authority]:
                    reasons.append(
                        f"Insufficient evidence authority (max rank {max_known_rank}) "
                        f"< required {required_authority!r} "
                        f"(rank {AUTHORITY_RANK[required_authority]})."
                    )

        if stale_artifact_detected is True:
            reasons.append(
                "Stale artifact SHA-256 mismatch detected; dependent obligations invalidated."
            )

        if contradiction_detected is True:
            reasons.append("Conflicting evidence detected against obligation ledger.")

        for obl in iter_obligations:
            if isinstance(obl, ObligationRecord):
                obl_id = obl.obligation_id
                obl_status = obl.status
                obl_unknowns: list[Any] = list(obl.residual_unknowns)
                obl_ev: list[Any] = list(obl.supporting_evidence)
                obl_req_auth: Any = obl.required_authority
            elif isinstance(obl, Mapping):
                raw_oid = obl.get("obligation_id")
                obl_id = (
                    raw_oid if isinstance(raw_oid, str) and raw_oid else "unknown"
                )
                raw_ost = obl.get("status")
                obl_status = (
                    raw_ost.strip().upper()
                    if isinstance(raw_ost, str)
                    else ("PENDING" if raw_ost is None else repr(raw_ost))
                )
                raw_unk_field = obl.get("residual_unknowns")
                if raw_unk_field is None:
                    obl_unknowns = []
                elif _is_non_str_sequence(raw_unk_field):
                    obl_unknowns = list(raw_unk_field)
                else:
                    reasons.append(
                        f"Obligation {obl_id!r} residual_unknowns must be a sequence, got {type(raw_unk_field).__name__}."
                    )
                    obl_unknowns = [raw_unk_field]

                raw_sup_field = obl.get("supporting_evidence")
                if raw_sup_field is None:
                    obl_ev = []
                elif _is_non_str_sequence(raw_sup_field):
                    obl_ev = list(raw_sup_field)
                else:
                    reasons.append(
                        f"Obligation {obl_id!r} supporting_evidence must be a sequence, got {type(raw_sup_field).__name__}."
                    )
                    obl_ev = []

                obl_req_auth = obl.get("required_authority", "shipped-artifact")
            else:
                reasons.append(
                    f"Invalid obligation entry {obl!r}: expected ObligationRecord or mapping."
                )
                continue

            obl_req_valid = (
                isinstance(obl_req_auth, str) and obl_req_auth in AUTHORITY_RANK
            )
            if not obl_req_valid:
                reasons.append(
                    f"Obligation {obl_id!r} has unknown required_authority {obl_req_auth!r}."
                )
            elif (empirical_claim is True) and obl_req_auth == "analyst-inference":
                reasons.append(
                    f"Obligation {obl_id!r} cannot satisfy empirical_claim=True with "
                    "required_authority='analyst-inference'."
                )

            if obl_status != "VERIFIED":
                reasons.append(
                    f"Obligation {obl_id!r} is in status {obl_status!r} (expected 'VERIFIED')."
                )
            if obl_unknowns:
                reasons.append(
                    f"Obligation {obl_id!r} has unresolved residual_unknowns: {obl_unknowns!r}."
                )
            if obl_status == "VERIFIED" and not obl_ev:
                reasons.append(
                    f"Obligation {obl_id!r} marked VERIFIED without supporting_evidence."
                )

            linked_valid_auths: list[str] = []
            for ev_ref in obl_ev:
                if not isinstance(ev_ref, str) or not EVIDENCE_ID_RE.match(ev_ref):
                    reasons.append(
                        f"Obligation {obl_id!r} references malformed evidence_id {ev_ref!r}."
                    )
                elif ev_ref in invalid_authority_ev_ids:
                    reasons.append(
                        f"Obligation {obl_id!r} references evidence_id {ev_ref!r} "
                        "with invalid authority."
                    )
                elif ev_ref in evidence_authority_by_id:
                    linked_valid_auths.append(evidence_authority_by_id[ev_ref])

            if obl_req_valid and obl_ev:
                if evidence_records is not None:
                    if not linked_valid_auths:
                        reasons.append(
                            f"Obligation {obl_id!r} has no supporting_evidence with "
                            "verified authority in evidence_records."
                        )
                    else:
                        best_rank = max(AUTHORITY_RANK[a] for a in linked_valid_auths)
                        if best_rank < AUTHORITY_RANK[obl_req_auth]:
                            reasons.append(
                                f"Obligation {obl_id!r} max supporting evidence authority "
                                f"(rank {best_rank}) < required {obl_req_auth!r} "
                                f"(rank {AUTHORITY_RANK[obl_req_auth]})."
                            )
                        elif (
                            (empirical_claim is True)
                            and best_rank <= AUTHORITY_RANK["analyst-inference"]
                        ):
                            reasons.append(
                                f"Obligation {obl_id!r} supporting evidence has only "
                                "'analyst-inference' authority for an empirical claim."
                            )
                elif (
                    isinstance(evidence_authority, str)
                    and evidence_authority in AUTHORITY_RANK
                    and AUTHORITY_RANK[evidence_authority] < AUTHORITY_RANK[obl_req_auth]
                ):
                    reasons.append(
                        f"Obligation {obl_id!r} evidence_authority {evidence_authority!r} "
                        f"< required {obl_req_auth!r}."
                    )

        if residual_unknowns is not None:
            if not _is_non_str_sequence(residual_unknowns):
                reasons.append(
                    f"residual_unknowns must be a sequence at Gate G3, got {type(residual_unknowns).__name__}."
                )
            else:
                for unk in residual_unknowns:
                    if isinstance(unk, ResidualUnknown):
                        if unk.status != "RESOLVED":
                            reasons.append(
                                f"ResidualUnknown {unk.unknown_id!r} remains {unk.status!r}."
                            )
                    elif isinstance(unk, Mapping):
                        raw_ust = unk.get("status")
                        u_status = (
                            raw_ust.strip().upper()
                            if isinstance(raw_ust, str)
                            else ("OPEN" if raw_ust is None else repr(raw_ust))
                        )
                        if u_status != "RESOLVED":
                            reasons.append(
                                f"ResidualUnknown {unk.get('unknown_id', 'unknown')!r} remains {u_status!r}."
                            )
                    elif isinstance(unk, str):
                        if unk.strip():
                            reasons.append(
                                f"Unresolved ResidualUnknown {unk!r} present at Gate G3."
                            )
                        else:
                            reasons.append(
                                "Invalid empty ResidualUnknown string entry at Gate G3."
                            )
                    else:
                        reasons.append(
                            f"Invalid ResidualUnknown entry {unk!r} at Gate G3: expected ResidualUnknown, mapping, or string."
                        )

        passed = len(reasons) == 0
        remediation = (
            None
            if passed
            else (
                "Reject unverified claim (fail closed), mark obligation as UNKNOWN with "
                "deterministic ResidualUnknown (unk_<sha256>), quarantine untrusted_tainted "
                "data from memory.db, and dispatch Explorer subagent or REA probe."
            )
        )
        verdict = GateVerdict(
            gate_id="G3",
            passed=passed,
            reasons=reasons,
            remediation=remediation,
            details={
                "evidence_ids": collected_ev_ids,
                "stale_artifact_detected": stale_artifact_detected is True,
                "contradiction_detected": contradiction_detected is True,
            },
        )
        return self._record_verdict(verdict)

    def evaluate_g4(
        self,
        *,
        obligations: Optional[
            Sequence[Union[ObligationRecord, Mapping[str, Any]]]
        ] = None,
        coverage: Optional[Mapping[str, Any]] = None,
        open_unknowns_count: int = 0,
        tests_passed: bool = True,
        test_exit_code: int = 0,
        git_clean: bool = True,
        commit_message: Optional[str] = None,
        handoff_complete: bool = True,
        handoff_markdown: Optional[str] = None,
        handoff_required: bool = False,
        zero_filler_passed: bool = True,
        require_prior_gates: bool = False,
    ) -> GateVerdict:
        """Evaluate Gate G4 (Delivery & Completion)."""
        reasons: list[str] = []

        for flag_name, flag_val in (
            ("tests_passed", tests_passed),
            ("git_clean", git_clean),
            ("handoff_complete", handoff_complete),
            ("handoff_required", handoff_required),
            ("zero_filler_passed", zero_filler_passed),
            ("require_prior_gates", require_prior_gates),
        ):
            if not isinstance(flag_val, bool):
                reasons.append(
                    f"{flag_name} must be a boolean at Gate G4, got {flag_val!r}."
                )

        if obligations is not None:
            if not _is_non_str_sequence(obligations):
                reasons.append(
                    f"obligations must be a sequence at Gate G4, got {type(obligations).__name__}."
                )
            else:
                blocked_reported = False
                for obl in obligations:
                    if isinstance(obl, ObligationRecord):
                        obl_status = obl.status
                        has_unknowns = len(obl.residual_unknowns) > 0
                    elif isinstance(obl, Mapping):
                        raw_st = obl.get("status")
                        obl_status = (
                            raw_st.strip().upper() if isinstance(raw_st, str) else ""
                        )
                        raw_unks = obl.get("residual_unknowns")
                        if raw_unks is None:
                            has_unknowns = False
                        elif _is_non_str_sequence(raw_unks):
                            has_unknowns = len(raw_unks) > 0
                        else:
                            reasons.append(
                                f"Invalid residual_unknowns on obligation at Gate G4: expected sequence, got {type(raw_unks).__name__}."
                            )
                            has_unknowns = True
                    else:
                        reasons.append(
                            f"Invalid obligation entry {obl!r} at Gate G4: expected ObligationRecord or mapping."
                        )
                        continue
                    if (obl_status != "VERIFIED" or has_unknowns) and not blocked_reported:
                        reasons.append(
                            "Task completion blocked: fewer than 100% of obligations are VERIFIED."
                        )
                        blocked_reported = True

        if coverage is not None:
            if not isinstance(coverage, Mapping):
                reasons.append("Obligation coverage must be a mapping at Gate G4.")
            else:
                raw_pending = coverage.get("pending", 0)
                raw_unknown = coverage.get("unknown", 0)
                raw_complete = coverage.get("complete", False)
                coverage_ok = (
                    _is_valid_int(raw_pending)
                    and raw_pending == 0
                    and _is_valid_int(raw_unknown)
                    and raw_unknown == 0
                    and raw_complete is True
                )
                if "total" in coverage or "verified" in coverage:
                    raw_total = coverage.get("total", 0)
                    raw_verified = coverage.get("verified", 0)
                    if (
                        not _is_valid_int(raw_total)
                        or not _is_valid_int(raw_verified)
                        or raw_total < 0
                        or raw_verified < raw_total
                    ):
                        coverage_ok = False
                if "coverage_ratio" in coverage:
                    raw_ratio = coverage.get("coverage_ratio")
                    if not _is_valid_real_number(raw_ratio) or float(raw_ratio) < 1.0:
                        coverage_ok = False
                if not coverage_ok:
                    reasons.append(
                        f"Obligation coverage incomplete: {dict(coverage)!r}."
                    )

        if not _is_valid_int(open_unknowns_count) or open_unknowns_count < 0:
            reasons.append(
                f"open_unknowns_count must be a non-negative integer, got {open_unknowns_count!r}."
            )
        elif open_unknowns_count > 0:
            reasons.append(
                f"Task has {open_unknowns_count} unresolved ResidualUnknown(s)."
            )

        tests_ok = (
            isinstance(tests_passed, bool)
            and tests_passed
            and _is_valid_int(test_exit_code)
            and test_exit_code == 0
        )
        if not tests_ok:
            reasons.append(
                f"Unit tests or compilation failed (tests_passed={tests_passed!r}, "
                f"exit_code={test_exit_code!r})."
            )

        if git_clean is not True:
            reasons.append("Git working tree is not clean at task completion.")

        if commit_message is not None:
            if not isinstance(commit_message, str) or not _MICRO_COMMIT_RE.match(
                commit_message
            ):
                reasons.append(
                    f"Git micro-commit message {commit_message!r} does not match "
                    "'feat(<module>): <intent> [ev:<evidence_id>]'."
                )

        if handoff_complete is not True:
            reasons.append("Structured 5-component handoff report is incomplete.")

        if handoff_markdown is not None and not isinstance(handoff_markdown, str):
            reasons.append(
                f"handoff_markdown must be a string at Gate G4, got {type(handoff_markdown).__name__}."
            )
        elif isinstance(handoff_markdown, str) or (handoff_required is True):
            text = handoff_markdown if isinstance(handoff_markdown, str) else ""
            missing_sections = [
                sec
                for sec in self.REQUIRED_HANDOFF_SECTIONS
                if re.search(rf"(?im)^#+\s*(?:\d+\.\s*)?{re.escape(sec)}\b", text)
                is None
            ]
            if missing_sections:
                reasons.append(
                    f"Handoff report missing required sections: {missing_sections}."
                )

        if zero_filler_passed is not True:
            reasons.append(
                "Final output contains conversational filler or moralizing disclaimers."
            )

        if require_prior_gates is True:
            prior = ("G0", "G1", "G2", "G3")
            failed_prior = [
                gid
                for gid in prior
                if gid not in self._latest_verdicts
                or not self._latest_verdicts[gid].passed
            ]
            if failed_prior:
                reasons.append(
                    f"Prior sequential gates have not passed: {failed_prior}."
                )

        passed = len(reasons) == 0
        if passed:
            remediation = None
        elif not tests_ok:
            remediation = (
                "Block completion; execute automated Git rollback on terminal "
                "regression or reactivate Executor subagent with AST diagnostics."
            )
        else:
            remediation = (
                "Block completion; reactivate Executor or Auditor subagent until "
                "100% of obligations are VERIFIED, tests pass, git working tree is "
                "clean, and handoff report is complete."
            )

        verdict = GateVerdict(
            gate_id="G4",
            passed=passed,
            reasons=reasons,
            remediation=remediation,
            details={
                "tests_passed": tests_ok,
                "git_clean": git_clean is True,
                "open_unknowns_count": (
                    int(open_unknowns_count)
                    if _is_valid_int(open_unknowns_count)
                    else -1
                ),
            },
        )
        return self._record_verdict(verdict)
