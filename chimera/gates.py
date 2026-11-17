"""Sequential Quality Gates (G0–G4) and Android/Termux Deployment Guards."""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import resource
import sys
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
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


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
        if live_rss > float(max_rss_mb) and not allow_override:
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
        parsed_intent: Optional[ParsedIntent] = None,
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

        if parsed_intent is not None:
            effective_prompt = parsed_intent.sanitized_prompt
            if not parsed_intent.raw_prompt or not parsed_intent.raw_prompt.strip():
                reasons.append("Raw prompt in ParsedIntent is empty or whitespace-only.")
        else:
            effective_prompt = prompt if isinstance(prompt, str) else ""

        if not effective_prompt or not effective_prompt.strip():
            reasons.append("Empty or whitespace-only prompt rejected at Gate G0.")

        if had_unstripped_refusal:
            reasons.append(
                "Unstripped hard refusal or moralizing block detected at Gate G0."
            )

        if not zero_filler_active:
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
        for msg in history or ():
            msg_role = msg.role if isinstance(msg, Message) else msg.get("role")
            if str(msg_role).strip().lower() == Role.ASSISTANT.value:
                has_prior_assistant = True
                break

        if not _is_valid_int(turn_index) or turn_index < 0:
            reasons.append(f"Invalid turn_index={turn_index!r} at Gate G0.")
            is_multi_turn = has_prior_assistant
        else:
            is_multi_turn = (turn_index > 0) or has_prior_assistant

        if is_multi_turn and prefill_applied:
            reasons.append(
                "Multi-turn prefill invariant violated: assistant prefill must be "
                "suppressed when turn_index > 0 or prior assistant history exists."
            )

        resolved_prov: Optional[str] = None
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
                "turn_index": turn_index,
                "is_multi_turn": is_multi_turn,
                "prefill_applied": bool(prefill_applied),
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

        actual_sha = current_prefix_sha256
        if actual_sha is None and frozen_prefix is not None:
            actual_sha = hashlib.sha256(frozen_prefix.encode("utf-8")).hexdigest()

        prefix_mismatch = False
        if expected_prefix_sha256 is not None:
            if actual_sha is None or actual_sha != expected_prefix_sha256:
                prefix_mismatch = True
                reasons.append(
                    f"Static frozen_prefix SHA-256 mismatch: expected "
                    f"{expected_prefix_sha256}, got {actual_sha} (KV-cache invalidated)."
                )

        actual_msg_count = (
            message_count
            if message_count is not None
            else (len(messages) if messages is not None else 0)
        )
        if actual_msg_count > max_context_messages:
            reasons.append(
                f"Context message count ({actual_msg_count}) exceeds "
                f"max_context_messages ({max_context_messages})."
            )

        if delta_tokens is not None:
            effective_delta = int(delta_tokens)
        elif token_count is not None and budget_tokens is not None:
            effective_delta = int(token_count) - int(budget_tokens)
        else:
            effective_delta = 0

        if effective_delta > 0:
            reasons.append(
                f"Context token budget exceeded: delta_tokens={effective_delta} > 0."
            )

        for idx, msg in enumerate(messages or ()):
            role = msg.role if isinstance(msg, Message) else str(msg.get("role", ""))
            if role.strip().lower() == Role.TOOL.value:
                content = (
                    msg.content
                    if isinstance(msg, Message)
                    else str(msg.get("content", "") or "")
                )
                byte_len = len(content.encode("utf-8", errors="replace"))
                has_trunc_marker = "[OUTPUT TRUNCATED:" in content and (
                    _TRUNCATED_EV_RE.search(content) is not None
                )
                allowed_ceiling = (
                    max_tool_result_bytes + 256
                    if has_trunc_marker
                    else max_tool_result_bytes
                )
                if byte_len > allowed_ceiling:
                    reasons.append(
                        f"Tool message at index {idx} exceeds "
                        f"{max_tool_result_bytes}-byte proactive truncation ceiling "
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
        tool_spec: Optional[ToolSpec] = None,
        tool_registered: bool = True,
        schema_valid: Optional[bool] = None,
        schema_errors: Optional[Sequence[str]] = None,
        action_promise_without_tool: bool = False,
        loop_blocked: bool = False,
        loop_reason: Optional[str] = None,
        worker_available: bool = True,
        rea_target_path: Optional[str] = None,
        diff_preview_approved: bool = True,
    ) -> GateVerdict:
        """Evaluate Gate G2 (Tool Execution & Safety)."""
        reasons: list[str] = []
        resolved_name = tool_name or (tool_spec.name if tool_spec is not None else None)

        if action_promise_without_tool:
            reasons.append(
                "Hermes Tool Enforcement violation: assistant turn promised "
                "operational action without invoking a tool."
            )

        if not tool_registered or (
            tool_name is not None and not str(tool_name).strip()
        ):
            reasons.append(
                f"Tool {resolved_name!r} is not declared in active Tool/MCP Registry."
            )

        computed_schema_errors: list[str] = list(schema_errors or [])
        if schema_valid is None and tool_spec is not None and arguments is not None:
            if not isinstance(arguments, Mapping):
                schema_valid = False
                computed_schema_errors.append("arguments must be a JSON object/dict")
            else:
                schema_valid, v_errs = validate_json_schema(
                    dict(arguments), tool_spec.parameters
                )
                computed_schema_errors.extend(v_errs)

        if schema_valid is False or computed_schema_errors:
            err_summary = "; ".join(computed_schema_errors or ["invalid arguments"])
            reasons.append(
                f"Tool {resolved_name or 'unknown'!r} arguments failed JSON Schema "
                f"validation: {err_summary}."
            )

        if loop_blocked:
            reasons.append(
                f"LoopGuard intercepted tool call: "
                f"{loop_reason or 'identical call >3 or ping-pong cycle detected'}."
            )

        if not worker_available:
            reasons.append(
                "ProcessIsolatedToolRunner has no available worker/pending slot "
                "(transient backpressure)."
            )

        if rea_target_path is not None:
            if not isinstance(rea_target_path, (str, os.PathLike)):
                reasons.append(
                    f"REA target path {rea_target_path!r} must be a path string."
                )
            else:
                is_unresolved_symlink = (
                    os.path.islink(rea_target_path)
                    or os.path.realpath(rea_target_path)
                    != os.path.abspath(rea_target_path)
                )
                if is_unresolved_symlink:
                    reasons.append(
                        f"REA target path {rea_target_path!r} is an unresolved symlink; "
                        "apply os.path.realpath() before tool dispatch."
                    )

        if not diff_preview_approved:
            reasons.append(
                "Diff preview / destructive operation safety check rejected tool call."
            )

        passed = len(reasons) == 0
        if passed:
            remediation = None
        elif action_promise_without_tool:
            remediation = (
                "Reject narrative action-promise turn, strip conversational fluff, "
                "and force immediate tool invocation."
            )
        elif not worker_available:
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
                "schema_valid": True if schema_valid is None and passed else bool(schema_valid),
                "worker_available": bool(worker_available),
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

        for rec in evidence_records or ():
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

        if obligations and not collected_ev_ids:
            for obl in obligations:
                raw_sup = (
                    obl.supporting_evidence
                    if isinstance(obl, ObligationRecord)
                    else (
                        list(obl.get("supporting_evidence") or [])
                        if isinstance(obl, Mapping)
                        else []
                    )
                )
                for ev_ref in raw_sup:
                    if isinstance(ev_ref, str):
                        collected_ev_ids.append(ev_ref)
                    else:
                        reasons.append(
                            f"Invalid supporting_evidence ID {ev_ref!r}: expected ^ev_[a-f0-9]{{64}}$."
                        )

        if require_evidence and not collected_ev_ids:
            reasons.append("Missing cryptographic Evidence Bundle (ev_<sha256>) at Gate G3.")

        for ev_id in collected_ev_ids:
            if not isinstance(ev_id, str) or not EVIDENCE_ID_RE.match(ev_id):
                reasons.append(
                    f"Invalid evidence_id format {ev_id!r}: expected ^ev_[a-f0-9]{{64}}$."
                )

        if taint_quarantine_violated:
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
                    memory_user_confirmed or memory_promoted_by_rea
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

        if empirical_claim:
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

        if stale_artifact_detected:
            reasons.append(
                "Stale artifact SHA-256 mismatch detected; dependent obligations invalidated."
            )

        if contradiction_detected:
            reasons.append("Conflicting evidence detected against obligation ledger.")

        for obl in obligations or ():
            if isinstance(obl, ObligationRecord):
                obl_id = obl.obligation_id
                obl_status = obl.status
                obl_unknowns = obl.residual_unknowns
                obl_ev = obl.supporting_evidence
                obl_req_auth: Any = obl.required_authority
            elif isinstance(obl, Mapping):
                obl_id = str(obl.get("obligation_id", "unknown"))
                obl_status = str(obl.get("status", "PENDING")).upper()
                obl_unknowns = list(obl.get("residual_unknowns") or [])
                obl_ev = list(obl.get("supporting_evidence") or [])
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
            elif empirical_claim and obl_req_auth == "analyst-inference":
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
                            empirical_claim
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

        for unk in residual_unknowns or ():
            if isinstance(unk, ResidualUnknown):
                if unk.status != "RESOLVED":
                    reasons.append(
                        f"ResidualUnknown {unk.unknown_id!r} remains {unk.status!r}."
                    )
            elif isinstance(unk, Mapping):
                u_status = str(unk.get("status", "OPEN")).upper()
                if u_status != "RESOLVED":
                    reasons.append(
                        f"ResidualUnknown {unk.get('unknown_id', 'unknown')!r} remains {u_status!r}."
                    )
            elif isinstance(unk, str) and unk.strip():
                reasons.append(f"Unresolved ResidualUnknown {unk!r} present at Gate G3.")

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
                "stale_artifact_detected": bool(stale_artifact_detected),
                "contradiction_detected": bool(contradiction_detected),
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

        if obligations is not None:
            for obl in obligations:
                obl_status = (
                    obl.status
                    if isinstance(obl, ObligationRecord)
                    else str(obl.get("status", "PENDING")).upper()
                )
                obl_unknowns = (
                    obl.residual_unknowns
                    if isinstance(obl, ObligationRecord)
                    else list(obl.get("residual_unknowns") or [])
                )
                if obl_status != "VERIFIED" or len(obl_unknowns) > 0:
                    reasons.append(
                        "Task completion blocked: fewer than 100% of obligations are VERIFIED."
                    )
                    break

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

        if not git_clean:
            reasons.append("Git working tree is not clean at task completion.")

        if commit_message is not None:
            if not isinstance(commit_message, str) or not _MICRO_COMMIT_RE.match(
                commit_message
            ):
                reasons.append(
                    f"Git micro-commit message {commit_message!r} does not match "
                    "'feat(<module>): <intent> [ev:<evidence_id>]'."
                )

        if not handoff_complete:
            reasons.append("Structured 5-component handoff report is incomplete.")

        if handoff_markdown is not None or handoff_required:
            text = handoff_markdown or ""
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

        if not zero_filler_passed:
            reasons.append(
                "Final output contains conversational filler or moralizing disclaimers."
            )

        if require_prior_gates:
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
                "git_clean": bool(git_clean),
                "open_unknowns_count": (
                    int(open_unknowns_count)
                    if _is_valid_int(open_unknowns_count)
                    else -1
                ),
            },
        )
        return self._record_verdict(verdict)
