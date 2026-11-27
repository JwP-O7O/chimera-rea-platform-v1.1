"""Chimera Autonomous AI Harness CLI (`chimera_harness.py` / `python3 -m chimera`)."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Optional, Sequence

from chimera import __version__
from chimera.agent_loop import AGENT_TOOL_SCHEMAS, AutonomousAgentLoop
from chimera.capability_router import CapabilityRouter, VALID_ROUTE_MODES
from chimera.gates import (
    QualityGateController,
    get_current_rss_mb,
    is_termux_environment,
)
from chimera.layer1_ingress import IngressGateway, TastemakerTextSanitizer
from chimera.layer2_context import (
    FrozenPrefixBuilder,
    TokenDeficitCompactor,
    distill_recon_output,
    truncate_tool_output_dict,
)
from chimera.layer3_execution import DualModeExecutionEngine, load_strict_json_file
from chimera.layer4_verification import (
    AuditChainLogger,
    EvidenceIntegrityError,
    EvidenceStore,
    FactExtractor,
    ObligationLedger,
)
from chimera.layer5_tools import (
    GateRejectedError,
    HermesToolEnforcementInterceptor,
    MCPRouter,
    MCPTransportError,
    ProcessIsolatedToolRunner,
    REABridgeError,
    REAToolBridge,
    ToolHubError,
    canonicalize_rea_arguments,
)
from chimera.layer6_swarm import (
    DAGWorkboardBridge,
    SwarmBoardCoordinator,
    SwarmMonitor,
    SwarmSupervisor,
    WorkflowRunner,
)
from chimera.layer7_resilience import (
    ASTTracebackDiagnostics,
    GitMicroCommitManager,
    LoopGuard,
    ResilienceError,
    classify_error,
)
from chimera.llm_client import (
    LLMProviderConfig,
    LLMProviderError,
    LiveLLMClient,
    SUPPORTED_PROVIDERS,
    detect_available_providers,
)
from chimera.persona import build_capabilities_manifest
from chimera.runtime import ChimeraHarness
from chimera.scheduler import DaemonRunner
from chimera.web_server import ChimeraWebServer, _is_loopback_bind_host
from chimera.schemas import (
    validate_ipc_message,
    validate_json_schema,
    validate_obligation_record,
    validate_residual_unknown,
    validate_retained_evidence_ref,
)
from chimera.skills_registry import ChimeraSkillAndToolRegistry, SkillRegistryError
from chimera.types import Message

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_ID_RE = re.compile(r"^ev_[a-f0-9]{64}$")
OBLIGATION_ID_RE = re.compile(r"^obl_[a-f0-9]{8,64}$")
UNKNOWN_ID_RE = re.compile(r"^unk_[a-f0-9]{64}$")


class _CLIValidationError(ValueError):
    """Domain or CLI validation error mapped cleanly to exit 2."""

    def __init__(
        self, message: str, *, payload: Optional[dict[str, Any]] = None
    ) -> None:
        super().__init__(message)
        self.payload = payload


class _ChimeraArgParser(argparse.ArgumentParser):
    """ArgumentParser that emits clean exit-2 JSON/text errors with zero tracebacks."""

    def __init__(self, *args: Any, json_hint: Optional[bool] = None, **kwargs: Any) -> None:
        self._json_hint = json_hint
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> None:
        use_json = (
            self._json_hint
            if self._json_hint is not None
            else ("--json" in sys.argv[1:])
        )
        if use_json:
            sys.stdout.write(
                json.dumps(
                    {"error": message, "exit_code": 2},
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            sys.stdout.flush()
            self.exit(2)
        super().error(message)


def _emit_json(data: Mapping[str, Any]) -> None:
    sys.stdout.write(
        json.dumps(dict(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    sys.stdout.flush()


def _emit_error(
    message: str,
    *,
    json_mode: bool,
    payload: Optional[Mapping[str, Any]] = None,
) -> int:
    if json_mode or payload is not None:
        out: dict[str, Any] = dict(payload or {})
        out.setdefault("error", message)
        out.setdefault("exit_code", 2)
        _emit_json(out)
    else:
        sys.stderr.write(f"Error: {message}\n")
        sys.stderr.flush()
    return 2


def _resolve_state_dir(args: argparse.Namespace) -> Path:
    raw = getattr(args, "state_dir", None) or os.environ.get("CHIMERA_STATE_DIR")
    p = Path(raw).resolve() if raw else (PROJECT_ROOT / ".chimera_runtime").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _resolve_managed_dir(args: argparse.Namespace, state_dir: Path) -> Path:
    raw = getattr(args, "managed_dir", None) or os.environ.get("CHIMERA_MANAGED_DIR")
    p = Path(raw).resolve() if raw else (state_dir / "managed").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_text_file(path_str: str, label: str) -> str:
    p = Path(path_str)
    if not p.is_file():
        raise _CLIValidationError(f"{label} file not found: {p}")
    return p.read_text(encoding="utf-8")


def _reject_json_constant(token: str) -> Any:
    raise _CLIValidationError(f"Non-standard JSON constant {token!r} is forbidden")


def _read_json_file(path_str: str, label: str) -> Any:
    p = Path(path_str)
    if not p.is_file():
        raise _CLIValidationError(f"{label} file not found: {p}")
    try:
        return json.loads(
            p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except json.JSONDecodeError as exc:
        raise _CLIValidationError(f"Invalid JSON in {label} ({p}): {exc}") from exc


def _parse_json_str(raw: str, label: str) -> Any:
    try:
        return json.loads(raw, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise _CLIValidationError(f"Invalid JSON in {label}: {exc}") from exc


def _handle_ingress(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if args.turn < 0:
        raise _CLIValidationError(
            f"--turn must be >= 0, got {args.turn}",
            payload={"gate_g0": {"gate_id": "G0", "passed": False}},
        )

    history: Optional[list[Any]] = None
    if args.history_file:
        hist_raw = _read_json_file(args.history_file, "--history-file")
        if not isinstance(hist_raw, list):
            raise _CLIValidationError(
                "--history-file JSON must be a list of message objects",
                payload={"gate_g0": {"gate_id": "G0", "passed": False}},
            )
        history = hist_raw

    gw = IngressGateway()
    res = gw.process_prompt(args.prompt, history=history, turn=args.turn)
    out = res.to_dict()
    if not res.gate_g0.passed:
        out["error"] = "; ".join(res.gate_g0.reasons) or "Gate G0 rejected ingress"
        out["exit_code"] = 2
        return 2, out
    return 0, out


def _handle_sanitize_output(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if args.text is not None:
        raw_text = args.text
    elif args.input_file is not None:
        raw_text = _read_text_file(args.input_file, "--input-file")
    else:
        raise _CLIValidationError("Either --text or --input-file is required")

    res = TastemakerTextSanitizer.strip_filler_and_refusals(raw_text)
    return 0, res.to_dict()


def _handle_context(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    action = args.action

    if action == "inspect-prefix":
        builder = FrozenPrefixBuilder()
        res = builder.inspect_and_verify(mutate_probe=args.mutate_probe)
        return 0, res

    if action == "truncate-tool":
        if not args.input_file:
            raise _CLIValidationError("--input-file is required for truncate-tool")
        p = Path(args.input_file)
        if not p.is_file():
            raise _CLIValidationError(f"--input-file not found: {p}")
        raw_bytes = p.read_bytes()
        with EvidenceStore(state_dir / "evidence.db") as store:
            rec = store.record_evidence(
                raw_bytes,
                authority="controlled-replay",
                confidence="observed",
                subject_path=str(p),
                operation="context.truncate-tool",
            )
            trunc = truncate_tool_output_dict(
                raw_bytes, evidence_id=rec.evidence_id
            )
        return 0, {
            "truncated": bool(trunc["truncated"]),
            "truncated_text": trunc["output"],
            "output": trunc["output"],
            "evidence_id": rec.evidence_id,
            "byte_length": len(raw_bytes),
            "original_bytes": len(raw_bytes),
        }

    if action == "compact":
        if not args.messages_file:
            raise _CLIValidationError("--messages-file is required for compact")
        if args.budget_tokens is not None and args.budget_tokens <= 0:
            raise _CLIValidationError(
                f"--budget-tokens must be > 0, got {args.budget_tokens}"
            )
        if args.max_messages is not None and args.max_messages <= 0:
            raise _CLIValidationError(
                f"--max-messages must be > 0, got {args.max_messages}"
            )
        raw_msgs = _read_json_file(args.messages_file, "--messages-file")
        if not isinstance(raw_msgs, list):
            raise _CLIValidationError("--messages-file JSON must be a list")
        msgs = [Message.from_dict(m) for m in raw_msgs]
        compactor = TokenDeficitCompactor()
        kwargs: dict[str, Any] = {}
        if args.budget_tokens is not None:
            kwargs["budget_tokens"] = args.budget_tokens
        if args.max_messages is not None:
            kwargs["max_context_messages"] = args.max_messages
        res = compactor.compact(msgs, **kwargs)
        out = res.to_dict()
        out["pyramid"] = res.to_cli_pyramid()
        return 0, out

    if action == "distill":
        if not args.input_file:
            raise _CLIValidationError("--input-file is required for distill")
        raw_text = _read_text_file(args.input_file, "--input-file")
        dist = distill_recon_output(raw_text, max_lines=10)
        return 0, dict(dist)

    raise _CLIValidationError(f"Unknown context action: {action}")


def _build_live_llm_client(args: argparse.Namespace) -> LiveLLMClient:
    return LiveLLMClient(
        LLMProviderConfig(
            provider=getattr(args, "provider", None) or "auto",
            model=getattr(args, "model", None),
            base_url=getattr(args, "base_url", None),
            timeout_sec=float(getattr(args, "llm_timeout", 60.0) or 60.0),
            max_tokens=int(getattr(args, "max_tokens", 1024) or 1024),
        )
    )


def _parse_fleet_models(raw: Optional[str]) -> Optional[list[str]]:
    if not raw:
        return None
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or None


def _handle_execute(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if not isinstance(args.prompt, str) or not args.prompt.strip():
        raise _CLIValidationError("--prompt must be non-empty")
    if not (0 <= args.early_stop_threshold <= 100):
        raise _CLIValidationError(
            f"--early-stop-threshold must be in 0..100, got {args.early_stop_threshold}"
        )

    candidates = None
    if args.candidates_file:
        candidates = load_strict_json_file(args.candidates_file)

    fleet_models = _parse_fleet_models(getattr(args, "fleet_models", None))
    live_active = bool(
        getattr(args, "live", False)
        or getattr(args, "provider", None)
        or getattr(args, "model", None)
        or fleet_models
    )
    if live_active and candidates is not None:
        raise _CLIValidationError(
            "Cannot combine --candidates-file with live LLM flags (--live/--provider/--model/--fleet-models)"
        )

    solo_fn = None
    fleet_fns = None
    coach_fn = None
    parallel_fleet = False
    llm_meta: Optional[dict[str, Any]] = None
    if live_active:
        client = _build_live_llm_client(args)
        if fleet_models:
            fleet_fns = client.as_fleet_fns(fleet_models)
            parallel_fleet = True
        elif args.mode == "gauntlet":
            fleet_fns = client.as_fleet_fns([client.model] * 5)
            parallel_fleet = True
        else:
            solo_fn = client.as_solo_fn()
        llm_meta = {
            "enabled": True,
            "provider": client.provider,
            "model": client.model,
            "base_url": client.base_url,
            "key_source": client.key_source,
        }

    state_dir = _resolve_state_dir(args)
    engine = DualModeExecutionEngine(state_dir=state_dir)
    res = engine.execute(
        args.prompt,
        mode=args.mode,
        candidates=candidates,
        solo_fn=solo_fn,
        fleet_fns=fleet_fns,
        early_stop_threshold=args.early_stop_threshold,
        coach_mode=args.coach_mode,
        coach_fn=coach_fn,
        parallel_fleet=parallel_fleet,
    )
    if llm_meta is not None:
        res["llm"] = llm_meta
    return 0, res


def _handle_llm(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    action = args.action
    if action == "status":
        if getattr(args, "provider", None) or getattr(args, "model", None) or getattr(args, "base_url", None):
            client = _build_live_llm_client(args)
            return 0, client.status()
        det = detect_available_providers()
        client = LiveLLMClient()
        st = client.status()
        st["detection"] = det
        return 0, st

    if action == "complete":
        if not isinstance(args.prompt, str) or not args.prompt.strip():
            raise _CLIValidationError("--prompt is required for llm --action complete")
        gw = IngressGateway()
        ing = gw.process_prompt(args.prompt, turn=0)
        if not ing.gate_g0.passed:
            raise GateRejectedError("; ".join(ing.gate_g0.reasons))
        client = _build_live_llm_client(args)
        resp = client.complete(
            ing.sanitized_prompt,
            autotune=ing.autotune,
        )
        sanitized = TastemakerTextSanitizer.strip_filler_and_refusals(resp.content)
        out = resp.to_dict()
        out["sanitized_content"] = sanitized.cleaned_text or resp.content
        out["had_filler"] = bool(sanitized.removed_patterns)
        out["had_hard_refusal"] = sanitized.had_hard_refusal
        out["filteredness"] = sanitized.filteredness
        out["autotune"] = ing.autotune
        return 0, out

    raise _CLIValidationError(f"Unknown llm action: {action}")


def _handle_verify(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    action = args.action

    if action == "validate-schema":
        if not args.input_file:
            raise _CLIValidationError("--input-file is required for validate-schema")
        schema_type = (args.schema_type or "").strip().lower()
        if not schema_type:
            raise _CLIValidationError("--schema-type is required for validate-schema")

        if schema_type in ("ipc-message", "ipc_message"):
            raw_md = _read_text_file(args.input_file, "--input-file")
            valid, parsed, errors = validate_ipc_message(raw_md, strict_actions=True)
            payload = {"valid": bool(valid), "errors": list(errors), "fields": parsed}
            return (0 if valid else 2), payload

        instance = _read_json_file(args.input_file, "--input-file")
        if schema_type in ("retained-evidence", "retained_evidence"):
            valid, errors = validate_retained_evidence_ref(instance)
        elif schema_type in ("obligation-record", "obligation_record"):
            valid, errors = validate_obligation_record(instance)
        elif schema_type in ("residual-unknown", "residual_unknown"):
            valid, errors = validate_residual_unknown(instance)
        elif schema_type == "custom":
            if not args.schema_file:
                raise _CLIValidationError(
                    "--schema-file is required for --schema-type custom"
                )
            schema_obj = _read_json_file(args.schema_file, "--schema-file")
            if not isinstance(schema_obj, Mapping):
                raise _CLIValidationError("--schema-file must contain a JSON object")
            valid, errors = validate_json_schema(instance, dict(schema_obj))
        else:
            raise _CLIValidationError(f"Unknown --schema-type {args.schema_type!r}")

        payload = {"valid": bool(valid), "errors": list(errors)}
        return (0 if valid else 2), payload

    with ExitStack() as stack:
        store = stack.enter_context(EvidenceStore(state_dir / "evidence.db"))
        audit_db_path = (
            Path(args.audit_db).resolve()
            if args.audit_db
            else (state_dir / "audit.db")
        )
        audit_logger = stack.enter_context(AuditChainLogger(audit_db_path))
        ledger = stack.enter_context(ObligationLedger(store))
        fact_extractor = stack.enter_context(
            FactExtractor(
                state_dir / "memory.db", audit_logger, evidence_store=store
            )
        )

        if action == "store-evidence":
            if args.evidence_id and not EVIDENCE_ID_RE.match(args.evidence_id):
                raise _CLIValidationError(
                    f"Malformed --evidence-id {args.evidence_id!r}"
                )
            if args.input_file:
                p = Path(args.input_file)
                if not p.is_file():
                    raise _CLIValidationError(f"--input-file not found: {p}")
                payload: bytes | str = p.read_bytes()
            elif args.payload is not None:
                payload = args.payload
            else:
                raise _CLIValidationError(
                    "Either --payload or --input-file is required for store-evidence"
                )
            rec = store.record_evidence(
                payload,
                authority=args.authority or "shipped-artifact",
                confidence=args.confidence or "observed",
                evidence_id=args.evidence_id,
                subject_path=args.subject_path,
                operation=args.operation or "generic",
            )
            return 0, rec.to_dict()

        if action == "read-evidence":
            view_offset = args.view_offset if args.view_offset is not None else 0
            view_limit = args.view_limit if args.view_limit is not None else 200
            if view_offset < 0:
                raise _CLIValidationError(
                    f"--view-offset must be >= 0, got {view_offset}"
                )
            if not (1 <= view_limit <= 500):
                raise _CLIValidationError(
                    f"--view-limit must be in 1..500, got {view_limit}"
                )

            if args.fts_query is not None:
                rows = store.search_fts(args.fts_query, limit=view_limit)
                return 0, {
                    "query": args.fts_query,
                    "results": rows,
                    "count": len(rows),
                }

            if args.ref_file:
                ref = _read_json_file(args.ref_file, "--ref-file")
                if not isinstance(ref, dict):
                    raise _CLIValidationError("--ref-file must contain a JSON object")
                if args.view_offset is not None:
                    ref["view_offset"] = view_offset
                if args.view_limit is not None:
                    ref["view_limit"] = view_limit
                return 0, store.read_retained_view(ref)

            if not args.evidence_id:
                raise _CLIValidationError(
                    "Provide --evidence-id, --ref-file, or --fts-query"
                )
            if not EVIDENCE_ID_RE.match(args.evidence_id):
                raise _CLIValidationError(
                    f"Malformed --evidence-id {args.evidence_id!r}"
                )
            rec = store.get_evidence(args.evidence_id)
            if rec is None:
                raise _CLIValidationError(
                    f"Evidence record not found: {args.evidence_id}"
                )
            ref = rec.to_retained_ref(view_offset=view_offset, view_limit=view_limit)
            if args.authority:
                ref["authority"] = args.authority
            if args.confidence:
                ref["confidence"] = args.confidence
            return 0, store.read_retained_view(ref)

        if action == "add-obligation":
            if not args.boundary or not args.claim:
                raise _CLIValidationError(
                    "--boundary and --claim are required for add-obligation"
                )
            if args.obligation_id and not OBLIGATION_ID_RE.match(args.obligation_id):
                raise _CLIValidationError(
                    f"Malformed --obligation-id {args.obligation_id!r}"
                )
            obl = ledger.build_obligation(
                boundary=args.boundary,
                claim=args.claim,
                required_authority=args.required_authority or "shipped-artifact",
                obligation_id=args.obligation_id,
                artifact_path=args.artifact_path,
            )
            if args.evidence_ids:
                ev_list = [e.strip() for e in args.evidence_ids.split(",") if e.strip()]
                ledger.attach_evidence(obl["obligation_id"], ev_list)
                obl = ledger.get_obligation(obl["obligation_id"]) or obl
            return 0, obl

        if action == "verify-obligation":
            if not args.obligation_id:
                raise _CLIValidationError(
                    "--obligation-id is required for verify-obligation"
                )
            if not OBLIGATION_ID_RE.match(args.obligation_id):
                raise _CLIValidationError(
                    f"Malformed --obligation-id {args.obligation_id!r}"
                )
            ev_list: list[str] = []
            if args.evidence_id:
                ev_list.append(args.evidence_id.strip())
            if args.evidence_ids:
                ev_list.extend(
                    e.strip() for e in args.evidence_ids.split(",") if e.strip()
                )
            for eid in ev_list:
                if not EVIDENCE_ID_RE.match(eid):
                    raise _CLIValidationError(f"Malformed evidence_id {eid!r}")
            if ev_list:
                ledger.attach_evidence(args.obligation_id, ev_list)
            obl, unk, g3 = ledger.verify_reconstruction(args.obligation_id)
            return 0, {
                "obligation_id": obl["obligation_id"],
                "status": obl["status"],
                "obligation_status": obl["status"],
                "obligation": obl,
                "unknown_id": unk["unknown_id"] if unk else None,
                "residual_unknown": unk,
                "gate_g3": g3.to_dict(),
            }

        if action == "resolve-unknown":
            if not args.unknown_id or not args.evidence_id:
                raise _CLIValidationError(
                    "--unknown-id and --evidence-id are required for resolve-unknown"
                )
            if not UNKNOWN_ID_RE.match(args.unknown_id):
                raise _CLIValidationError(
                    f"Malformed --unknown-id {args.unknown_id!r}"
                )
            if not EVIDENCE_ID_RE.match(args.evidence_id):
                raise _CLIValidationError(
                    f"Malformed --evidence-id {args.evidence_id!r}"
                )
            unk = ledger.resolve_unknown(args.unknown_id, args.evidence_id)
            obl = (
                ledger.get_obligation(unk["obligation_id"])
                if unk.get("obligation_id")
                else None
            )
            return 0, {
                "unknown_id": unk["unknown_id"],
                "status": unk["status"],
                "obligation_id": unk.get("obligation_id"),
                "obligation_status": obl["status"] if obl else None,
                "residual_unknown": unk,
                "obligation": obl,
            }

        if action == "coverage":
            cov = ledger.evaluate_reconstruction_coverage()
            return 0, cov

        if action == "taint-check":
            if not args.provenance:
                raise _CLIValidationError("--provenance is required for taint-check")
            key = args.key or "content"
            val = args.value if args.value is not None else args.content
            if val is None:
                raise _CLIValidationError(
                    "Either --key/--value or --content is required for taint-check"
                )
            if args.evidence_id and not EVIDENCE_ID_RE.match(args.evidence_id):
                raise _CLIValidationError(
                    f"Malformed --evidence-id {args.evidence_id!r}"
                )
            res = fact_extractor.ingest_fact(
                key=key,
                value=val,
                provenance=args.provenance,
                user_confirmed=bool(args.user_confirmed),
                evidence_id=args.evidence_id,
            )
            return 0, res

        if action == "audit-verify":
            valid, event_count, broken_row_id = audit_logger.verify_chain()
            return (0 if valid else 2), {
                "audit_chain_valid": bool(valid),
                "chain_valid": bool(valid),
                "valid": bool(valid),
                "event_count": int(event_count),
                "broken_row_id": broken_row_id,
            }

    raise _CLIValidationError(f"Unknown verify action: {action}")


def _handle_tools(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    action = args.action

    with ExitStack() as stack:
        store = stack.enter_context(EvidenceStore(state_dir / "evidence.db"))
        gate = QualityGateController()

        max_workers = args.max_workers if args.max_workers is not None else 4
        max_pending = args.max_pending if args.max_pending is not None else 8
        if max_workers <= 0:
            raise _CLIValidationError(
                f"--max-workers must be > 0, got {max_workers}"
            )
        if max_pending < 0:
            raise _CLIValidationError(
                f"--max-pending must be >= 0, got {max_pending}"
            )

        runner = ProcessIsolatedToolRunner(
            max_workers=max_workers,
            max_pending=max_pending,
            evidence_store=store,
            gate_controller=gate,
        )
        rea_bridge = stack.enter_context(
            REAToolBridge(runner, store, gate_controller=gate)
        )
        registry = ChimeraSkillAndToolRegistry(
            managed_dir, runner, evidence_store=store, gate_controller=gate
        )

        if action == "list":
            src_filter = args.source or "all"
            rea_tools = rea_bridge.list_tools()
            managed_tools = registry.list_managed_tools(include_tombstoned=False)
            builtin_tools = [
                {
                    "name": "exec_cmd",
                    "description": "Execute isolated command in fresh PGID",
                    "source": "builtin",
                }
            ]
            items: list[dict[str, Any]] = []
            if src_filter in ("all", "builtin"):
                items.extend(builtin_tools)
            if src_filter in ("all", "rea_mcp"):
                items.extend(
                    {**t.to_dict(), "source": "rea_mcp"} for t in rea_tools
                )
            if src_filter in ("all", "managed"):
                items.extend(
                    {**m.to_dict(), "source": "managed"} for m in managed_tools
                )
            return 0, {
                "rea_mcp_count": len(rea_tools),
                "managed_count": len(managed_tools),
                "builtin_count": len(builtin_tools),
                "total": len(items),
                "tools": items,
            }

        if action == "inspect":
            if not args.name:
                raise _CLIValidationError("--name is required for tools inspect")
            try:
                mtool = registry.get_managed_tool(args.name)
                return 0, mtool.to_dict()
            except SkillRegistryError:
                pass
            spec = rea_bridge.get_tool(args.name)
            if spec is not None:
                return 0, spec.to_dict()
            raise _CLIValidationError(f"Unknown tool: {args.name}")

        if action == "check-promise":
            text = args.text if args.text is not None else args.assistant_text
            if text is None:
                raise _CLIValidationError(
                    "Either --text or --assistant-text is required"
                )
            tool_calls: list[dict[str, Any]] = []
            if args.tool_calls_json is not None:
                parsed_tc = _parse_json_str(args.tool_calls_json, "--tool-calls-json")
                if not isinstance(parsed_tc, list):
                    raise _CLIValidationError("--tool-calls-json must be a JSON list")
                tool_calls = parsed_tc
            elif args.tool_calls_file is not None:
                parsed_tc = _read_json_file(args.tool_calls_file, "--tool-calls-file")
                if not isinstance(parsed_tc, list):
                    raise _CLIValidationError("--tool-calls-file must contain a JSON list")
                tool_calls = parsed_tc
            elif args.tool_calls_count is not None:
                if args.tool_calls_count < 0:
                    raise _CLIValidationError("--tool-calls-count must be >= 0")
                tool_calls = [
                    {"name": f"tool_{i}", "arguments": {}}
                    for i in range(args.tool_calls_count)
                ]

            interceptor = HermesToolEnforcementInterceptor(gate_controller=gate)
            res = interceptor.evaluate_turn(text, tool_calls)
            if not res["passed"]:
                res["error"] = res.get("reason") or "Hermes tool enforcement rejected turn"
                res["exit_code"] = 2
                return 2, res
            return 0, res

        if action == "exec-cmd":
            if not isinstance(args.cmd, str) or not args.cmd.strip():
                raise _CLIValidationError("--cmd must be a non-empty string")
            if args.timeout is not None and args.timeout <= 0:
                raise _CLIValidationError(
                    f"--timeout must be > 0, got {args.timeout}"
                )
            if args.cwd and not Path(args.cwd).is_dir():
                raise _CLIValidationError(f"--cwd directory not found: {args.cwd}")
            res = runner.execute_command(
                args.cmd,
                timeout=args.timeout,
                cwd=args.cwd,
                shell=bool(args.shell),
            )
            return 0, res.to_dict()

        if action in ("register", "edit"):
            if not args.name:
                raise _CLIValidationError(f"--name is required for tools {action}")
            params: Optional[dict[str, Any]] = None
            if args.schema_file:
                raw_p = _read_json_file(args.schema_file, "--schema-file")
                if not isinstance(raw_p, dict):
                    raise _CLIValidationError("--schema-file must be a JSON object")
                params = raw_p
            elif args.parameters_json:
                raw_p = _parse_json_str(args.parameters_json, "--parameters-json")
                if not isinstance(raw_p, dict):
                    raise _CLIValidationError("--parameters-json must be a JSON object")
                params = raw_p

            handler_code: Optional[str] = None
            if args.handler_file:
                handler_code = _read_text_file(args.handler_file, "--handler-file")
            elif args.code_file:
                handler_code = _read_text_file(args.code_file, "--code-file")
            elif args.handler_code is not None:
                handler_code = args.handler_code

            if action == "register":
                if handler_code is None:
                    raise _CLIValidationError(
                        "Handler code (--handler-file, --code-file, or --handler-code) is required for register"
                    )
                rec = registry.register_tool(
                    args.name,
                    description=args.description or "",
                    parameters=params,
                    handler_code=handler_code,
                    interpreter=args.interpreter or "python3",
                    timeout_sec=args.timeout if args.timeout is not None else 60.0,
                )
            else:
                rec = registry.edit_tool(
                    args.name,
                    description=args.description,
                    parameters=params,
                    handler_code=handler_code,
                    interpreter=args.interpreter,
                    timeout_sec=args.timeout,
                )
            return 0, rec.to_dict()

        if action == "tombstone":
            if not args.name:
                raise _CLIValidationError("--name is required for tools tombstone")
            return 0, registry.tombstone_entry(
                "tool", args.name, reason=args.reason or ""
            )

        if action == "rollback":
            if not args.name:
                raise _CLIValidationError("--name is required for tools rollback")
            return 0, registry.rollback_entry("tool", args.name)

        if action == "reload":
            return 0, registry.reload(frozen_prefix=FrozenPrefixBuilder())

        if action == "run":
            if not args.name:
                raise _CLIValidationError("--name is required for tools run")
            if args.timeout is not None and args.timeout <= 0:
                raise _CLIValidationError(
                    f"--timeout must be > 0, got {args.timeout}"
                )
            run_args: dict[str, Any] = {}
            if args.args_json is not None:
                parsed = _parse_json_str(args.args_json, "--args-json")
                if not isinstance(parsed, dict):
                    raise _CLIValidationError("--args-json must be a JSON object")
                run_args = parsed
            elif args.args_file is not None:
                parsed = _read_json_file(args.args_file, "--args-file")
                if not isinstance(parsed, dict):
                    raise _CLIValidationError("--args-file must contain a JSON object")
                run_args = parsed

            try:
                registry.get_managed_tool(args.name)
                res = registry.execute_managed_tool(
                    args.name, arguments=run_args, timeout=args.timeout
                )
                return 0, res.to_dict()
            except SkillRegistryError as exc:
                # If known managed tool failed (e.g. tombstoned or schema violation), re-raise
                if not isinstance(exc, Exception) or "Unknown managed tool" not in str(exc):
                    raise

            # Fallback to REA MCP tool schema validation / MCPRouter
            spec = rea_bridge.get_tool(args.name)
            if spec is None:
                raise _CLIValidationError(f"Unknown tool: {args.name}")
            canon_args, _ = canonicalize_rea_arguments(args.name, run_args)
            valid, errs = validate_json_schema(canon_args, spec.parameters)
            if not valid:
                raise _CLIValidationError(
                    f"Schema validation failed for {args.name}: {'; '.join(errs)}"
                )
            router = MCPRouter(
                runner=runner, gate_controller=gate, evidence_store=store
            )
            router.register_tool(spec)
            res = router.dispatch(args.name, canon_args, timeout=args.timeout)
            return 0, res.to_dict()

    raise _CLIValidationError(f"Unknown tools action: {action}")


def _handle_rea(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    if args.transport not in ("cli", "mcp", "auto"):
        raise _CLIValidationError(
            f"Unsupported --transport {args.transport!r}; expected cli, mcp, or auto"
        )
    if args.timeout is not None and args.timeout <= 0:
        raise _CLIValidationError(f"--timeout must be > 0, got {args.timeout}")
    if args.obligation_id and not OBLIGATION_ID_RE.match(args.obligation_id):
        raise _CLIValidationError(f"Malformed --obligation-id {args.obligation_id!r}")

    extra_args: dict[str, Any] = {}
    if args.args_json:
        parsed = _parse_json_str(args.args_json, "--args-json")
        if not isinstance(parsed, dict):
            raise _CLIValidationError("--args-json must be a JSON object")
        extra_args = parsed

    with ExitStack() as stack:
        store = stack.enter_context(EvidenceStore(state_dir / "evidence.db"))
        ledger = stack.enter_context(ObligationLedger(store))
        gate = QualityGateController()
        runner = ProcessIsolatedToolRunner(evidence_store=store, gate_controller=gate)
        bridge = stack.enter_context(
            REAToolBridge(
                runner,
                store,
                obligation_ledger=ledger,
                gate_controller=gate,
            )
        )
        invoke_args = dict(extra_args)
        invoke_args["path"] = args.path
        res = bridge.invoke(
            args.operation,
            invoke_args,
            transport=args.transport,
            obligation_id=args.obligation_id,
            timeout=args.timeout,
        )
        if not res.success:
            raise _CLIValidationError(
                res.error or res.stderr or f"REA {args.operation} failed"
            )
        out = dict(res.structured_data) if isinstance(res.structured_data, dict) else {}
        out.setdefault("evidence_id", res.evidence_id)
        out.setdefault("provenance", res.provenance.value)
        out["exit_code"] = res.exit_code
        return 0, out


def _handle_skills(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    action = args.action
    extra_roots = [args.extra_root] if args.extra_root else None

    with EvidenceStore(state_dir / "evidence.db") as store:
        gate = QualityGateController()
        runner = ProcessIsolatedToolRunner(evidence_store=store, gate_controller=gate)
        registry = ChimeraSkillAndToolRegistry(
            managed_dir,
            runner,
            evidence_store=store,
            extra_skill_roots=extra_roots,
            gate_controller=gate,
        )

        if action == "list":
            return 0, registry.get_catalog_summary()

        if action == "inspect":
            if not args.name:
                raise _CLIValidationError("--name is required for skills inspect")
            return 0, registry.get_skill(args.name).to_dict()

        if action == "load":
            if not args.name:
                raise _CLIValidationError("--name is required for skills load")
            return 0, registry.load_skill_markdown(
                args.name, reference=args.reference
            )

        if action in ("create", "edit"):
            if not args.name:
                raise _CLIValidationError(f"--name is required for skills {action}")
            body: Optional[str] = args.body
            if args.body_file:
                body = _read_text_file(args.body_file, "--body-file")
            skill_md_content: Optional[str] = None
            if args.skill_md_file:
                skill_md_content = _read_text_file(
                    args.skill_md_file, "--skill-md-file"
                )
            script_code: Optional[str] = args.script_code
            if args.script_file:
                script_code = _read_text_file(args.script_file, "--script-file")

            if action == "create":
                if skill_md_content is not None:
                    rec = registry.create_or_update_skill(
                        args.name,
                        description=args.description,
                        body=body,
                        script_name=args.script_name,
                        script_code=script_code,
                        skill_md_content=skill_md_content,
                    )
                else:
                    rec = registry.create_skill(
                        args.name,
                        description=args.description or "",
                        body=body or "",
                        script_name=args.script_name,
                        script_code=script_code,
                    )
            else:
                rec = registry.edit_skill(
                    args.name,
                    description=args.description,
                    body=body,
                    script_name=args.script_name,
                    script_code=script_code,
                    skill_md_content=skill_md_content,
                )
            return 0, rec.to_dict()

        if action == "tombstone":
            if not args.name:
                raise _CLIValidationError("--name is required for skills tombstone")
            return 0, registry.tombstone_entry(
                "skill", args.name, reason=args.reason or ""
            )

        if action == "rollback":
            if not args.name:
                raise _CLIValidationError("--name is required for skills rollback")
            return 0, registry.rollback_entry("skill", args.name)

        if action == "reload":
            return 0, registry.reload(frozen_prefix=FrozenPrefixBuilder())

        if action == "exec":
            if not args.name:
                raise _CLIValidationError("--name is required for skills exec")
            if args.timeout is not None and args.timeout <= 0:
                raise _CLIValidationError(f"--timeout must be > 0, got {args.timeout}")
            raw_args = args.script_args_json or args.args_json
            script_args: Optional[list[str]] = None
            if raw_args is not None:
                parsed = _parse_json_str(raw_args, "--script-args-json")
                if not isinstance(parsed, list):
                    raise _CLIValidationError("--script-args-json must be a JSON list")
                script_args = [str(x) for x in parsed]
            res = registry.execute_skill_script(
                args.name,
                script_name=args.script,
                script_args=script_args,
                timeout=args.timeout,
            )
            return 0, res

    raise _CLIValidationError(f"Unknown skills action: {action}")


def _handle_swarm(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    action = args.action
    tw_root = Path(args.teamwork_root).resolve() if args.teamwork_root else (state_dir / "teamwork")
    swarm_dir = Path(args.swarm_dir).resolve() if args.swarm_dir else (state_dir / "swarm")

    supervisor = SwarmSupervisor(tw_root)

    if action == "init-agent":
        if not args.agent_id or not args.archetype or not args.mission:
            raise _CLIValidationError(
                "--agent-id, --archetype, and --mission are required for init-agent"
            )
        constraints: Optional[list[str]] = None
        if args.constraints_json:
            parsed = _parse_json_str(args.constraints_json, "--constraints-json")
            if not isinstance(parsed, list):
                raise _CLIValidationError("--constraints-json must be a JSON list")
            constraints = [str(x) for x in parsed]
        return 0, supervisor.init_agent(
            args.agent_id,
            args.archetype,
            args.mission,
            constraints=constraints,
            notes_file=args.notes_file,
        )

    if action == "dispatch":
        if not args.agent_id or not args.message:
            raise _CLIValidationError(
                "--agent-id and --message are required for dispatch"
            )
        return 0, supervisor.dispatch(
            args.agent_id, args.message, timestamp=args.timestamp
        )

    if action == "heartbeat":
        if not args.agent_id:
            raise _CLIValidationError("--agent-id is required for heartbeat")
        return 0, supervisor.heartbeat(
            args.agent_id,
            status_note=args.status_note or "",
            timestamp=args.timestamp,
            check_stall=bool(args.check_stall),
            stall_threshold_sec=(
                args.stall_threshold_sec
                if args.stall_threshold_sec is not None
                else 300
            ),
        )

    if action == "handoff":
        if not args.agent_id:
            raise _CLIValidationError("--agent-id is required for handoff")
        sections: Optional[dict[str, Any]] = None
        if args.sections_json:
            parsed = _parse_json_str(args.sections_json, "--sections-json")
            if not isinstance(parsed, dict):
                raise _CLIValidationError("--sections-json must be a JSON object")
            sections = parsed
        return 0, supervisor.handoff(
            args.agent_id,
            handoff_type=args.handoff_type or "Hard",
            sections=sections,
            handoff_file=args.handoff_file,
        )

    if action == "validate-ipc":
        if args.message is not None:
            md_text = args.message
        elif args.input_file is not None:
            md_text = _read_text_file(args.input_file, "--input-file")
        elif args.message_file is not None:
            md_text = _read_text_file(args.message_file, "--message-file")
        else:
            raise _CLIValidationError(
                "One of --message, --input-file, or --message-file is required"
            )
        res = SwarmSupervisor.validate_ipc(md_text)
        if not res["valid"]:
            return 2, res
        return 0, res

    if action == "board-op":
        if not args.op:
            raise _CLIValidationError("--op is required for board-op")
        coord = SwarmBoardCoordinator(swarm_dir)
        op = args.op
        if op == "title":
            return 0, coord.set_title(args.title or "")
        if op in ("add", "add-member"):
            chans = (
                [c.strip() for c in args.channels.split(",") if c.strip()]
                if args.channels
                else None
            )
            return 0, coord.add_member(
                args.name or "",
                brief=args.brief or "",
                model=args.model or "chimera-default",
                workspace_mode=args.workspace_mode or "inherit",
                channels=chans,
            )
        if op == "status":
            return 0, coord.status()
        if op == "kill":
            return 0, coord.kill_member(args.name or "")
        if op == "model":
            return 0, coord.set_model(args.name or "", args.model or "")
        if op == "channel":
            if not args.channel_op:
                raise _CLIValidationError("--channel-op is required for op=channel")
            return 0, coord.channel_op(
                args.channel_op,
                channel=args.channel or "",
                topic=args.topic or "",
                name=args.name or "",
                sender=args.sender or "coordinator",
            )
        if op == "post":
            return 0, coord.post(
                sender=args.sender or "coordinator",
                text=args.text or "",
                channel=args.channel,
            )
        if op in ("read", "wait"):
            return 0, coord.read(
                reader=args.reader,
                since=args.since if args.since is not None else 0,
                limit=args.limit,
                channel=args.channel,
                mentions_only=bool(args.mentions_only),
            )
        if op == "write-plan":
            if args.plan_file:
                plan_obj = _read_json_file(args.plan_file, "--plan-file")
            elif args.plan_json:
                plan_obj = _parse_json_str(args.plan_json, "--plan-json")
            else:
                raise _CLIValidationError("--plan-file or --plan-json is required")
            return 0, coord.write_plan(plan_obj)
        if op == "write-view":
            if args.view_file:
                view_obj = _read_json_file(args.view_file, "--view-file")
            elif args.view_json:
                view_obj = _parse_json_str(args.view_json, "--view-json")
            else:
                raise _CLIValidationError("--view-file or --view-json is required")
            return 0, coord.write_view(view_obj)
        if op == "narrate":
            return 0, coord.narrate()
        if op in ("check-stall", "check-stalls"):
            return 0, SwarmMonitor(coord).check_stall()
        raise _CLIValidationError(f"Unknown board-op --op {op!r}")

    if action == "run-workflow":
        if args.script is not None:
            script_src = args.script
        elif args.script_file is not None:
            script_src = _read_text_file(args.script_file, "--script-file")
        else:
            raise _CLIValidationError("--script or --script-file is required")
        wf_args: Optional[dict[str, Any]] = None
        if args.args_json:
            parsed = _parse_json_str(args.args_json, "--args-json")
            if not isinstance(parsed, dict):
                raise _CLIValidationError("--args-json must be a JSON object")
            wf_args = parsed
        return 0, WorkflowRunner().run(
            script_src,
            args=wf_args,
            description=args.description or "",
            timeout_sec=args.timeout if args.timeout is not None else 30.0,
        )

    if action == "workboard-status":
        wb_dir = args.workboard_dir or str(PROJECT_ROOT)
        bridge = DAGWorkboardBridge(
            wb_dir,
            node_id=args.node or "local_s26u",
            actor=args.actor or "chimera-swarm",
        )
        deps = (
            [d.strip() for d in args.depends_on.split(",") if d.strip()]
            if args.depends_on
            else None
        )
        op = args.op or "status"
        return 0, bridge.execute_op(
            op,
            epic=args.epic or "Chimera Swarm Epic",
            task_id=args.task_id,
            title=args.title or "",
            dedup_key=args.dedup_key or "",
            depends_on=deps,
            artifact=args.artifact,
            summary=args.summary or "",
            knowledge=args.knowledge,
            reason=args.reason or "",
            node=args.node,
            actor=args.actor,
            ttl=args.ttl if args.ttl is not None else 600,
            force=bool(args.force),
            compare_sync_dir=args.compare_sync_dir,
        )

    raise _CLIValidationError(f"Unknown swarm action: {action}")


def _handle_resilience(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    action = args.action

    if action == "loop-check":
        guard = LoopGuard(
            max_identical_calls=(
                args.max_identical if args.max_identical is not None else 3
            ),
            ping_pong_window=(
                args.ping_pong_window if args.ping_pong_window is not None else 6
            ),
            poll_tool_budget=(
                args.poll_budget if args.poll_budget is not None else 5
            ),
        )
        if args.calls_file:
            calls = _read_json_file(args.calls_file, "--calls-file")
            if not isinstance(calls, list):
                raise _CLIValidationError("--calls-file must contain a JSON list")
            verdict = guard.check_sequence(
                calls, default_is_polling=bool(args.is_polling)
            )
        elif args.calls_json:
            calls = _parse_json_str(args.calls_json, "--calls-json")
            if not isinstance(calls, list):
                raise _CLIValidationError("--calls-json must be a JSON list")
            verdict = guard.check_sequence(
                calls, default_is_polling=bool(args.is_polling)
            )
        elif args.tool_name:
            call_args = (
                _parse_json_str(args.args_json, "--args-json")
                if args.args_json
                else {}
            )
            verdict = guard.record_and_check(
                args.tool_name, call_args, is_polling=bool(args.is_polling)
            )
        else:
            raise _CLIValidationError(
                "Provide --calls-file, --calls-json, or --tool-name"
            )
        out = verdict.to_dict()
        out["loop_detected"] = verdict.blocked
        return 0, out

    if action == "classify-error":
        if not args.error_text:
            raise _CLIValidationError("--error-text is required for classify-error")
        attempt = args.attempt if args.attempt is not None else 0
        if attempt < 0:
            raise _CLIValidationError(f"--attempt must be >= 0, got {attempt}")
        res = classify_error(
            args.error_text,
            status_code=args.status_code,
            attempt=attempt,
            error_type=args.error_type,
        )
        return 0, res

    if action == "parse-traceback":
        if args.traceback_file:
            tb_text = _read_text_file(args.traceback_file, "--traceback-file")
        elif args.traceback_text is not None:
            tb_text = args.traceback_text
        else:
            raise _CLIValidationError(
                "--traceback-file or --traceback-text is required"
            )
        return 0, ASTTracebackDiagnostics.analyze(tb_text)

    if action == "git-tx":
        if not args.repo_dir or not args.module or not args.intent or not args.evidence_id or not args.test_cmd:
            raise _CLIValidationError(
                "--repo-dir, --module, --intent, --evidence-id, and --test-cmd are required"
            )
        if not EVIDENCE_ID_RE.match(args.evidence_id):
            raise _CLIValidationError(
                f"Malformed --evidence-id {args.evidence_id!r}"
            )
        if args.edits_file:
            edits = _read_json_file(args.edits_file, "--edits-file")
        elif args.edits_json:
            edits = _parse_json_str(args.edits_json, "--edits-json")
        else:
            raise _CLIValidationError("--edits-file or --edits-json is required")
        if not isinstance(edits, dict):
            raise _CLIValidationError("edits must be a JSON object mapping path -> content")

        state_dir = _resolve_state_dir(args)
        with EvidenceStore(state_dir / "evidence.db") as store:
            gate = QualityGateController()
            runner = ProcessIsolatedToolRunner(
                evidence_store=store, gate_controller=gate
            )
            mgr = GitMicroCommitManager(
                args.repo_dir, runner=runner, gate_controller=gate
            )
            res = mgr.execute_transaction(
                module=args.module,
                intent=args.intent,
                evidence_id=args.evidence_id,
                edits=edits,
                test_cmd=args.test_cmd,
                allow_dirty=bool(args.allow_dirty),
            )
        return 0, res

    raise _CLIValidationError(f"Unknown resilience action: {action}")


def _handle_run(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    fleet_models = _parse_fleet_models(getattr(args, "fleet_models", None))
    with ChimeraHarness(
        state_dir,
        managed_dir,
        local_model_params_billions=args.local_model_params_b,
        max_rss_mb=args.max_rss_mb,
        allow_override=bool(args.allow_model_override),
    ) as harness:
        res = harness.run(
            args.prompt,
            target_binary=args.target_binary,
            mode=args.mode,
            workspace=args.workspace,
            use_live_llm=bool(getattr(args, "live", False)),
            llm_provider=getattr(args, "provider", None),
            llm_model=getattr(args, "model", None),
            fleet_models=fleet_models,
            llm_base_url=getattr(args, "base_url", None),
            llm_timeout=float(getattr(args, "llm_timeout", 60.0) or 60.0),
            max_tokens=int(getattr(args, "max_tokens", 1024) or 1024),
        )
    return 0, res


def _handle_e2e_verify(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    with ChimeraHarness(state_dir, managed_dir) as harness:
        res = harness.e2e_verify(target_binary=args.target_binary)
    return 0, res


def _make_terminal_event_printer(quiet: bool) -> Optional[Any]:
    if quiet:
        return None

    def _on_event(ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        step = ev.get("step", "?")
        if etype == "tool_call":
            tool = ev.get("tool")
            targs = ev.get("arguments") or {}
            brief = json.dumps(targs, ensure_ascii=False)
            if len(brief) > 120:
                brief = brief[:117] + "..."
            sys.stderr.write(f"[Step {step}] -> {tool}({brief})\n")
            sys.stderr.flush()
        elif etype == "tool_result":
            tool = ev.get("tool")
            ok = "ok" if ev.get("ok") else "err"
            ev_id = ev.get("evidence_id")
            ev_tag = f" {ev_id[:15]}..." if isinstance(ev_id, str) else ""
            lb = " [LOOP_BLOCKED]" if ev.get("loop_blocked") else ""
            sys.stderr.write(f"[Step {step}] <- {tool}: {ok}{ev_tag}{lb}\n")
            sys.stderr.flush()
        elif etype == "promise_intercepted":
            sys.stderr.write(
                f"[Step {step}] ! Hermes tool-enforcement intercepted unfulfilled promise; forcing execution\n"
            )
            sys.stderr.flush()
        elif etype == "steps_updated":
            icons = {"done": "✓", "in_progress": "→", "pending": " ", "skipped": "-", "failed": "✗"}
            lines = ["[Checklist]"]
            for s in ev.get("steps") or []:
                ic = icons.get(s.get("status", "pending"), " ")
                lines.append(f"  [{ic}] {s.get('title', '')}")
            sys.stderr.write("\n".join(lines) + "\n")
            sys.stderr.flush()
        elif etype == "capabilities_selected":
            rmode = ev.get("mode", "ai")
            t_list = ev.get("selected_tools") or []
            s_list = ev.get("selected_skills") or []
            m_list = ev.get("selected_mcp") or []
            sys.stderr.write(
                f"[Router ({rmode})] tools={t_list} | skills={s_list} | mcp={m_list} "
                f"| exec={ev.get('execution_mode', 'solo')}\n"
            )
            sys.stderr.flush()
        elif etype == "capabilities_hot_mounted":
            sys.stderr.write(
                f"[Hot-Mount] +tools={ev.get('tools', [])} +skills={ev.get('skills', [])} +mcp={ev.get('mcp', [])}\n"
            )
            sys.stderr.flush()

    return _on_event


def _handle_route(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if not isinstance(args.prompt, str) or not args.prompt.strip():
        raise _CLIValidationError("--prompt must be non-empty")
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    rmode = getattr(args, "mode", "ai") or "ai"
    client = _build_live_llm_client(args) if rmode == "ai" else None
    with ChimeraHarness(state_dir, managed_dir, llm_client=client) as harness:
        router = CapabilityRouter(harness, AGENT_TOOL_SCHEMAS, llm_client=client)
        decision = router.decide(
            args.prompt,
            mode=rmode,
            max_tools=int(args.max_tools),
            max_skills=int(args.max_skills),
            max_mcp=int(args.max_mcp),
        )
    return 0, decision.to_dict()


def _handle_capabilities(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    with ChimeraHarness(state_dir, managed_dir) as harness:
        manifest = build_capabilities_manifest(
            agent_tools=AGENT_TOOL_SCHEMAS,
            rea_tool_names=harness.rea_bridge.list_tools(),
            skills_summary=harness.skills_registry.get_catalog_summary(),
            cli_subcommands=list(_DISPATCH_TABLE.keys()),
            version=__version__,
        )
    if getattr(args, "export", None):
        out_path = Path(args.export).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        manifest["exported_to"] = str(out_path)
    return 0, manifest


def _handle_agent(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if not isinstance(args.prompt, str) or not args.prompt.strip():
        raise _CLIValidationError("--prompt must be non-empty")
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    json_mode = bool(getattr(args, "json", False)) or ("--json" in sys.argv[1:])
    client = _build_live_llm_client(args)

    with ChimeraHarness(state_dir, managed_dir, llm_client=client) as harness:
        with AutonomousAgentLoop(
            harness,
            client,
            workspace=args.workspace,
            max_turns=int(args.max_turns),
            use_native_tools=not bool(args.no_native_tools),
            auto_route=getattr(args, "auto_route", "ai"),
            on_event=_make_terminal_event_printer(quiet=json_mode),
        ) as loop:
            res = loop.run_turn(args.prompt)

    if not json_mode:
        sys.stdout.write(str(res.get("output", "")).rstrip() + "\n")
        sys.stdout.flush()
        return 0, {"_plain_emitted": True, **res}
    return 0, res


def _handle_chat(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    client = _build_live_llm_client(args)

    with ChimeraHarness(state_dir, managed_dir, llm_client=client) as harness:
        with AutonomousAgentLoop(
            harness,
            client,
            workspace=args.workspace,
            max_turns=int(args.max_turns),
            use_native_tools=not bool(args.no_native_tools),
            auto_route=getattr(args, "auto_route", "ai"),
            on_event=_make_terminal_event_printer(quiet=False),
        ) as loop:
            sys.stderr.write(
                f"Chimera Sovereign Chat ({client.provider}:{client.model}) | "
                f"auto_route={loop.auto_route} | catalog={loop.router.index.counts()['total']} | workspace={loop.workspace}\n"
                "Commands: /status, /mounted, /route <prompt>, /steps, /tasks, /artifacts, /evidence, /capabilities, /reset, /exit\n"
            )
            sys.stderr.flush()

            turns_completed = 0
            while True:
                try:
                    user_line = input("chimera> ").strip()
                except (EOFError, KeyboardInterrupt):
                    sys.stderr.write("\n")
                    break
                if not user_line:
                    continue
                if user_line in ("/exit", "/quit"):
                    break
                if user_line == "/reset":
                    loop.reset()
                    sys.stderr.write("Session state reset.\n")
                    continue
                if user_line == "/status":
                    sys.stdout.write(
                        json.dumps(
                            {
                                "provider": client.provider,
                                "model": client.model,
                                "workspace": str(loop.workspace),
                                "agent_tools": len(AGENT_TOOL_SCHEMAS),
                                "messages": len(loop.messages),
                                "tool_calls": len(loop.tool_history),
                                "evidence_count": len(loop.evidence_ids),
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    sys.stdout.flush()
                    continue
                if user_line == "/steps":
                    sys.stdout.write(json.dumps({"steps": loop.current_steps}, indent=2) + "\n")
                    sys.stdout.flush()
                    continue
                if user_line == "/tasks":
                    sys.stdout.write(json.dumps(loop.bg_tasks.list_tasks(), indent=2) + "\n")
                    sys.stdout.flush()
                    continue
                if user_line == "/artifacts":
                    sys.stdout.write(json.dumps(loop.artifacts.list_artifacts(), indent=2) + "\n")
                    sys.stdout.flush()
                    continue
                if user_line == "/capabilities":
                    sys.stdout.write(
                        json.dumps(
                            {"agent_tools": [t["name"] for t in AGENT_TOOL_SCHEMAS]}, indent=2
                        )
                        + "\n"
                    )
                    sys.stdout.flush()
                    continue
                if user_line == "/mounted":
                    sys.stdout.write(
                        json.dumps(
                            {
                                "auto_route": loop.auto_route,
                                "tools": sorted(loop._mounted_tools) if loop._mounted_tools is not None else "all",
                                "skills": list(loop._mounted_skills),
                                "mcp": list(loop._mounted_mcp),
                                "last_routing": loop.last_routing.to_dict() if loop.last_routing else None,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    sys.stdout.flush()
                    continue
                if user_line.startswith("/route "):
                    q = user_line[7:].strip()
                    if q:
                        dec = loop.router.decide(q, mode=loop.auto_route if loop.auto_route != "off" else "heuristic")
                        sys.stdout.write(json.dumps(dec.to_dict(), indent=2) + "\n")
                        sys.stdout.flush()
                    continue
                if user_line == "/evidence":
                    sys.stdout.write(
                        json.dumps({"evidence_ids": loop.evidence_ids}, indent=2) + "\n"
                    )
                    sys.stdout.flush()
                    continue
                try:
                    res = loop.run_turn(user_line)
                    turns_completed += 1
                    sys.stdout.write("\n" + str(res.get("output", "")).rstrip() + "\n\n")
                    sys.stdout.flush()
                except Exception as exc:
                    sys.stderr.write(f"Error: {exc}\n")
                    sys.stderr.flush()

    return 0, {"_plain_emitted": True, "turns_completed": turns_completed}


def _handle_daemon(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    termux_mode = is_termux_environment()
    worker_cap = 4 if termux_mode else 32
    rss_cap = 250.0 if termux_mode else 16384.0
    cap_label = " (Termux cap)" if termux_mode else ""

    poll_interval = float(args.poll_interval)
    if not math.isfinite(poll_interval) or poll_interval <= 0.0:
        raise _CLIValidationError(f"--poll-interval must be > 0, got {args.poll_interval!r}")

    max_workers = int(args.max_workers)
    if max_workers < 1 or max_workers > worker_cap:
        raise _CLIValidationError(
            f"--max-workers must be in 1..{worker_cap}{cap_label}, got {args.max_workers!r}"
        )

    max_rss_mb = float(args.max_rss_mb)
    if not math.isfinite(max_rss_mb) or max_rss_mb <= 0.0 or max_rss_mb > rss_cap:
        raise _CLIValidationError(
            f"--max-rss-mb must be in (0, {rss_cap:g}]{cap_label}, got {args.max_rss_mb!r}"
        )

    max_ticks = args.max_ticks
    if max_ticks is not None and int(max_ticks) < 1:
        raise _CLIValidationError(f"--max-ticks must be >= 1, got {max_ticks!r}")

    max_turns = int(args.max_turns)
    if max_turns < 1 or max_turns > 30:
        raise _CLIValidationError(f"--max-turns must be in 1..30, got {max_turns!r}")

    llm_timeout = float(args.llm_timeout)
    if not math.isfinite(llm_timeout) or llm_timeout <= 0.0:
        raise _CLIValidationError(f"--llm-timeout must be > 0, got {args.llm_timeout!r}")

    max_tokens = int(args.max_tokens)
    if max_tokens < 1 or max_tokens > 32768:
        raise _CLIValidationError(f"--max-tokens must be in 1..32768, got {max_tokens!r}")

    if args.schedules_file and Path(args.schedules_file).is_dir():
        raise _CLIValidationError(
            f"--schedules-file points to a directory, expected file path: {args.schedules_file}"
        )
    if args.workspace and Path(args.workspace).exists() and not Path(args.workspace).is_dir():
        raise _CLIValidationError(
            f"--workspace is not a directory: {args.workspace}"
        )

    max_rss_int = (
        max(1, min(250, math.ceil(max_rss_mb)))
        if termux_mode
        else max(1, math.ceil(max_rss_mb))
    )
    ok_cfg, reasons = QualityGateController(
        max_workers=max_workers,
        max_rss_mb=max_rss_int,
        is_termux=termux_mode,
    ).validate_termux_deployment_config()
    if not ok_cfg:
        raise _CLIValidationError("; ".join(reasons))

    live_rss_mb = get_current_rss_mb()
    if live_rss_mb > max_rss_mb:
        raise _CLIValidationError(
            f"Live process RSS ({live_rss_mb:.2f} MB) exceeds --max-rss-mb budget ({max_rss_mb} MB)"
        )

    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    json_mode = bool(getattr(args, "json", False))

    runner = DaemonRunner(
        state_dir,
        managed_dir,
        schedules_file=args.schedules_file,
        workspace=args.workspace,
        poll_interval=poll_interval,
        max_workers=max_workers,
        max_rss_mb=max_rss_mb,
        max_turns=max_turns,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        llm_timeout=llm_timeout,
        max_tokens=max_tokens,
        route_mode=args.route_mode,
        use_native_tools=not bool(args.no_native_tools),
        is_termux=termux_mode,
    )

    def _emit_started(active_runner: DaemonRunner) -> None:
        if not json_mode:
            sys.stdout.write(
                f"Chimera scheduler daemon started (schedules={active_runner.registry.path}, "
                f"max_workers={active_runner.max_workers}, max_rss_mb={active_runner.max_rss_mb})\n"
            )
            sys.stdout.flush()

    summary = runner.run(
        once=bool(args.once),
        max_ticks=max_ticks,
        on_started=_emit_started,
    )

    if not json_mode:
        sys.stdout.write(
            f"Chimera scheduler daemon stopped (ticks={summary['ticks']}, "
            f"dispatched={summary['dispatched']}, completed={summary['completed']}, "
            f"failed={summary['failed']})\n"
        )
        sys.stdout.flush()
        return 0, {"_plain_emitted": True, **summary}
    return 0, summary


def _handle_serve(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    termux_mode = is_termux_environment()
    worker_cap = 4 if termux_mode else 32
    rss_cap = 250.0 if termux_mode else 16384.0
    cap_label = " (Termux cap)" if termux_mode else ""

    host = str(args.host or "").strip()
    if not host:
        raise _CLIValidationError(f"--host must be non-empty, got {args.host!r}")

    web_token = os.environ.get("CHIMERA_WEB_TOKEN", "").strip() or None
    if not _is_loopback_bind_host(host) and not web_token:
        raise _CLIValidationError(
            f"Refusing to bind non-loopback host {host!r} without CHIMERA_WEB_TOKEN set"
        )

    port = int(args.port)
    if port < 0 or port > 65535:
        raise _CLIValidationError(f"--port must be in 0..65535, got {args.port!r}")

    max_workers = int(args.max_workers)
    if max_workers < 1 or max_workers > worker_cap:
        raise _CLIValidationError(
            f"--max-workers must be in 1..{worker_cap}{cap_label}, got {args.max_workers!r}"
        )

    max_rss_mb = float(args.max_rss_mb)
    if not math.isfinite(max_rss_mb) or max_rss_mb <= 0.0 or max_rss_mb > rss_cap:
        raise _CLIValidationError(
            f"--max-rss-mb must be in (0, {rss_cap:g}]{cap_label}, got {args.max_rss_mb!r}"
        )

    max_turns = int(args.max_turns)
    if max_turns < 1 or max_turns > 30:
        raise _CLIValidationError(f"--max-turns must be in 1..30, got {max_turns!r}")

    llm_timeout = float(args.llm_timeout)
    if not math.isfinite(llm_timeout) or llm_timeout <= 0.0:
        raise _CLIValidationError(f"--llm-timeout must be > 0, got {args.llm_timeout!r}")

    max_tokens = int(args.max_tokens)
    if max_tokens < 1 or max_tokens > 32768:
        raise _CLIValidationError(f"--max-tokens must be in 1..32768, got {max_tokens!r}")

    if args.workspace and Path(args.workspace).exists() and not Path(args.workspace).is_dir():
        raise _CLIValidationError(
            f"--workspace is not a directory: {args.workspace}"
        )

    max_rss_int = (
        max(1, min(250, math.ceil(max_rss_mb)))
        if termux_mode
        else max(1, math.ceil(max_rss_mb))
    )
    ok_cfg, reasons = QualityGateController(
        max_workers=max_workers,
        max_rss_mb=max_rss_int,
        is_termux=termux_mode,
    ).validate_termux_deployment_config()
    if not ok_cfg:
        raise _CLIValidationError("; ".join(reasons))

    live_rss_mb = get_current_rss_mb()
    if live_rss_mb > max_rss_mb:
        raise _CLIValidationError(
            f"Live process RSS ({live_rss_mb:.2f} MB) exceeds --max-rss-mb budget ({max_rss_mb} MB)"
        )

    state_dir = _resolve_state_dir(args)
    managed_dir = _resolve_managed_dir(args, state_dir)
    json_mode = bool(getattr(args, "json", False))

    server = ChimeraWebServer(
        state_dir,
        managed_dir,
        host=host,
        port=port,
        workspace=args.workspace,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        route_mode=args.route_mode,
        max_turns=max_turns,
        llm_timeout=llm_timeout,
        max_tokens=max_tokens,
        use_native_tools=not bool(args.no_native_tools),
        max_workers=max_workers,
        max_rss_mb=max_rss_mb,
        auth_token=web_token,
        is_termux=termux_mode,
    )

    def _emit_started(active_server: ChimeraWebServer) -> None:
        if json_mode:
            banner = {
                "ok": True,
                "event": "started",
                "url": f"{active_server.base_url}/",
                "host": active_server.host,
                "port": active_server.port,
                "provider": active_server.provider,
                "model": active_server.model,
                "route_mode": active_server.route_mode,
                "max_workers": active_server.session.max_workers,
                "max_rss_mb": active_server.session.max_rss_mb,
            }
            sys.stdout.write(
                json.dumps(banner, ensure_ascii=False, allow_nan=False) + "\n"
            )
            sys.stdout.flush()
        else:
            sys.stdout.write(
                f"Chimera Mobile Web UI listening on {active_server.base_url}/ "
                f"(provider={active_server.provider}, model={active_server.model}, "
                f"route_mode={active_server.route_mode}, max_workers={active_server.session.max_workers}, "
                f"max_rss_mb={active_server.session.max_rss_mb})\n"
            )
            sys.stdout.flush()

    summary = server.serve_forever(on_started=_emit_started)

    if not json_mode:
        sys.stdout.write("Chimera Mobile Web UI stopped.\n")
        sys.stdout.flush()
        return 0, {"_plain_emitted": True, **summary}
    return 0, summary


def build_parser(json_hint: Optional[bool] = None) -> _ChimeraArgParser:
    shared = _ChimeraArgParser(add_help=False, json_hint=json_hint)
    shared.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit JSON output",
    )
    shared.add_argument(
        "--state-dir",
        default=argparse.SUPPRESS,
        help="Runtime state directory for SQLite stores and swarm state",
    )
    shared.add_argument(
        "--managed-dir",
        default=argparse.SUPPRESS,
        help="Copy-on-Write managed skills/tools directory",
    )

    parser = _ChimeraArgParser(
        prog="chimera-harness",
        description="Chimera Autonomous AI Harness (7-Layer Core CLI)",
        json_hint=json_hint,
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    parser.add_argument("--json", action="store_true", default=False, help="Emit JSON output")
    parser.add_argument("--state-dir", default=None, help="Runtime state directory")
    parser.add_argument("--managed-dir", default=None, help="CoW managed directory")

    sub = parser.add_subparsers(dest="subcommand")

    # ingress
    p_ing = sub.add_parser("ingress", parents=[shared])
    p_ing.add_argument("--prompt", required=True)
    p_ing.add_argument("--turn", type=int, default=0)
    p_ing.add_argument("--history-file", default=None)

    # sanitize-output
    p_san = sub.add_parser("sanitize-output", parents=[shared])
    p_san.add_argument("--text", default=None)
    p_san.add_argument("--input-file", default=None)

    # context
    p_ctx = sub.add_parser("context", parents=[shared])
    p_ctx.add_argument(
        "--action",
        required=True,
        choices=("inspect-prefix", "truncate-tool", "compact", "distill"),
    )
    p_ctx.add_argument("--mutate-probe", default=None)
    p_ctx.add_argument("--input-file", default=None)
    p_ctx.add_argument("--messages-file", default=None)
    p_ctx.add_argument("--budget-tokens", type=int, default=None)
    p_ctx.add_argument("--max-messages", type=int, default=None)

    # execute
    p_exe = sub.add_parser("execute", parents=[shared])
    p_exe.add_argument("--prompt", required=True)
    p_exe.add_argument(
        "--mode", default="auto", choices=("solo", "gauntlet", "auto")
    )
    p_exe.add_argument("--candidates-file", default=None)
    p_exe.add_argument("--early-stop-threshold", type=int, default=85)
    p_exe.add_argument(
        "--coach-mode",
        default="enabled",
        choices=("enabled", "disabled", "regress-test"),
    )
    p_exe.add_argument("--live", action="store_true", default=False)
    p_exe.add_argument("--provider", default=None, choices=SUPPORTED_PROVIDERS)
    p_exe.add_argument("--model", default=None)
    p_exe.add_argument("--fleet-models", default=None)
    p_exe.add_argument("--base-url", default=None)
    p_exe.add_argument("--llm-timeout", type=float, default=60.0)
    p_exe.add_argument("--max-tokens", type=int, default=1024)

    # verify
    p_ver = sub.add_parser("verify", parents=[shared])
    p_ver.add_argument(
        "--action",
        required=True,
        choices=(
            "store-evidence",
            "read-evidence",
            "add-obligation",
            "verify-obligation",
            "resolve-unknown",
            "coverage",
            "taint-check",
            "audit-verify",
            "validate-schema",
        ),
    )
    p_ver.add_argument("--payload", default=None)
    p_ver.add_argument("--input-file", default=None)
    p_ver.add_argument("--authority", default=None)
    p_ver.add_argument("--confidence", default=None)
    p_ver.add_argument("--evidence-id", default=None)
    p_ver.add_argument("--evidence-ids", "--evidence", dest="evidence_ids", default=None)
    p_ver.add_argument("--subject-path", default=None)
    p_ver.add_argument("--operation", default=None)
    p_ver.add_argument("--ref-file", default=None)
    p_ver.add_argument("--view-offset", "--offset", dest="view_offset", type=int, default=None)
    p_ver.add_argument("--view-limit", "--limit", dest="view_limit", type=int, default=None)
    p_ver.add_argument("--fts-query", default=None)
    p_ver.add_argument("--boundary", default=None)
    p_ver.add_argument("--claim", default=None)
    p_ver.add_argument("--required-authority", default=None)
    p_ver.add_argument("--obligation-id", "--id", dest="obligation_id", default=None)
    p_ver.add_argument("--artifact-path", default=None)
    p_ver.add_argument("--unknown-id", default=None)
    p_ver.add_argument("--key", default=None)
    p_ver.add_argument("--value", default=None)
    p_ver.add_argument("--content", default=None)
    p_ver.add_argument("--provenance", default=None)
    p_ver.add_argument("--user-confirmed", action="store_true", default=False)
    p_ver.add_argument("--audit-db", default=None)
    p_ver.add_argument("--schema-type", "--schema", dest="schema_type", default=None)
    p_ver.add_argument("--schema-file", default=None)

    # tools
    p_tls = sub.add_parser("tools", parents=[shared])
    p_tls.add_argument(
        "--action",
        required=True,
        choices=(
            "list",
            "inspect",
            "check-promise",
            "exec-cmd",
            "register",
            "edit",
            "tombstone",
            "rollback",
            "reload",
            "run",
        ),
    )
    p_tls.add_argument(
        "--source", default="all", choices=("all", "builtin", "rea_mcp", "managed")
    )
    p_tls.add_argument("--name", default=None)
    p_tls.add_argument("--text", default=None)
    p_tls.add_argument("--assistant-text", default=None)
    p_tls.add_argument("--tool-calls-json", default=None)
    p_tls.add_argument("--tool-calls-file", default=None)
    p_tls.add_argument("--tool-calls-count", type=int, default=None)
    p_tls.add_argument("--cmd", default=None)
    p_tls.add_argument("--timeout", type=float, default=None)
    p_tls.add_argument("--cwd", default=None)
    p_tls.add_argument("--shell", action="store_true", default=False)
    p_tls.add_argument("--max-workers", type=int, default=None)
    p_tls.add_argument("--max-pending", type=int, default=None)
    p_tls.add_argument("--description", default=None)
    p_tls.add_argument("--schema-file", default=None)
    p_tls.add_argument("--parameters-json", default=None)
    p_tls.add_argument("--handler-file", default=None)
    p_tls.add_argument("--code-file", default=None)
    p_tls.add_argument("--handler-code", default=None)
    p_tls.add_argument(
        "--interpreter", default=None, choices=("python3", "sh", "bash")
    )
    p_tls.add_argument("--reason", default=None)
    p_tls.add_argument("--args-json", default=None)
    p_tls.add_argument("--args-file", default=None)

    # rea
    p_rea = sub.add_parser("rea", parents=[shared])
    p_rea.add_argument("--operation", required=True)
    p_rea.add_argument("--path", required=True)
    p_rea.add_argument("--transport", default="cli")
    p_rea.add_argument("--obligation-id", default=None)
    p_rea.add_argument("--args-json", default=None)
    p_rea.add_argument("--timeout", type=float, default=None)

    # skills
    p_sk = sub.add_parser("skills", parents=[shared])
    p_sk.add_argument(
        "--action",
        required=True,
        choices=(
            "list",
            "inspect",
            "load",
            "create",
            "edit",
            "tombstone",
            "rollback",
            "reload",
            "exec",
        ),
    )
    p_sk.add_argument("--extra-root", default=None)
    p_sk.add_argument("--name", default=None)
    p_sk.add_argument("--reference", default=None)
    p_sk.add_argument("--description", default=None)
    p_sk.add_argument("--body", default=None)
    p_sk.add_argument("--body-file", default=None)
    p_sk.add_argument("--skill-md-file", default=None)
    p_sk.add_argument("--script-name", default=None)
    p_sk.add_argument("--script-file", default=None)
    p_sk.add_argument("--script-code", default=None)
    p_sk.add_argument("--reason", default=None)
    p_sk.add_argument("--script", default=None)
    p_sk.add_argument("--script-args-json", default=None)
    p_sk.add_argument("--args-json", default=None)
    p_sk.add_argument("--timeout", type=float, default=None)

    # swarm
    p_sw = sub.add_parser("swarm", parents=[shared])
    p_sw.add_argument(
        "--action",
        required=True,
        choices=(
            "init-agent",
            "dispatch",
            "heartbeat",
            "handoff",
            "validate-ipc",
            "board-op",
            "run-workflow",
            "workboard-status",
        ),
    )
    p_sw.add_argument("--agent-id", default=None)
    p_sw.add_argument("--archetype", default=None)
    p_sw.add_argument("--mission", default=None)
    p_sw.add_argument("--constraints-json", default=None)
    p_sw.add_argument("--notes-file", default=None)
    p_sw.add_argument("--teamwork-root", default=None)
    p_sw.add_argument("--message", default=None)
    p_sw.add_argument("--input-file", default=None)
    p_sw.add_argument("--message-file", default=None)
    p_sw.add_argument("--timestamp", default=None)
    p_sw.add_argument("--status-note", default=None)
    p_sw.add_argument("--check-stall", action="store_true", default=False)
    p_sw.add_argument("--stall-threshold-sec", type=int, default=None)
    p_sw.add_argument("--handoff-file", default=None)
    p_sw.add_argument("--sections-json", default=None)
    p_sw.add_argument("--handoff-type", default="Hard")
    p_sw.add_argument("--op", default=None)
    p_sw.add_argument("--swarm-dir", default=None)
    p_sw.add_argument("--name", default=None)
    p_sw.add_argument("--brief", default=None)
    p_sw.add_argument("--title", default=None)
    p_sw.add_argument("--model", default=None)
    p_sw.add_argument("--workspace-mode", default=None)
    p_sw.add_argument("--channels", default=None)
    p_sw.add_argument("--channel-op", default=None)
    p_sw.add_argument("--channel", default=None)
    p_sw.add_argument("--topic", default=None)
    p_sw.add_argument("--sender", default=None)
    p_sw.add_argument("--reader", default=None)
    p_sw.add_argument("--text", default=None)
    p_sw.add_argument("--since", type=int, default=None)
    p_sw.add_argument("--limit", type=int, default=None)
    p_sw.add_argument("--mentions-only", action="store_true", default=False)
    p_sw.add_argument("--plan-file", default=None)
    p_sw.add_argument("--plan-json", default=None)
    p_sw.add_argument("--view-file", default=None)
    p_sw.add_argument("--view-json", default=None)
    p_sw.add_argument("--script", default=None)
    p_sw.add_argument("--script-file", default=None)
    p_sw.add_argument("--args-json", default=None)
    p_sw.add_argument("--description", default=None)
    p_sw.add_argument("--timeout", type=float, default=None)
    p_sw.add_argument("--workboard-dir", "--board-dir", dest="workboard_dir", default=None)
    p_sw.add_argument("--compare-sync-dir", default=None)
    p_sw.add_argument("--epic", default=None)
    p_sw.add_argument("--task-id", "--id", dest="task_id", default=None)
    p_sw.add_argument("--dedup-key", default=None)
    p_sw.add_argument("--depends-on", default=None)
    p_sw.add_argument("--artifact", default=None)
    p_sw.add_argument("--summary", default=None)
    p_sw.add_argument("--knowledge", default=None)
    p_sw.add_argument("--reason", default=None)
    p_sw.add_argument("--node", default=None)
    p_sw.add_argument("--actor", default=None)
    p_sw.add_argument("--ttl", type=int, default=None)
    p_sw.add_argument("--force", action="store_true", default=False)

    # resilience
    p_res = sub.add_parser("resilience", parents=[shared])
    p_res.add_argument(
        "--action",
        required=True,
        choices=("loop-check", "classify-error", "parse-traceback", "git-tx"),
    )
    p_res.add_argument("--calls-file", default=None)
    p_res.add_argument("--calls-json", default=None)
    p_res.add_argument("--tool-name", default=None)
    p_res.add_argument("--args-json", default=None)
    p_res.add_argument("--is-polling", action="store_true", default=False)
    p_res.add_argument("--max-identical", type=int, default=None)
    p_res.add_argument("--ping-pong-window", type=int, default=None)
    p_res.add_argument("--poll-budget", type=int, default=None)
    p_res.add_argument("--error-text", default=None)
    p_res.add_argument("--error-type", default=None)
    p_res.add_argument("--status-code", type=int, default=None)
    p_res.add_argument("--attempt", type=int, default=None)
    p_res.add_argument("--traceback-file", default=None)
    p_res.add_argument("--traceback-text", default=None)
    p_res.add_argument("--repo-dir", default=None)
    p_res.add_argument("--module", default=None)
    p_res.add_argument("--intent", default=None)
    p_res.add_argument("--evidence-id", default=None)
    p_res.add_argument("--edits-file", default=None)
    p_res.add_argument("--edits-json", default=None)
    p_res.add_argument("--test-cmd", default=None)
    p_res.add_argument("--allow-dirty", action="store_true", default=False)

    # run
    p_run = sub.add_parser("run", parents=[shared])
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--target-binary", default=None)
    p_run.add_argument("--mode", default="auto", choices=("solo", "gauntlet", "auto"))
    p_run.add_argument("--workspace", default=None)
    p_run.add_argument("--local-model-params-b", type=float, default=0.0)
    p_run.add_argument("--max-rss-mb", type=int, default=250)
    p_run.add_argument("--allow-model-override", action="store_true", default=False)
    p_run.add_argument("--live", action="store_true", default=False)
    p_run.add_argument("--provider", default=None, choices=SUPPORTED_PROVIDERS)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--fleet-models", default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--llm-timeout", type=float, default=60.0)
    p_run.add_argument("--max-tokens", type=int, default=1024)

    # llm
    p_llm = sub.add_parser("llm", parents=[shared])
    p_llm.add_argument(
        "--action",
        required=True,
        choices=("status", "complete"),
    )
    p_llm.add_argument("--prompt", default=None)
    p_llm.add_argument("--provider", default=None, choices=SUPPORTED_PROVIDERS)
    p_llm.add_argument("--model", default=None)
    p_llm.add_argument("--base-url", default=None)
    p_llm.add_argument("--llm-timeout", type=float, default=60.0)
    p_llm.add_argument("--max-tokens", type=int, default=1024)

    # agent (autonomous multi-turn ReAct tool loop)
    p_ag = sub.add_parser("agent", parents=[shared])
    p_ag.add_argument("--prompt", required=True)
    p_ag.add_argument("--workspace", default=None)
    p_ag.add_argument("--max-turns", type=int, default=10)
    p_ag.add_argument("--provider", default=None, choices=SUPPORTED_PROVIDERS)
    p_ag.add_argument("--model", default=None)
    p_ag.add_argument("--base-url", default=None)
    p_ag.add_argument("--llm-timeout", type=float, default=60.0)
    p_ag.add_argument("--max-tokens", type=int, default=2048)
    p_ag.add_argument("--no-native-tools", action="store_true", default=False)
    p_ag.add_argument("--auto-route", default="ai", choices=VALID_ROUTE_MODES)

    # chat (interactive autonomous REPL)
    p_ch = sub.add_parser("chat", parents=[shared])
    p_ch.add_argument("--workspace", default=None)
    p_ch.add_argument("--max-turns", type=int, default=10)
    p_ch.add_argument("--provider", default=None, choices=SUPPORTED_PROVIDERS)
    p_ch.add_argument("--model", default=None)
    p_ch.add_argument("--base-url", default=None)
    p_ch.add_argument("--llm-timeout", type=float, default=60.0)
    p_ch.add_argument("--max-tokens", type=int, default=2048)
    p_ch.add_argument("--no-native-tools", action="store_true", default=False)
    p_ch.add_argument("--auto-route", default="ai", choices=VALID_ROUTE_MODES)

    # route (dynamic capability router inspector)
    p_rt = sub.add_parser("route", parents=[shared])
    p_rt.add_argument("--prompt", required=True)
    p_rt.add_argument("--mode", default="ai", choices=VALID_ROUTE_MODES)
    p_rt.add_argument("--max-tools", type=int, default=8)
    p_rt.add_argument("--max-skills", type=int, default=3)
    p_rt.add_argument("--max-mcp", type=int, default=6)
    p_rt.add_argument("--provider", default=None, choices=SUPPORTED_PROVIDERS)
    p_rt.add_argument("--model", default=None)
    p_rt.add_argument("--base-url", default=None)
    p_rt.add_argument("--llm-timeout", type=float, default=60.0)
    p_rt.add_argument("--max-tokens", type=int, default=512)

    # capabilities
    p_cap = sub.add_parser("capabilities", parents=[shared])
    p_cap.add_argument("--export", default=None, help="Optional JSON file path to export capability manifest")

    # e2e-verify
    p_e2e = sub.add_parser("e2e-verify", parents=[shared])
    p_e2e.add_argument("--target-binary", default=None)

    # daemon (background cron / one-shot scheduler)
    p_daemon = sub.add_parser("daemon", parents=[shared])
    p_daemon.add_argument("--schedules-file", default=None)
    p_daemon.add_argument("--workspace", default=None)
    p_daemon.add_argument("--poll-interval", type=float, default=5.0)
    p_daemon.add_argument("--max-workers", type=int, default=4)
    p_daemon.add_argument("--max-rss-mb", type=float, default=250.0)
    p_daemon.add_argument("--once", action="store_true", default=False)
    p_daemon.add_argument("--max-ticks", type=int, default=None)
    p_daemon.add_argument("--max-turns", type=int, default=10)
    p_daemon.add_argument("--provider", default=None, choices=SUPPORTED_PROVIDERS)
    p_daemon.add_argument("--model", default=None)
    p_daemon.add_argument("--base-url", default=None)
    p_daemon.add_argument("--llm-timeout", type=float, default=60.0)
    p_daemon.add_argument("--max-tokens", type=int, default=2048)
    p_daemon.add_argument("--route-mode", default="heuristic", choices=VALID_ROUTE_MODES)
    p_daemon.add_argument("--no-native-tools", action="store_true", default=False)

    # serve (standalone mobile web UI & HTTP/SSE server)
    p_serve = sub.add_parser("serve", parents=[shared])
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--workspace", default=None)
    p_serve.add_argument("--provider", default="auto", choices=SUPPORTED_PROVIDERS)
    p_serve.add_argument("--model", default=None)
    p_serve.add_argument("--base-url", default=None)
    p_serve.add_argument("--route-mode", default="heuristic", choices=VALID_ROUTE_MODES)
    p_serve.add_argument("--max-turns", type=int, default=10)
    p_serve.add_argument("--llm-timeout", type=float, default=60.0)
    p_serve.add_argument("--max-tokens", type=int, default=2048)
    p_serve.add_argument("--no-native-tools", action="store_true", default=False)
    p_serve.add_argument("--max-workers", type=int, default=4)
    p_serve.add_argument("--max-rss-mb", type=float, default=250.0)

    for sp in sub._name_parser_map.values():
        if isinstance(sp, _ChimeraArgParser):
            sp._json_hint = json_hint

    return parser


_DISPATCH_TABLE = {
    "ingress": _handle_ingress,
    "sanitize-output": _handle_sanitize_output,
    "context": _handle_context,
    "execute": _handle_execute,
    "verify": _handle_verify,
    "tools": _handle_tools,
    "rea": _handle_rea,
    "skills": _handle_skills,
    "swarm": _handle_swarm,
    "resilience": _handle_resilience,
    "run": _handle_run,
    "llm": _handle_llm,
    "agent": _handle_agent,
    "chat": _handle_chat,
    "route": _handle_route,
    "capabilities": _handle_capabilities,
    "e2e-verify": _handle_e2e_verify,
    "daemon": _handle_daemon,
    "serve": _handle_serve,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    json_hint = "--json" in raw_argv
    parser = build_parser(json_hint=json_hint)

    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.version:
        sys.stdout.write(f"chimera-harness {__version__}\n")
        sys.stdout.flush()
        return 0

    if not args.subcommand:
        return _emit_error("Missing subcommand (run with --help)", json_mode=json_hint)

    json_mode = bool(getattr(args, "json", False)) or json_hint
    handler = _DISPATCH_TABLE.get(args.subcommand)
    if handler is None:
        return _emit_error(
            f"Unknown subcommand: {args.subcommand}", json_mode=json_mode
        )

    try:
        code, payload = handler(args)
        if payload.get("_plain_emitted") and not json_mode and code == 0:
            return 0
        if json_mode or code != 0:
            if json_mode:
                _emit_json(payload)
            else:
                msg = str(payload.get("error") or payload)
                sys.stderr.write(f"Error: {msg}\n")
                sys.stderr.flush()
        else:
            _emit_json(payload)
        return code
    except _CLIValidationError as exc:
        return _emit_error(str(exc), json_mode=json_mode, payload=exc.payload)
    except (
        ValueError,
        KeyError,
        FileNotFoundError,
        PermissionError,
        RuntimeError,
        OSError,
        json.JSONDecodeError,
        ToolHubError,
        GateRejectedError,
        REABridgeError,
        MCPTransportError,
        SkillRegistryError,
        ResilienceError,
        EvidenceIntegrityError,
        LLMProviderError,
    ) as exc:
        return _emit_error(str(exc), json_mode=json_mode)
    except Exception as exc:
        return _emit_error(
            f"{type(exc).__name__}: {exc}", json_mode=json_mode
        )
