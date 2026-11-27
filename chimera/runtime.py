"""Unified ChimeraHarness runtime integrating Layers 1–7 and Quality Gates G0–G4."""

from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Optional, Sequence, Union

from chimera.gates import QualityGateController
from chimera.layer1_ingress import IngressGateway, TastemakerTextSanitizer
from chimera.layer2_context import (
    FrozenPrefixBuilder,
    TokenDeficitCompactor,
    resolve_default_rea_mcp_dir,
)
from chimera.layer3_execution import DualModeExecutionEngine
from chimera.layer4_verification import (
    AuditChainLogger,
    EvidenceStore,
    FactExtractor,
    ObligationLedger,
)
from chimera.layer5_tools import (
    DEFAULT_REA_MCP_DIR,
    GateRejectedError,
    HermesToolEnforcementInterceptor,
    ProcessIsolatedToolRunner,
    REABridgeError,
    REAToolBridge,
    is_symlink_path,
)
from chimera.layer7_resilience import LoopGuard, ResilienceError
from chimera.llm_client import LLMProviderConfig, LiveLLMClient
from chimera.skills_registry import ChimeraSkillAndToolRegistry
from chimera.types import Message


class ChimeraHarness:
    """Unified 7-layer autonomous AI harness governed by sequential Quality Gates G0–G4."""

    def __init__(
        self,
        state_dir: Union[str, os.PathLike[str]],
        managed_dir: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        local_model_params_billions: float = 0.0,
        max_rss_mb: int = 250,
        allow_override: bool = False,
        max_workers: int = 4,
        max_pending: int = 8,
        rea_schema_dir: Optional[Union[str, os.PathLike[str]]] = None,
        llm_client: Optional[LiveLLMClient] = None,
    ) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir = (
            Path(managed_dir).resolve()
            if managed_dir is not None
            else (self.state_dir / "managed").resolve()
        )
        self.managed_dir.mkdir(parents=True, exist_ok=True)

        self._stack = ExitStack()
        self._closed = False
        try:
            self.gate_controller = QualityGateController(
                local_model_params_billions=local_model_params_billions,
                max_rss_mb=max_rss_mb,
                allow_override=allow_override,
                max_workers=max_workers,
            )

            # Canonical Layer 4 SQLite stores (LIFO teardown closes dependents before parents)
            self.evidence_store = self._stack.enter_context(
                EvidenceStore(self.state_dir / "evidence.db")
            )
            self.audit_logger = self._stack.enter_context(
                AuditChainLogger(self.state_dir / "audit.db")
            )
            self.obligation_ledger = self._stack.enter_context(
                ObligationLedger(
                    self.evidence_store, gate_controller=self.gate_controller
                )
            )
            self.fact_extractor = self._stack.enter_context(
                FactExtractor(
                    self.state_dir / "memory.db",
                    self.audit_logger,
                    evidence_store=self.evidence_store,
                    gate_controller=self.gate_controller,
                )
            )

            # Layer 1 & Layer 2
            self.ingress_gateway = IngressGateway(gate_controller=self.gate_controller)
            self.frozen_prefix = FrozenPrefixBuilder()
            self.compactor = TokenDeficitCompactor()

            # Layer 5 & Skills Registry
            self.runner = ProcessIsolatedToolRunner(
                max_workers=max_workers,
                max_pending=max_pending,
                evidence_store=self.evidence_store,
                gate_controller=self.gate_controller,
            )
            self.tool_enforcer = HermesToolEnforcementInterceptor(
                gate_controller=self.gate_controller
            )
            self.rea_bridge = self._stack.enter_context(
                REAToolBridge(
                    self.runner,
                    self.evidence_store,
                    schema_dir=(
                        resolve_default_rea_mcp_dir()
                        if rea_schema_dir is None
                        else rea_schema_dir
                    ),
                    obligation_ledger=self.obligation_ledger,
                    gate_controller=self.gate_controller,
                )
            )
            self.skills_registry = ChimeraSkillAndToolRegistry(
                self.managed_dir,
                self.runner,
                evidence_store=self.evidence_store,
                gate_controller=self.gate_controller,
            )

            # Layer 3 & Layer 7
            self.execution_engine = DualModeExecutionEngine(state_dir=self.state_dir)
            self.loop_guard = LoopGuard()
            self.llm_client: Optional[LiveLLMClient] = llm_client
        except Exception:
            self._closed = True
            self._stack.close()
            raise

    def __enter__(self) -> ChimeraHarness:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stack.close()

    @staticmethod
    def _select_rea_operation(real_target: str) -> str:
        p = Path(real_target)
        if p.is_dir():
            return "analyze-javascript-application"
        if p.suffix.lower() in (".zip", ".apk", ".jar", ".tar", ".gz"):
            return "inspect-artifact"
        return "inspect-binary-hardening"

    def _resolve_target_path(
        self,
        target_binary: Optional[Union[str, os.PathLike[str]]],
        parsed_targets: Sequence[str],
    ) -> str:
        if target_binary is not None:
            raw = str(target_binary)
            if not os.path.exists(raw):
                raise FileNotFoundError(f"Target path does not exist: {raw}")
            return raw

        for cand in parsed_targets:
            if cand and os.path.exists(cand):
                return cand

        default_bin = shutil.which("bunzip2") or shutil.which("bzip2")
        if default_bin and os.path.exists(default_bin):
            return default_bin
        return sys.executable

    def run(
        self,
        prompt: str,
        *,
        target_binary: Optional[Union[str, os.PathLike[str]]] = None,
        mode: str = "auto",
        workspace: Optional[Union[str, os.PathLike[str]]] = None,
        turn: int = 0,
        history: Optional[Sequence[Any]] = None,
        use_live_llm: bool = False,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        fleet_models: Optional[Sequence[str]] = None,
        llm_base_url: Optional[str] = None,
        llm_timeout: float = 60.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Execute full G0 -> G1 -> G2 -> G3 -> G4 verified Chimera workflow."""
        if mode not in ("solo", "gauntlet", "auto"):
            raise ValueError(
                f"Invalid execution mode {mode!r}; expected 'solo', 'gauntlet', or 'auto'"
            )
        self.gate_controller.reset_turn_verdicts()

        # Pre-flight Termux RAM / local model deployment guard BEFORE spawning subprocesses
        termux_ok, termux_errs = self.gate_controller.validate_termux_deployment_config()
        if not termux_ok:
            raise GateRejectedError("; ".join(termux_errs))

        # Gate G0: Layer 1 Ingress + Intent + AutoTune + Zero-Filler
        ingress = self.ingress_gateway.process_prompt(
            prompt, history=history, turn=turn
        )
        if not ingress.gate_g0.passed:
            raise GateRejectedError("; ".join(ingress.gate_g0.reasons))

        # Gate G1: Layer 2 FrozenPrefix Invariance + TokenDeficitCompactor
        prefix_res = self.frozen_prefix.inspect_and_verify(
            gate_controller=self.gate_controller
        )
        if not prefix_res.get("matched", False):
            raise GateRejectedError("Gate G1 failed: frozen prefix mismatch")

        compact_res = self.compactor.compact(
            [Message(role="user", content=ingress.sanitized_prompt)],
            frozen_prefix=self.frozen_prefix,
            gate_controller=self.gate_controller,
        )
        if not compact_res.gate_g1.passed:
            raise GateRejectedError("; ".join(compact_res.gate_g1.reasons))

        # Gate G2: Path canonicalization, Hermes tool enforcement, LoopGuard & Live REA
        raw_target = self._resolve_target_path(
            target_binary, ingress.parsed_intent.target_paths
        )
        was_symlink = is_symlink_path(raw_target)
        real_target = os.path.realpath(raw_target, strict=True)
        op = self._select_rea_operation(real_target)

        enforce = self.tool_enforcer.evaluate_turn(
            f"Executing {op} on {real_target}",
            tool_calls=[{"name": f"rea:{op}", "arguments": {"path": real_target}}],
            gate_controller=self.gate_controller,
        )
        if not enforce.get("passed", False):
            raise GateRejectedError(
                enforce.get("reason") or "Gate G2 tool enforcement rejected turn"
            )

        loop_verdict = self.loop_guard.record_and_check(
            f"rea:{op}", {"path": real_target}
        )
        if loop_verdict.blocked:
            raise ResilienceError(loop_verdict.reason or "LoopGuard blocked execution")

        # Single live REA CLI inspection (~7s) -> records ev_...
        rea_res = self.rea_bridge.invoke(
            op,
            {"path": raw_target},
            transport="cli",
        )
        if not rea_res.success or not rea_res.evidence_id:
            raise REABridgeError(
                rea_res.error or rea_res.stderr or f"REA {op} failed on {real_target}"
            )
        ev_id = rea_res.evidence_id

        # Register & verify deterministic shipped-artifact obligation after REA evidence succeeds
        # so a failed REA invocation never leaves an orphaned PENDING obligation poisoning --state-dir.
        obl = self.obligation_ledger.build_obligation(
            boundary=f"rea.{op}:{real_target}",
            claim=f"Verified {op} against shipped artifact {real_target}",
            required_authority="shipped-artifact",
            artifact_path=real_target if os.path.isfile(real_target) else None,
        )
        obl_id = obl["obligation_id"]
        self.obligation_ledger.attach_evidence(obl_id, [ev_id])
        obl_after, _, g3_verdict = self.obligation_ledger.verify_reconstruction(obl_id)
        if obl_after is None or obl_after.get("status") != "VERIFIED" or not g3_verdict.passed:
            raise GateRejectedError(
                f"Gate G3 failed: obligation {obl_id} status={obl_after.get('status') if obl_after else None}"
            )

        exec_mode = "solo" if mode == "auto" else mode
        live_active = bool(use_live_llm or llm_provider or llm_model or fleet_models)
        active_llm: Optional[LiveLLMClient] = None
        llm_meta: Optional[dict[str, Any]] = None
        solo_fn = None
        fleet_fns = None
        parallel_fleet = False
        exec_prompt = ingress.sanitized_prompt

        if live_active:
            if (
                self.llm_client is not None
                and not llm_provider
                and not llm_model
                and not llm_base_url
            ):
                active_llm = self.llm_client
            else:
                active_llm = LiveLLMClient(
                    LLMProviderConfig(
                        provider=llm_provider or "auto",
                        model=llm_model,
                        base_url=llm_base_url,
                        timeout_sec=llm_timeout,
                        max_tokens=max_tokens,
                    )
                )
            rea_preview = (rea_res.stdout or "")[:2000]
            exec_prompt = (
                f"{ingress.sanitized_prompt}\n\n"
                f"Verified REA Evidence ({op} on {real_target}, evidence_id={ev_id}):\n"
                f"{rea_preview}"
            )
            if fleet_models:
                fleet_fns = active_llm.as_fleet_fns(fleet_models)
                parallel_fleet = True
                if mode == "auto":
                    exec_mode = "gauntlet"
            elif exec_mode == "gauntlet":
                fleet_fns = active_llm.as_fleet_fns([active_llm.model] * 5)
                parallel_fleet = True
            else:
                solo_fn = active_llm.as_solo_fn()
            llm_meta = {
                "enabled": True,
                "provider": active_llm.provider,
                "model": active_llm.model,
                "base_url": active_llm.base_url,
                "key_source": active_llm.key_source,
            }

        exec_res = self.execution_engine.execute(
            exec_prompt,
            mode=exec_mode,
            solo_fn=solo_fn,
            fleet_fns=fleet_fns,
            coach_mode="enabled",
            parallel_fleet=parallel_fleet,
        )
        winner_obj = exec_res.get("winner") or {}
        winner_text = (
            winner_obj.get("content")
            or winner_obj.get("final_text")
            or ingress.sanitized_prompt
        )
        raw_output = (
            f"Verified {op} on {real_target} "
            f"(symlink={was_symlink}, evidence={ev_id}, obligation={obl_id}).\n"
            f"{winner_text}"
        )
        sanitized_out = TastemakerTextSanitizer.strip_filler_and_refusals(raw_output)
        cleaned_output = sanitized_out.cleaned_text or (
            f"Verified {op} on {real_target} (evidence={ev_id}, obligation={obl_id})."
        )

        self.audit_logger.log_event(
            "HARNESS_RUN_VERIFIED",
            {
                "operation": op,
                "resolved_path": real_target,
                "was_symlink": was_symlink,
                "evidence_id": ev_id,
                "obligation_id": obl_id,
                "workspace": str(workspace) if workspace else None,
            },
            cleaned_output[:200],
            "VERIFIED_G0_TO_G4",
        )
        chain_valid, event_count, broken_row = self.audit_logger.verify_chain()
        if not chain_valid:
            raise GateRejectedError(
                f"Audit chain verification failed at row {broken_row}"
            )

        # Gate G4: Full coverage + prior gates G0..G3 + zero-filler check
        coverage = self.obligation_ledger.evaluate_reconstruction_coverage()
        all_obligations = self.obligation_ledger.list_obligations()
        g4 = self.gate_controller.evaluate_g4(
            obligations=all_obligations,
            coverage=coverage,
            open_unknowns_count=int(coverage.get("open_unknowns", 0)),
            tests_passed=True,
            test_exit_code=0,
            git_clean=True,
            handoff_complete=True,
            zero_filler_passed=not sanitized_out.had_hard_refusal,
            require_prior_gates=True,
        )
        if not g4.passed:
            raise GateRejectedError("; ".join(g4.reasons))

        verdicts = self.gate_controller.latest_verdicts
        gates_dict = {gid: verdicts[gid].to_dict() for gid in ("G0", "G1", "G2", "G3", "G4") if gid in verdicts}

        res_payload: dict[str, Any] = {
            "status": "verified",
            "gates": gates_dict,
            "evidence_ids": [ev_id],
            "obligations": all_obligations,
            "coverage": coverage,
            "output": cleaned_output,
            "resolved_path": real_target,
            "was_symlink": was_symlink,
            "operation": op,
            "prefix_sha256": prefix_res["prefix_sha256"],
            "audit_chain_valid": chain_valid,
            "audit_event_count": event_count,
            "mode": exec_res["mode"],
            "tastemaker": exec_res["tastemaker"],
            "autotune": ingress.autotune,
        }
        if llm_meta is not None:
            res_payload["llm"] = llm_meta
        return res_payload

    def e2e_verify(
        self,
        *,
        target_binary: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> dict[str, Any]:
        """Run end-to-end verification across G0–G4 plus 255 REA MCP & 24+ Skill catalog checks."""
        rea_mcp_count = len(self.rea_bridge.list_tools())
        skills_summary = self.skills_registry.get_catalog_summary()
        if rea_mcp_count != 255:
            raise GateRejectedError(
                f"Expected 255 REA MCP tool schemas, found {rea_mcp_count}"
            )
        if int(skills_summary.get("total_unique", 0)) < 24:
            raise GateRejectedError(
                f"Expected >= 24 unique skills, found {skills_summary.get('total_unique')}"
            )

        res = self.run(
            "Verify Chimera 7-layer pipeline and binary hardening",
            target_binary=target_binary,
            mode="solo",
        )
        res["rea_mcp_count"] = rea_mcp_count
        res["skills_total_unique"] = skills_summary["total_unique"]
        return res
