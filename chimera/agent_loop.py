"""Chimera Autonomous Multi-Turn ReAct Agent Loop (M9 + M10 Full Capability Export).

Connects all 7 Chimera layers and all 21 exported autonomous capabilities into an
iterative Thought -> Action -> Observation execution engine:
- Layer 1: Exported Chimera Soul (`AGENTS.md` + `chimera-core/SKILL.md`), IngressGateway (G0 + AutoTune) & Tastemaker zero-filler sanitization
- Layer 2: TokenDeficitCompactor + 16KB tool output truncation & evidence paging
- Layer 3: LiveLLMClient multi-turn chat (native tool_calls + `<chimera_tool>` fallback)
- Layer 4: EvidenceStore (SHA-256 `ev_<sha256>`), Merkle AuditChainLogger, FTS5 memory & taint quarantine
- Layer 5: ProcessIsolatedToolRunner, REAToolBridge (255 tools), HermesToolEnforcementInterceptor, CoW Self-Extension
- Layer 6: Bounded Subagent Spawning (`spawn_subagent` / `run_parallel_subagents`, research & executor modes)
- Layer 7: LoopGuard cycle/ping-pong blocker, ASTTracebackDiagnostics, GitMicroCommitManager & BackgroundTaskManager
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional, Union

from chimera.agent_tools_ext import (
    ArtifactStore,
    BackgroundTaskManager,
    EXTENDED_AGENT_TOOL_SCHEMAS,
    ScheduleRegistry,
    WebResearchTools,
)
from chimera.capability_router import (
    CapabilityRouter,
    RoutingDecision,
    VALID_ROUTE_MODES,
)
from chimera.layer1_ingress import TastemakerTextSanitizer
from chimera.layer2_context import truncate_tool_output_dict
from chimera.layer5_tools import GateRejectedError
from chimera.layer7_resilience import (
    ASTTracebackDiagnostics,
    GitMicroCommitManager,
    LoopGuard,
)
from chimera.llm_client import LiveLLMClient
from chimera.persona import build_exported_system_prompt
from chimera.runtime import ChimeraHarness
from chimera.types import Message, ProvenanceLevel

__all__ = [
    "CORE_AGENT_TOOL_SCHEMAS",
    "AGENT_TOOL_SCHEMAS",
    "parse_chimera_tool_blocks",
    "AutonomousAgentLoop",
]

def _get_protected_host_dirs() -> tuple[Path, ...]:
    home = Path.home()
    return (
        (home / ".gemini" / "antigravity-cli" / "builtin").resolve(),
        (home / ".agents" / "skills").resolve(),
        (home / ".hermes" / "skills").resolve(),
    )


_PROTECTED_HOST_DIRS: tuple[Path, ...] = _get_protected_host_dirs()

_READ_ONLY_BLOCKED_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "run_shell",
        "start_background_task",
        "manage_background_task",
        "schedule_task",
        "self_extend",
        "managed_tool",
        "spawn_subagent",
        "run_parallel_subagents",
    }
)

_CHIMERA_TOOL_TAG_RE = re.compile(
    r"<chimera_tool>\s*(.*?)\s*</chimera_tool>", re.DOTALL | re.IGNORECASE
)
_CHIMERA_TOOL_FENCE_RE = re.compile(
    r"```chimera_tool\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE
)

CORE_AGENT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "name": "run_shell",
        "description": "Execute a shell command in an isolated process group with timeout. Returns stdout, stderr, exit_code, and SHA-256 evidence_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run."},
                "cwd": {"type": "string", "description": "Optional working directory (defaults to workspace)."},
                "timeout": {"type": "number", "description": "Timeout in seconds (default 30, max 120)."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file with line numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path (relative to workspace or absolute)."},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line (default 250)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a text file on disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write."},
                "content": {"type": "string", "description": "Full file content."},
                "overwrite": {"type": "boolean", "description": "Allow overwriting existing file (default true)."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact text block in an existing file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to edit."},
                "target": {"type": "string", "description": "Exact existing text to replace."},
                "replacement": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "target", "replacement"],
        },
    },
    {
        "name": "list_dir",
        "description": "List files and directories inside a path.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path (default workspace root)."},
                "max_depth": {"type": "integer", "description": "Max directory depth (1..3, default 2)."},
            },
        },
    },
    {
        "name": "search_files",
        "description": "Search text or regex pattern across files in a directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex or substring pattern to search."},
                "path": {"type": "string", "description": "Directory or file path (default workspace root)."},
                "max_results": {"type": "integer", "description": "Maximum matching lines (default 40)."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "rea_inspect",
        "description": "Run a standalone REA Engine analysis operation on a binary, archive, or JS directory with SHA-256 evidence.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "description": "REA CLI operation, e.g. inspect-binary-hardening, inspect-elf-notes, inspect-native-exports, inspect-byte-entropy, inspect-artifact, analyze-javascript-application.",
                },
                "path": {"type": "string", "description": "Target file or directory path."},
            },
            "required": ["operation", "path"],
        },
    },
    {
        "name": "read_evidence",
        "description": "Page into retained >16KB evidence stored in EvidenceStore by evidence_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "evidence_id": {"type": "string", "description": "Evidence ID (ev_<64 hex>)."},
                "offset": {"type": "integer", "description": "Byte/line offset (default 0)."},
                "limit": {"type": "integer", "description": "Max lines to read (default 100, max 500)."},
            },
            "required": ["evidence_id"],
        },
    },
    {
        "name": "load_skill",
        "description": "Load instructions from one of Chimera's installed skills (e.g. reverse-engineer-anything, chimera-core, dag-workboard).",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill canonical name or directory alias."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "managed_tool",
        "description": "Execute a Hermes CoW user-defined managed tool registered in Chimera.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Managed tool name."},
                "arguments": {"type": "object", "description": "JSON arguments object for the tool."},
            },
            "required": ["name"],
        },
    },
)

AGENT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    CORE_AGENT_TOOL_SCHEMAS + EXTENDED_AGENT_TOOL_SCHEMAS
)


def parse_chimera_tool_blocks(text: str) -> list[dict[str, Any]]:
    """Extract fallback ``<chimera_tool>`` or ```` ```chimera_tool ```` JSON calls from model text."""
    calls: list[dict[str, Any]] = []
    if not text:
        return calls

    matches = list(_CHIMERA_TOOL_TAG_RE.findall(text))
    if not matches:
        matches = list(_CHIMERA_TOOL_FENCE_RE.findall(text))

    for idx, raw in enumerate(matches):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = parsed if isinstance(parsed, list) else [parsed]
        for item in items:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            args = item.get("arguments", {})
            if not isinstance(args, Mapping):
                args = {}
            calls.append(
                {
                    "id": str(item.get("id") or f"chimera_call_{idx}_{len(calls)}"),
                    "name": name,
                    "arguments": dict(args),
                }
            )
    return calls


def _is_protected_host_path(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    for root in _get_protected_host_dirs():
        if resolved == root or root in resolved.parents:
            return True
    return False


class AutonomousAgentLoop:
    """Multi-turn autonomous ReAct agent governed by all 7 Chimera layers."""

    def __init__(
        self,
        harness: ChimeraHarness,
        llm_client: LiveLLMClient,
        *,
        workspace: Optional[Union[str, os.PathLike[str]]] = None,
        max_turns: int = 10,
        use_native_tools: bool = True,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
        system_prompt_extra: Optional[str] = None,
        read_only: bool = False,
        role: str = "primary",
        auto_route: str = "off",
        _depth: int = 0,
    ) -> None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or not (1 <= max_turns <= 30):
            raise ValueError(f"max_turns must be an integer in 1..30, got {max_turns!r}")
        clean_route = str(auto_route or "off").strip().lower()
        if clean_route not in VALID_ROUTE_MODES:
            raise ValueError(
                f"auto_route must be one of {VALID_ROUTE_MODES}, got {auto_route!r}"
            )
        self.harness = harness
        self.llm_client = llm_client
        self.workspace = Path(workspace).resolve() if workspace else Path.cwd().resolve()
        self.max_turns = max_turns
        self.use_native_tools = use_native_tools
        self.on_event = on_event
        self.system_prompt_extra = system_prompt_extra
        self.read_only = bool(read_only)
        self.role = str(role or "primary").strip()
        self.auto_route: str = clean_route
        self._depth = int(_depth)

        self.loop_guard = LoopGuard(max_identical_calls=3, ping_pong_window=6, poll_tool_budget=5)
        self.bg_tasks = BackgroundTaskManager(self.harness.state_dir / "bg_tasks")
        self.schedules = ScheduleRegistry(self.harness.state_dir)
        self.artifacts = ArtifactStore(self.harness.state_dir)

        base_allowed = frozenset(t["name"] for t in self._base_tool_schemas())
        self.router = CapabilityRouter(
            self.harness,
            AGENT_TOOL_SCHEMAS,
            llm_client=self.llm_client,
            allowed_tool_names=base_allowed,
        )

        self.messages: list[dict[str, str]] = []
        self.evidence_ids: list[str] = []
        self.tool_history: list[dict[str, Any]] = []
        self.current_steps: list[dict[str, str]] = []
        self._mounted_tools: Optional[set[str]] = None
        self._mounted_skills: list[str] = []
        self._mounted_mcp: list[str] = []
        self.last_routing: Optional[RoutingDecision] = None
        self._turn_counter: int = 0
        self._closed: bool = False

    def __enter__(self) -> AutonomousAgentLoop:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.bg_tasks.close()

    def reset(self) -> None:
        self.messages.clear()
        self.evidence_ids.clear()
        self.tool_history.clear()
        self.current_steps.clear()
        self._mounted_tools = None
        self._mounted_skills.clear()
        self._mounted_mcp.clear()
        self.last_routing = None
        self.loop_guard = LoopGuard(max_identical_calls=3, ping_pong_window=6, poll_tool_budget=5)
        self._turn_counter = 0

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                pass

    def _base_tool_schemas(self) -> tuple[dict[str, Any], ...]:
        if self.read_only:
            return tuple(
                t for t in AGENT_TOOL_SCHEMAS if t["name"] not in _READ_ONLY_BLOCKED_TOOLS
            )
        if self._depth >= 2:
            return tuple(
                t for t in AGENT_TOOL_SCHEMAS if t["name"] not in ("spawn_subagent", "run_parallel_subagents")
            )
        return AGENT_TOOL_SCHEMAS

    def _active_tool_schemas(self) -> tuple[dict[str, Any], ...]:
        base = self._base_tool_schemas()
        if self._mounted_tools is None:
            return base
        return tuple(
            t
            for t in base
            if t["name"] in self._mounted_tools or t["name"] == "request_capabilities"
        )

    def _render_mounted_context(self) -> Optional[str]:
        blocks: list[str] = []
        if self.system_prompt_extra:
            blocks.append(self.system_prompt_extra)

        if self.last_routing is not None and self.last_routing.mode != "off":
            blocks.append(
                f"ACTIVE CAPABILITY ROUTING ({self.last_routing.mode}, execution_mode={self.last_routing.execution_mode}): "
                f"{self.last_routing.rationale}\n"
                "If you discover you need additional tools, skills, or REA MCP tools mid-task, "
                "call `request_capabilities` to hot-mount them immediately."
            )

        if self._mounted_skills:
            skill_parts: list[str] = ["AUTO-MOUNTED SKILLS FOR THIS TASK:"]
            for sname in self._mounted_skills:
                try:
                    sk = self.harness.skills_registry.load_skill_markdown(sname)
                    body = str(sk.get("markdown_body") or "").strip()[:1800]
                    skill_parts.append(f"### Skill: {sk.get('canonical_name', sname)}\n{body}")
                except Exception:
                    continue
            if len(skill_parts) > 1:
                blocks.append("\n\n".join(skill_parts))

        if self._mounted_mcp:
            mcp_parts: list[str] = [
                "AUTO-MOUNTED REA MCP TOOLS (invoke via `mcp_call(tool_name, arguments)`):"
            ]
            for mname in self._mounted_mcp:
                entry = self.router.index.mcp_tools.get(mname)
                if entry is None:
                    continue
                schema = entry.schema or {}
                params = schema.get("inputSchema") or schema.get("parameters") or {}
                props = params.get("properties") if isinstance(params, Mapping) else {}
                req = params.get("required") if isinstance(params, Mapping) else []
                prop_keys = list(props.keys())[:10] if isinstance(props, Mapping) else []
                mcp_parts.append(
                    f"- {mname}: {entry.description[:140]} | required={req} | params={prop_keys}"
                )
            if len(mcp_parts) > 1:
                blocks.append("\n".join(mcp_parts))

        return "\n\n".join(blocks) if blocks else None

    def _build_system_prompt(self) -> str:
        active_schemas = self._active_tool_schemas()
        try:
            skills_count = int(self.harness.skills_registry.get_catalog_summary().get("total_unique", 25))
        except Exception:
            skills_count = 25
        try:
            rea_count = len(self.harness.rea_bridge.list_tools())
        except Exception:
            rea_count = 255
        return build_exported_system_prompt(
            self.workspace,
            active_schemas,
            role=self.role,
            read_only=self.read_only,
            skills_count=skills_count,
            rea_tools_count=rea_count,
            extra_context=self._render_mounted_context(),
        )

    def _resolve_path(self, raw_path: Optional[str]) -> Path:
        if not raw_path or not str(raw_path).strip():
            return self.workspace
        p = Path(str(raw_path).strip()).expanduser()
        if not p.is_absolute():
            p = self.workspace / p
        return p.resolve()

    def _record_tool_evidence(
        self,
        tool_name: str,
        payload_text: str,
        *,
        subject_path: Optional[str] = None,
        authority: str = "controlled-replay",
    ) -> tuple[str, dict[str, Any]]:
        rec = self.harness.evidence_store.record_evidence(
            payload_text.encode("utf-8", errors="replace"),
            authority=authority,
            confidence="observed",
            subject_path=subject_path,
            operation=f"agent.{tool_name}",
        )
        ev_id = rec.evidence_id
        if ev_id not in self.evidence_ids:
            self.evidence_ids.append(ev_id)
        trunc = truncate_tool_output_dict(
            payload_text.encode("utf-8", errors="replace"),
            evidence_id=ev_id,
        )
        return ev_id, trunc

    def _run_child_subagent(
        self,
        role: str,
        prompt: str,
        *,
        mode: str = "research",
        max_turns: int = 5,
    ) -> dict[str, Any]:
        if self._depth >= 2:
            return {"ok": False, "error": "Max subagent nesting depth (2) reached"}
        clean_mode = (mode or "research").strip().lower()
        if clean_mode not in ("research", "executor"):
            return {"ok": False, "error": f"Invalid subagent mode: {mode!r}"}
        child_read_only = self.read_only or (clean_mode == "research")
        bounded_turns = min(max(int(max_turns or 5), 1), 10)
        with AutonomousAgentLoop(
            self.harness,
            self.llm_client,
            workspace=self.workspace,
            max_turns=bounded_turns,
            use_native_tools=self.use_native_tools,
            read_only=child_read_only,
            role=role,
            _depth=self._depth + 1,
        ) as child:
            sub_res = child.run_turn(prompt)
        for ev_id in sub_res.get("evidence_ids", []):
            if ev_id not in self.evidence_ids:
                self.evidence_ids.append(ev_id)
        return {
            "ok": sub_res.get("status") == "completed",
            "role": role,
            "mode": "research" if child_read_only else "executor",
            "status": sub_res.get("status"),
            "tool_calls_count": sub_res.get("tool_calls_count", 0),
            "evidence_ids": sub_res.get("evidence_ids", []),
            "output": sub_res.get("output", ""),
        }

    def _execute_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if self.read_only and name in _READ_ONLY_BLOCKED_TOOLS:
            return {
                "ok": False,
                "error": f"Tool '{name}' is disabled in read-only research subagent mode.",
            }

        args = dict(arguments)
        t0 = time.monotonic()

        if name == "run_shell":
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return {"ok": False, "error": "command is required"}
            cwd = self._resolve_path(args.get("cwd")) if args.get("cwd") else self.workspace
            timeout = min(max(float(args.get("timeout", 30.0) or 30.0), 1.0), 120.0)
            tr = self.harness.runner.execute_command(
                cmd,
                timeout=timeout,
                cwd=str(cwd),
                shell=True,
                tool_name="agent.run_shell",
                record_evidence=True,
            )
            ev_id = tr.evidence_id
            if ev_id and ev_id not in self.evidence_ids:
                self.evidence_ids.append(ev_id)
            combined = tr.stdout or ""
            if tr.stderr:
                combined = (combined + "\n[STDERR]\n" + tr.stderr).strip()
            if not ev_id:
                ev_id, trunc = self._record_tool_evidence(name, combined or "(no output)", subject_path=str(cwd))
                out_text = trunc["output"]
                truncated = bool(trunc["truncated"])
            else:
                trunc = truncate_tool_output_dict(
                    (combined or "(no output)").encode("utf-8", errors="replace"),
                    evidence_id=ev_id,
                )
                out_text = trunc["output"]
                truncated = bool(trunc["truncated"])
            res: dict[str, Any] = {
                "ok": tr.success,
                "exit_code": tr.exit_code,
                "timed_out": tr.timed_out,
                "output": out_text,
                "truncated": truncated,
                "evidence_id": ev_id,
                "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
            if tr.stderr and "Traceback (most recent call last):" in tr.stderr:
                try:
                    res["traceback_diagnostics"] = ASTTracebackDiagnostics.analyze(tr.stderr)
                except Exception:
                    pass
            return res

        if name == "read_file":
            fpath = self._resolve_path(args.get("path"))
            if not fpath.is_file():
                return {"ok": False, "error": f"File not found: {fpath}"}
            start_line = max(1, int(args.get("start_line", 1) or 1))
            end_line = max(start_line, int(args.get("end_line", start_line + 249) or (start_line + 249)))
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            total = len(lines)
            sliced = lines[start_line - 1 : end_line]
            numbered = "\n".join(f"{start_line + i}: {ln}" for i, ln in enumerate(sliced))
            ev_id, trunc = self._record_tool_evidence(
                name, numbered or "(empty file)", subject_path=str(fpath)
            )
            return {
                "ok": True,
                "path": str(fpath),
                "total_lines": total,
                "range": [start_line, min(end_line, total)],
                "content": trunc["output"],
                "truncated": bool(trunc["truncated"]),
                "evidence_id": ev_id,
            }

        if name == "write_file":
            fpath = self._resolve_path(args.get("path"))
            if _is_protected_host_path(fpath):
                return {"ok": False, "error": f"Refused write to protected host path: {fpath}"}
            overwrite = bool(args.get("overwrite", True))
            if fpath.exists() and not overwrite:
                return {"ok": False, "error": f"File already exists and overwrite=False: {fpath}"}
            content = str(args.get("content", ""))
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")
            ev_id, _ = self._record_tool_evidence(
                name, f"Wrote {len(content.encode('utf-8'))} bytes to {fpath}", subject_path=str(fpath)
            )
            return {
                "ok": True,
                "path": str(fpath),
                "bytes_written": len(content.encode("utf-8")),
                "evidence_id": ev_id,
            }

        if name == "edit_file":
            fpath = self._resolve_path(args.get("path"))
            if _is_protected_host_path(fpath):
                return {"ok": False, "error": f"Refused edit on protected host path: {fpath}"}
            if not fpath.is_file():
                return {"ok": False, "error": f"File not found: {fpath}"}
            target = str(args.get("target", ""))
            replacement = str(args.get("replacement", ""))
            if not target:
                return {"ok": False, "error": "target must be non-empty"}
            raw = fpath.read_text(encoding="utf-8")
            count = raw.count(target)
            if count == 0:
                return {"ok": False, "error": f"target text not found in {fpath}"}
            updated = raw.replace(target, replacement)
            fpath.write_text(updated, encoding="utf-8")
            ev_id, _ = self._record_tool_evidence(
                name, f"Replaced {count} occurrence(s) in {fpath}", subject_path=str(fpath)
            )
            return {
                "ok": True,
                "path": str(fpath),
                "replacements": count,
                "evidence_id": ev_id,
            }

        if name == "list_dir":
            dpath = self._resolve_path(args.get("path"))
            if not dpath.is_dir():
                return {"ok": False, "error": f"Directory not found: {dpath}"}
            max_depth = min(max(int(args.get("max_depth", 2) or 2), 1), 3)
            entries: list[str] = []
            base_depth = len(dpath.parts)
            for root, dirs, files in os.walk(dpath):
                cur = Path(root)
                depth = len(cur.parts) - base_depth
                dirs[:] = sorted(
                    d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache", "node_modules")
                )
                rel_dir = "." if cur == dpath else str(cur.relative_to(dpath))
                if depth > 0:
                    entries.append(f"[dir]  {rel_dir}/")
                for fname in sorted(files):
                    rel_f = fname if cur == dpath else f"{rel_dir}/{fname}"
                    entries.append(f"[file] {rel_f}")
                if depth >= max_depth:
                    dirs.clear()
                if len(entries) >= 300:
                    entries.append("... (truncated at 300 entries)")
                    break
            body = "\n".join(entries) or "(empty directory)"
            ev_id, trunc = self._record_tool_evidence(name, body, subject_path=str(dpath))
            return {
                "ok": True,
                "path": str(dpath),
                "count": len(entries),
                "listing": trunc["output"],
                "evidence_id": ev_id,
            }

        if name == "search_files":
            pattern = str(args.get("pattern") or "")
            if not pattern:
                return {"ok": False, "error": "pattern is required"}
            target_path = self._resolve_path(args.get("path"))
            max_results = min(max(int(args.get("max_results", 40) or 40), 1), 200)
            try:
                rx = re.compile(pattern)
            except re.error:
                rx = re.compile(re.escape(pattern))
            hits: list[str] = []
            files_to_scan: list[Path] = []
            if target_path.is_file():
                files_to_scan = [target_path]
            elif target_path.is_dir():
                for root, dirs, files in os.walk(target_path):
                    dirs[:] = sorted(
                        d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache", "node_modules")
                    )
                    for fname in sorted(files):
                        files_to_scan.append(Path(root) / fname)
            else:
                return {"ok": False, "error": f"Path not found: {target_path}"}

            for fp in files_to_scan:
                if len(hits) >= max_results:
                    break
                try:
                    if fp.stat().st_size > 1024 * 1024:
                        continue
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for lineno, line in enumerate(txt.splitlines(), 1):
                    if rx.search(line):
                        rel = str(fp.relative_to(self.workspace)) if self.workspace in fp.parents else str(fp)
                        hits.append(f"{rel}:{lineno}: {line.strip()[:160]}")
                        if len(hits) >= max_results:
                            break
            body = "\n".join(hits) or "(no matches)"
            ev_id, trunc = self._record_tool_evidence(name, body, subject_path=str(target_path))
            return {
                "ok": True,
                "match_count": len(hits),
                "matches": trunc["output"],
                "evidence_id": ev_id,
            }

        if name == "rea_inspect":
            op = str(args.get("operation") or "").strip()
            raw_p = str(args.get("path") or "").strip()
            if not op or not raw_p:
                return {"ok": False, "error": "operation and path are required"}
            resolved = self._resolve_path(raw_p)
            if not resolved.exists():
                return {"ok": False, "error": f"Target path not found: {resolved}"}
            rea_res = self.harness.rea_bridge.invoke(
                op, {"path": str(resolved)}, transport="cli"
            )
            ev_id = rea_res.evidence_id
            if ev_id and ev_id not in self.evidence_ids:
                self.evidence_ids.append(ev_id)
            raw_out = rea_res.stdout or rea_res.stderr or rea_res.error or ""
            trunc = truncate_tool_output_dict(
                raw_out.encode("utf-8", errors="replace"),
                evidence_id=ev_id or "ev_" + "0" * 64,
            )
            return {
                "ok": rea_res.success,
                "operation": op,
                "path": str(resolved),
                "evidence_id": ev_id,
                "output": trunc["output"],
                "truncated": bool(trunc["truncated"]),
                "error": rea_res.error,
            }

        if name == "read_evidence":
            ev_id = str(args.get("evidence_id") or "").strip()
            if not ev_id:
                return {"ok": False, "error": "evidence_id is required"}
            offset = max(0, int(args.get("offset", 0) or 0))
            limit = min(max(int(args.get("limit", 100) or 100), 1), 500)
            page = self.harness.evidence_store.read_retained_evidence(
                {
                    "kind": "retained-evidence",
                    "evidence_id": ev_id,
                    "view_offset": offset,
                    "view_limit": limit,
                }
            )
            return {"ok": True, **page}

        if name == "load_skill":
            sk_name = str(args.get("name") or "").strip()
            if not sk_name:
                return {"ok": False, "error": "name is required"}
            sk = self.harness.skills_registry.load_skill_markdown(sk_name)
            body = sk.get("markdown_body", "")
            ev_id, trunc = self._record_tool_evidence(name, body)
            return {
                "ok": True,
                "name": sk.get("canonical_name", sk_name),
                "content": trunc["output"],
                "evidence_id": ev_id,
            }

        if name == "managed_tool":
            tname = str(args.get("name") or "").strip()
            targs = args.get("arguments")
            if not tname:
                return {"ok": False, "error": "name is required"}
            if not isinstance(targs, Mapping):
                targs = {}
            tr = self.harness.skills_registry.execute_managed_tool(tname, dict(targs))
            ev_id = tr.evidence_id
            if ev_id and ev_id not in self.evidence_ids:
                self.evidence_ids.append(ev_id)
            return {
                "ok": tr.success,
                "exit_code": tr.exit_code,
                "stdout": tr.stdout,
                "stderr": tr.stderr,
                "evidence_id": ev_id,
            }

        # --- M10 Exported Capabilities ---

        if name == "update_steps":
            raw_steps = args.get("steps")
            if not isinstance(raw_steps, list) or not raw_steps:
                return {"ok": False, "error": "steps must be a non-empty list"}
            valid_statuses = {"pending", "in_progress", "done", "skipped", "failed"}
            cleaned: list[dict[str, str]] = []
            for item in raw_steps[:12]:
                if not isinstance(item, Mapping):
                    continue
                title = str(item.get("title") or "").strip()
                status = str(item.get("status") or "pending").strip().lower()
                if title and status in valid_statuses:
                    cleaned.append({"title": title, "status": status})
            if not cleaned:
                return {"ok": False, "error": "No valid step entries provided"}
            self.current_steps = cleaned
            self._emit({"type": "steps_updated", "steps": cleaned})
            return {"ok": True, "count": len(cleaned), "steps": cleaned}

        if name == "spawn_subagent":
            role = str(args.get("role") or "Subagent").strip()
            sub_prompt = str(args.get("prompt") or "").strip()
            if not sub_prompt:
                return {"ok": False, "error": "prompt is required"}
            mode = str(args.get("mode") or "research").strip()
            max_turns = int(args.get("max_turns", 5) or 5)
            return self._run_child_subagent(role, sub_prompt, mode=mode, max_turns=max_turns)

        if name == "run_parallel_subagents":
            raw_tasks = args.get("tasks")
            if not isinstance(raw_tasks, list) or not (1 <= len(raw_tasks) <= 4):
                return {"ok": False, "error": "tasks must contain 1..4 subtask specs"}
            specs: list[tuple[str, str, str, int]] = []
            for idx, t in enumerate(raw_tasks):
                if not isinstance(t, Mapping) or not str(t.get("prompt") or "").strip():
                    return {"ok": False, "error": f"tasks[{idx}] requires a non-empty prompt"}
                specs.append(
                    (
                        str(t.get("role") or f"Worker-{idx + 1}").strip(),
                        str(t["prompt"]).strip(),
                        str(t.get("mode") or "research").strip(),
                        int(t.get("max_turns", 5) or 5),
                    )
                )
            with ThreadPoolExecutor(max_workers=min(4, len(specs))) as pool:
                futures = [
                    pool.submit(
                        self._run_child_subagent, r, p, mode=m, max_turns=mt
                    )
                    for r, p, m, mt in specs
                ]
                results = [f.result() for f in futures]
            return {
                "ok": all(r.get("ok") for r in results),
                "count": len(results),
                "results": results,
            }

        if name == "web_search":
            query = str(args.get("query") or "").strip()
            max_results = int(args.get("max_results", 5) or 5)
            res = WebResearchTools.web_search(query, max_results=max_results)
            ev_id, _ = self._record_tool_evidence(
                name, json.dumps(res, ensure_ascii=False), authority="controlled-replay"
            )
            res["evidence_id"] = ev_id
            return res

        if name == "fetch_url":
            url = str(args.get("url") or "").strip()
            timeout = float(args.get("timeout", 15.0) or 15.0)
            res = WebResearchTools.fetch_url(url, timeout=timeout)
            text_body = str(res.get("text") or res.get("error") or "")
            ev_id, trunc = self._record_tool_evidence(
                name, text_body, subject_path=url, authority="controlled-replay"
            )
            if "text" in res:
                res["text"] = trunc["output"]
                res["truncated"] = bool(res.get("truncated") or trunc["truncated"])
            res["evidence_id"] = ev_id
            return res

        if name == "start_background_task":
            cmd = str(args.get("command") or "").strip()
            cwd = self._resolve_path(args.get("cwd")) if args.get("cwd") else self.workspace
            return self.bg_tasks.start(cmd, cwd=cwd)

        if name == "manage_background_task":
            act = str(args.get("action") or "").strip().lower()
            if act == "list":
                return self.bg_tasks.list_tasks()
            tid = str(args.get("task_id") or "").strip()
            if not tid:
                return {"ok": False, "error": "task_id is required"}
            if act == "status":
                return self.bg_tasks.status(tid, tail_lines=int(args.get("tail_lines", 40) or 40))
            if act == "kill":
                return self.bg_tasks.kill(tid)
            return {"ok": False, "error": f"Unknown background task action: {act!r}"}

        if name == "schedule_task":
            act = str(args.get("action") or "").strip().lower()
            if act == "list":
                return self.schedules.list_all()
            if act == "create":
                return self.schedules.create(
                    str(args.get("prompt") or ""),
                    cron=args.get("cron"),
                    delay_seconds=args.get("delay_seconds"),
                )
            if act == "cancel":
                sid = str(args.get("schedule_id") or "").strip()
                if not sid:
                    return {"ok": False, "error": "schedule_id is required"}
                return self.schedules.cancel(sid)
            return {"ok": False, "error": f"Unknown schedule action: {act!r}"}

        if name == "memory_store":
            act = str(args.get("action") or "").strip().lower()
            if act == "save":
                key = str(args.get("key") or "").strip()
                val = str(args.get("value") or "").strip()
                if not key or not val:
                    return {"ok": False, "error": "key and value are required"}
                prov = str(args.get("provenance") or ProvenanceLevel.USER_DIRECT.value)
                ev_arg = args.get("evidence_id")
                ingested = self.harness.fact_extractor.ingest_fact(
                    key, val, provenance=prov, evidence_id=ev_arg
                )
                return {"ok": bool(ingested.get("stored")), **ingested}
            if act == "search":
                q = str(args.get("query") or "").strip()
                limit = min(max(int(args.get("limit", 10) or 10), 1), 50)
                if not q:
                    return {"ok": False, "error": "query is required"}
                q_low = q.lower()
                facts = [
                    f
                    for f in self.harness.fact_extractor.list_facts()
                    if q_low in str(f.get("key", "")).lower()
                    or q_low in str(f.get("value", "")).lower()
                ][:limit]
                ev_hits = self.harness.evidence_store.search_fts(q, limit=limit)
                return {
                    "ok": True,
                    "query": q,
                    "facts": facts,
                    "evidence_hits": ev_hits,
                }
            return {"ok": False, "error": f"Unknown memory_store action: {act!r}"}

        if name == "save_artifact":
            art_name = str(args.get("name") or "").strip()
            art_content = str(args.get("content") or "")
            art_summary = str(args.get("summary") or "")
            saved = self.artifacts.save(art_name, art_content, summary=art_summary)
            ev_id, _ = self._record_tool_evidence(
                name, art_content, subject_path=saved["path"]
            )
            saved["evidence_id"] = ev_id
            return saved

        if name == "self_extend":
            act = str(args.get("action") or "").strip().lower()
            if act == "list_rea_tools":
                q = str(args.get("query") or "").strip().lower()
                tools = self.harness.rea_bridge.list_tools()
                if q:
                    tools = [t for t in tools if q in t.lower()]
                return {"ok": True, "count": len(tools), "tools": tools[:100]}
            if act == "create_tool":
                tname = str(args.get("name") or "").strip()
                code = str(args.get("handler_code") or "")
                desc = str(args.get("description") or f"Managed tool {tname}")
                params = args.get("parameters")
                if not tname or not code:
                    return {"ok": False, "error": "name and handler_code are required"}
                reg = self.harness.skills_registry
                try:
                    existing = reg.get_managed_tool(tname)
                except Exception:
                    existing = None
                if existing is not None:
                    entry = reg.edit_tool(
                        tname,
                        description=desc,
                        parameters=dict(params) if isinstance(params, Mapping) else None,
                        handler_code=code,
                    )
                else:
                    entry = reg.register_tool(
                        tname,
                        description=desc,
                        parameters=dict(params) if isinstance(params, Mapping) else None,
                        handler_code=code,
                    )
                return {"ok": True, "tool": entry.to_dict()}
            if act == "create_skill":
                sname = str(args.get("name") or "").strip()
                body = str(args.get("body") or "")
                desc = str(args.get("description") or f"Managed skill {sname}")
                if not sname or not body:
                    return {"ok": False, "error": "name and body are required"}
                entry = self.harness.skills_registry.create_skill(
                    sname, description=desc, body=body
                )
                return {"ok": True, "skill": entry.to_dict()}
            if act == "git_micro_commit":
                repo_dir = self._resolve_path(args.get("repo_dir"))
                module = str(args.get("module") or "").strip()
                intent = str(args.get("intent") or "").strip()
                ev_id = str(args.get("evidence_id") or "").strip()
                edits = args.get("edits")
                test_cmd = str(args.get("test_cmd") or "").strip()
                if not (module and intent and ev_id and test_cmd and isinstance(edits, Mapping)):
                    return {
                        "ok": False,
                        "error": "module, intent, evidence_id, edits, and test_cmd are required",
                    }
                mgr = GitMicroCommitManager(
                    repo_dir,
                    runner=self.harness.runner,
                    gate_controller=self.harness.gate_controller,
                )
                tx = mgr.execute_transaction(
                    module=module,
                    intent=intent,
                    evidence_id=ev_id,
                    edits=dict(edits),
                    test_cmd=test_cmd,
                )
                return {"ok": bool(tx.get("committed")), **tx}
            return {"ok": False, "error": f"Unknown self_extend action: {act!r}"}

        if name == "mcp_call":
            tname = str(args.get("tool_name") or "").strip()
            targs = args.get("arguments")
            transport = str(args.get("transport") or "auto").strip().lower()
            if not tname:
                return {"ok": False, "error": "tool_name is required"}
            if not isinstance(targs, Mapping):
                targs = {}
            if transport not in ("auto", "cli", "mcp"):
                transport = "auto"
            rea_res = self.harness.rea_bridge.invoke(
                tname, dict(targs), transport=transport  # type: ignore[arg-type]
            )
            ev_id = rea_res.evidence_id
            if ev_id and ev_id not in self.evidence_ids:
                self.evidence_ids.append(ev_id)
            raw_out = rea_res.stdout or rea_res.stderr or rea_res.error or ""
            trunc = truncate_tool_output_dict(
                raw_out.encode("utf-8", errors="replace"),
                evidence_id=ev_id or "ev_" + "0" * 64,
            )
            return {
                "ok": rea_res.success,
                "tool_name": tname,
                "transport": transport,
                "evidence_id": ev_id,
                "output": trunc["output"],
                "truncated": bool(trunc["truncated"]),
                "error": rea_res.error,
            }

        if name == "request_capabilities":
            query = str(args.get("query") or "").strip()
            add_tools = args.get("add_tools") if isinstance(args.get("add_tools"), list) else []
            add_skills = args.get("add_skills") if isinstance(args.get("add_skills"), list) else []
            add_mcp = args.get("add_mcp") if isinstance(args.get("add_mcp"), list) else []

            mounted_new_tools: list[str] = []
            mounted_new_skills: list[str] = []
            mounted_new_mcp: list[str] = []
            rejected: list[str] = []

            if self._mounted_tools is None:
                self._mounted_tools = set(self.router.index.tools.keys())

            for tn in add_tools:
                key = str(tn).strip()
                if key in self.router.index.tools:
                    if key not in self._mounted_tools:
                        self._mounted_tools.add(key)
                        mounted_new_tools.append(key)
                else:
                    rejected.append(f"tool:{key}")

            for sn in add_skills:
                key = str(sn).strip()
                if key in self.router.index.skills:
                    if key not in self._mounted_skills:
                        self._mounted_skills.append(key)
                        mounted_new_skills.append(key)
                else:
                    rejected.append(f"skill:{key}")

            for mn in add_mcp:
                key = str(mn).strip()
                if key in self.router.index.mcp_tools:
                    if key not in self._mounted_mcp:
                        self._mounted_mcp.append(key)
                        mounted_new_mcp.append(key)
                    if "mcp_call" in self.router.index.tools:
                        self._mounted_tools.add("mcp_call")
                else:
                    rejected.append(f"mcp:{key}")

            search_res = self.router.search_catalog(query) if query else None
            if mounted_new_tools or mounted_new_skills or mounted_new_mcp:
                self._emit(
                    {
                        "type": "capabilities_hot_mounted",
                        "tools": mounted_new_tools,
                        "skills": mounted_new_skills,
                        "mcp": mounted_new_mcp,
                    }
                )
            return {
                "ok": True,
                "hot_mounted": {
                    "tools": mounted_new_tools,
                    "skills": mounted_new_skills,
                    "mcp": mounted_new_mcp,
                },
                "rejected": rejected,
                "currently_mounted": {
                    "tools": sorted(self._mounted_tools),
                    "skills": list(self._mounted_skills),
                    "mcp": list(self._mounted_mcp),
                },
                "search_results": search_res,
            }

        return {"ok": False, "error": f"Unknown tool: {name!r}"}

    def _compact_if_needed(self) -> None:
        if len(self.messages) <= 12:
            return
        msg_objs = [
            Message(role=m["role"], content=m["content"]) for m in self.messages
        ]
        res = self.harness.compactor.compact(
            msg_objs,
            budget_tokens=6000,
            max_context_messages=12,
        )
        compacted = [{"role": m.role, "content": m.content} for m in res.messages]
        if compacted and self.messages and compacted[0]["content"] != self.messages[0]["content"]:
            compacted.insert(0, self.messages[0])
        self.messages = compacted

    def run_turn(self, prompt: str) -> dict[str, Any]:
        """Run an autonomous multi-turn ReAct execution for ``prompt`` until completion or max_turns."""
        ingress = self.harness.ingress_gateway.process_prompt(
            prompt, turn=self._turn_counter
        )
        if not ingress.gate_g0.passed:
            raise GateRejectedError("; ".join(ingress.gate_g0.reasons))

        self.messages.append({"role": "user", "content": ingress.sanitized_prompt})

        # Dynamic Capability Routing (M11): AI or heuristic selects tools, skills & REA MCP tools
        if self.auto_route != "off":
            decision = self.router.decide(ingress.sanitized_prompt, mode=self.auto_route)
            self.last_routing = decision
            if self._mounted_tools is None:
                self._mounted_tools = set(decision.selected_tools)
            else:
                self._mounted_tools.update(decision.selected_tools)
            for sname in decision.selected_skills:
                if sname not in self._mounted_skills:
                    self._mounted_skills.append(sname)
            for mname in decision.selected_mcp:
                if mname not in self._mounted_mcp:
                    self._mounted_mcp.append(mname)
            self.harness.audit_logger.log_event(
                "CAPABILITY_ROUTING_DECIDED",
                decision.to_dict(),
                decision.rationale[:200],
                "ROUTED",
            )
            self._emit({"type": "capabilities_selected", **decision.to_dict()})

        steps_taken: list[dict[str, Any]] = []
        promise_nudges = 0
        final_text = ""
        completed = False
        stop_reason = "completed"

        for step_idx in range(1, self.max_turns + 1):
            self._turn_counter += 1
            self._compact_if_needed()

            # Rebuild active prompt & tool list each turn so mid-task hot-mounts take effect immediately
            system_prompt = self._build_system_prompt()
            active_schemas = self._active_tool_schemas()
            tools_param = active_schemas if self.use_native_tools else None

            self._emit(
                {
                    "type": "turn_start",
                    "step": step_idx,
                    "max_turns": self.max_turns,
                    "provider": self.llm_client.provider,
                    "model": self.llm_client.model,
                }
            )

            resp = self.llm_client.chat(
                self.messages,
                autotune=ingress.autotune,
                system_prompt=system_prompt,
                tools=tools_param,
            )

            tool_calls: list[dict[str, Any]] = list(resp.tool_calls)
            if not tool_calls and resp.content:
                tool_calls = parse_chimera_tool_blocks(resp.content)

            if not tool_calls:
                enforce = self.harness.tool_enforcer.evaluate_turn(
                    resp.content, tool_calls=[]
                )
                if not enforce.get("passed", True) and step_idx < self.max_turns and promise_nudges < 2:
                    promise_nudges += 1
                    self.messages.append({"role": "assistant", "content": resp.content})
                    nudge = (
                        "HERMES ENFORCEMENT: You promised an operational action without invoking a tool. "
                        "Execute the required tool right now using function calling or "
                        '<chimera_tool>{"name": "...", "arguments": {...}}</chimera_tool>.'
                    )
                    self.messages.append({"role": "user", "content": nudge})
                    steps_taken.append(
                        {
                            "step": step_idx,
                            "type": "promise_intercepted",
                            "reason": enforce.get("reason"),
                        }
                    )
                    self._emit(
                        {
                            "type": "promise_intercepted",
                            "step": step_idx,
                            "reason": enforce.get("reason"),
                        }
                    )
                    continue

                sanitized = TastemakerTextSanitizer.strip_filler_and_refusals(resp.content)
                final_text = sanitized.cleaned_text or resp.content
                self.messages.append({"role": "assistant", "content": final_text})
                completed = True
                stop_reason = "completed"
                self._emit({"type": "final_answer", "step": step_idx, "content": final_text})
                break

            assistant_summary = resp.content.strip() if resp.content else ""
            if not assistant_summary:
                assistant_summary = "Invoking tools: " + ", ".join(tc["name"] for tc in tool_calls)
            self.messages.append({"role": "assistant", "content": assistant_summary})

            observations: list[str] = []
            for tc in tool_calls:
                t_name = str(tc.get("name", "")).strip()
                t_args = tc.get("arguments") if isinstance(tc.get("arguments"), Mapping) else {}

                self._emit(
                    {
                        "type": "tool_call",
                        "step": step_idx,
                        "tool": t_name,
                        "arguments": dict(t_args),
                    }
                )

                lv = self.loop_guard.record_and_check(t_name, dict(t_args))
                if lv.blocked:
                    result_obj: dict[str, Any] = {
                        "ok": False,
                        "loop_blocked": True,
                        "error": f"LoopGuard blocked repeated call: {lv.reason}. Change strategy or conclude.",
                    }
                else:
                    try:
                        result_obj = self._execute_tool(t_name, t_args)
                    except Exception as exc:
                        result_obj = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

                self.harness.audit_logger.log_event(
                    "AGENT_TOOL_CALL",
                    {
                        "role": self.role,
                        "step": step_idx,
                        "tool": t_name,
                        "ok": bool(result_obj.get("ok")),
                        "evidence_id": result_obj.get("evidence_id"),
                        "loop_blocked": bool(result_obj.get("loop_blocked", False)),
                    },
                    json.dumps(result_obj, ensure_ascii=False)[:200],
                    "OK" if result_obj.get("ok") else "ERROR",
                )

                record_entry = {
                    "step": step_idx,
                    "tool": t_name,
                    "arguments": dict(t_args),
                    "ok": bool(result_obj.get("ok")),
                    "evidence_id": result_obj.get("evidence_id"),
                    "loop_blocked": bool(result_obj.get("loop_blocked", False)),
                }
                self.tool_history.append(record_entry)
                steps_taken.append(record_entry)
                self._emit(
                    {
                        "type": "tool_result",
                        "step": step_idx,
                        "tool": t_name,
                        "ok": bool(result_obj.get("ok")),
                        "evidence_id": result_obj.get("evidence_id"),
                        "loop_blocked": bool(result_obj.get("loop_blocked", False)),
                    }
                )

                obs_json = json.dumps(result_obj, ensure_ascii=False, allow_nan=False)
                observations.append(f"[TOOL RESULT: {t_name}]\n{obs_json}")

            self.messages.append(
                {
                    "role": "user",
                    "content": "\n\n".join(observations)
                    + "\n\nUse these verified tool results to continue or provide the final answer.",
                }
            )
        else:
            stop_reason = "max_turns_reached"
            final_text = (
                f"Reached max_turns ({self.max_turns}) after {len(self.tool_history)} tool call(s). "
                "Inspect tool_history and evidence_ids for collected findings."
            )

        chain_valid, audit_count, _ = self.harness.audit_logger.verify_chain()
        return {
            "status": "completed" if completed else "max_turns_reached",
            "stop_reason": stop_reason,
            "output": final_text,
            "turns_used": len({s["step"] for s in steps_taken}) + (1 if completed else 0),
            "tool_calls_count": len(self.tool_history),
            "steps": steps_taken,
            "checklist": list(self.current_steps),
            "routing": self.last_routing.to_dict() if self.last_routing is not None else None,
            "mounted_capabilities": {
                "tools": sorted(self._mounted_tools) if self._mounted_tools is not None else [t["name"] for t in self._base_tool_schemas()],
                "skills": list(self._mounted_skills),
                "mcp": list(self._mounted_mcp),
            },
            "evidence_ids": list(self.evidence_ids),
            "audit_chain_valid": chain_valid,
            "audit_event_count": audit_count,
            "workspace": str(self.workspace),
            "role": self.role,
            "llm": {
                "provider": self.llm_client.provider,
                "model": self.llm_client.model,
                "base_url": self.llm_client.base_url,
            },
            "autotune": ingress.autotune,
        }
