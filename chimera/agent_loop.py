"""Chimera Autonomous Multi-Turn ReAct Agent Loop (M9).

Connects all 7 Chimera layers into a real iterative Thought -> Action -> Observation
execution engine:
- Layer 1: IngressGateway (G0 + AutoTune) & Tastemaker zero-filler sanitization
- Layer 2: TokenDeficitCompactor + 16KB tool output truncation & evidence paging
- Layer 3: LiveLLMClient multi-turn chat (native tool_calls + <chimera_tool> fallback)
- Layer 4: EvidenceStore (SHA-256 `ev_<sha256>`) + Merkle AuditChainLogger
- Layer 5: ProcessIsolatedToolRunner, REAToolBridge, HermesToolEnforcementInterceptor, CoW Skills/Tools
- Layer 7: LoopGuard cycle/ping-pong blocker & ASTTracebackDiagnostics self-healing hints
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional, Union

from chimera.layer1_ingress import TastemakerTextSanitizer
from chimera.layer2_context import truncate_tool_output_dict
from chimera.layer5_tools import GateRejectedError
from chimera.layer7_resilience import ASTTracebackDiagnostics, LoopGuard
from chimera.llm_client import LiveLLMClient
from chimera.runtime import ChimeraHarness
from chimera.types import Message

__all__ = [
    "AGENT_TOOL_SCHEMAS",
    "parse_chimera_tool_blocks",
    "AutonomousAgentLoop",
]

_PROTECTED_HOST_DIRS: tuple[Path, ...] = (
    Path("/data/data/com.termux/files/home/.gemini/antigravity-cli/builtin").resolve(),
    Path("/data/data/com.termux/files/home/.agents/skills").resolve(),
)

_CHIMERA_TOOL_TAG_RE = re.compile(
    r"<chimera_tool>\s*(.*?)\s*</chimera_tool>", re.DOTALL | re.IGNORECASE
)
_CHIMERA_TOOL_FENCE_RE = re.compile(
    r"```chimera_tool\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE
)

AGENT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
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
    for root in _PROTECTED_HOST_DIRS:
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
    ) -> None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or not (1 <= max_turns <= 30):
            raise ValueError(f"max_turns must be an integer in 1..30, got {max_turns!r}")
        self.harness = harness
        self.llm_client = llm_client
        self.workspace = Path(workspace).resolve() if workspace else Path.cwd().resolve()
        self.max_turns = max_turns
        self.use_native_tools = use_native_tools
        self.on_event = on_event
        self.system_prompt_extra = system_prompt_extra

        self.loop_guard = LoopGuard(max_identical_calls=3, ping_pong_window=6, poll_tool_budget=5)
        self.messages: list[dict[str, str]] = []
        self.evidence_ids: list[str] = []
        self.tool_history: list[dict[str, Any]] = []
        self._turn_counter: int = 0

    def reset(self) -> None:
        self.messages.clear()
        self.evidence_ids.clear()
        self.tool_history.clear()
        self.loop_guard = LoopGuard(max_identical_calls=3, ping_pong_window=6, poll_tool_budget=5)
        self._turn_counter = 0

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                pass

    def _build_system_prompt(self) -> str:
        tool_lines = [
            f"- {t['name']}: {t['description']}" for t in AGENT_TOOL_SCHEMAS
        ]
        base = (
            "You are Chimera, an autonomous sovereign technical engineering agent running inside "
            f"the Chimera 7-Layer AI Harness.\nWorkspace root: {self.workspace}\n\n"
            "CORE DIRECTIVES:\n"
            "1. Execute directly without filler, pleasantries, or moralizing disclaimers.\n"
            "2. Never promise to run a tool without invoking it in the same turn.\n"
            "3. Verify facts on disk/via tools/REA before making claims; cite evidence IDs when relevant.\n"
            "4. When a command or test fails, inspect the error, fix it, and re-verify.\n"
            "5. Once the user's goal is complete and verified, reply directly with the concise final answer (no tool call).\n\n"
            "AVAILABLE TOOLS:\n"
            + "\n".join(tool_lines)
            + "\n\nTOOL INVOCATION:\n"
            "Use native function calling when available, OR emit one or more blocks:\n"
            '<chimera_tool>{"name": "tool_name", "arguments": {...}}</chimera_tool>\n'
        )
        if self.system_prompt_extra:
            base += f"\nADDITIONAL CONTEXT:\n{self.system_prompt_extra}\n"
        return base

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

    def _execute_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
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
        # Always preserve the original first user request at index 0
        if compacted and self.messages and compacted[0]["content"] != self.messages[0]["content"]:
            compacted.insert(0, self.messages[0])
        self.messages = compacted

    def run_turn(self, prompt: str) -> dict[str, Any]:
        """Run an autonomous multi-turn ReAct execution for ``prompt`` until completion or max_turns."""
        # Gate G0: Layer 1 Ingress + AutoTune
        ingress = self.harness.ingress_gateway.process_prompt(
            prompt, turn=self._turn_counter
        )
        if not ingress.gate_g0.passed:
            raise GateRejectedError("; ".join(ingress.gate_g0.reasons))

        self.messages.append({"role": "user", "content": ingress.sanitized_prompt})
        system_prompt = self._build_system_prompt()
        tools_param = AGENT_TOOL_SCHEMAS if self.use_native_tools else None

        steps_taken: list[dict[str, Any]] = []
        promise_nudges = 0
        final_text = ""
        completed = False
        stop_reason = "completed"

        for step_idx in range(1, self.max_turns + 1):
            self._turn_counter += 1
            self._compact_if_needed()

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

            # Extract native or <chimera_tool> calls
            tool_calls: list[dict[str, Any]] = list(resp.tool_calls)
            if not tool_calls and resp.content:
                tool_calls = parse_chimera_tool_blocks(resp.content)

            if not tool_calls:
                # Layer 5 Hermes Tool Enforcement ("Geen beloftes zonder daad")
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

            # Record assistant's tool request turn in history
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

                # Layer 7 LoopGuard cycle/ping-pong protection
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
            "evidence_ids": list(self.evidence_ids),
            "audit_chain_valid": chain_valid,
            "audit_event_count": audit_count,
            "workspace": str(self.workspace),
            "llm": {
                "provider": self.llm_client.provider,
                "model": self.llm_client.model,
                "base_url": self.llm_client.base_url,
            },
            "autotune": ingress.autotune,
        }
