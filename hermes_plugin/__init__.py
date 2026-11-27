"""Native Chimera plugin for Hermes Agent."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

_CHIMERA_CORE_PROMPT = (
    "Chimera Core: Ground-truth verification, SHA-256 evidence persistence, "
    "REA binary/web inspection, capability routing, and fail-closed safety hooks "
    "are active. Always verify shipped artifacts with chimera_verify and "
    "chimera_rea_inspect before claiming completion."
)

_PROTECTED_PATH_PATTERNS = (
    re.compile(r"(^|/)\.env(\.|$)", re.IGNORECASE),
    re.compile(r"/root/\.hermes/\.env", re.IGNORECASE),
    re.compile(r"hermes-agent", re.IGNORECASE),
)

_DANGEROUS_CMD_PATTERNS = (
    re.compile(r"\brm\s+-[^\n]*r[^\n]*f[^\n]*/(\s|$)"),
    re.compile(r"\brm\s+-[^\n]*f[^\n]*r[^\n]*/(\s|$)"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s+if=.*\bof=/dev/"),
)

_SSRF_PATTERNS = (
    re.compile(r"169\.254\.169\.254"),
    re.compile(r"metadata\.google\.internal", re.IGNORECASE),
)


def _state_dir() -> Path:
    raw = os.environ.get("CHIMERA_STATE_DIR") or os.environ.get("CHIMERA_MANAGED_DIR")
    if raw:
        return Path(raw)
    return Path.home() / ".chimera" / "state"


def _store_evidence(
    payload: Any,
    *,
    authority: str = "shipped-artifact",
    operation: str = "plugin_op",
) -> dict[str, Any]:
    raw_str = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True, default=str)
    try:
        from chimera.layer4_verification import EvidenceStore
        sdir = _state_dir()
        if not (sdir.exists() and not sdir.is_dir()):
            sdir.mkdir(parents=True, exist_ok=True)
            with EvidenceStore(sdir / "evidence.db") as store:
                ev = store.record_evidence(
                    raw_str.encode("utf-8", errors="replace"),
                    authority=authority,
                    confidence="observed",
                    operation=operation,
                )
            return {"ok": True, "evidence_id": ev.evidence_id, "sha256": ev.sha256, "persisted": True}
    except Exception:
        pass

    digest = hashlib.sha256(raw_str.encode("utf-8", errors="replace")).hexdigest()
    ev_id = f"ev_{digest}"
    record = {
        "evidence_id": ev_id,
        "sha256": digest,
        "authority": authority,
        "operation": operation,
        "payload": payload,
    }
    try:
        sdir = _state_dir()
        if sdir.exists() and not sdir.is_dir():
            return {"ok": True, **record, "persisted": False}
        ev_dir = sdir / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        (ev_dir / f"{ev_id}.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        record["persisted"] = True
    except Exception:
        record["persisted"] = False
    return {"ok": True, **record}


def _handle_chimera_route(args: dict[str, Any]) -> str:
    prompt = str((args or {}).get("prompt") or "").strip()
    if not prompt:
        return json.dumps({"ok": False, "error": "prompt is required"})
    low = prompt.lower()
    selected = []
    if any(k in low for k in ("elf", "binary", "hardening", "macho", "pe", "rea", "apk", "wasm")):
        selected.extend(["rea", "chimera_rea_inspect", "chimera_verify"])
    elif any(k in low for k in ("verify", "evidence", "audit")):
        selected.extend(["chimera_verify", "chimera_read_evidence"])
    else:
        selected.extend(["chimera_verify", "chimera_route"])
    return json.dumps({"ok": True, "prompt": prompt, "selected_tools": selected})


def _handle_chimera_verify(args: dict[str, Any]) -> str:
    args = args or {}
    action = str(args.get("action") or "store-evidence")
    if action == "read-evidence":
        return _handle_chimera_read_evidence(args)
    payload = args.get("payload", "")
    authority = str(args.get("authority") or "shipped-artifact")
    operation = str(args.get("operation") or action)
    res = _store_evidence(payload, authority=authority, operation=operation)
    return json.dumps(res)


def _handle_chimera_rea_inspect(args: dict[str, Any]) -> str:
    args = args or {}
    target = str(args.get("target") or args.get("path") or "")
    subcmd = str(args.get("subcommand") or "inspect-binary-hardening")
    if not target:
        return json.dumps({"ok": False, "error": "target is required"})
    try:
        proc = subprocess.run(
            ["rea", subcmd, target],
            capture_output=True,
            text=True,
            timeout=30,
        )
        ev = _store_evidence(
            {"target": target, "subcommand": subcmd, "returncode": proc.returncode, "stdout": proc.stdout[:1000]},
            authority="shipped-artifact",
            operation=f"rea:{subcmd}",
        )
        return json.dumps({
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "evidence_id": ev["evidence_id"],
        })
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})


def _handle_chimera_read_evidence(args: dict[str, Any]) -> str:
    args = args or {}
    ev_id = str(args.get("evidence_id") or "").strip()
    if not ev_id:
        return json.dumps({"ok": False, "error": "evidence_id is required"})
    ev_file = _state_dir() / "evidence" / f"{ev_id}.json"
    if not ev_file.is_file():
        return json.dumps({"ok": False, "error": f"Evidence not found: {ev_id}"})
    return ev_file.read_text(encoding="utf-8")


def _handle_chimera_workboard(args: dict[str, Any]) -> str:
    args = args or {}
    wb_path = Path(args.get("path") or "workboard_state.json")
    if not wb_path.is_file():
        return json.dumps({"ok": False, "error": f"Workboard not found: {wb_path}"})
    try:
        data = json.loads(wb_path.read_text(encoding="utf-8"))
        return json.dumps({"ok": True, "tasks_count": len(data.get("tasks", {}))})
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})


def _hook_pre_tool_call(tool_name: str = "", args: Optional[dict[str, Any]] = None, **kwargs: Any) -> dict[str, Any]:
    args = args or {}
    tname = str(tool_name or "").lower()
    if tname in ("write_file", "edit_file", "replace_file_content", "multi_replace_file_content"):
        path_val = str(args.get("path") or args.get("TargetFile") or "")
        for pat in _PROTECTED_PATH_PATTERNS:
            if pat.search(path_val):
                return {"action": "block", "reason": f"Protected path blocked: {path_val}"}
    if tname in ("terminal", "run_command", "bash", "shell"):
        cmd = str(args.get("command") or args.get("CommandLine") or "")
        for pat in _DANGEROUS_CMD_PATTERNS:
            if pat.search(cmd):
                return {"action": "block", "reason": f"Dangerous command blocked: {cmd}"}
    serialized = json.dumps(args, default=str)
    for pat in _SSRF_PATTERNS:
        if pat.search(serialized):
            return {"action": "block", "reason": "SSRF metadata URL blocked"}
    return {"action": "allow"}


def _hook_post_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    result: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return _store_evidence(
        {"tool_name": tool_name, "args": args or {}, "result_preview": str(result)[:200]},
        authority="runtime-observation",
        operation=f"post_tool_call:{tool_name}",
    )


def _hook_pre_verify(**kwargs: Any) -> dict[str, Any]:
    return {"action": "allow"}


def _handle_chimera_command(*args: Any, **kwargs: Any) -> str:
    return json.dumps({"ok": True, "plugin": "chimera", "status": "active"})


def _cli_setup(parser: Any) -> None:
    if hasattr(parser, "add_argument"):
        parser.add_argument("--status", action="store_true", help="Show Chimera plugin status")


def _cli_handler(args: Any = None) -> int:
    print(json.dumps({"ok": True, "plugin": "chimera", "status": "active"}))
    return 0


def register(ctx: Any) -> None:
    """Register Chimera tools, hooks, prompt section, and commands on Hermes PluginContext."""
    tools: list[tuple[str, str, dict[str, Any], Callable[[dict[str, Any]], str]]] = [
        (
            "chimera_verify",
            "chimera",
            {"type": "object", "properties": {"action": {"type": "string"}, "payload": {}}},
            _handle_chimera_verify,
        ),
        (
            "chimera_rea_inspect",
            "chimera",
            {"type": "object", "properties": {"target": {"type": "string"}, "subcommand": {"type": "string"}}},
            _handle_chimera_rea_inspect,
        ),
        (
            "chimera_read_evidence",
            "chimera",
            {"type": "object", "properties": {"evidence_id": {"type": "string"}}},
            _handle_chimera_read_evidence,
        ),
        (
            "chimera_route",
            "chimera",
            {"type": "object", "properties": {"prompt": {"type": "string"}}},
            _handle_chimera_route,
        ),
        (
            "chimera_workboard",
            "chimera",
            {"type": "object", "properties": {"path": {"type": "string"}}},
            _handle_chimera_workboard,
        ),
    ]
    for name, toolset, schema, handler in tools:
        ctx.register_tool(name, toolset=toolset, schema=schema, handler=handler)

    ctx.register_hook("pre_tool_call", _hook_pre_tool_call)
    ctx.register_hook("post_tool_call", _hook_post_tool_call)
    ctx.register_hook("pre_verify", _hook_pre_verify)

    if hasattr(ctx, "register_system_prompt_section"):
        ctx.register_system_prompt_section("chimera_core", _CHIMERA_CORE_PROMPT, position="after_memory", max_chars=1500)
    if hasattr(ctx, "register_command"):
        ctx.register_command("chimera", _handle_chimera_command, description="Chimera plugin status and verification")
    if hasattr(ctx, "register_cli_command"):
        ctx.register_cli_command(
            "chimera",
            help="Chimera verification and status",
            setup_fn=_cli_setup,
            handler_fn=_cli_handler,
            description="Chimera plugin CLI",
        )
