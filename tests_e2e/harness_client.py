"""Opaque-box subprocess client, $TMPDIR fixture engine, and strict assertion helpers."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Optional, Sequence
import unittest
import zipfile

_REPO_PARENT = str(Path(__file__).resolve().parent.parent)
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)

from tests_e2e import (
    BUILTIN_CHECKSUM_EXPECTED,
    MANAGED_SUBCOMMANDS,
    READONLY_WORKSPACE_SHA256,
    STATEFUL_SUBCOMMANDS,
    STATELESS_SUBCOMMANDS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HARNESS_BIN = PROJECT_ROOT / "chimera_harness.py"
DEFAULT_AI_HARNESS_CORE = Path.home() / "ai_harness_core"
TERMUX_USR_BIN = Path(sys.executable).resolve().parent
REA_MCP_SCHEMA_DIR = Path.home() / ".gemini" / "antigravity-cli" / "mcp" / "rea"
BUILTIN_ROOT = Path.home() / ".gemini" / "antigravity-cli" / "builtin"
BUILTIN_CHECKSUM_FILE = BUILTIN_ROOT / ".checksum"
GLOBAL_AGENTS_SKILLS_DIR = Path.home() / ".agents" / "skills"


def resolve_host_bin(name: str) -> Path:
    found = shutil.which(name)
    if found:
        return Path(found)
    cand = TERMUX_USR_BIN / name
    if cand.exists():
        return cand
    return Path(sys.executable)


def ensure_symlink_binary(
    fixtures_dir: Path, name: str, link_name: Optional[str] = None
) -> Path:
    target = os.path.realpath(str(resolve_host_bin(name)))
    link = fixtures_dir / (link_name or f"{name}_sym")
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(target, link)
    return link

EVIDENCE_ID_RE = re.compile(r"^ev_[a-f0-9]{64}$")
UNKNOWN_ID_RE = re.compile(r"^unk_[a-f0-9]{64}$")
OBLIGATION_ID_RE = re.compile(r"^obl_[a-f0-9]{8,64}$")
SHA256_HEX_RE = re.compile(r"^[a-f0-9]{64}$")
MICRO_COMMIT_RE = re.compile(r"^feat\([a-zA-Z0-9_.-]+\):\s+.+\s+\[ev:ev_[a-f0-9]{64}\]$")

REV1_WORKBOARD_STATE: dict[str, Any] = {
    "revision_id": 1,
    "active_epic": "Custom AI Harness Architecture & Autonomous Development",
    "baseline_milestones": [
        {
            "id": "TASK-M1-HARNESS",
            "milestone": "M1: Architecture Blueprint & Core Components",
            "status": "READY",
            "artifact": "/root/orionx/projects/ai_harness_core/AI_HARNESS_BLUEPRINT.md",
            "validation": "Antigravity build target",
        }
    ],
    "tasks": {
        "TASK-M1-HARNESS": {
            "id": "TASK-M1-HARNESS",
            "title": "M1: Architecture Blueprint & Core Components",
            "dedup_key": "harness-m1-blueprint",
            "task_type": "ARCHITECT",
            "target": "AI Harness Core",
            "tier": "Tier 1: Strategie",
            "assigned_agent": "antigravity-builder",
            "assigned_model": "gemini-3.6-flash",
            "status": "READY",
            "priority": "HIGH",
            "depends_on": [],
            "subtasks": [],
            "parent_task_id": None,
            "created_at": "2026-11-16T06:28:00Z",
            "started_at": None,
            "completed_at": None,
            "output_artifact": "/root/orionx/projects/ai_harness_core/AI_HARNESS_BLUEPRINT.md",
            "findings_count": 0,
            "findings_summary": "",
            "cumulative_knowledge": [
                "Clean dedicated harness workboard initialized."
            ],
            "retry_count": 0,
            "deduction_rule": None,
            "audit_trail": [],
        }
    },
    "concurrency_lease": {
        "holder_node": "unlocked",
        "acquired_at": None,
        "expires_at": None,
        "lease_epoch": 1,
    },
    "nodes_telemetry": {
        "local_s26u_heartbeat": "2026-11-16T06:28:00Z",
        "hetzner_vps_heartbeat": "2026-11-16T06:28:00Z",
        "active_primary_node": "tablet_node",
        "inactivity_watchdog_status": "HEALTHY",
    },
    "cumulative_knowledge": [
        "Clean dedicated harness workboard initialized."
    ],
}

REV1_WORKBOARD_HISTORY_LINES: tuple[str, ...] = (
    json.dumps(
        {
            "timestamp": "2026-11-16T06:19:26Z",
            "event_type": "SEED_INITIALIZED",
            "task_id": None,
            "actor": "dag_workboard_engine",
            "node_id": "local_s26u",
            "details": {
                "seeded_tasks": [
                    "TASK-M1-001",
                    "TASK-M2-002",
                    "TASK-M3-003",
                    "TASK-M4-004",
                    "TASK-M5-005",
                    "TASK-M6-006",
                    "TASK-M7-007",
                    "TASK-M8-008",
                    "TASK-PTAAS-001",
                    "TASK-GRC-001",
                    "TASK-OSINT-001",
                ],
                "dedup_keys": [
                    "m1-rea-industry-leaders-blueprint",
                    "m2-corporate-pyramid-souls-v1",
                    "m3-swarm-engine-interactions-api",
                    "m4-live-workboard-gdrive-mirror",
                    "m5-e2e-4tier-85-of-85-baseline",
                    "m6-continuous-autonomous-loop-blueprint",
                    "m7-dynamic-dag-workboard-schema",
                    "m8-frontier-triad-tacp-ratified",
                    "ptaas-verify-scan-orionx-nl-cycle-1",
                    "grc-dora-nis2-compliance-matrix-v1",
                    "osint-kvk-delft-denhaag-enrichment-v1",
                ],
                "revision_id": 1,
            },
        },
        separators=(", ", ": "),
    ),
    json.dumps(
        {
            "timestamp": "2026-11-16T06:19:26Z",
            "event_type": "TASK_CREATED",
            "task_id": "TASK-RESEARCH-001",
            "actor": "dag_workboard_engine",
            "node_id": "local_s26u",
            "details": {
                "title": "M1: Reverse Engineering & Feature Matrix populaire AI Harnesses (Cursor, Antigravity, OpenJarvis, Hermis, AutoGen)",
                "dedup_key": "harness-m1-feature-matrix",
                "status": "READY",
                "depends_on": [],
                "parent_task_id": None,
            },
        },
        separators=(", ", ": "),
    ),
    json.dumps(
        {
            "timestamp": "2026-11-16T06:19:26Z",
            "event_type": "TASK_CREATED",
            "task_id": "TASK-HARDENING-001",
            "actor": "dag_workboard_engine",
            "node_id": "local_s26u",
            "details": {
                "title": "M2: Core Architecture Synthesis & Unified Protocol Standard (Interactions API + DAG Engine)",
                "dedup_key": "harness-m2-arch-synthesis",
                "status": "BACKLOG",
                "depends_on": ["TASK-RESEARCH-001"],
                "parent_task_id": None,
            },
        },
        separators=(", ", ": "),
    ),
)

REV1_WORKBOARD_MD = """# 🛡️ CyberAgency Autonomous Swarm — Live Werkboard (DAG)

> **Status:** ⚙️ **ACTIVE / CONTINUOUS AUTONOMOUS MODE** — Revision `1` | Watchdog: `HEALTHY`  
> **API Standaard:** `gemini-interaction-api` (Google GenAI Interactions API `v1beta`, Zero Legacy Endpoints)  
> **Veiligheidsgarantie:** Strict Zero-Deletion Policy (`rclone copy --update -v`) & Tombstone Archival  
> **Primary Node:** `tablet_node` | **Laatste Synchronisatie:** `None`  

---

## 📊 Swarm Kanban Board (Workboard)

| 📋 Backlog | ⚙️ In Progress | 🔍 Review | ✅ Done |
| :--- | :--- | :--- | :--- |
| 0 tasks (Ready: 1, Blocked: 0) | 0 tasks | 0 tasks | 0 tasks (Tombstone: 0) |

> **Cloud Sync Targets:** `Gdrive:cyberagency/WORKBOARD.md/`, `Gdrive:cyberagency/01_DISCOVERY_EN_BENCHMARKS/`, `Gdrive:cyberagency/02_AGENCY_PYRAMID_AGENTS/`

## 🚀 Mijlpalen Baseline (M1–M8 Preserved)

| Task ID | Mijlpaal | Status | Artifact | Validatie |
| :--- | :--- | :--- | :--- | :--- |
| `TASK-M1-HARNESS` | M1: Architecture Blueprint & Core Components | ✅ **READY** | `/root/orionx/projects/ai_harness_core/AI_HARNESS_BLUEPRINT.md` | - |

## 🧩 Dynamische DAG Taken

| Task ID | Titel | Status | Prioriteit | Agent | Depends On | Dedup Key | Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |

## 🧠 Cumulative Knowledge & Episodic Memory

- Clean dedicated harness workboard initialized.

## 📈 Recente Werkboard Historie (`workboard_history.jsonl`)

- `[2026-11-16T06:19:26Z]` **SEED_INITIALIZED** (`SYSTEM`) by `dag_workboard_engine`
- `[2026-11-16T06:19:26Z]` **TASK_CREATED** (`TASK-RESEARCH-001`) by `dag_workboard_engine`
- `[2026-11-16T06:19:26Z]` **TASK_CREATED** (`TASK-HARDENING-001`) by `dag_workboard_engine`
"""

_MISSING = object()


def resolve_harness_bin(explicit_bin: Optional[str | Path] = None) -> Path:
    """Resolve target chimera_harness.py entrypoint path."""
    if explicit_bin is not None:
        return Path(explicit_bin).resolve()
    env_bin = os.environ.get("CHIMERA_HARNESS_BIN", "").strip()
    if env_bin:
        return Path(env_bin).resolve()
    return DEFAULT_HARNESS_BIN


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase 64-hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    """Compute lowercase 64-hex SHA-256 digest of a file on disk."""
    return sha256_bytes(Path(path).read_bytes())


def pick(data: Mapping[str, Any], *dotted_aliases: str, default: Any = _MISSING) -> Any:
    """Extract value from mapping across candidate dotted key paths."""
    for dotted in dotted_aliases:
        cur: Any = data
        matched = True
        for part in dotted.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                matched = False
                break
        if matched:
            return cur
    if default is not _MISSING:
        return default
    raise KeyError(f"None of {dotted_aliases!r} found in keys {list(data.keys())!r}")


def extract_winner_text(data: Mapping[str, Any]) -> str:
    """Extract winner content string whether winner is dict or scalar string."""
    winner = data.get("winner")
    if isinstance(winner, Mapping):
        for key in ("content", "final_text", "text", "output"):
            if key in winner and isinstance(winner[key], str):
                return winner[key]
        return json.dumps(dict(winner), sort_keys=True)
    if isinstance(winner, str):
        return winner
    for key in ("final_text", "output", "content"):
        if isinstance(data.get(key), str):
            return str(data[key])
    return ""


def extract_winner_model(data: Mapping[str, Any]) -> str:
    """Extract winner model name from execute JSON response."""
    winner = data.get("winner")
    if isinstance(winner, Mapping) and isinstance(winner.get("model"), str):
        return str(winner["model"])
    for key in ("winner_model", "selected_model", "leader_model"):
        if isinstance(data.get(key), str):
            return str(data[key])
    if isinstance(winner, str):
        return winner
    return ""


def extract_coverage(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return nested coverage mapping or top-level coverage fields."""
    cov = data.get("coverage")
    if isinstance(cov, Mapping):
        return cov
    return data


def extract_skill_digest(
    data: Mapping[str, Any],
    fallback_path: Optional[Path | str] = None,
) -> str:
    """Extract and normalize skill SHA-256 digest (accepting raw 64-hex or ev_<64-hex>)."""
    val = pick(
        data,
        "sha256_digest",
        "sha256",
        "digest",
        "content_sha256",
        "skill_sha256",
        "evidence_id",
        "skill.sha256_digest",
        "skill.sha256",
        "skill.digest",
        "skill.content_sha256",
        "skill.skill_sha256",
        "skill.evidence_id",
        default=None,
    )
    if val is not None:
        if not isinstance(val, str):
            raise ValueError(f"Expected string skill digest, got {type(val).__name__}: {val!r}")
        if EVIDENCE_ID_RE.match(val):
            return val[3:]
        if SHA256_HEX_RE.match(val):
            return val
        raise ValueError(f"Malformed skill digest {val!r} (expected 64-hex or ev_<64-hex>)")

    resp_path = pick(
        data,
        "path",
        "skill_path",
        "managed_path",
        "file_path",
        "skill.path",
        "skill.skill_path",
        "skill.managed_path",
        default=None,
    )
    if isinstance(resp_path, str) and resp_path.strip():
        rp = Path(resp_path)
        if rp.is_file():
            return sha256_file(rp)
        if rp.is_dir() and (rp / "SKILL.md").is_file():
            return sha256_file(rp / "SKILL.md")
        if fallback_path is not None and Path(fallback_path).is_file():
            return sha256_file(fallback_path)

    raise KeyError(
        f"No skill digest key found in {list(data.keys())!r} and no valid on-disk path returned"
    )


def extract_retained_lines(data: Mapping[str, Any]) -> list[str]:
    """Extract retained evidence slice as list of lines from list or string payload."""
    lines_val = pick(data, "lines", "retained_lines", "slice_lines", default=None)
    if isinstance(lines_val, list):
        return [str(item) for item in lines_val]
    txt = pick(data, "content", "text", "slice", "view", "payload", "output", default=None)
    if isinstance(txt, str):
        return txt.splitlines()
    raise KeyError(f"No retained lines or content text found in {list(data.keys())!r}")


def extract_retained_text(data: Mapping[str, Any]) -> str:
    """Extract retained evidence slice as joined text from string or lines list."""
    txt = pick(data, "content", "text", "slice", "view", "payload", "output", default=None)
    if isinstance(txt, str):
        return txt
    lines_val = pick(data, "lines", "retained_lines", "slice_lines", default=None)
    if isinstance(lines_val, list):
        return "\n".join(str(item) for item in lines_val)
    raise KeyError(f"No retained text or lines list found in {list(data.keys())!r}")


def extract_traceback_diag(data: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize resilience parse-traceback fields across top-level and nested frame schemas."""
    _NOT_FOUND = object()
    nested: Mapping[str, Any] = {}
    raw_frame = data.get("frame")
    if isinstance(raw_frame, Mapping):
        nested = raw_frame
    else:
        raw_frames = data.get("frames")
        if isinstance(raw_frames, list) and raw_frames and isinstance(raw_frames[-1], Mapping):
            nested = raw_frames[-1]

    def _lookup(*aliases: str) -> Any:
        v = pick(data, *aliases, default=_NOT_FOUND)
        if v is not _NOT_FOUND and v is not None:
            return v
        if nested:
            v2 = pick(nested, *aliases, default=_NOT_FOUND)
            if v2 is not _NOT_FOUND and v2 is not None:
                return v2
        if v is not _NOT_FOUND:
            return v
        return None

    exception_type = _lookup("exception_type", "error_type", "exc_type")
    file_path = _lookup("file_path", "file", "filename", "path")
    lineno = _lookup("lineno", "line_number", "line")
    enclosing_class = _lookup("enclosing_class", "class_name", "class")
    enclosing_function = _lookup(
        "enclosing_function",
        "function_name",
        "func_name",
        "function",
        "scope",
    )
    source_snippet = _lookup(
        "source_snippet",
        "snippet",
        "code_context",
        "line_text",
        "code",
        "source",
    )
    if exception_type is None or file_path is None or lineno is None:
        raise KeyError(
            "parse-traceback response missing core (exception_type, file_path, lineno) fields"
        )
    if (
        enclosing_class is None
        and isinstance(enclosing_function, str)
        and "." in enclosing_function
    ):
        cls_part, fn_part = enclosing_function.rsplit(".", 1)
        if cls_part and fn_part:
            enclosing_class = cls_part
            enclosing_function = fn_part

    return {
        "exception_type": exception_type,
        "file_path": file_path,
        "lineno": lineno,
        "enclosing_class": enclosing_class,
        "enclosing_function": enclosing_function,
        "source_snippet": source_snippet,
    }


def extract_rea_resolved_path(data: Mapping[str, Any]) -> str:
    """Extract canonical resolved target path from rea subcommand JSON output."""
    val = pick(
        data,
        "resolved_path",
        "realpath",
        "canonical_path",
        "subject_path",
        "resolved_paths.path",
        "resolved_paths.target",
    )
    return str(val)


def extract_rea_was_symlink(
    data: Mapping[str, Any],
    input_path: Optional[Path | str] = None,
) -> bool:
    """Extract symlink-resolution indicator or infer from resolved_path vs input_path."""
    val = pick(data, "was_symlink", "symlink_resolved", "is_symlink", default=None)
    if isinstance(val, bool):
        return val
    if input_path is not None:
        in_str = str(input_path)
        real_in = os.path.realpath(in_str)
        rpath = extract_rea_resolved_path(data)
        if real_in != in_str:
            return Path(rpath).resolve() == Path(real_in).resolve() and rpath != in_str
        return False
    raise KeyError(f"No was_symlink/symlink_resolved field in {list(data.keys())!r}")


def extract_briefing_path(data: Mapping[str, Any], tw_root: Path, agent_id: str) -> Path:
    """Resolve agent BRIEFING.md path from swarm response or canonical teamwork folder."""
    raw = pick(data, "briefing_path", "path", "agent_dir", default=None)
    if isinstance(raw, str) and raw.strip():
        cand = Path(raw)
        if cand.is_dir() or cand.name != "BRIEFING.md":
            if (cand / "BRIEFING.md").exists() or not cand.suffix:
                return cand / "BRIEFING.md"
        return cand
    return Path(tw_root) / agent_id / "BRIEFING.md"


def _force_reap_leaked_pid(pid: int) -> None:
    """Best-effort SIGKILL of a leaked child/grandchild PID and its non-runner PGID."""
    if pid <= 1 or pid == os.getpid():
        return
    runner_pgrp = os.getpgrp()
    try:
        pgid = os.getpgid(pid)
        if pgid > 1 and pgid != runner_pgrp:
            os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


RESILIENT_TOOL_ARGS_PRELUDE = (
    "import json, os, select, sys\n"
    "from pathlib import Path as _Path\n"
    "raw = next((a.strip() for a in sys.argv[1:] if a.strip().startswith('{')), '')\n"
    "if not raw:\n"
    "    for _i, _a in enumerate(sys.argv[1:], 1):\n"
    "        if _a == '--args-file' and _i + 1 < len(sys.argv) and os.path.isfile(sys.argv[_i + 1]):\n"
    "            raw = _Path(sys.argv[_i + 1]).read_text(encoding='utf-8').strip()\n"
    "            break\n"
    "        if _a.startswith('--args-file=') and os.path.isfile(_a.split('=', 1)[1]):\n"
    "            raw = _Path(_a.split('=', 1)[1]).read_text(encoding='utf-8').strip()\n"
    "            break\n"
    "if not raw:\n"
    "    raw = (\n"
    "        os.environ.get('CHIMERA_TOOL_ARGS')\n"
    "        or os.environ.get('TOOL_ARGS_JSON')\n"
    "        or os.environ.get('MCP_TOOL_ARGS')\n"
    "        or ''\n"
    "    ).strip()\n"
    "if not raw:\n"
    "    _af = os.environ.get('CHIMERA_TOOL_ARGS_FILE', '').strip()\n"
    "    if _af and os.path.isfile(_af):\n"
    "        raw = _Path(_af).read_text(encoding='utf-8').strip()\n"
    "if not raw and not sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.2)[0]:\n"
    "    raw = sys.stdin.read().strip()\n"
    "args = json.loads(raw) if raw else {}\n"
)


@dataclass(frozen=True)
class CLIResponse:
    """Structured result from an opaque-box chimera_harness.py subprocess invocation."""

    cmd: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_sec: float
    json_data: Optional[dict[str, Any]]
    json_error: Optional[str]


class HarnessClient:
    """100% opaque-box subprocess client for chimera_harness.py."""

    def __init__(
        self,
        state_dir: Path,
        managed_dir: Path,
        harness_bin: Optional[str | Path] = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.managed_dir = Path(managed_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.harness_bin = resolve_harness_bin(harness_bin)

    def invoke(
        self,
        subcommand: str,
        *args: str,
        timeout: Optional[float] = None,
        auto_state_dir: bool = True,
        auto_managed_dir: Optional[bool] = None,
        auto_json: bool = True,
        cwd: Optional[Path] = None,
        env_overrides: Optional[Mapping[str, str]] = None,
    ) -> CLIResponse:
        """Execute `python3 <chimera_harness.py> <subcommand> [args]` in a fresh PGID."""
        final_args: list[str] = [str(a) for a in args]

        is_stateless = subcommand in STATELESS_SUBCOMMANDS
        if not is_stateless and subcommand in STATEFUL_SUBCOMMANDS:
            if auto_state_dir and "--state-dir" not in final_args:
                final_args.extend(["--state-dir", str(self.state_dir)])
            use_managed = (
                auto_managed_dir
                if auto_managed_dir is not None
                else (subcommand in MANAGED_SUBCOMMANDS)
            )
            if use_managed and "--managed-dir" not in final_args:
                final_args.extend(["--managed-dir", str(self.managed_dir)])

        if subcommand != "--version" and auto_json and "--json" not in final_args:
            final_args.append("--json")

        if timeout is None:
            effective_timeout = 50.0 if subcommand in ("rea", "run", "e2e-verify") else 30.0
        else:
            effective_timeout = float(timeout)
        if subcommand == "rea":
            for idx, tok in enumerate(final_args):
                if tok == "--transport" and idx + 1 < len(final_args):
                    if final_args[idx + 1] in ("mcp", "auto"):
                        effective_timeout = max(effective_timeout, 50.0)

        cmd = [sys.executable, str(self.harness_bin), subcommand, *final_args]
        env = os.environ.copy()
        if env_overrides:
            env.update({str(k): str(v) for k, v in env_overrides.items()})

        start_ts = time.monotonic()
        timed_out = False
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd or PROJECT_ROOT),
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()

        duration = time.monotonic() - start_ts
        exit_code = int(proc.returncode if proc.returncode is not None else -9)

        json_data: Optional[dict[str, Any]] = None
        json_error: Optional[str] = None
        raw_out = stdout.strip()
        if raw_out:
            try:
                parsed = json.loads(raw_out)
                if isinstance(parsed, dict):
                    json_data = parsed
                else:
                    json_data = {"_value": parsed}
            except json.JSONDecodeError as exc:
                json_error = str(exc)

        return CLIResponse(
            cmd=cmd,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_sec=duration,
            json_data=json_data,
            json_error=json_error,
        )


def create_isolated_workboard(wb_dir: Path | str) -> Path:
    """Materialize isolated Rev-1 DAG workboard + engine copy inside $TMPDIR."""
    resolved = Path(wb_dir).resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    if not str(resolved).startswith(str(tmp_root)):
        raise ValueError(f"Refusing isolated workboard outside $TMPDIR ({tmp_root}): {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)

    src_engine = PROJECT_ROOT / "dag_workboard_engine.py"
    dst_engine = resolved / "dag_workboard_engine.py"
    shutil.copyfile(src_engine, dst_engine)
    dst_engine.chmod(0o700)

    state_copy = copy.deepcopy(REV1_WORKBOARD_STATE)
    (resolved / "workboard_state.json").write_text(
        json.dumps(state_copy, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (resolved / "workboard_history.jsonl").write_text(
        "\n".join(REV1_WORKBOARD_HISTORY_LINES) + "\n",
        encoding="utf-8",
    )
    (resolved / "AI_HARNESS_WORKBOARD.md").write_text(
        REV1_WORKBOARD_MD,
        encoding="utf-8",
    )
    return resolved


class E2ETestCase(unittest.TestCase):
    """Isolated $TMPDIR base TestCase with strict non-vacuous contract assertions."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp_ctx = tempfile.TemporaryDirectory(prefix="chimera_e2e_")
        self.addCleanup(self._tmp_ctx.cleanup)
        self.tmp_dir = Path(self._tmp_ctx.name).resolve()
        expected_tmp_root = Path(tempfile.gettempdir()).resolve()
        self.assertTrue(
            str(self.tmp_dir).startswith(str(expected_tmp_root)),
            f"Temporary directory {self.tmp_dir} outside $TMPDIR {expected_tmp_root}",
        )
        self.state_dir = self.tmp_dir / "state"
        self.managed_dir = self.tmp_dir / "managed"
        self.fixtures_dir = self.tmp_dir / "fixtures"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.fixtures_dir.mkdir(parents=True, exist_ok=True)
        self.client = HarnessClient(
            state_dir=self.state_dir,
            managed_dir=self.managed_dir,
        )

    # ------------------------------------------------------------------
    # Isolated $TMPDIR Fixture Builders (Zero Live Workspace Mutation)
    # ------------------------------------------------------------------

    def write_fixture_text(self, rel_name: str, content: str) -> Path:
        target = self.fixtures_dir / rel_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def write_fixture_bytes(self, rel_name: str, content: bytes) -> Path:
        target = self.fixtures_dir / rel_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def write_fixture_json(self, rel_name: str, payload: Any) -> Path:
        return self.write_fixture_text(
            rel_name,
            json.dumps(payload, indent=2, ensure_ascii=False),
        )

    def create_isolated_git_repo(
        self,
        name: str = "git_repo",
        files: Optional[Mapping[str, str]] = None,
        configure_author: bool = True,
    ) -> Path:
        """Create an isolated git repository strictly inside $TMPDIR."""
        repo_dir = (self.tmp_dir / name).resolve()
        tmp_root = Path(tempfile.gettempdir()).resolve()
        self.assertTrue(
            str(repo_dir).startswith(str(tmp_root)),
            f"Refusing git init outside $TMPDIR: {repo_dir}",
        )
        self.assertNotEqual(repo_dir, PROJECT_ROOT.resolve())
        repo_dir.mkdir(parents=True, exist_ok=True)

        clean_env = os.environ.copy()
        clean_env["GIT_CONFIG_NOSYSTEM"] = "1"
        if not configure_author:
            no_global = self.tmp_dir / f"{name}_empty_gitconfig"
            no_global.write_text("", encoding="utf-8")
            clean_env["GIT_CONFIG_GLOBAL"] = str(no_global)
            clean_env.pop("GIT_AUTHOR_NAME", None)
            clean_env.pop("GIT_AUTHOR_EMAIL", None)
            clean_env.pop("GIT_COMMITTER_NAME", None)
            clean_env.pop("GIT_COMMITTER_EMAIL", None)

        subprocess.run(
            ["git", "init", "-b", "main"],
            cwd=str(repo_dir),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )

        seed_files = dict(
            files
            if files is not None
            else {
                "calc.py": (
                    "def add(a: int, b: int) -> int:\n"
                    "    return a + b\n"
                ),
                "test_calc.py": (
                    "import unittest\n"
                    "from calc import add\n\n"
                    "class CalcTests(unittest.TestCase):\n"
                    "    def test_add(self) -> None:\n"
                    "        self.assertEqual(add(2, 3), 5)\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            }
        )
        seed_files.setdefault(".gitignore", "__pycache__/\n*.py[cod]\n")
        rel_paths: list[str] = []
        for rel, body in seed_files.items():
            fp = repo_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")
            rel_paths.append(rel)

        subprocess.run(
            ["git", "add", "--", *rel_paths],
            cwd=str(repo_dir),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )

        if configure_author:
            subprocess.run(
                ["git", "config", "--local", "user.name", "Chimera Test Seed"],
                cwd=str(repo_dir),
                env=clean_env,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["git", "config", "--local", "user.email", "seed@chimera.local"],
                cwd=str(repo_dir),
                env=clean_env,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["git", "commit", "-m", "chore(seed): baseline repository"],
                cwd=str(repo_dir),
                env=clean_env,
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Seed Init",
                    "-c",
                    "user.email=seed@init.local",
                    "commit",
                    "-m",
                    "chore(seed): baseline repository without persisted author",
                ],
                cwd=str(repo_dir),
                env=clean_env,
                check=True,
                capture_output=True,
                text=True,
            )

        return repo_dir

    def create_isolated_workboard(self, name: str = "wb") -> Path:
        """Materialize isolated Rev-1 DAG workboard + engine copy in $TMPDIR."""
        wb_dir = (self.tmp_dir / name).resolve()
        self.assertTrue(str(wb_dir).startswith(str(Path(tempfile.gettempdir()).resolve())))
        return create_isolated_workboard(wb_dir)

    def create_sample_zip_with_symlink(self, prefix: str = "pkg") -> tuple[Path, Path]:
        """Create a deterministic .zip archive and a symlink to it inside $TMPDIR."""
        real_zip = self.fixtures_dir / f"{prefix}_real.zip"
        link_zip = self.fixtures_dir / f"{prefix}_link.zip"
        with zipfile.ZipFile(real_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "manifest.json",
                json.dumps({"name": "chimera-probe", "version": "1.0.0"}),
            )
            zf.writestr("README.txt", "Chimera REA archive verification fixture.\n")
        if link_zip.exists() or link_zip.is_symlink():
            link_zip.unlink()
        link_zip.symlink_to(real_zip)
        return real_zip, link_zip

    def create_sample_js_app_with_symlink(self, prefix: str = "js_app") -> tuple[Path, Path]:
        """Create a minimal JS application directory and symlink inside $TMPDIR."""
        real_dir = self.fixtures_dir / f"{prefix}_real"
        link_dir = self.fixtures_dir / f"{prefix}_link"
        real_dir.mkdir(parents=True, exist_ok=True)
        (real_dir / "package.json").write_text(
            json.dumps(
                {
                    "name": "chimera-sample-js",
                    "version": "1.0.0",
                    "main": "index.js",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (real_dir / "index.js").write_text(
            "function verifyToken(tok) {\n"
            "  return typeof tok === 'string' && tok.startsWith('ev_');\n"
            "}\n"
            "module.exports = { verifyToken };\n",
            encoding="utf-8",
        )
        if link_dir.exists() or link_dir.is_symlink():
            link_dir.unlink()
        link_dir.symlink_to(real_dir)
        return real_dir, link_dir

    # ------------------------------------------------------------------
    # Strict Opaque-Box Assertion Helpers
    # ------------------------------------------------------------------

    def assert_no_traceback(self, resp: CLIResponse) -> None:
        self.assertNotIn(
            "Traceback (most recent call last):",
            resp.stderr,
            f"Unhandled Python traceback on stderr for {resp.cmd!r}:\n{resp.stderr}",
        )
        if resp.json_data is None:
            self.assertNotIn(
                "Traceback (most recent call last):",
                resp.stdout,
                f"Unhandled Python traceback on stdout for {resp.cmd!r}:\n{resp.stdout}",
            )

    def assert_ok_json(self, resp: CLIResponse) -> dict[str, Any]:
        self.assertFalse(
            resp.timed_out,
            f"Command timed out after {resp.duration_sec:.2f}s: {resp.cmd!r}",
        )
        self.assert_no_traceback(resp)
        self.assertEqual(
            resp.exit_code,
            0,
            f"Expected exit 0, got {resp.exit_code} for {resp.cmd!r}\n"
            f"STDOUT:\n{resp.stdout}\nSTDERR:\n{resp.stderr}",
        )
        self.assertIsNotNone(
            resp.json_data,
            f"Expected valid JSON dict on stdout for {resp.cmd!r}, "
            f"json_error={resp.json_error!r}\nSTDOUT:\n{resp.stdout}",
        )
        assert resp.json_data is not None
        self.assertNotIn(
            "_value",
            resp.json_data,
            f"Expected top-level JSON object dict, got scalar/list: {resp.stdout}",
        )
        return resp.json_data

    def assert_graceful_error(
        self,
        resp: CLIResponse,
        expected_exit: int = 2,
    ) -> Optional[dict[str, Any]]:
        self.assertFalse(
            resp.timed_out,
            f"Error-path command hung/timed out: {resp.cmd!r}",
        )
        self.assert_no_traceback(resp)
        self.assertEqual(
            resp.exit_code,
            expected_exit,
            f"Expected graceful exit {expected_exit}, got {resp.exit_code} for {resp.cmd!r}\n"
            f"STDOUT:\n{resp.stdout}\nSTDERR:\n{resp.stderr}",
        )
        has_diag = bool(resp.stdout.strip() or resp.stderr.strip())
        self.assertTrue(
            has_diag,
            f"Expected structured error output on exit {expected_exit} for {resp.cmd!r}",
        )
        return resp.json_data

    def assert_evidence_id(self, val: Any, msg: str = "") -> str:
        self.assertIsInstance(val, str, msg or f"Expected str evidence_id, got {val!r}")
        self.assertRegex(
            val,
            EVIDENCE_ID_RE,
            msg or f"Malformed evidence_id {val!r}",
        )
        return str(val)

    def assert_unknown_id(self, val: Any, msg: str = "") -> str:
        self.assertIsInstance(val, str, msg or f"Expected str unknown_id, got {val!r}")
        self.assertRegex(
            val,
            UNKNOWN_ID_RE,
            msg or f"Malformed unknown_id {val!r}",
        )
        return str(val)

    def assert_obligation_id(self, val: Any, msg: str = "") -> str:
        self.assertIsInstance(val, str, msg or f"Expected str obligation_id, got {val!r}")
        self.assertRegex(
            val,
            OBLIGATION_ID_RE,
            msg or f"Malformed obligation_id {val!r}",
        )
        return str(val)

    def assert_sha256(self, val: Any, msg: str = "") -> str:
        self.assertIsInstance(val, str, msg or f"Expected str sha256, got {val!r}")
        self.assertRegex(
            val,
            SHA256_HEX_RE,
            msg or f"Malformed 64-hex sha256 {val!r}",
        )
        return str(val)

    def assert_skill_digest(
        self,
        data: Mapping[str, Any],
        fallback_path: Optional[Path | str] = None,
    ) -> str:
        """Validate skill digest (raw 64-hex or ev_<64-hex>) and return normalized 64-hex."""
        try:
            digest = extract_skill_digest(data, fallback_path=fallback_path)
        except (KeyError, ValueError) as exc:
            self.fail(str(exc))
        self.assertRegex(digest, SHA256_HEX_RE)
        return digest

    def assert_strict_bool(self, val: Any, expected: Optional[bool] = None) -> bool:
        self.assertIsInstance(val, bool, f"Expected bool, got {type(val).__name__}: {val!r}")
        if expected is not None:
            self.assertIs(val, expected)
        return bool(val)

    def assert_strict_int(self, val: Any) -> int:
        self.assertTrue(
            isinstance(val, int) and not isinstance(val, bool),
            f"Expected strict int (not bool), got {type(val).__name__}: {val!r}",
        )
        return int(val)

    def register_pidfile_cleanup(self, pid_file: Path | str) -> Path:
        """Register teardown cleanup to SIGKILL any integer PIDs recorded in `pid_file`."""
        target = Path(pid_file)

        def _reap_from_pidfile() -> None:
            if not target.exists():
                return
            try:
                raw = target.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return
            for tok in re.findall(r"\b\d+\b", raw):
                try:
                    pid_val = int(tok)
                except ValueError:
                    continue
                _force_reap_leaked_pid(pid_val)

        self.addCleanup(_reap_from_pidfile)
        return target

    def _reap_and_wait_briefly(self, pid: int) -> None:
        _force_reap_leaked_pid(pid)
        reap_deadline = time.monotonic() + 0.25
        while time.monotonic() < reap_deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            except OSError:
                return
            time.sleep(0.02)

    def assert_pid_reaped(self, pid: int, wait_sec: float = 1.0) -> None:
        """Verify `pid` is dead/reaped; force-SIGKILL leaked sleeper BEFORE failing."""
        deadline = time.monotonic() + wait_sec
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                self.fail(f"Unexpected PermissionError probing child PID {pid}")

            proc_stat = Path(f"/proc/{pid}/stat")
            if proc_stat.exists():
                try:
                    stat_txt = proc_stat.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    return
                if time.monotonic() >= deadline:
                    is_zombie = ") Z " in stat_txt
                    self._reap_and_wait_briefly(pid)
                    if is_zombie:
                        self.fail(
                            f"Unreaped zombie process PID {pid} after timeout: {stat_txt}"
                        )
                    self.fail(
                        f"Leaked child process PID {pid} still alive after SIGKILL: {stat_txt}"
                    )
            elif time.monotonic() >= deadline:
                self._reap_and_wait_briefly(pid)
                self.fail(f"Leaked child process PID {pid} still responds to kill(pid, 0)")
            time.sleep(0.05)

    def assert_builtin_and_readonly_files_intact(self) -> None:
        """Verify builtin/.checksum and the 5 read-only workspace specs are untouched."""
        if BUILTIN_CHECKSUM_FILE.exists():
            actual_ck = BUILTIN_CHECKSUM_FILE.read_text(encoding="utf-8").strip()
            self.assertEqual(
                actual_ck,
                BUILTIN_CHECKSUM_EXPECTED,
                "CRITICAL: builtin/.checksum was mutated!",
            )
        for fname, expected_digest in READONLY_WORKSPACE_SHA256.items():
            fpath = PROJECT_ROOT / fname
            self.assertTrue(fpath.is_file(), f"Missing read-only workspace file {fpath}")
            self.assertEqual(
                sha256_file(fpath),
                expected_digest,
                f"CRITICAL: Read-only workspace file {fname} SHA-256 drifted!",
            )


ChimeraE2ETestCase = E2ETestCase
