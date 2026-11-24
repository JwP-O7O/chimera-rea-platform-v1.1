"""Extended Autonomous Capabilities for Chimera Agent Loop (M10).

Pure-stdlib implementations exported into Chimera:
- ``BackgroundTaskManager``: process-group isolated async tasks (`os.setsid` / `os.killpg`)
- ``WebResearchTools``: DuckDuckGo Lite web search + bounded HTML-to-text URL fetch
- ``ScheduleRegistry``: persistent cron / one-shot schedule storage
- ``ArtifactStore``: SHA-256 digested markdown reports/artifacts
- ``EXTENDED_AGENT_TOOL_SCHEMAS``: 11 additional autonomous tool contracts
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Set as AbstractSet
import contextlib
from datetime import datetime, timezone
import fcntl
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Optional, Union
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.request import Request, urlopen

from chimera.types import utc_now_iso

__all__ = [
    "MAX_WEB_FETCH_BYTES",
    "EXTENDED_AGENT_TOOL_SCHEMAS",
    "BackgroundTaskManager",
    "WebResearchTools",
    "ScheduleRegistry",
    "ArtifactStore",
]

MAX_WEB_FETCH_BYTES: int = 512 * 1024  # 512 KiB per fetch (Termux RSS guard)

EXTENDED_AGENT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "name": "update_steps",
        "description": "Update and display the live ordered progress checklist for multi-step tasks.",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "done", "skipped", "failed"],
                            },
                        },
                        "required": ["title", "status"],
                    },
                }
            },
            "required": ["steps"],
        },
    },
    {
        "name": "spawn_subagent",
        "description": "Launch a bounded child Chimera agent (read-only 'research' or full 'executor') to handle a focused subtask and return distilled verified findings.",
        "parameters": {
            "type": "object",
            "properties": {
                "role": {"type": "string", "description": "Short job title, e.g. 'Codebase Researcher' or 'Test Engineer'."},
                "prompt": {"type": "string", "description": "Actionable task instructions for the subagent."},
                "mode": {"type": "string", "enum": ["research", "executor"], "description": "Default 'research' (read-only) or 'executor' (full write/shell)."},
                "max_turns": {"type": "integer", "description": "Max turns for child agent (1..10, default 5)."},
            },
            "required": ["role", "prompt"],
        },
    },
    {
        "name": "run_parallel_subagents",
        "description": "Fan out 2..4 independent subtasks concurrently across bounded parallel subagents and aggregate their verified reports.",
        "parameters": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "prompt": {"type": "string"},
                            "mode": {"type": "string", "enum": ["research", "executor"]},
                            "max_turns": {"type": "integer"},
                        },
                        "required": ["role", "prompt"],
                    },
                }
            },
            "required": ["tasks"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web (DuckDuckGo Lite) and return titles, URLs, and snippets. Output is marked UNTRUSTED_TAINTED.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "max_results": {"type": "integer", "description": "Max results (1..10, default 5)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_url",
        "description": "Fetch an HTTP/HTTPS URL and extract clean text (bounded to 512KB). Output is marked UNTRUSTED_TAINTED.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "http:// or https:// URL to fetch."},
                "timeout": {"type": "number", "description": "Timeout in seconds (default 15, max 45)."},
            },
            "required": ["url"],
        },
    },
    {
        "name": "start_background_task",
        "description": "Start a long-running shell command in its own background process group and return its task_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run in background."},
                "cwd": {"type": "string", "description": "Optional working directory."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "manage_background_task",
        "description": "Inspect or control background tasks: 'list', 'status' (recent logs + exit code), or 'kill' (SIGKILL process group).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "status", "kill"]},
                "task_id": {"type": "string", "description": "Required for 'status' and 'kill'."},
                "tail_lines": {"type": "integer", "description": "Log tail lines for 'status' (default 40)."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "schedule_task",
        "description": "Create, list, or cancel persistent recurring cron or one-shot scheduled prompts/commands.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "list", "cancel"]},
                "schedule_id": {"type": "string", "description": "Required for 'cancel'."},
                "prompt": {"type": "string", "description": "Task prompt or command to schedule."},
                "cron": {"type": "string", "description": "5-field cron expression, e.g. '0 9 * * *'."},
                "delay_seconds": {"type": "integer", "description": "One-shot delay in seconds."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "memory_store",
        "description": "Save a verified fact into Layer 4 persistent memory (with taint quarantine) or search memory & evidence via SQLite FTS5.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["save", "search"]},
                "key": {"type": "string", "description": "Fact key (required for 'save')."},
                "value": {"type": "string", "description": "Fact value (required for 'save')."},
                "provenance": {
                    "type": "string",
                    "enum": ["user_direct", "rea_verified", "untrusted_tainted"],
                    "description": "Provenance level (default 'user_direct').",
                },
                "evidence_id": {"type": "string", "description": "Optional supporting ev_<sha256>."},
                "query": {"type": "string", "description": "Search query (required for 'search')."},
                "limit": {"type": "integer", "description": "Max search results (default 10)."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "save_artifact",
        "description": "Write a structured markdown report or analysis artifact to the Chimera artifacts directory with SHA-256 digest.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Artifact filename, e.g. 'security_report.md'."},
                "content": {"type": "string", "description": "Full markdown or JSON content."},
                "summary": {"type": "string", "description": "Short summary of the artifact."},
            },
            "required": ["name", "content"],
        },
    },
    {
        "name": "self_extend",
        "description": "Hermes Copy-on-Write self-extension: create/edit a permanent managed tool (AST-validated Python/bash) or skill, or inspect all 255 REA MCP tools, or run an atomic test-gated git micro-commit.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create_tool", "create_skill", "list_rea_tools", "git_micro_commit"],
                },
                "name": {"type": "string", "description": "Tool or skill slug name."},
                "description": {"type": "string"},
                "parameters": {"type": "object", "description": "JSON schema for create_tool."},
                "handler_code": {"type": "string", "description": "Python handler code for create_tool."},
                "body": {"type": "string", "description": "Markdown body for create_skill."},
                "query": {"type": "string", "description": "Optional substring filter for list_rea_tools."},
                "repo_dir": {"type": "string", "description": "Git repository path for git_micro_commit."},
                "module": {"type": "string", "description": "Commit module scope for git_micro_commit."},
                "intent": {"type": "string", "description": "Commit intent summary for git_micro_commit."},
                "evidence_id": {"type": "string", "description": "Evidence ID for git_micro_commit."},
                "edits": {"type": "object", "description": "Map of relative file path -> full content for git_micro_commit."},
                "test_cmd": {"type": "string", "description": "Verification test command for git_micro_commit."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "mcp_call",
        "description": "Invoke any of Chimera's 255 REA MCP tools directly with Draft 2020-12 schema validation and SHA-256 evidence.",
        "parameters": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "description": "REA MCP tool name, e.g. inspect_binary_hardening, inspect_elf_notes, inspect_sqlite_database."},
                "arguments": {"type": "object", "description": "Arguments matching the MCP tool's JSON schema."},
                "transport": {"type": "string", "enum": ["auto", "cli", "mcp"], "description": "Transport mode (default 'auto')."},
            },
            "required": ["tool_name", "arguments"],
        },
    },
    {
        "name": "request_capabilities",
        "description": "Search the full 300+ Chimera catalog and dynamically hot-mount additional agent tools, skills, or REA MCP tool schemas mid-task.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional search query across all tools, skills, and 255 REA MCP tools."},
                "add_tools": {"type": "array", "items": {"type": "string"}, "description": "Exact agent tool names to hot-mount."},
                "add_skills": {"type": "array", "items": {"type": "string"}, "description": "Exact skill names to hot-mount into context."},
                "add_mcp": {"type": "array", "items": {"type": "string"}, "description": "Exact REA MCP tool names to hot-mount schemas for."},
            },
        },
    },
)


class _TextExtractor(HTMLParser):
    """Minimal pure-stdlib HTML-to-text extractor skipping script/style tags."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip += 1
        elif tag.lower() in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            cleaned = re.sub(r"\s+", " ", data)
            if cleaned.strip():
                self._chunks.append(cleaned)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return "\n".join(lines)


class _DDGLiteParser(HTMLParser):
    """Parse DuckDuckGo Lite HTML search results without external packages."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_href = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").lower()
        if tag == "a" and "result-link" in cls:
            self._in_link = True
            self._cur_href = attr_map.get("href") or ""
            self._cur_title = []
        elif tag == "td" and "result-snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = "".join(self._cur_title).strip()
            href = self._unwrap_ddg_url(self._cur_href)
            if title and href:
                self.results.append({"title": title, "url": href, "snippet": ""})
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False
            snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
            if self.results and snippet:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)

    @staticmethod
    def _unwrap_ddg_url(raw_href: str) -> str:
        if raw_href.startswith("//"):
            raw_href = "https:" + raw_href
        parsed = urlparse(raw_href)
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
        return raw_href


class WebResearchTools:
    """Pure-stdlib web search and URL fetcher with strict byte & timeout caps."""

    SEARCH_ENDPOINT = "https://lite.duckduckgo.com/lite/"

    @classmethod
    def fetch_url(
        cls,
        url: str,
        *,
        timeout: float = 15.0,
        max_bytes: int = MAX_WEB_FETCH_BYTES,
    ) -> dict[str, Any]:
        cleaned = url.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid URL (only http/https allowed): {url!r}")
        req = Request(
            cleaned,
            headers={
                "User-Agent": "Chimera-Harness/1.0 (Autonomous Research)",
                "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.5",
            },
            method="GET",
        )
        t0 = time.monotonic()
        try:
            with urlopen(req, timeout=min(max(float(timeout), 1.0), 45.0)) as resp:
                status = getattr(resp, "status", 200)
                ctype = str(resp.headers.get("Content-Type", ""))
                raw = resp.read(max_bytes + 1)
                truncated = len(raw) > max_bytes
                if truncated:
                    raw = raw[:max_bytes]
        except HTTPError as exc:
            code = exc.code
            try:
                exc.close()
            except Exception:
                pass
            return {
                "ok": False,
                "url": cleaned,
                "status_code": code,
                "error": f"HTTP {code}",
                "provenance": "untrusted_tainted",
            }
        except (URLError, TimeoutError, OSError) as exc:
            return {
                "ok": False,
                "url": cleaned,
                "error": str(exc)[:240],
                "provenance": "untrusted_tainted",
            }

        decoded = raw.decode("utf-8", errors="replace")
        if "html" in ctype.lower() or decoded.lstrip().startswith("<"):
            extractor = _TextExtractor()
            extractor.feed(decoded)
            text = extractor.get_text()
        else:
            text = decoded
        return {
            "ok": True,
            "url": cleaned,
            "status_code": status,
            "content_type": ctype,
            "truncated": truncated,
            "bytes_read": len(raw),
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "text": text,
            "provenance": "untrusted_tainted",
        }

    @classmethod
    def web_search(
        cls,
        query: str,
        *,
        max_results: int = 5,
        endpoint: Optional[str] = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        q = query.strip()
        if not q:
            raise ValueError("query must be non-empty")
        limit = min(max(int(max_results), 1), 10)
        url = f"{endpoint or cls.SEARCH_ENDPOINT}?q={quote_plus(q)}"
        req = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Linux; Android 14) Chimera-Harness/1.0",
                "Accept": "text/html",
            },
            method="GET",
        )
        try:
            with urlopen(req, timeout=timeout) as resp:
                html = resp.read(MAX_WEB_FETCH_BYTES).decode("utf-8", errors="replace")
        except HTTPError as exc:
            code = exc.code
            try:
                exc.close()
            except Exception:
                pass
            return {
                "ok": False,
                "query": q,
                "error": f"HTTP {code}",
                "results": [],
                "provenance": "untrusted_tainted",
            }
        except (URLError, TimeoutError, OSError) as exc:
            return {
                "ok": False,
                "query": q,
                "error": str(exc)[:240],
                "results": [],
                "provenance": "untrusted_tainted",
            }

        parser = _DDGLiteParser()
        parser.feed(html)
        return {
            "ok": True,
            "query": q,
            "count": len(parser.results[:limit]),
            "results": parser.results[:limit],
            "provenance": "untrusted_tainted",
        }


class BackgroundTaskManager:
    """Manages process-group-isolated background shell tasks with deterministic cleanup."""

    def __init__(self, log_dir: Union[str, os.PathLike[str]], *, max_tasks: int = 8) -> None:
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_tasks = max_tasks
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._seq = 0

    def start(self, command: str, *, cwd: Optional[Union[str, os.PathLike[str]]] = None) -> dict[str, Any]:
        cmd = command.strip()
        if not cmd:
            raise ValueError("command must be non-empty")
        with self._lock:
            running = sum(1 for t in self._tasks.values() if t["proc"].poll() is None)
            if running >= self.max_tasks:
                raise RuntimeError(f"Background task limit reached ({self.max_tasks})")
            self._seq += 1
            task_id = f"bg_{self._seq:03d}"
            log_path = self.log_dir / f"{task_id}.log"
            fh = open(log_path, "wb")
            try:
                proc = subprocess.Popen(
                    cmd,
                    shell=True,
                    cwd=str(cwd) if cwd else None,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    preexec_fn=os.setsid,
                )
            except Exception:
                fh.close()
                raise
            self._tasks[task_id] = {
                "task_id": task_id,
                "command": cmd,
                "cwd": str(cwd) if cwd else os.getcwd(),
                "pid": proc.pid,
                "proc": proc,
                "fh": fh,
                "log_path": log_path,
                "started_at": utc_now_iso(),
            }
            return {
                "ok": True,
                "task_id": task_id,
                "pid": proc.pid,
                "status": "running",
                "log_path": str(log_path),
            }

    def list_tasks(self) -> dict[str, Any]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for tid, entry in self._tasks.items():
                rc = entry["proc"].poll()
                if rc is not None and not entry["fh"].closed:
                    entry["fh"].close()
                items.append(
                    {
                        "task_id": tid,
                        "pid": entry["pid"],
                        "command": entry["command"][:120],
                        "status": "running" if rc is None else "exited",
                        "exit_code": rc,
                        "started_at": entry["started_at"],
                    }
                )
            return {"ok": True, "count": len(items), "tasks": items}

    def status(self, task_id: str, *, tail_lines: int = 40) -> dict[str, Any]:
        with self._lock:
            entry = self._tasks.get(task_id)
            if entry is None:
                return {"ok": False, "error": f"Unknown task_id: {task_id!r}"}
            rc = entry["proc"].poll()
            if rc is not None and not entry["fh"].closed:
                entry["fh"].close()
            log_path: Path = entry["log_path"]
            tail = ""
            if log_path.is_file():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-max(1, min(int(tail_lines), 200)) :])
            return {
                "ok": True,
                "task_id": task_id,
                "pid": entry["pid"],
                "status": "running" if rc is None else "exited",
                "exit_code": rc,
                "log_tail": tail,
            }

    def kill(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._tasks.get(task_id)
            if entry is None:
                return {"ok": False, "error": f"Unknown task_id: {task_id!r}"}
            proc: subprocess.Popen[bytes] = entry["proc"]
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
            if not entry["fh"].closed:
                entry["fh"].close()
            return {
                "ok": True,
                "task_id": task_id,
                "killed": True,
                "exit_code": proc.returncode,
            }

    def close(self) -> None:
        with self._lock:
            for entry in self._tasks.values():
                proc: subprocess.Popen[bytes] = entry["proc"]
                if proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
                if not entry["fh"].closed:
                    entry["fh"].close()
            self._tasks.clear()


class ScheduleRegistry:
    """Atomic JSON registry for recurring cron and one-shot Chimera schedules."""

    def __init__(
        self,
        state_dir: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        schedules_file: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> None:
        if schedules_file is not None:
            self.path = Path(schedules_file).resolve()
        elif state_dir is not None:
            self.path = Path(state_dir).resolve() / "schedules.json"
        else:
            raise ValueError("Specify state_dir or schedules_file for ScheduleRegistry")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.path.with_name(f"{self.path.name}.lock")
        self._lock = threading.RLock()
        self._file_lock_depth = 0

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock:
            if self._file_lock_depth == 0:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fh = open(self._lock_path, "a+", encoding="utf-8")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    self._file_lock_depth += 1
                    yield
                finally:
                    self._file_lock_depth = max(0, self._file_lock_depth - 1)
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        fh.close()
            else:
                self._file_lock_depth += 1
                try:
                    yield
                finally:
                    self._file_lock_depth = max(0, self._file_lock_depth - 1)

    @staticmethod
    def _normalize_entry(schedule_id: str, raw: Any) -> dict[str, Any]:
        entry: dict[str, Any] = dict(raw) if isinstance(raw, Mapping) else {}
        if not isinstance(entry.get("schedule_id"), str) or not entry["schedule_id"].strip():
            entry["schedule_id"] = schedule_id
        if not isinstance(entry.get("prompt"), str):
            entry["prompt"] = "" if entry.get("prompt") is None else str(entry["prompt"])
        entry.setdefault("cron", None)
        entry.setdefault("delay_seconds", None)
        if not isinstance(entry.get("status"), str) or not entry["status"].strip():
            entry["status"] = "ACTIVE"
        if not isinstance(entry.get("created_at"), str) or not entry["created_at"].strip():
            entry["created_at"] = utc_now_iso()
        entry.setdefault("last_run_at", None)
        entry.setdefault("last_run_slot", None)
        raw_rc = entry.get("run_count", 0)
        if isinstance(raw_rc, bool) or raw_rc is None:
            entry["run_count"] = 0
        else:
            try:
                entry["run_count"] = int(raw_rc)
            except (TypeError, ValueError):
                entry["run_count"] = 0
        entry.setdefault("last_status", None)
        entry.setdefault("last_error", None)
        entry.setdefault("last_output", None)
        entry.setdefault("last_evidence_id", None)
        return entry

    def _load(self) -> dict[str, dict[str, Any]]:
        with self._locked():
            if not self.path.is_file():
                return {}
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}

            out: dict[str, dict[str, Any]] = {}
            if isinstance(data, dict):
                for sid, raw in data.items():
                    if isinstance(sid, str) and isinstance(raw, Mapping):
                        out[sid] = self._normalize_entry(sid, raw)
            elif isinstance(data, list):
                for raw in data:
                    if isinstance(raw, Mapping) and isinstance(raw.get("schedule_id"), str) and raw["schedule_id"]:
                        sid = raw["schedule_id"]
                        out[sid] = self._normalize_entry(sid, raw)
            return out

    def _save(self, items: Mapping[str, Any]) -> None:
        with self._locked():
            fd, tmp = tempfile.mkstemp(prefix=".sched_", dir=str(self.path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(dict(items), fh, indent=2, ensure_ascii=False)
                os.replace(tmp, self.path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise

    def create(
        self,
        prompt: str,
        *,
        cron: Optional[str] = None,
        delay_seconds: Optional[int] = None,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt is required for schedule creation")
        if bool(cron) == (delay_seconds is not None):
            raise ValueError("Specify exactly one of 'cron' or 'delay_seconds'")
        clean_cron: Optional[str] = None
        if cron:
            if not isinstance(cron, str) or len(cron.strip().split()) != 5:
                raise ValueError(f"cron must be a 5-field expression, got {cron!r}")
            from chimera.scheduler import parse_cron_expression

            clean_cron = parse_cron_expression(cron).expression
        if delay_seconds is not None:
            if isinstance(delay_seconds, bool) or not isinstance(delay_seconds, (int, float)):
                raise ValueError("delay_seconds must be a positive integer")
            if isinstance(delay_seconds, float) and (
                not math.isfinite(delay_seconds) or not delay_seconds.is_integer()
            ):
                raise ValueError("delay_seconds must be a positive integer")
            if int(delay_seconds) <= 0:
                raise ValueError("delay_seconds must be a positive integer")

        with self._locked():
            items = self._load()
            sid = "sched_" + hashlib.sha256(
                f"{utc_now_iso()}:{prompt}:{len(items)}".encode("utf-8")
            ).hexdigest()[:12]
            while sid in items:
                sid = "sched_" + hashlib.sha256(
                    f"{utc_now_iso()}:{prompt}:{len(items)}:{sid}".encode("utf-8")
                ).hexdigest()[:12]
            entry = self._normalize_entry(
                sid,
                {
                    "schedule_id": sid,
                    "prompt": prompt.strip(),
                    "cron": clean_cron,
                    "delay_seconds": int(delay_seconds) if delay_seconds is not None else None,
                    "status": "ACTIVE",
                    "created_at": utc_now_iso(),
                },
            )
            items[sid] = entry
            self._save(items)
            return {"ok": True, "schedule": dict(entry)}

    def get(self, schedule_id: str) -> Optional[dict[str, Any]]:
        with self._locked():
            items = self._load()
            entry = items.get(schedule_id)
            return dict(entry) if entry is not None else None

    def list_all(self) -> dict[str, Any]:
        with self._locked():
            items = self._load()
            return {
                "ok": True,
                "count": len(items),
                "schedules": [dict(v) for v in items.values()],
            }

    def cancel(self, schedule_id: str) -> dict[str, Any]:
        with self._locked():
            items = self._load()
            if schedule_id not in items:
                return {"ok": False, "error": f"Unknown schedule_id: {schedule_id!r}"}
            items[schedule_id]["status"] = "CANCELLED"
            items[schedule_id]["cancelled_at"] = utc_now_iso()
            self._save(items)
            return {"ok": True, "schedule": dict(items[schedule_id])}

    @staticmethod
    def _pid_is_alive(pid: Any) -> bool:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def mark_running(
        self,
        schedule_id: str,
        *,
        run_slot: str,
        started_at: Optional[str] = None,
        owner_pid: Optional[int] = None,
        owner_token: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._locked():
            items = self._load()
            entry = items.get(schedule_id)
            if entry is None:
                return {"ok": False, "error": f"Unknown schedule_id: {schedule_id!r}"}
            if entry.get("status") != "ACTIVE":
                return {
                    "ok": False,
                    "error": f"Schedule {schedule_id!r} is not ACTIVE ({entry.get('status')})",
                }
            if entry.get("last_status") == "RUNNING":
                return {
                    "ok": False,
                    "error": f"Schedule {schedule_id!r} is already RUNNING",
                }
            if run_slot == "oneshot":
                if int(entry.get("run_count") or 0) > 0 or entry.get("last_run_slot") == "oneshot":
                    return {
                        "ok": False,
                        "error": f"One-shot schedule {schedule_id!r} already executed",
                    }
            elif entry.get("last_run_slot") == run_slot:
                return {
                    "ok": False,
                    "error": f"Schedule {schedule_id!r} already ran in slot {run_slot}",
                }

            entry["prev_run_slot"] = entry.get("last_run_slot")
            entry["last_status"] = "RUNNING"
            entry["last_run_slot"] = run_slot
            entry["last_run_at"] = started_at or utc_now_iso()
            entry["running_pid"] = int(owner_pid) if owner_pid is not None else os.getpid()
            if owner_token is not None:
                entry["running_token"] = str(owner_token)
            items[schedule_id] = entry
            self._save(items)
            return {"ok": True, "schedule": dict(entry)}

    def rollback_running(
        self,
        schedule_id: str,
        *,
        prev_status: Optional[str] = None,
        prev_run_slot: Optional[str] = None,
        prev_run_at: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._locked():
            items = self._load()
            entry = items.get(schedule_id)
            if entry is None:
                return {"ok": False, "error": f"Unknown schedule_id: {schedule_id!r}"}
            if entry.get("last_status") == "RUNNING":
                entry["last_status"] = prev_status
                entry["last_run_slot"] = prev_run_slot
                entry["last_run_at"] = prev_run_at
                entry.pop("prev_run_slot", None)
                entry.pop("running_pid", None)
                entry.pop("running_token", None)
                items[schedule_id] = entry
                self._save(items)
            return {"ok": True, "schedule": dict(entry)}

    def recover_stale_running(
        self,
        *,
        active_ids: Optional[AbstractSet[str]] = None,
        live_tokens: Optional[AbstractSet[str]] = None,
        only_owner_token: Optional[str] = None,
        error: str = "Recovered stale RUNNING state from interrupted daemon",
    ) -> list[str]:
        recovered: list[str] = []
        with self._locked():
            items = self._load()
            changed = False
            cur_pid = os.getpid()
            for sid, entry in items.items():
                if entry.get("last_status") != "RUNNING":
                    continue
                if active_ids is not None and sid in active_ids:
                    continue
                entry_token = entry.get("running_token")
                if only_owner_token is not None:
                    if entry_token != only_owner_token:
                        continue
                else:
                    if live_tokens is not None and isinstance(entry_token, str) and entry_token in live_tokens:
                        continue
                    entry_pid = entry.get("running_pid")
                    if (
                        isinstance(entry_pid, int)
                        and not isinstance(entry_pid, bool)
                        and entry_pid != cur_pid
                        and self._pid_is_alive(entry_pid)
                    ):
                        continue

                entry["last_status"] = "FAILED"
                entry["last_error"] = error[:1000]
                if "prev_run_slot" in entry:
                    entry["last_run_slot"] = entry.pop("prev_run_slot")
                else:
                    entry["last_run_slot"] = None
                entry.pop("running_pid", None)
                entry.pop("running_token", None)
                items[sid] = entry
                recovered.append(sid)
                changed = True
            if changed:
                self._save(items)
        return recovered

    def record_validation_failure(
        self,
        schedule_id: str,
        *,
        error: str,
        finished_at: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._locked():
            items = self._load()
            entry = items.get(schedule_id)
            if entry is None:
                return {"ok": False, "error": f"Unknown schedule_id: {schedule_id!r}"}
            entry["run_count"] = int(entry.get("run_count") or 0)
            entry["last_run_at"] = finished_at or utc_now_iso()
            entry["last_status"] = "FAILED"
            entry["last_error"] = error[:1000]
            items[schedule_id] = entry
            self._save(items)
            return {"ok": True, "schedule": dict(entry)}

    def record_execution(
        self,
        schedule_id: str,
        *,
        status: str,
        run_slot: Optional[str],
        finished_at: Optional[str] = None,
        error: Optional[str] = None,
        output: Optional[str] = None,
        evidence_id: Optional[str] = None,
        complete_oneshot: bool = False,
        increment_run_count: bool = True,
        restore_prev_slot: bool = False,
    ) -> dict[str, Any]:
        with self._locked():
            items = self._load()
            entry = items.get(schedule_id)
            if entry is None:
                return {"ok": False, "error": f"Unknown schedule_id: {schedule_id!r}"}
            base_count = int(entry.get("run_count") or 0)
            entry["run_count"] = base_count + 1 if increment_run_count else base_count
            entry["last_run_at"] = finished_at or utc_now_iso()
            if restore_prev_slot:
                entry["last_run_slot"] = entry.pop("prev_run_slot", None)
            else:
                entry.pop("prev_run_slot", None)
                if run_slot is not None:
                    entry["last_run_slot"] = run_slot
            entry.pop("running_pid", None)
            entry.pop("running_token", None)
            entry["last_status"] = status
            entry["last_error"] = error[:1000] if isinstance(error, str) else error
            entry["last_output"] = output[:4000] if isinstance(output, str) else output
            entry["last_evidence_id"] = evidence_id
            if complete_oneshot and entry.get("status") == "ACTIVE":
                entry["status"] = "COMPLETED"
            items[schedule_id] = entry
            self._save(items)
            return {"ok": True, "schedule": dict(entry)}


class ArtifactStore:
    """Persistent artifact writer storing SHA-256 digested reports in state_dir/artifacts."""

    _SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\Z")

    def __init__(self, state_dir: Union[str, os.PathLike[str]]) -> None:
        self.root = Path(state_dir).resolve() / "artifacts"
        self.root.mkdir(parents=True, exist_ok=True)
        self._meta_dir = self.root / ".meta"
        self._lock_path = self.root / ".artifacts.lock"
        self._lock = threading.RLock()
        self._file_lock_depth = 0

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock:
            if self._file_lock_depth == 0:
                self.root.mkdir(parents=True, exist_ok=True)
                fh = open(self._lock_path, "a+", encoding="utf-8")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    self._file_lock_depth += 1
                    yield
                finally:
                    self._file_lock_depth = max(0, self._file_lock_depth - 1)
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        fh.close()
            else:
                self._file_lock_depth += 1
                try:
                    yield
                finally:
                    self._file_lock_depth = max(0, self._file_lock_depth - 1)

    def _resolve_artifact_path(self, name: str) -> tuple[str, Path]:
        if not isinstance(name, str):
            raise ValueError(f"Invalid artifact filename: {name!r}")
        if (
            "\x00" in name
            or "\n" in name
            or "\r" in name
            or "/" in name
            or "\\" in name
            or ".." in name
        ):
            raise ValueError(f"Invalid artifact filename: {name!r}")
        clean = name.strip()
        if not self._SAFE_NAME_RE.match(clean) or ".." in clean:
            raise ValueError(f"Invalid artifact filename: {name!r}")
        candidate = self.root / clean
        if candidate.is_symlink():
            raise ValueError(f"Symlink artifact path not allowed: {name!r}")
        dest = candidate.resolve()
        if dest.parent != self.root or self.root not in dest.parents:
            raise ValueError("Artifact path escaped artifact root")
        return clean, dest

    def _meta_path(self, clean: str) -> Path:
        return self._meta_dir / f"{clean}.json"

    def _load_meta(self, clean: str) -> dict[str, Any]:
        mp = self._meta_path(clean)
        if not mp.is_file():
            return {}
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_meta(self, clean: str, meta: Mapping[str, Any]) -> None:
        self._meta_dir.mkdir(parents=True, exist_ok=True)
        mp = self._meta_path(clean)
        fd, tmp = tempfile.mkstemp(prefix=".meta_", dir=str(self._meta_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(dict(meta), fh, indent=2, ensure_ascii=False)
            os.replace(tmp, mp)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _mtime_iso(path: Path) -> str:
        return datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    def save(self, name: str, content: str, *, summary: str = "") -> dict[str, Any]:
        clean, dest = self._resolve_artifact_path(name)
        data = content.encode("utf-8")
        sha = hashlib.sha256(data).hexdigest()
        clean_summary = summary.strip() if isinstance(summary, str) else str(summary or "").strip()
        saved_at = utc_now_iso()
        meta = {
            "name": clean,
            "bytes": len(data),
            "sha256": sha,
            "summary": clean_summary,
            "saved_at": saved_at,
        }
        with self._locked():
            self.root.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".art_", dir=str(self.root))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                os.replace(tmp, dest)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            self._save_meta(clean, meta)
        return {
            "ok": True,
            "name": clean,
            "path": str(dest),
            "bytes": len(data),
            "sha256": sha,
            "summary": clean_summary,
            "saved_at": saved_at,
        }

    def read(self, name: str) -> dict[str, Any]:
        clean, dest = self._resolve_artifact_path(name)
        with self._locked():
            if not dest.is_file():
                raise FileNotFoundError(f"Artifact not found: {clean!r}")
            data = dest.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            meta = self._load_meta(clean)
            if meta.get("sha256") == sha:
                summary = str(meta.get("summary") or "")
                saved_at = str(meta.get("saved_at") or self._mtime_iso(dest))
            else:
                summary = ""
                saved_at = self._mtime_iso(dest)
        return {
            "ok": True,
            "name": clean,
            "path": str(dest),
            "content": data.decode("utf-8", errors="replace"),
            "bytes": len(data),
            "sha256": sha,
            "summary": summary,
            "saved_at": saved_at,
        }

    def list_artifacts(self) -> dict[str, Any]:
        with self._locked():
            files = sorted(
                p
                for p in self.root.iterdir()
                if p.is_file() and not p.name.startswith(".") and not p.is_symlink()
            )
            out: list[dict[str, Any]] = []
            for p in files:
                data = p.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                meta = self._load_meta(p.name)
                if meta.get("sha256") == sha:
                    summary = str(meta.get("summary") or "")
                    saved_at = str(meta.get("saved_at") or self._mtime_iso(p))
                else:
                    summary = ""
                    saved_at = self._mtime_iso(p)
                out.append(
                    {
                        "name": p.name,
                        "path": str(p),
                        "bytes": len(data),
                        "sha256": sha,
                        "summary": summary,
                        "saved_at": saved_at,
                    }
                )
        return {"ok": True, "count": len(out), "artifacts": out}
