"""Layer 6: Swarm Supervisor (Teamwork IPC), Native Swarm Board/Monitor, Async WorkflowRunner & DAGWorkboardBridge."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import datetime
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata

from chimera.gates import QualityGateController
from chimera.schemas import validate_ipc_message
from chimera.types import utc_now_iso

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALID_ARCHETYPES: tuple[str, ...] = ("Coordinator", "Explorer", "Executor", "Auditor")
MAX_BRIEFING_LINES: int = 100
AGENT_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,128}\Z")
UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
DISPATCH_HEADER_RE = re.compile(
    r"(?m)^##\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s*$"
)
HANDOFF_HEADING_RE = re.compile(
    r"(?m)^##(?!#)\s*(?:\d+\.\s*)?([A-Za-z][A-Za-z0-9 _/-]*?)\s*$"
)
_HANDOFF_ANY_HEADING_RE = re.compile(
    r"(?m)^#+\s*(?:\d+\.\s*)?([A-Za-z][A-Za-z0-9 _/-]*?)\s*$"
)

CHANNEL_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{0,23}\Z")
RESERVED_CHANNELS: frozenset[str] = frozenset({"main", "all", "here"})
RESERVED_MEMBER_NAMES: frozenset[str] = frozenset({"coordinator", "all"})
ALL_BY_ROLE: frozenset[str] = frozenset({"coordinator", "narrator", "monitor"})
ROLE_WORKER_NAME_RE = re.compile(r"^(?:narrator|monitor)(?:-\d+)?\Z")
PREFIX_DIGITS_RE = re.compile(r"^(.+)-\d+$")
DONE_MARKER_RE = re.compile(r"^(?:@\S+\s+)?\[done\](?:\s|$)", re.IGNORECASE)

VIEW_MAX_BYTES: int = 65536
VIEW_ID_RE = re.compile(r"^[a-z0-9-]{1,40}\Z")
VALID_WORKSTREAM_STATES: frozenset[str] = frozenset(
    {"queued", "active", "blocked", "review", "done", "failed"}
)
VALID_ATTENTION_KINDS: frozenset[str] = frozenset(
    {"decision", "failure", "review", "stuck", "quota", "error", "fyi"}
)
VALID_ATTENTION_SEVERITIES: frozenset[str] = frozenset({"high", "med", "low"})

WORKBOARD_SYNC_FILES: tuple[str, ...] = (
    "workboard_state.json",
    "workboard_history.jsonl",
    "AI_HARNESS_WORKBOARD.md",
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def _parse_utc_iso(ts: str) -> datetime.datetime:
    if not isinstance(ts, str) or not UTC_ISO_RE.match(ts.strip()):
        raise ValueError(
            f"Timestamp must match YYYY-MM-DDTHH:MM:SSZ, got {ts!r}"
        )
    return datetime.datetime.strptime(ts.strip(), "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=datetime.timezone.utc
    )


def _is_name_rune(ch: str) -> bool:
    if not ch:
        return False
    if ch in ("_", "-"):
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat == "Nd"


def _named_token(lower_text: str, lower_name: str) -> bool:
    if not lower_name:
        return False
    idx = lower_text.find("@")
    while idx >= 0:
        if idx > 0 and _is_name_rune(lower_text[idx - 1]):
            idx = lower_text.find("@", idx + 1)
            continue
        start = idx + 1
        if lower_text.startswith(lower_name, start):
            end = start + len(lower_name)
            if end >= len(lower_text) or not _is_name_rune(lower_text[end]):
                return True
        idx = lower_text.find("@", idx + 1)
    return False


def _named(lower_text: str, lower_name: str) -> bool:
    if _named_token(lower_text, lower_name):
        return True
    m = PREFIX_DIGITS_RE.match(lower_name)
    if m:
        return _named_token(lower_text, m.group(1))
    return False


def mentions_of(text: str, names: Sequence[str]) -> dict[str, Any]:
    """Port of channels.mjs mentionsOf(text, names)."""
    lower = str(text or "").lower()
    matched = [str(n) for n in names if _named(lower, str(n).lower())]
    return {"mentions": matched, "all": _named(lower, "all")}


def mentions(text: str, name: str) -> bool:
    """Port of channels.mjs mentions(text, name)."""
    lower = str(text or "").lower()
    return _named(lower, str(name or "").lower()) or _named(lower, "all")


def channel_of(msg: Mapping[str, Any]) -> str:
    ch = msg.get("channel")
    return ch if isinstance(ch, str) and ch else "main"


def control_of(msg: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    ctrl = msg.get("control")
    return dict(ctrl) if isinstance(ctrl, Mapping) else None


def effective_channels(
    role: Optional[str], stored_set: Optional[Sequence[str]], name: str
) -> list[str]:
    """Port of channels.mjs effectiveChannels(role, set, name)."""
    if isinstance(stored_set, list):
        return list(stored_set)
    if role in ALL_BY_ROLE:
        return ["*"]
    if (not role or role == "worker") and ROLE_WORKER_NAME_RE.match(str(name or "")):
        return ["*"]
    return []


def channel_mentions(text: str) -> list[str]:
    """Port of channels.mjs channelMentions(text)."""
    lower = str(text or "").lower()
    out: list[str] = []
    idx = lower.find("@#")
    while idx >= 0:
        if idx > 0 and _is_name_rune(lower[idx - 1]):
            idx = lower.find("@#", idx + 1)
            continue
        j = idx + 2
        while j < len(lower) and _is_name_rune(lower[j]):
            j += 1
        name = lower[idx + 2 : j]
        if (
            name == "main"
            or (CHANNEL_NAME_RE.match(name) and name not in RESERVED_CHANNELS)
        ) and name not in out:
            out.append(name)
        idx = lower.find("@#", idx + 1)
    return out


def mentions_in(
    text: str,
    name: str,
    channel_set: Sequence[str],
    active_fn: Optional[Callable[[str], bool]],
) -> bool:
    """Port of channels.mjs mentionsIn(text, name, set, active)."""
    if mentions(text, name):
        return True
    if active_fn is None:
        return False
    see_all = "*" in channel_set
    for ch in channel_mentions(text):
        if ch != "main" and (see_all or ch in channel_set) and active_fn(ch):
            return True
    return False


def sees_in(
    name: str,
    channel_set: Sequence[str],
    msg: Mapping[str, Any],
    active_fn: Optional[Callable[[str], bool]],
) -> bool:
    """Port of channels.mjs seesIn(name, set, msg, active)."""
    ch = channel_of(msg)
    if ch == "main" or msg.get("agent") == name:
        return True
    if "*" in channel_set or ch in channel_set:
        return True
    return mentions_in(str(msg.get("text") or ""), name, channel_set, active_fn)


class SwarmSupervisor:
    """File-mediated Teamwork IPC supervisor for Coordinator/Explorer/Executor/Auditor agents."""

    def __init__(self, teamwork_root: Optional[str | Path] = None) -> None:
        self.teamwork_root = (
            Path(teamwork_root).resolve() if teamwork_root is not None else None
        )

    def _resolve_agent_dir(
        self, agent_id: str, teamwork_root: Optional[str | Path] = None
    ) -> Path:
        if not isinstance(agent_id, str) or not AGENT_ID_RE.match(agent_id):
            raise ValueError(
                f"Invalid agent_id {agent_id!r}: must match {AGENT_ID_RE.pattern}"
            )
        if ".." in agent_id or "/" in agent_id or "\\" in agent_id or "\x00" in agent_id:
            raise ValueError(f"Unsafe agent_id {agent_id!r}")
        root_raw = teamwork_root if teamwork_root is not None else self.teamwork_root
        if root_raw is None:
            raise ValueError("teamwork_root must be provided")
        root = Path(root_raw).resolve()
        proj_forbidden = (PROJECT_ROOT / ".agents" / "teamwork").resolve()
        if root == proj_forbidden or str(root).startswith(str(proj_forbidden) + os.sep):
            raise ValueError(
                f"Refusing to write .agents/teamwork inside live project workspace: {root}"
            )
        agent_dir = (root / agent_id).resolve()
        if agent_dir.parent != root:
            raise ValueError(f"Path traversal detected for agent_id {agent_id!r}")
        return agent_dir

    def init_agent(
        self,
        agent_id: str,
        archetype: str,
        mission: str,
        *,
        constraints: Optional[Sequence[str]] = None,
        notes: Optional[str] = None,
        notes_file: Optional[str | Path] = None,
        teamwork_root: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        if archetype not in VALID_ARCHETYPES:
            raise ValueError(
                f"Invalid archetype {archetype!r}; expected one of {VALID_ARCHETYPES}"
            )
        if not isinstance(mission, str) or not mission.strip():
            raise ValueError("mission must be a non-empty string")
        agent_dir = self._resolve_agent_dir(agent_id, teamwork_root)
        agent_dir.mkdir(parents=True, exist_ok=True)

        ts = utc_now_iso()
        constraint_list = [str(c).strip() for c in (constraints or []) if str(c).strip()]
        if not constraint_list:
            constraint_list = ["Follow Handoff Protocol and Integrity Mandate"]

        locked_lines: list[str] = [
            f"# BRIEFING — {ts}",
            "",
            "## Mission",
            mission.strip(),
            "",
            "## 🔒 My Identity",
            f"- Agent ID: {agent_id}",
            f"- Archetype: {archetype}",
            f"- State folder: {agent_dir}",
            "",
            "## 🔒 Key Constraints",
        ]
        for c in constraint_list:
            locked_lines.append(f"- {c}")

        note_lines: list[str] = []
        if notes_file is not None:
            nf = Path(notes_file)
            if not nf.is_file():
                raise FileNotFoundError(f"notes_file not found: {nf}")
            note_lines.extend(nf.read_text(encoding="utf-8").splitlines())
        if notes:
            note_lines.extend(str(notes).splitlines())

        briefing_path = agent_dir / "BRIEFING.md"
        archive_path = agent_dir / "BRIEFING_ARCHIVE.md"
        archived = False

        mutable_header = ["", "## Investigation Notes"]
        candidate_lines = locked_lines + (mutable_header + note_lines if note_lines else [])

        if len(candidate_lines) > MAX_BRIEFING_LINES:
            archived = True
            pointer_line = (
                f"- [Archived overflow lines to BRIEFING_ARCHIVE.md at {ts}]"
            )
            budget_for_notes = (
                MAX_BRIEFING_LINES - len(locked_lines) - len(mutable_header) - 1
            )
            if budget_for_notes >= 0 and note_lines:
                kept_notes = note_lines[:budget_for_notes]
                overflow_items = note_lines[budget_for_notes:]
                final_lines = (
                    locked_lines
                    + mutable_header
                    + kept_notes
                    + [pointer_line]
                )
            elif len(locked_lines) > MAX_BRIEFING_LINES - 1:
                kept_locked = locked_lines[: MAX_BRIEFING_LINES - 1]
                overflow_locked = locked_lines[MAX_BRIEFING_LINES - 1 :]
                final_lines = kept_locked + [pointer_line]
                overflow_items = overflow_locked + (
                    mutable_header + note_lines if note_lines else []
                )
            else:
                final_lines = locked_lines + [pointer_line]
                overflow_items = mutable_header + note_lines

            archive_header = f"\n## Archive {ts}\n"
            existing_archive = (
                archive_path.read_text(encoding="utf-8")
                if archive_path.is_file()
                else "# BRIEFING_ARCHIVE\n"
            )
            archive_body = (
                existing_archive.rstrip("\n")
                + archive_header
                + "\n".join(overflow_items)
                + "\n"
            )
            _atomic_write_text(archive_path, archive_body)
        else:
            final_lines = candidate_lines

        briefing_text = "\n".join(final_lines) + "\n"
        _atomic_write_text(briefing_path, briefing_text)

        return {
            "agent_id": agent_id,
            "archetype": archetype,
            "agent_dir": str(agent_dir),
            "briefing_path": str(briefing_path),
            "line_count": len(briefing_text.splitlines()),
            "archived": archived,
            "archive_path": str(archive_path) if archived else None,
        }

    def dispatch(
        self,
        agent_id: str,
        message: str,
        *,
        timestamp: Optional[str] = None,
        teamwork_root: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Dispatch message must be non-empty")
        ts = timestamp.strip() if isinstance(timestamp, str) and timestamp.strip() else utc_now_iso()
        _parse_utc_iso(ts)

        agent_dir = self._resolve_agent_dir(agent_id, teamwork_root)
        agent_dir.mkdir(parents=True, exist_ok=True)
        dispatch_path = agent_dir / "DISPATCH.md"

        existing_text = (
            dispatch_path.read_text(encoding="utf-8") if dispatch_path.is_file() else ""
        )
        entries: list[tuple[str, str]] = []
        matches = list(DISPATCH_HEADER_RE.finditer(existing_text))
        for idx, match in enumerate(matches):
            body_start = match.end()
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(existing_text)
            entries.append((match.group(1), existing_text[body_start:body_end].strip()))

        clean_msg = message.strip()
        if entries and entries[-1][1] == clean_msg:
            return {
                "agent_id": agent_id,
                "dispatch_path": str(dispatch_path),
                "appended": False,
                "deduplicated": True,
                "skipped_duplicate": True,
                "entry_count": len(entries),
                "timestamp": ts,
            }

        header_prefix = "" if existing_text.strip() else "# DISPATCH\n\n"
        base = existing_text.rstrip() + "\n\n" if existing_text.strip() else header_prefix
        new_text = f"{base}## {ts}\n\n{clean_msg}\n"
        _atomic_write_text(dispatch_path, new_text)

        return {
            "agent_id": agent_id,
            "dispatch_path": str(dispatch_path),
            "appended": True,
            "deduplicated": False,
            "skipped_duplicate": False,
            "entry_count": len(entries) + 1,
            "timestamp": ts,
        }

    def heartbeat(
        self,
        agent_id: str,
        *,
        status_note: str = "",
        timestamp: Optional[str] = None,
        check_stall: bool = False,
        stall_threshold_sec: int = 300,
        teamwork_root: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        if isinstance(stall_threshold_sec, bool) or not isinstance(
            stall_threshold_sec, (int, float)
        ):
            raise ValueError(
                f"stall_threshold_sec must be a finite number >= 0, got {stall_threshold_sec!r}"
            )
        try:
            eff_threshold = float(stall_threshold_sec)
        except OverflowError as exc:
            raise ValueError("stall_threshold_sec is too large") from exc
        if not math.isfinite(eff_threshold) or eff_threshold < 0.0:
            raise ValueError(
                f"stall_threshold_sec must be >= 0, got {stall_threshold_sec!r}"
            )
        ts = timestamp.strip() if isinstance(timestamp, str) and timestamp.strip() else utc_now_iso()
        now_dt = _parse_utc_iso(ts)
        agent_dir = self._resolve_agent_dir(agent_id, teamwork_root)
        agent_dir.mkdir(parents=True, exist_ok=True)
        progress_path = agent_dir / "progress.md"

        prev_dt: Optional[datetime.datetime] = None
        if progress_path.is_file():
            prev_raw = progress_path.read_text(encoding="utf-8")
            m = re.search(
                r"Last visited:\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)", prev_raw
            )
            if m:
                prev_dt = _parse_utc_iso(m.group(1))

        stalled = False
        if check_stall and prev_dt is not None:
            stalled = (now_dt - prev_dt).total_seconds() > eff_threshold

        note = status_note.strip() or "active"
        content = (
            f"# Progress — {agent_id}\n"
            f"Last visited: {ts}\n\n"
            f"- Status: {note}\n"
        )
        _atomic_write_text(progress_path, content)

        return {
            "agent_id": agent_id,
            "progress_path": str(progress_path),
            "last_visited": ts,
            "status_note": note,
            "stalled": stalled,
        }

    def handoff(
        self,
        agent_id: str,
        *,
        handoff_type: str = "Hard",
        sections: Optional[Mapping[str, Any]] = None,
        handoff_file: Optional[str | Path] = None,
        teamwork_root: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        if handoff_type not in ("Hard", "Soft", "Partial"):
            raise ValueError(
                f"Invalid handoff_type {handoff_type!r}; expected Hard, Soft, or Partial"
            )
        agent_dir = self._resolve_agent_dir(agent_id, teamwork_root)
        agent_dir.mkdir(parents=True, exist_ok=True)

        parsed_sections: dict[str, str] = {}
        if handoff_file is not None:
            hf = Path(handoff_file)
            if not hf.is_file():
                raise FileNotFoundError(f"handoff_file not found: {hf}")
            raw_md = hf.read_text(encoding="utf-8")
            matches = list(HANDOFF_HEADING_RE.finditer(raw_md))
            if not matches:
                matches = list(_HANDOFF_ANY_HEADING_RE.finditer(raw_md))
            for idx, m in enumerate(matches):
                title = m.group(1).strip().lower()
                start = m.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_md)
                parsed_sections[title] = raw_md[start:end].strip()
        elif sections is not None:
            if not isinstance(sections, Mapping):
                raise ValueError("sections must be a mapping")
            for k, v in sections.items():
                parsed_sections[str(k).strip().lower()] = str(v or "").strip()
        else:
            raise ValueError("Either sections or handoff_file must be provided")

        required = list(QualityGateController.REQUIRED_HANDOFF_SECTIONS)
        if handoff_type == "Soft":
            required.append("Remaining Work")

        missing: list[str] = []
        rendered_sections: list[str] = []
        ordered_names: list[str] = []
        for idx, sec_name in enumerate(required, start=1):
            val = parsed_sections.get(sec_name.lower(), "").strip()
            if not val:
                missing.append(sec_name)
            else:
                ordered_names.append(sec_name)
                rendered_sections.append(f"## {idx}. {sec_name}\n{val}\n")

        if missing:
            raise ValueError(
                f"Missing or empty {handoff_type} handoff section(s): {', '.join(missing)}"
            )

        # Include Remaining Work if supplied on Partial handoff too
        if handoff_type != "Soft" and "remaining work" in parsed_sections:
            rw = parsed_sections["remaining work"].strip()
            if rw:
                ordered_names.append("Remaining Work")
                rendered_sections.append(
                    f"## {len(rendered_sections) + 1}. Remaining Work\n{rw}\n"
                )

        handoff_path = agent_dir / "handoff.md"
        md_out = (
            f"# Handoff Report ({handoff_type}) — {agent_id}\n\n"
            + "\n".join(rendered_sections)
        )
        _atomic_write_text(handoff_path, md_out)

        return {
            "agent_id": agent_id,
            "handoff_type": handoff_type,
            "handoff_path": str(handoff_path),
            "valid": True,
            "sections": ordered_names,
        }

    @staticmethod
    def validate_ipc(markdown_text: str) -> dict[str, Any]:
        valid, parsed, errors = validate_ipc_message(
            markdown_text, strict_actions=True
        )
        fields = {
            "Context": parsed.get("context", ""),
            "Content": parsed.get("content", ""),
            "Action": parsed.get("action", ""),
            "context": parsed.get("context", ""),
            "content": parsed.get("content", ""),
            "action": parsed.get("action", ""),
        }
        return {
            "valid": bool(valid),
            "errors": list(errors),
            "fields": fields,
        }


class SwarmBoardCoordinator:
    """Native Swarm shared board (board.jsonl, members.json, plan.json, view.json)."""

    def __init__(self, swarm_dir: str | Path) -> None:
        self.swarm_dir = Path(swarm_dir).resolve()
        self.board_path = self.swarm_dir / "board.jsonl"
        self.members_path = self.swarm_dir / "members.json"
        self.plan_path = self.swarm_dir / "plan.json"
        self.view_path = self.swarm_dir / "view.json"

    def _ensure_files(self) -> None:
        self.swarm_dir.mkdir(parents=True, exist_ok=True)
        if not self.members_path.is_file():
            _atomic_write_json(
                self.members_path,
                {
                    "title": "Chimera Swarm",
                    "channels": [
                        {
                            "name": "main",
                            "topic": "General swarm coordination",
                            "created_by": "coordinator",
                            "archived": False,
                        }
                    ],
                    "members": {},
                },
            )
        if not self.board_path.is_file():
            _atomic_write_text(self.board_path, "")

    def _load_members(self) -> dict[str, Any]:
        self._ensure_files()
        data = json.loads(self.members_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Corrupt members.json")
        data.setdefault("title", "Chimera Swarm")
        data.setdefault("channels", [])
        data.setdefault("members", {})
        return data

    def _save_members(self, data: dict[str, Any]) -> None:
        _atomic_write_json(self.members_path, data)

    def _load_board(self) -> list[dict[str, Any]]:
        self._ensure_files()
        msgs: list[dict[str, Any]] = []
        raw = self.board_path.read_text(encoding="utf-8")
        for line in raw.splitlines():
            s = line.strip()
            if s:
                msgs.append(json.loads(s))
        return msgs

    def _append_board_msg(self, msg: dict[str, Any]) -> None:
        self._ensure_files()
        with self.board_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(msg, ensure_ascii=False) + "\n")
            handle.flush()

    def _active_channel_fn(
        self, channels_list: Sequence[Mapping[str, Any]]
    ) -> Callable[[str], bool]:
        by_name = {
            str(c.get("name")): bool(c.get("archived", False))
            for c in channels_list
            if isinstance(c, Mapping) and c.get("name")
        }

        def _is_active(ch_name: str) -> bool:
            return ch_name in by_name and not by_name[ch_name]

        return _is_active

    def set_title(self, title: str) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be non-empty")
        state = self._load_members()
        state["title"] = title.strip()
        self._save_members(state)
        return {"title": state["title"], "members_path": str(self.members_path)}

    def add_member(
        self,
        name: str,
        *,
        brief: str = "",
        model: str = "chimera-default",
        workspace_mode: str = "inherit",
        channels: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Member name must be non-empty")
        clean_name = name.strip()
        if clean_name.lower() in RESERVED_MEMBER_NAMES:
            raise ValueError(
                f"Member name {clean_name!r} is reserved and cannot be used"
            )
        if workspace_mode not in ("inherit", "share", "branch"):
            raise ValueError(f"Invalid workspace_mode {workspace_mode!r}")

        state = self._load_members()
        members = state["members"]
        if clean_name in members:
            prev = members[clean_name]
            if prev.get("killed"):
                raise ValueError(
                    f"Member name {clean_name!r} was previously killed and cannot be reused; use {clean_name}-2"
                )
            raise ValueError(f"Member {clean_name!r} already exists on the board")

        if re.match(r"^narrator(?:-\d+)?\Z", clean_name):
            role = "narrator"
        elif re.match(r"^monitor(?:-\d+)?\Z", clean_name):
            role = "monitor"
        else:
            role = "worker"

        chan_list: Optional[list[str]] = None
        if channels is not None:
            chan_list = [str(c).strip() for c in channels if str(c).strip()]
            if not chan_list:
                chan_list = None

        known_ch = {c.get("name"): c for c in state.get("channels", [])}
        if chan_list:
            for ch_item in chan_list:
                if ch_item != "main":
                    if ch_item not in known_ch:
                        raise ValueError(f"Unknown channel {ch_item!r}")
                    if known_ch[ch_item].get("archived"):
                        raise ValueError(f"Channel {ch_item!r} is archived")
        if brief.strip() and "main" in channel_mentions(brief):
            raise ValueError("Cannot mention @#main; use @all instead")

        now = utc_now_iso()
        member_entry = {
            "name": clean_name,
            "role": role,
            "model": model,
            "workspace_mode": workspace_mode,
            "channels": chan_list,
            "killed": False,
            "status": "waiting",
            "wait_since": now,
            "last_read_seq": 0,
            "last_post_seq": 0,
            "brief": brief.strip(),
        }
        members[clean_name] = member_entry
        self._save_members(state)

        first_ch = chan_list[0] if chan_list else "main"
        if brief.strip():
            self.post(
                sender="coordinator",
                text=f"@{clean_name} {brief.strip()}",
                channel=first_ch,
            )

        return {"added": True, "member": member_entry}

    def kill_member(self, name: str) -> dict[str, Any]:
        state = self._load_members()
        members = state["members"]
        if name not in members:
            raise ValueError(f"Unknown member {name!r}")
        members[name]["killed"] = True
        members[name]["status"] = "killed"
        self._save_members(state)
        return {"killed": True, "name": name}

    def set_model(self, name: str, model: str) -> dict[str, Any]:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-empty")
        state = self._load_members()
        members = state["members"]
        if name not in members:
            raise ValueError(f"Unknown member {name!r}")
        members[name]["model"] = model.strip()
        self._save_members(state)
        return {"name": name, "model": members[name]["model"]}

    def channel_op(
        self,
        op: str,
        *,
        channel: str = "",
        topic: str = "",
        name: str = "",
        sender: str = "coordinator",
    ) -> dict[str, Any]:
        state = self._load_members()
        channels_reg: list[dict[str, Any]] = state["channels"]
        members = state["members"]
        msgs = self._load_board()
        next_seq = (max((int(m.get("seq", 0)) for m in msgs), default=0)) + 1

        if op == "list":
            return {"channels": channels_reg}

        ch_clean = channel.strip().lower()
        if not ch_clean or not CHANNEL_NAME_RE.match(ch_clean) or ch_clean in RESERVED_CHANNELS:
            raise ValueError(
                f"Invalid channel name {channel!r}; must match {CHANNEL_NAME_RE.pattern} and not be reserved"
            )

        if op == "create":
            if any(c.get("name") == ch_clean for c in channels_reg):
                raise ValueError(f"Channel {ch_clean!r} already exists")
            entry = {
                "name": ch_clean,
                "topic": topic.strip(),
                "created_by": sender,
                "archived": False,
            }
            channels_reg.append(entry)
            self._save_members(state)
            self._append_board_msg(
                {
                    "seq": next_seq,
                    "agent": sender,
                    "channel": ch_clean,
                    "text": f"Created channel #{ch_clean}",
                    "time": utc_now_iso(),
                    "control": {
                        "op": "create",
                        "channel": ch_clean,
                        "topic": topic.strip(),
                    },
                }
            )
            return {"created": True, "channel": entry}

        if op == "archive":
            target = next((c for c in channels_reg if c.get("name") == ch_clean), None)
            if target is None:
                raise ValueError(f"Unknown channel {ch_clean!r}")
            target["archived"] = True
            self._save_members(state)
            self._append_board_msg(
                {
                    "seq": next_seq,
                    "agent": sender,
                    "channel": ch_clean,
                    "text": f"Archived channel #{ch_clean}",
                    "time": utc_now_iso(),
                    "control": {"op": "archive", "channel": ch_clean},
                }
            )
            return {"archived": True, "channel": target}

        if op in ("subscribe", "unsubscribe"):
            if name not in members:
                raise ValueError(f"Unknown member {name!r}")
            prev_val = members[name].get("channels")
            cur_list = list(prev_val) if isinstance(prev_val, list) else []
            if op == "subscribe":
                if ch_clean not in cur_list:
                    cur_list.append(ch_clean)
            else:
                cur_list = [c for c in cur_list if c != ch_clean]
            members[name]["channels"] = cur_list
            self._save_members(state)
            self._append_board_msg(
                {
                    "seq": next_seq,
                    "agent": sender,
                    "channel": ch_clean,
                    "text": f"{op} {name} #{ch_clean}",
                    "time": utc_now_iso(),
                    "control": {
                        "op": op,
                        "channel": ch_clean,
                        "members": [name],
                        "prev": {name: prev_val},
                        "next": {name: cur_list},
                    },
                }
            )
            return {"op": op, "name": name, "channels": cur_list}

        raise ValueError(f"Unknown channel op {op!r}")

    def post(
        self,
        *,
        sender: str,
        text: str,
        channel: Optional[str] = None,
    ) -> dict[str, Any]:
        if not isinstance(sender, str) or not sender.strip():
            raise ValueError("sender must be non-empty")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("post text must be non-empty")
        sender_clean = sender.strip()
        ch_clean = (channel or "main").strip() or "main"

        ch_mentions = channel_mentions(text)
        if "main" in ch_mentions:
            raise ValueError("Cannot mention @#main; use @all instead")

        state = self._load_members()
        members = state["members"]
        if sender_clean != "coordinator" and sender_clean in members and members[sender_clean].get("killed"):
            raise ValueError(f"Killed member {sender_clean!r} cannot post")

        if ch_clean != "main":
            known_ch = {c.get("name"): c for c in state.get("channels", [])}
            if ch_clean not in known_ch:
                raise ValueError(f"Unknown channel {ch_clean!r}")
            if known_ch[ch_clean].get("archived"):
                raise ValueError(f"Channel {ch_clean!r} is archived")

        active_fn = self._active_channel_fn(state.get("channels", []))
        woken: list[str] = []
        for m_name, m_obj in members.items():
            if m_name == sender_clean or m_obj.get("killed"):
                continue
            eff = effective_channels(m_obj.get("role"), m_obj.get("channels"), m_name)
            if mentions_in(text, m_name, eff, active_fn):
                woken.append(m_name)
        if sender_clean != "coordinator" and mentions(text, "coordinator"):
            if "coordinator" not in woken:
                woken.append("coordinator")

        msgs = self._load_board()
        next_seq = (max((int(m.get("seq", 0)) for m in msgs), default=0)) + 1
        now = utc_now_iso()
        record = {
            "seq": next_seq,
            "agent": sender_clean,
            "channel": ch_clean,
            "text": text,
            "time": now,
            "woken_members": woken,
        }
        self._append_board_msg(record)

        if sender_clean in members:
            members[sender_clean]["last_post_seq"] = next_seq
            members[sender_clean]["last_post_time"] = now
            self._save_members(state)

        return {
            "seq": next_seq,
            "agent": sender_clean,
            "channel": ch_clean,
            "text": text,
            "time": now,
            "woken_members": woken,
            "mentions": woken,
        }

    def read(
        self,
        *,
        reader: Optional[str] = None,
        since: int = 0,
        limit: Optional[int] = None,
        channel: Optional[str] = None,
        mentions_only: bool = False,
    ) -> dict[str, Any]:
        if since < 0:
            raise ValueError("--since must be >= 0")
        state = self._load_members()
        members = state["members"]
        msgs = self._load_board()
        head_seq = max((int(m.get("seq", 0)) for m in msgs), default=0)
        active_fn = self._active_channel_fn(state.get("channels", []))

        reader_clean = reader.strip() if isinstance(reader, str) and reader.strip() else None
        if reader_clean is not None:
            if reader_clean in members:
                m_obj = members[reader_clean]
                eff = effective_channels(m_obj.get("role"), m_obj.get("channels"), reader_clean)
            elif reader_clean in ALL_BY_ROLE or ROLE_WORKER_NAME_RE.match(reader_clean):
                eff = ["*"]
            else:
                eff = []
        else:
            eff = ["*"]

        visible: list[dict[str, Any]] = []
        for msg in msgs:
            seq = int(msg.get("seq", 0))
            if seq <= since:
                continue
            if channel and channel_of(msg) != channel:
                continue
            if reader_clean is not None and not sees_in(reader_clean, eff, msg, active_fn):
                continue
            if mentions_only:
                if reader_clean is None:
                    continue
                if not mentions_in(str(msg.get("text") or ""), reader_clean, eff, active_fn):
                    continue
            visible.append(msg)

        if limit is not None:
            if limit <= 0:
                raise ValueError("--limit must be > 0")
            visible = visible[:limit]

        if reader_clean is not None and reader_clean in members:
            members[reader_clean]["last_read_seq"] = head_seq
            self._save_members(state)

        return {
            "messages": visible,
            "head_seq": head_seq,
            "count": len(visible),
        }

    def write_plan(self, plan_obj: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(plan_obj, Mapping):
            raise ValueError("plan must be a JSON object")
        _atomic_write_json(self.plan_path, dict(plan_obj))
        return {"written": True, "plan_path": str(self.plan_path)}

    def write_view(self, view_obj: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(view_obj, Mapping):
            raise ValueError("view must be a JSON object")

        # Validate enums and IDs before touching view.json
        raw_workstreams = view_obj.get("workstreams")
        if raw_workstreams is not None and not isinstance(raw_workstreams, list):
            raise ValueError("workstreams must be a list")
        for ws in raw_workstreams or []:
            if not isinstance(ws, Mapping):
                raise ValueError("workstreams items must be objects")
            ws_id = ws.get("id")
            if ws_id is not None and not VIEW_ID_RE.match(str(ws_id)):
                raise ValueError(f"Invalid workstream id {ws_id!r}")
            st = ws.get("state")
            if st not in VALID_WORKSTREAM_STATES:
                raise ValueError(
                    f"Invalid workstream state {st!r}; allowed: {sorted(VALID_WORKSTREAM_STATES)}"
                )

        raw_attention = view_obj.get("attention")
        if raw_attention is not None and not isinstance(raw_attention, list):
            raise ValueError("attention must be a list")
        for att in raw_attention or []:
            if not isinstance(att, Mapping):
                raise ValueError("attention items must be objects")
            att_id = att.get("id")
            if att_id is not None and not VIEW_ID_RE.match(str(att_id)):
                raise ValueError(f"Invalid attention id {att_id!r}")
            kind = att.get("kind")
            if kind not in VALID_ATTENTION_KINDS:
                raise ValueError(
                    f"Invalid attention kind {kind!r}; allowed: {sorted(VALID_ATTENTION_KINDS)}"
                )
            sev = att.get("severity")
            if sev not in VALID_ATTENTION_SEVERITIES:
                raise ValueError(
                    f"Invalid attention severity {sev!r}; allowed: {sorted(VALID_ATTENTION_SEVERITIES)}"
                )

        for bucket in ("threads", "milestones", "risks"):
            raw_bucket = view_obj.get(bucket)
            if raw_bucket is not None and not isinstance(raw_bucket, list):
                raise ValueError(f"{bucket} must be a list")
            for item in raw_bucket or []:
                if not isinstance(item, Mapping):
                    raise ValueError(f"{bucket} items must be objects")
                if item.get("id") is not None:
                    if not VIEW_ID_RE.match(str(item["id"])):
                        raise ValueError(f"Invalid {bucket} id {item['id']!r}")

        serialized = (
            json.dumps(dict(view_obj), indent=2, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
        byte_len = len(serialized.encode("utf-8"))
        if byte_len > VIEW_MAX_BYTES:
            raise ValueError(
                f"view.json exceeds {VIEW_MAX_BYTES} byte limit ({byte_len} bytes)"
            )

        _atomic_write_text(self.view_path, serialized)
        return {
            "written": True,
            "view_path": str(self.view_path),
            "bytes": byte_len,
        }

    def status(self) -> dict[str, Any]:
        state = self._load_members()
        msgs = self._load_board()
        head_seq = max((int(m.get("seq", 0)) for m in msgs), default=0)
        return {
            "title": state.get("title"),
            "head_seq": head_seq,
            "channels": state.get("channels", []),
            "members": state.get("members", {}),
            "has_plan": self.plan_path.is_file(),
            "has_view": self.view_path.is_file(),
        }

    def narrate(self) -> dict[str, Any]:
        st = self.status()
        msgs = self._load_board()
        return {
            "title": st["title"],
            "head_seq": st["head_seq"],
            "member_count": len(st["members"]),
            "recent_messages": msgs[-10:],
            "has_view": st["has_view"],
        }


class SwarmMonitor:
    """Detects board stalls (unaddressed posts / unanswered mentions) vs [done] dormancy."""

    def __init__(self, coordinator: SwarmBoardCoordinator) -> None:
        self.coordinator = coordinator

    def check_stall(self) -> dict[str, Any]:
        state = self.coordinator._load_members()
        members = state.get("members", {})
        msgs = self.coordinator._load_board()
        head_seq = max((int(m.get("seq", 0)) for m in msgs), default=0)
        ordinary = [m for m in msgs if control_of(m) is None]

        # Check for coordinator [done] completion marker after which no ordinary work post occurs
        last_done_seq = 0
        for m in ordinary:
            txt = str(m.get("text") or "").strip()
            if m.get("agent") == "coordinator" and DONE_MARKER_RE.match(txt):
                last_done_seq = int(m.get("seq", 0))
        if last_done_seq > 0 and all(
            int(m.get("seq", 0)) <= last_done_seq for m in ordinary
        ):
            return {
                "stalled": False,
                "dormant": True,
                "reason": "done_marker_posted",
                "unanswered_seqs": [],
                "stalled_members": [],
                "head_seq": head_seq,
            }

        unanswered_seqs: list[int] = []
        stalled_members: list[str] = []
        active_fn = self.coordinator._active_channel_fn(state.get("channels", []))

        for idx, m in enumerate(ordinary):
            seq = int(m.get("seq", 0))
            sender = str(m.get("agent") or "")
            txt = str(m.get("text") or "")
            later_msgs = ordinary[idx + 1 :]

            # 1. Non-coordinator post with zero woken members or targeting @coordinator/@all
            if sender != "coordinator":
                woken = list(m.get("woken_members") or [])
                if not woken:
                    coord_replied = any(
                        lm.get("agent") == "coordinator" for lm in later_msgs
                    )
                    if not coord_replied:
                        unanswered_seqs.append(seq)
                        if sender not in stalled_members:
                            stalled_members.append(sender)
                        continue
                elif "coordinator" in woken or mentions(txt, "coordinator"):
                    coord_replied = any(
                        lm.get("agent") == "coordinator" for lm in later_msgs
                    )
                    if not coord_replied:
                        if seq not in unanswered_seqs:
                            unanswered_seqs.append(seq)
                        if "coordinator" not in stalled_members:
                            stalled_members.append("coordinator")

            # 2. Unanswered @mention to any live member
            for m_name, m_obj in members.items():
                if m_name == sender or m_obj.get("killed"):
                    continue
                eff = effective_channels(m_obj.get("role"), m_obj.get("channels"), m_name)
                if mentions_in(txt, m_name, eff, active_fn):
                    replied = any(lm.get("agent") == m_name for lm in later_msgs)
                    if not replied:
                        if seq not in unanswered_seqs:
                            unanswered_seqs.append(seq)
                        if m_name not in stalled_members:
                            stalled_members.append(m_name)

        stalled = bool(unanswered_seqs)
        return {
            "stalled": stalled,
            "dormant": False,
            "reason": "unanswered_messages" if stalled else "active",
            "unanswered_seqs": unanswered_seqs,
            "stalled_members": stalled_members,
            "head_seq": head_seq,
        }


def _synthesize_schema_value(
    schema: Optional[Mapping[str, Any]], prompt: str, role: str
) -> Any:
    if not isinstance(schema, Mapping):
        return f"[{role}] {prompt}"
    t = schema.get("type")
    if t == "string":
        return f"[{role}] {prompt}"
    if t == "boolean":
        return True
    if t == "integer":
        return 1
    if t == "number":
        return 1.0
    if t == "array":
        return [prompt]
    if t == "object":
        props = schema.get("properties")
        if isinstance(props, Mapping):
            return {
                str(k): _synthesize_schema_value(
                    v if isinstance(v, Mapping) else None, prompt, role
                )
                for k, v in props.items()
            }
        return {"role": role, "prompt": prompt}
    return f"[{role}] {prompt}"


class _WorkflowAgent:
    """Lazy awaitable + multi-turn callable injected as `agent(...)` in WorkflowRunner."""

    def __init__(
        self,
        on_execute: Callable[[str, Optional[Mapping[str, Any]], str], Any],
        prompt: str,
        schema: Optional[Mapping[str, Any]],
        role: str,
    ) -> None:
        self._on_execute = on_execute
        self._prompt = prompt
        self._schema = schema
        self._role = role
        self._executed = False
        self._cached: Any = None

    async def _run(self) -> Any:
        if not self._executed:
            self._cached = self._on_execute(self._prompt, self._schema, self._role)
            self._executed = True
        return self._cached

    def __await__(self):
        return self._run().__await__()

    def __call__(
        self,
        prompt: Optional[str] = None,
        schema: Optional[Mapping[str, Any]] = None,
    ) -> _WorkflowAgent:
        return _WorkflowAgent(
            self._on_execute,
            prompt if prompt is not None else self._prompt,
            schema if schema is not None else self._schema,
            self._role,
        )


_WORKFLOW_CHILD_PREAMBLE = """from __future__ import annotations


def _synthesize_schema_value(schema, prompt: str, role: str):
    from collections.abc import Mapping

    if not isinstance(schema, Mapping):
        return f"[{role}] {prompt}"
    t = schema.get("type")
    if t == "string":
        return f"[{role}] {prompt}"
    if t == "boolean":
        return True
    if t == "integer":
        return 1
    if t == "number":
        return 1.0
    if t == "array":
        return [prompt]
    if t == "object":
        props = schema.get("properties")
        if isinstance(props, Mapping):
            return {
                str(k): _synthesize_schema_value(
                    v if isinstance(v, Mapping) else None, prompt, role
                )
                for k, v in props.items()
            }
        return {"role": role, "prompt": prompt}
    return f"[{role}] {prompt}"


class _WorkflowAgent:
    def __init__(self, on_execute, prompt: str, schema, role: str) -> None:
        self._on_execute = on_execute
        self._prompt = prompt
        self._schema = schema
        self._role = role
        self._executed = False
        self._cached = None

    async def _run(self):
        if not self._executed:
            self._cached = self._on_execute(self._prompt, self._schema, self._role)
            self._executed = True
        return self._cached

    def __await__(self):
        return self._run().__await__()

    def __call__(self, prompt=None, schema=None):
        return _WorkflowAgent(
            self._on_execute,
            prompt if prompt is not None else self._prompt,
            schema if schema is not None else self._schema,
            self._role,
        )


def _init_workflow_env():
    import asyncio
    import inspect
    import json
    from pathlib import Path

    input_path = Path(__file__).resolve().parent / "input.json"
    cfg = json.loads(input_path.read_text(encoding="utf-8"))
    wf_args = dict(cfg.get("args") or {})
    description = str(cfg.get("description") or "")
    workspaces = list(cfg.get("workspaces") or [])
    eff_timeout = float(cfg["timeout_sec"])

    state = {"phases": [], "logs": [], "agents_run": 0}

    def _phase(name: str) -> None:
        state["phases"].append(str(name))

    def _log(*items) -> None:
        state["logs"].append(" ".join(str(x) for x in items))

    def _execute_agent(prompt: str, schema, role: str):
        state["agents_run"] += 1
        return _synthesize_schema_value(schema, prompt, role)

    def _agent(
        prompt=None,
        schema=None,
        *,
        role=None,
        type_name: str = "self",
        workspace: str = "inherit",
        model=None,
    ) -> _WorkflowAgent:
        return _WorkflowAgent(
            _execute_agent,
            str(prompt or description or "workflow step"),
            schema,
            str(role or type_name or "worker"),
        )

    async def _invoke_item(fn, item):
        res = fn(item)
        if inspect.isawaitable(res):
            return await res
        return res

    async def _parallel(items, fn):
        return list(await asyncio.gather(*(_invoke_item(fn, it) for it in items)))

    async def _pipeline(items, fn):
        out = []
        for it in items:
            out.append(await _invoke_item(fn, it))
        return out

    return (
        wf_args,
        workspaces,
        "chimera-workflow",
        0,
        _phase,
        _log,
        _agent,
        _parallel,
        _pipeline,
        eff_timeout,
        state,
    )


(
    args,
    WORKSPACES,
    CONVERSATION_ID,
    STEP_INDEX,
    phase,
    log,
    agent,
    parallel,
    pipeline,
    _wf_timeout,
    _wf_state,
) = _init_workflow_env()
"""

_WORKFLOW_CHILD_EPILOGUE = """

def _main() -> int:
    import asyncio
    import contextlib
    import io
    import json
    from pathlib import Path

    base_dir = Path(__file__).resolve().parent
    stdout_buf = io.StringIO()

    async def _runner():
        return await asyncio.wait_for(__chimera_workflow__(), timeout=_wf_timeout)

    try:
        with contextlib.redirect_stdout(stdout_buf):
            asyncio.run(_runner())
    except Exception as exc:
        err_payload = {
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        (base_dir / "error.json").write_text(
            json.dumps(err_payload, ensure_ascii=False),
            encoding="utf-8",
        )
        return 1

    res_payload = {
        "success": True,
        "phases": _wf_state["phases"],
        "logs": _wf_state["logs"],
        "agents_run": _wf_state["agents_run"],
        "output": stdout_buf.getvalue(),
    }
    (base_dir / "result.json").write_text(
        json.dumps(res_payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
"""


class WorkflowRunner:
    """Executes Python async workflow scripts with top-level `await` and Swarm primitives."""

    def run(
        self,
        script: str,
        *,
        args: Optional[Mapping[str, Any]] = None,
        description: str = "",
        timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        if not isinstance(script, str) or not script.strip():
            raise ValueError("Workflow script must be non-empty")
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
            raise ValueError(
                f"timeout_sec must be a finite number > 0 (not bool), got {timeout_sec!r}"
            )
        try:
            eff_timeout = float(timeout_sec)
        except OverflowError as exc:
            raise ValueError("timeout_sec is too large") from exc
        if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
            raise ValueError(
                f"timeout_sec must be a finite number > 0, got {timeout_sec!r}"
            )

        parsed = ast.parse(script, filename="<chimera_workflow>", mode="exec")
        async_fn = ast.AsyncFunctionDef(
            name="__chimera_workflow__",
            args=ast.arguments(
                posonlyargs=[],
                args=[],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=parsed.body or [ast.Pass()],
            decorator_list=[],
            returns=None,
            type_params=[],
        )
        wrapper_mod = ast.Module(body=[async_fn], type_ignores=[])
        ast.fix_missing_locations(wrapper_mod)
        compile(wrapper_mod, filename="<chimera_workflow>", mode="exec")
        unparsed_fn = ast.unparse(wrapper_mod)

        input_payload = {
            "args": dict(args or {}),
            "description": str(description),
            "workspaces": [str(PROJECT_ROOT)],
            "timeout_sec": eff_timeout,
        }

        with tempfile.TemporaryDirectory(prefix="chimera_wf_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "input.json").write_text(
                json.dumps(input_payload, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            runner_py = tmp_path / "workflow_exec.py"
            runner_py.write_text(
                _WORKFLOW_CHILD_PREAMBLE + "\n" + unparsed_fn + _WORKFLOW_CHILD_EPILOGUE,
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [sys.executable, "-I", str(runner_py)],
                cwd=str(tmp_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
            stdout_text = ""
            stderr_text = ""
            try:
                stdout_text, stderr_text = proc.communicate(timeout=eff_timeout)
            except subprocess.TimeoutExpired as exc:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.communicate(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                raise TimeoutError(
                    f"Workflow exceeded timeout_sec={eff_timeout}"
                ) from exc
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None and not pipe.closed:
                        try:
                            pipe.close()
                        except OSError:
                            pass

            error_path = tmp_path / "error.json"
            if error_path.is_file():
                err_data = json.loads(error_path.read_text(encoding="utf-8"))
                err_type = str(err_data.get("error_type") or "RuntimeError")
                err_msg = str(err_data.get("error") or "Workflow failed")
                if err_type == "TimeoutError":
                    raise TimeoutError(err_msg)
                if err_type == "ValueError":
                    raise ValueError(err_msg)
                if err_type == "SyntaxError":
                    raise SyntaxError(err_msg)
                raise RuntimeError(f"{err_type}: {err_msg}")

            if proc.returncode != 0:
                detail = stderr_text.strip() or stdout_text.strip()
                raise RuntimeError(
                    detail or f"Workflow exited with code {proc.returncode}"
                )

            result_path = tmp_path / "result.json"
            if not result_path.is_file():
                raise RuntimeError("Workflow completed without producing result.json")
            res = json.loads(result_path.read_text(encoding="utf-8"))
            return {
                "success": bool(res.get("success", True)),
                "phases": list(res.get("phases") or []),
                "logs": list(res.get("logs") or []),
                "agents_run": int(res.get("agents_run") or 0),
                "output": str(res.get("output") or ""),
            }


def _sha256_file_bytes(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_dag_engine_cls(workboard_dir: Path) -> Any:
    candidate = workboard_dir / "dag_workboard_engine.py"
    if not candidate.is_file():
        candidate = PROJECT_ROOT / "dag_workboard_engine.py"
    if not candidate.is_file():
        raise FileNotFoundError(f"dag_workboard_engine.py not found near {workboard_dir}")
    spec = importlib.util.spec_from_file_location("_chimera_dag_engine", str(candidate))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load dag_workboard_engine.py from {candidate}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DAGWorkboardEngine


class DAGWorkboardBridge:
    """Bridge wrapping dag_workboard_engine.py with cycle checks and SHA-256 sync verification."""

    def __init__(
        self,
        workboard_dir: Optional[str | Path] = None,
        *,
        node_id: str = "local_s26u",
        actor: str = "chimera-swarm",
    ) -> None:
        self.workboard_dir = (
            Path(workboard_dir).resolve()
            if workboard_dir is not None
            else PROJECT_ROOT.resolve()
        )
        self.node_id = node_id
        self.actor = actor
        self._engine_cls = _load_dag_engine_cls(self.workboard_dir)
        self.engine = self._engine_cls(self.workboard_dir)

    def _compute_counts(self, state: Mapping[str, Any]) -> dict[str, list[str]]:
        counts: dict[str, list[str]] = {
            "READY": [],
            "IN_PROGRESS": [],
            "BLOCKED": [],
            "REVIEW": [],
            "DONE": [],
            "TOMBSTONE": [],
        }
        for tid, task in (state.get("tasks") or {}).items():
            st = str(task.get("status", "BACKLOG"))
            if st in ("BACKLOG", "BLOCKED"):
                counts["BLOCKED"].append(str(tid))
            elif st in counts:
                counts[st].append(str(tid))
        return counts

    def _compare_sync(self, compare_sync_dir: Path) -> tuple[bool, dict[str, Any]]:
        sync_root = Path(compare_sync_dir).resolve()
        details: dict[str, Any] = {}
        all_ok = True
        for fname in WORKBOARD_SYNC_FILES:
            src = self.workboard_dir / fname
            dst = sync_root / fname
            if not src.is_file() or not dst.is_file():
                all_ok = False
                details[fname] = {
                    "match": False,
                    "src_exists": src.is_file(),
                    "dst_exists": dst.is_file(),
                }
                continue
            h_src = _sha256_file_bytes(src)
            h_dst = _sha256_file_bytes(dst)
            matched = h_src == h_dst and src.read_bytes() == dst.read_bytes()
            if not matched:
                all_ok = False
            details[fname] = {
                "match": matched,
                "src_sha256": h_src,
                "dst_sha256": h_dst,
            }
        return all_ok, details

    def status(
        self, *, compare_sync_dir: Optional[str | Path] = None
    ) -> dict[str, Any]:
        state = self.engine.load_state()
        tasks = state.get("tasks", {})
        cycle_path = self.engine._has_cycle(tasks)
        counts = self._compute_counts(state)
        lease = dict(state.get("concurrency_lease") or {})
        out: dict[str, Any] = {
            "revision_id": int(state.get("revision_id", 0)),
            "active_epic": state.get("active_epic", ""),
            "lease": lease,
            "concurrency_lease": lease,
            "counts": counts,
            "by_status": counts,
            "has_cycle": cycle_path is not None,
            "cycle_path": cycle_path,
        }
        if compare_sync_dir is not None:
            sync_ok, sync_details = self._compare_sync(Path(compare_sync_dir))
            out["sync_identical"] = sync_ok
            out["sync_details"] = sync_details
        return out

    def execute_op(
        self,
        op: str,
        *,
        epic: str = "Chimera Swarm Epic",
        task_id: Optional[str] = None,
        title: str = "",
        dedup_key: str = "",
        depends_on: Optional[Sequence[str]] = None,
        artifact: Optional[str] = None,
        summary: str = "",
        knowledge: Optional[str] = None,
        reason: str = "",
        node: Optional[str] = None,
        actor: Optional[str] = None,
        ttl: int = 600,
        force: bool = False,
        compare_sync_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        eff_node = node or self.node_id
        eff_actor = actor or self.actor

        if op == "status":
            return self.status(compare_sync_dir=compare_sync_dir)

        if op == "init":
            state = self.engine.init_board(
                epic=epic, primary_node=eff_node, actor=eff_actor
            )
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["initialized"] = True
            res["active_epic"] = state.get("active_epic", epic)
            return res

        if op == "lease-acquire":
            if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl <= 0:
                raise ValueError(f"--ttl must be a positive integer > 0, got {ttl!r}")
            lease = self.engine.acquire_lease(
                node_id=eff_node, ttl_seconds=int(ttl), force=bool(force)
            )
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["lease"] = lease
            res["concurrency_lease"] = lease
            return res

        if op == "lease-release":
            lease = self.engine.release_lease(node_id=eff_node, force=bool(force))
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["lease"] = lease
            res["concurrency_lease"] = lease
            return res

        if op == "add":
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError("--task-id is required and must be non-empty for add")
            if not isinstance(title, str) or not title.strip():
                raise ValueError("--title is required and must be non-empty for add")
            clean_tid = task_id.strip()
            clean_title = title.strip()
            deps = [str(d).strip() for d in (depends_on or []) if str(d).strip()]
            if clean_tid in deps:
                raise ValueError(
                    f"Cycle detected: self-dependency on task '{clean_tid}'"
                )
            dk = dedup_key.strip() or clean_tid.lower()
            task = self.engine.add_task(
                task_id=clean_tid,
                title=clean_title,
                dedup_key=dk,
                depends_on=deps,
                actor=eff_actor,
                node_id=eff_node,
            )
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["task"] = task
            return res

        if op == "claim":
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError("--task-id is required and must be non-empty for claim")
            task = self.engine.claim_task(
                task_id=task_id.strip(), agent=eff_actor, node_id=eff_node
            )
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["task"] = task
            return res

        if op == "complete":
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError("--task-id is required and must be non-empty for complete")
            comp = self.engine.complete_task(
                task_id=task_id.strip(),
                summary=summary,
                artifact=artifact,
                knowledge=knowledge,
                actor=eff_actor,
                node_id=eff_node,
            )
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["completed"] = comp
            return res

        if op == "tombstone":
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError("--task-id is required and must be non-empty for tombstone")
            updated = self.engine.update_status(
                task_id=task_id.strip(),
                status="TOMBSTONE",
                reason=reason,
                actor=eff_actor,
                node_id=eff_node,
            )
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["task"] = updated
            return res

        if op == "render":
            md_path = self.engine.render_markdown(self.engine.load_state())
            res = self.status(compare_sync_dir=compare_sync_dir)
            res["markdown_path"] = str(md_path)
            return res

        raise ValueError(f"Unknown workboard op {op!r}")
