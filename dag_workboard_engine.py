#!/usr/bin/env python3
"""
CyberAgency Autonomous Swarm — DAG Workboard Engine
Manages workboard_state.json, workboard_history.jsonl, and renders AI_HARNESS_WORKBOARD.md.
Supports cycle detection, automatic dependency unblocking, concurrency leases,
atomic file writes, and tombstone soft-archival (Strict Zero-Deletion Policy).
"""

import argparse
import datetime
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DAGWorkboardEngine:
    def __init__(self, board_dir: Path, workboard_md_name: Optional[str] = None):
        self.board_dir = board_dir.resolve()
        self.state_file = self.board_dir / "workboard_state.json"
        self.history_file = self.board_dir / "workboard_history.jsonl"
        self.workboard_md_name = workboard_md_name

    def _detect_md_file(self, state: Dict[str, Any]) -> Path:
        if self.workboard_md_name:
            return self.board_dir / self.workboard_md_name
        if "workboard_md" in state and state["workboard_md"]:
            return self.board_dir / state["workboard_md"]
        # Check existing *_WORKBOARD.md or WORKBOARD.md
        candidates = sorted(self.board_dir.glob("*WORKBOARD*.md"))
        if candidates:
            return candidates[0]
        return self.board_dir / "AI_HARNESS_WORKBOARD.md"

    def load_state(self) -> Dict[str, Any]:
        if not self.state_file.exists():
            raise FileNotFoundError(f"State file not found: {self.state_file}")
        with open(self.state_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_history(self, limit: int = 15) -> List[Dict[str, Any]]:
        if not self.history_file.exists():
            return []
        entries: List[Dict[str, Any]] = []
        with open(self.history_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return entries[-limit:] if limit > 0 else entries

    def append_history(
        self,
        event_type: str,
        task_id: Optional[str],
        actor: str,
        node_id: str,
        details: Dict[str, Any],
    ) -> Dict[str, Any]:
        self.board_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": utc_now_iso(),
            "event_type": event_type,
            "task_id": task_id,
            "actor": actor,
            "node_id": node_id,
            "details": details,
        }
        with open(self.history_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def save_state(self, state: Dict[str, Any], bump_revision: bool = True) -> None:
        self.board_dir.mkdir(parents=True, exist_ok=True)
        if bump_revision:
            state["revision_id"] = int(state.get("revision_id", 0)) + 1

        # Atomic write via temporary file in the same directory
        fd, tmp_path = tempfile.mkstemp(dir=str(self.board_dir), prefix=".state_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp_path, self.state_file)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

        self.render_markdown(state)

    def _has_cycle(self, tasks: Dict[str, Any]) -> Optional[List[str]]:
        """Detect any dependency cycle using DFS. Returns the cycle path if found."""
        visited: Set[str] = set()
        rec_stack: Set[str] = set()
        path: List[str] = []

        def dfs(node: str) -> bool:
            visited.add(node)
            rec_stack.add(node)
            path.append(node)
            task = tasks.get(node, {})
            for dep in task.get("depends_on", []):
                if dep not in visited:
                    if dfs(dep):
                        return True
                elif dep in rec_stack:
                    path.append(dep)
                    return True
            path.pop()
            rec_stack.remove(node)
            return False

        for tid in tasks:
            if tid not in visited:
                if dfs(tid):
                    return path
        return None

    def recompute_dag_readiness(
        self, state: Dict[str, Any], actor: str = "dag_workboard_engine", node_id: str = "local_s26u"
    ) -> List[str]:
        """
        Evaluate all tasks in BACKLOG or BLOCKED or READY:
        - If a task has unmet dependencies (not DONE), mark it BLOCKED (if it was READY) or keep BACKLOG/BLOCKED.
        - If all dependencies in `depends_on` are DONE, automatically promote BACKLOG/BLOCKED -> READY.
        - Sync baseline_milestones status with matching tasks.
        """
        tasks = state.get("tasks", {})
        unblocked: List[str] = []

        for tid, task in tasks.items():
            status = task.get("status", "BACKLOG")
            if status in ("IN_PROGRESS", "REVIEW", "DONE", "TOMBSTONE"):
                continue

            deps = task.get("depends_on", [])
            if not deps:
                if status in ("BACKLOG", "BLOCKED"):
                    task["status"] = "READY"
                    unblocked.append(tid)
            else:
                all_done = all(tasks.get(d, {}).get("status") == "DONE" for d in deps)
                if all_done and status in ("BACKLOG", "BLOCKED"):
                    task["status"] = "READY"
                    unblocked.append(tid)
                elif not all_done and status == "READY":
                    task["status"] = "BLOCKED"

        # Synchronize baseline_milestones table with task states
        for bm in state.get("baseline_milestones", []):
            bm_id = bm.get("id")
            if bm_id in tasks:
                bm["status"] = tasks[bm_id]["status"]
                if tasks[bm_id].get("output_artifact"):
                    bm["artifact"] = tasks[bm_id]["output_artifact"]

        for tid in unblocked:
            self.append_history(
                "TASK_UNBLOCKED_READY",
                tid,
                actor,
                node_id,
                {"new_status": "READY", "depends_on": tasks[tid].get("depends_on", [])},
            )
        return unblocked

    def render_markdown(self, state: Dict[str, Any]) -> Path:
        md_file = self._detect_md_file(state)
        tasks: Dict[str, Dict[str, Any]] = state.get("tasks", {})

        ready_count = sum(1 for t in tasks.values() if t.get("status") == "READY")
        blocked_count = sum(1 for t in tasks.values() if t.get("status") in ("BLOCKED", "BACKLOG"))
        backlog_total = ready_count + blocked_count
        in_progress_count = sum(1 for t in tasks.values() if t.get("status") == "IN_PROGRESS")
        review_count = sum(1 for t in tasks.values() if t.get("status") == "REVIEW")
        done_count = sum(1 for t in tasks.values() if t.get("status") == "DONE")
        tombstone_count = sum(1 for t in tasks.values() if t.get("status") == "TOMBSTONE")

        telemetry = state.get("nodes_telemetry", {})
        primary_node = telemetry.get("active_primary_node", "local_s26u")
        watchdog = telemetry.get("inactivity_watchdog_status", "HEALTHY")
        last_sync = telemetry.get("last_sync", None)
        rev = state.get("revision_id", 1)

        lines: List[str] = [
            "# 🛡️ CyberAgency Autonomous Swarm — Live Werkboard (DAG)",
            "",
            f"> **Status:** ⚙️ **ACTIVE / CONTINUOUS AUTONOMOUS MODE** — Revision `{rev}` | Watchdog: `{watchdog}`  ",
            "> **API Standaard:** `gemini-interaction-api` (Google GenAI Interactions API `v1beta`, Zero Legacy Endpoints)  ",
            "> **Veiligheidsgarantie:** Strict Zero-Deletion Policy (`rclone copy --update -v`) & Tombstone Archival  ",
            f"> **Primary Node:** `{primary_node}` | **Laatste Synchronisatie:** `{last_sync}`  ",
            "",
            "---",
            "",
            "## 📊 Swarm Kanban Board (Workboard)",
            "",
            "| 📋 Backlog | ⚙️ In Progress | 🔍 Review | ✅ Done |",
            "| :--- | :--- | :--- | :--- |",
            f"| {backlog_total} tasks (Ready: {ready_count}, Blocked: {blocked_count}) | {in_progress_count} tasks | {review_count} tasks | {done_count} tasks (Tombstone: {tombstone_count}) |",
            "",
            "> **Cloud Sync Targets:** `Gdrive:cyberagency/WORKBOARD.md/`, `Gdrive:cyberagency/01_DISCOVERY_EN_BENCHMARKS/`, `Gdrive:cyberagency/02_AGENCY_PYRAMID_AGENTS/`",
            "",
            "## 🚀 Mijlpalen Baseline (M1–M8 Preserved)",
            "",
            "| Task ID | Mijlpaal | Status | Artifact | Validatie |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]

        status_badges = {
            "READY": "✅ **READY**",
            "IN_PROGRESS": "⚙️ **IN_PROGRESS**",
            "REVIEW": "🔍 **REVIEW**",
            "DONE": "🏁 **DONE**",
            "BLOCKED": "🔒 **BLOCKED**",
            "BACKLOG": "📋 **BACKLOG**",
            "TOMBSTONE": "🪦 **TOMBSTONE**",
        }

        for bm in state.get("baseline_milestones", []):
            st = bm.get("status", "READY")
            badge = status_badges.get(st, f"**{st}**")
            art = bm.get("artifact") or "-"
            val = bm.get("validation") or "-"
            lines.append(f"| `{bm.get('id')}` | {bm.get('milestone')} | {badge} | `{art}` | {val} |")

        lines.extend(
            [
                "",
                "## 🧩 Dynamische DAG Taken",
                "",
                "| Task ID | Titel | Status | Prioriteit | Agent | Depends On | Dedup Key | Artifact |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )

        baseline_ids = {bm.get("id") for bm in state.get("baseline_milestones", [])}
        for tid, t in tasks.items():
            # Show all non-baseline dynamic tasks, or all tasks if dynamic_display is enabled
            if tid in baseline_ids and len(tasks) == len(baseline_ids):
                continue
            st = t.get("status", "BACKLOG")
            badge = status_badges.get(st, st)
            prio = t.get("priority", "MEDIUM")
            agent = t.get("assigned_agent", "unassigned")
            deps = ", ".join(f"`{d}`" for d in t.get("depends_on", [])) or "-"
            dedup = f"`{t.get('dedup_key')}`" if t.get("dedup_key") else "-"
            art = f"`{t.get('output_artifact')}`" if t.get("output_artifact") else "-"
            lines.append(
                f"| `{tid}` | {t.get('title')} | {badge} | `{prio}` | `{agent}` | {deps} | {dedup} | {art} |"
            )

        lines.extend(
            [
                "",
                "## 🧠 Cumulative Knowledge & Episodic Memory",
                "",
            ]
        )
        knowledge = state.get("cumulative_knowledge", [])
        if knowledge:
            for k in knowledge:
                lines.append(f"- {k}")
        else:
            lines.append("- Clean dedicated harness workboard initialized.")

        lines.extend(
            [
                "",
                "## 📈 Recente Werkboard Historie (`workboard_history.jsonl`)",
                "",
            ]
        )
        recent_history = self.load_history(limit=15)
        for h in recent_history:
            ts = h.get("timestamp", "")
            ev = h.get("event_type", "")
            tid = h.get("task_id") or "SYSTEM"
            actor = h.get("actor", "dag_workboard_engine")
            lines.append(f"- `[{ts}]` **{ev}** (`{tid}`) by `{actor}`")

        lines.append("")
        with open(md_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return md_file

    # --- Operations ---

    def init_board(
        self,
        epic: str,
        primary_node: str = "local_s26u",
        actor: str = "dag_workboard_engine",
        clean: bool = False,
    ) -> Dict[str, Any]:
        self.board_dir.mkdir(parents=True, exist_ok=True)
        now = utc_now_iso()
        state: Dict[str, Any] = {
            "revision_id": 1,
            "active_epic": epic,
            "baseline_milestones": [],
            "tasks": {},
            "concurrency_lease": {
                "holder_node": "unlocked",
                "acquired_at": None,
                "expires_at": None,
                "lease_epoch": 1,
            },
            "nodes_telemetry": {
                "local_s26u_heartbeat": now,
                "hetzner_vps_heartbeat": now,
                "active_primary_node": primary_node,
                "inactivity_watchdog_status": "HEALTHY",
            },
            "cumulative_knowledge": [
                "Clean dedicated harness workboard initialized."
            ],
        }
        if clean and self.history_file.exists():
            self.history_file.unlink()
        self.append_history(
            "BOARD_INITIALIZED",
            None,
            actor,
            primary_node,
            {"active_epic": epic, "revision_id": 1},
        )
        self.save_state(state, bump_revision=False)
        return state

    def acquire_lease(self, node_id: str, ttl_seconds: int = 600, force: bool = False) -> Dict[str, Any]:
        state = self.load_state()
        lease = state.get("concurrency_lease", {})
        holder = lease.get("holder_node", "unlocked")
        now_dt = datetime.datetime.now(datetime.timezone.utc)
        expires_str = lease.get("expires_at")

        expired = False
        if expires_str:
            try:
                exp_dt = datetime.datetime.strptime(expires_str, "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=datetime.timezone.utc
                )
                if now_dt >= exp_dt:
                    expired = True
            except ValueError:
                expired = True

        if holder not in ("unlocked", None, node_id) and not expired and not force:
            raise RuntimeError(
                f"Lease currently locked by '{holder}' until {expires_str}. Use --force to override."
            )

        exp_iso = (now_dt + datetime.timedelta(seconds=ttl_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        lease["holder_node"] = node_id
        lease["acquired_at"] = now_iso
        lease["expires_at"] = exp_iso
        lease["lease_epoch"] = int(lease.get("lease_epoch", 0)) + 1
        state["concurrency_lease"] = lease

        telemetry = state.setdefault("nodes_telemetry", {})
        telemetry[f"{node_id}_heartbeat"] = now_iso
        telemetry["active_primary_node"] = node_id

        self.append_history(
            "LEASE_ACQUIRED",
            None,
            node_id,
            node_id,
            {"lease_epoch": lease["lease_epoch"], "expires_at": exp_iso},
        )
        self.save_state(state)
        return lease

    def release_lease(self, node_id: str, force: bool = False) -> Dict[str, Any]:
        state = self.load_state()
        lease = state.get("concurrency_lease", {})
        holder = lease.get("holder_node", "unlocked")
        if holder not in ("unlocked", None, node_id) and not force:
            raise RuntimeError(
                f"Cannot release lease held by '{holder}' from node '{node_id}' without --force."
            )
        lease["holder_node"] = "unlocked"
        lease["acquired_at"] = None
        lease["expires_at"] = None
        state["concurrency_lease"] = lease
        self.append_history(
            "LEASE_RELEASED",
            None,
            node_id,
            node_id,
            {"lease_epoch": lease.get("lease_epoch", 1)},
        )
        self.save_state(state)
        return lease

    def add_task(
        self,
        task_id: str,
        title: str,
        dedup_key: str,
        task_type: str = "EXECUTION",
        target: str = "AI Harness Core",
        tier: str = "Tier 2: Executie",
        assigned_agent: str = "antigravity-builder",
        assigned_model: str = "gemini-3.6-flash",
        priority: str = "HIGH",
        depends_on: Optional[List[str]] = None,
        parent_task_id: Optional[str] = None,
        output_artifact: str = "",
        is_baseline: bool = False,
        validation: str = "-",
        actor: str = "dag_workboard_engine",
        node_id: str = "local_s26u",
    ) -> Dict[str, Any]:
        state = self.load_state()
        tasks = state.setdefault("tasks", {})

        # Deduplication guard
        for existing_id, existing_task in tasks.items():
            if existing_id == task_id:
                raise ValueError(f"Task ID '{task_id}' already exists.")
            if dedup_key and existing_task.get("dedup_key") == dedup_key and existing_task.get("status") != "TOMBSTONE":
                raise ValueError(
                    f"Duplicate dedup_key '{dedup_key}' already active in task '{existing_id}'."
                )

        deps = depends_on or []
        for d in deps:
            if d not in tasks:
                raise ValueError(f"Dependency task '{d}' does not exist in workboard.")

        now = utc_now_iso()
        initial_status = "READY" if all(tasks[d].get("status") == "DONE" for d in deps) else "BLOCKED"

        new_task = {
            "id": task_id,
            "title": title,
            "dedup_key": dedup_key,
            "task_type": task_type,
            "target": target,
            "tier": tier,
            "assigned_agent": assigned_agent,
            "assigned_model": assigned_model,
            "status": initial_status,
            "priority": priority,
            "depends_on": deps,
            "subtasks": [],
            "parent_task_id": parent_task_id,
            "created_at": now,
            "started_at": None,
            "completed_at": None,
            "output_artifact": output_artifact,
            "findings_count": 0,
            "findings_summary": "",
            "cumulative_knowledge": [],
            "retry_count": 0,
            "deduction_rule": None,
            "audit_trail": [
                {"timestamp": now, "event": "CREATED", "actor": actor, "status": initial_status}
            ],
        }

        tasks[task_id] = new_task
        if parent_task_id and parent_task_id in tasks:
            if task_id not in tasks[parent_task_id].setdefault("subtasks", []):
                tasks[parent_task_id]["subtasks"].append(task_id)

        cycle = self._has_cycle(tasks)
        if cycle:
            del tasks[task_id]
            raise ValueError(f"Cycle detected in DAG dependencies: {' -> '.join(cycle)}")

        if is_baseline:
            bms = state.setdefault("baseline_milestones", [])
            if not any(b.get("id") == task_id for b in bms):
                bms.append(
                    {
                        "id": task_id,
                        "milestone": title,
                        "status": initial_status,
                        "artifact": output_artifact,
                        "validation": validation,
                    }
                )

        self.append_history(
            "TASK_CREATED",
            task_id,
            actor,
            node_id,
            {
                "title": title,
                "dedup_key": dedup_key,
                "status": initial_status,
                "depends_on": deps,
                "parent_task_id": parent_task_id,
            },
        )
        self.recompute_dag_readiness(state, actor=actor, node_id=node_id)
        self.save_state(state)
        return new_task

    def claim_task(
        self,
        task_id: Optional[str] = None,
        agent: str = "antigravity-builder",
        node_id: str = "local_s26u",
    ) -> Optional[Dict[str, Any]]:
        state = self.load_state()
        self.recompute_dag_readiness(state, actor=agent, node_id=node_id)
        tasks = state.get("tasks", {})

        priority_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}

        target_task: Optional[Dict[str, Any]] = None
        if task_id:
            if task_id not in tasks:
                raise KeyError(f"Task '{task_id}' not found.")
            t = tasks[task_id]
            if t.get("status") not in ("READY", "IN_PROGRESS"):
                raise RuntimeError(
                    f"Task '{task_id}' cannot be claimed because its status is '{t.get('status')}' (must be READY)."
                )
            target_task = t
        else:
            ready_tasks = [t for t in tasks.values() if t.get("status") == "READY"]
            if not ready_tasks:
                return None
            ready_tasks.sort(
                key=lambda x: (
                    priority_rank.get(x.get("priority", "MEDIUM"), 9),
                    x.get("created_at") or "",
                )
            )
            target_task = ready_tasks[0]

        now = utc_now_iso()
        target_task["status"] = "IN_PROGRESS"
        target_task["assigned_agent"] = agent
        if not target_task.get("started_at"):
            target_task["started_at"] = now
        target_task.setdefault("audit_trail", []).append(
            {"timestamp": now, "event": "CLAIMED", "actor": agent, "node_id": node_id}
        )

        # Sync baseline milestone if applicable
        for bm in state.get("baseline_milestones", []):
            if bm.get("id") == target_task["id"]:
                bm["status"] = "IN_PROGRESS"

        telemetry = state.setdefault("nodes_telemetry", {})
        telemetry[f"{node_id}_heartbeat"] = now
        telemetry["active_primary_node"] = node_id

        self.append_history(
            "TASK_CLAIMED",
            target_task["id"],
            agent,
            node_id,
            {"status": "IN_PROGRESS", "assigned_agent": agent},
        )
        self.save_state(state)
        return target_task

    def complete_task(
        self,
        task_id: str,
        summary: str = "",
        artifact: Optional[str] = None,
        knowledge: Optional[str] = None,
        findings_count: Optional[int] = None,
        actor: str = "antigravity-builder",
        node_id: str = "local_s26u",
    ) -> Dict[str, Any]:
        state = self.load_state()
        tasks = state.get("tasks", {})
        if task_id not in tasks:
            raise KeyError(f"Task '{task_id}' not found.")

        t = tasks[task_id]
        now = utc_now_iso()
        t["status"] = "DONE"
        t["completed_at"] = now
        if summary:
            t["findings_summary"] = summary
        if artifact:
            t["output_artifact"] = artifact
        if findings_count is not None:
            t["findings_count"] = findings_count
        if knowledge:
            t.setdefault("cumulative_knowledge", []).append(knowledge)
            board_knowledge = state.setdefault("cumulative_knowledge", [])
            if knowledge not in board_knowledge:
                board_knowledge.append(knowledge)

        t.setdefault("audit_trail", []).append(
            {
                "timestamp": now,
                "event": "COMPLETED",
                "actor": actor,
                "node_id": node_id,
                "summary": summary,
            }
        )

        self.append_history(
            "TASK_COMPLETED",
            task_id,
            actor,
            node_id,
            {
                "status": "DONE",
                "output_artifact": t.get("output_artifact"),
                "findings_summary": summary,
            },
        )

        unblocked = self.recompute_dag_readiness(state, actor=actor, node_id=node_id)
        self.save_state(state)
        return {"completed_task": t, "unblocked_tasks": unblocked}

    def update_status(
        self,
        task_id: str,
        status: str,
        reason: str = "",
        actor: str = "antigravity-builder",
        node_id: str = "local_s26u",
    ) -> Dict[str, Any]:
        valid_statuses = {"BACKLOG", "READY", "BLOCKED", "IN_PROGRESS", "REVIEW", "DONE", "TOMBSTONE"}
        if status not in valid_statuses:
            raise ValueError(f"Invalid status '{status}'. Must be one of {sorted(valid_statuses)}")

        state = self.load_state()
        tasks = state.get("tasks", {})
        if task_id not in tasks:
            raise KeyError(f"Task '{task_id}' not found.")

        t = tasks[task_id]
        old_status = t.get("status")
        now = utc_now_iso()
        t["status"] = status
        if status == "TOMBSTONE":
            # Soft-archive only (Zero-Deletion Policy)
            t["tombstoned_at"] = now
            t["tombstone_reason"] = reason

        t.setdefault("audit_trail", []).append(
            {
                "timestamp": now,
                "event": f"STATUS_{status}",
                "from": old_status,
                "actor": actor,
                "reason": reason,
            }
        )

        self.append_history(
            f"TASK_{status}",
            task_id,
            actor,
            node_id,
            {"from_status": old_status, "to_status": status, "reason": reason},
        )
        self.recompute_dag_readiness(state, actor=actor, node_id=node_id)
        self.save_state(state)
        return t


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CyberAgency Autonomous DAG Workboard Engine")
    p.add_argument(
        "--dir",
        default=os.environ.get("DAG_WORKBOARD_DIR", "."),
        help="Path to the workboard project directory (default: current directory or $DAG_WORKBOARD_DIR)",
    )
    p.add_argument("--md", default=None, help="Override Markdown filename (e.g. AI_HARNESS_WORKBOARD.md)")
    p.add_argument("--actor", default="antigravity-builder", help="Agent or actor identifier")
    p.add_argument("--node", default="local_s26u", help="Node identifier")

    sub = p.add_subparsers(dest="cmd", required=True)

    # init
    p_init = sub.add_parser("init", help="Initialize a clean workboard in the target directory")
    p_init.add_argument("--epic", required=True, help="Active epic title")
    p_init.add_argument("--clean", action="store_true", help="Reset history file if present")

    # status
    sub.add_parser("status", help="Show current workboard summary & ready tasks as JSON")

    # render
    sub.add_parser("render", help="Re-evaluate DAG readiness and render Markdown workboard")

    # lease
    p_lease = sub.add_parser("lease", help="Acquire or release concurrency lease")
    p_lease.add_argument("action", choices=["acquire", "release"])
    p_lease.add_argument("--ttl", type=int, default=600, help="Lease TTL in seconds")
    p_lease.add_argument("--force", action="store_true", help="Force override existing lease")

    # add
    p_add = sub.add_parser("add", help="Add a task to the DAG workboard")
    p_add.add_argument("--id", required=True, help="Unique Task ID (e.g. TASK-M1-HARNESS)")
    p_add.add_argument("--title", required=True, help="Task title")
    p_add.add_argument("--dedup-key", required=True, help="Unique deduplication key")
    p_add.add_argument("--type", default="EXECUTION", help="Task type (ARCHITECT, RESEARCH, EXECUTION, VERIFY)")
    p_add.add_argument("--target", default="AI Harness Core", help="Target module/system")
    p_add.add_argument("--tier", default="Tier 2: Executie", help="Pyramid tier")
    p_add.add_argument("--agent", default="antigravity-builder", help="Assigned agent")
    p_add.add_argument("--model", default="gemini-3.6-flash", help="Assigned model")
    p_add.add_argument("--priority", default="HIGH", choices=["CRITICAL", "HIGH", "MEDIUM", "LOW"])
    p_add.add_argument("--depends-on", default="", help="Comma-separated list of prerequisite Task IDs")
    p_add.add_argument("--parent", default=None, help="Optional parent Task ID")
    p_add.add_argument("--artifact", default="", help="Expected output artifact path")
    p_add.add_argument("--baseline", action="store_true", help="Also register in baseline_milestones")
    p_add.add_argument("--validation", default="-", help="Validation criteria for baseline milestone")

    # claim
    p_claim = sub.add_parser("claim", help="Claim a specific READY task or the next highest-priority READY task")
    p_claim.add_argument("--id", default=None, help="Specific Task ID to claim (optional)")

    # complete
    p_done = sub.add_parser("complete", help="Complete a task, record findings/knowledge, and unblock dependents")
    p_done.add_argument("--id", required=True, help="Task ID to mark DONE")
    p_done.add_argument("--summary", default="", help="Findings or execution summary")
    p_done.add_argument("--artifact", default=None, help="Verified output artifact path")
    p_done.add_argument("--knowledge", default=None, help="Distilled episodic memory bullet to persist")
    p_done.add_argument("--findings-count", type=int, default=None, help="Number of verified findings")

    # set-status / tombstone
    p_set = sub.add_parser("set-status", help="Transition task status (including TOMBSTONE archival)")
    p_set.add_argument("--id", required=True, help="Task ID")
    p_set.add_argument(
        "--status",
        required=True,
        choices=["BACKLOG", "READY", "BLOCKED", "IN_PROGRESS", "REVIEW", "DONE", "TOMBSTONE"],
    )
    p_set.add_argument("--reason", default="", help="Reason for status change or tombstone")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    engine = DAGWorkboardEngine(Path(args.dir), workboard_md_name=args.md)

    if args.cmd == "init":
        state = engine.init_board(epic=args.epic, primary_node=args.node, actor=args.actor, clean=args.clean)
        print(json.dumps({"status": "initialized", "revision_id": state["revision_id"], "dir": str(engine.board_dir)}, indent=2))

    elif args.cmd == "status":
        state = engine.load_state()
        tasks = state.get("tasks", {})
        summary = {
            "revision_id": state.get("revision_id"),
            "active_epic": state.get("active_epic"),
            "lease": state.get("concurrency_lease"),
            "counts": {
                "READY": [tid for tid, t in tasks.items() if t.get("status") == "READY"],
                "IN_PROGRESS": [tid for tid, t in tasks.items() if t.get("status") == "IN_PROGRESS"],
                "BLOCKED": [tid for tid, t in tasks.items() if t.get("status") in ("BLOCKED", "BACKLOG")],
                "REVIEW": [tid for tid, t in tasks.items() if t.get("status") == "REVIEW"],
                "DONE": [tid for tid, t in tasks.items() if t.get("status") == "DONE"],
                "TOMBSTONE": [tid for tid, t in tasks.items() if t.get("status") == "TOMBSTONE"],
            },
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    elif args.cmd == "render":
        state = engine.load_state()
        unblocked = engine.recompute_dag_readiness(state, actor=args.actor, node_id=args.node)
        engine.save_state(state, bump_revision=bool(unblocked))
        md_path = engine.render_markdown(state)
        print(json.dumps({"rendered": str(md_path), "unblocked": unblocked, "revision_id": state.get("revision_id")}, indent=2))

    elif args.cmd == "lease":
        if args.action == "acquire":
            res = engine.acquire_lease(node_id=args.node, ttl_seconds=args.ttl, force=args.force)
        else:
            res = engine.release_lease(node_id=args.node, force=args.force)
        print(json.dumps(res, indent=2))

    elif args.cmd == "add":
        deps = [d.strip() for d in args.depends_on.split(",") if d.strip()]
        task = engine.add_task(
            task_id=args.id,
            title=args.title,
            dedup_key=args.dedup_key,
            task_type=args.type,
            target=args.target,
            tier=args.tier,
            assigned_agent=args.agent,
            assigned_model=args.model,
            priority=args.priority,
            depends_on=deps,
            parent_task_id=args.parent,
            output_artifact=args.artifact,
            is_baseline=args.baseline,
            validation=args.validation,
            actor=args.actor,
            node_id=args.node,
        )
        print(json.dumps(task, indent=2, ensure_ascii=False))

    elif args.cmd == "claim":
        task = engine.claim_task(task_id=args.id, agent=args.actor, node_id=args.node)
        print(json.dumps(task, indent=2, ensure_ascii=False))

    elif args.cmd == "complete":
        res = engine.complete_task(
            task_id=args.id,
            summary=args.summary,
            artifact=args.artifact,
            knowledge=args.knowledge,
            findings_count=args.findings_count,
            actor=args.actor,
            node_id=args.node,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))

    elif args.cmd == "set-status":
        res = engine.update_status(
            task_id=args.id,
            status=args.status,
            reason=args.reason,
            actor=args.actor,
            node_id=args.node,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
