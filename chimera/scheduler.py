"""Pure-stdlib 5-field cron parser, due evaluator, and background scheduler daemon (M12-A)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
import queue
import random
import signal
import sqlite3
import threading
import time
from typing import Any, Optional, TypeVar, Union
import uuid

from chimera.agent_loop import AutonomousAgentLoop
from chimera.agent_tools_ext import ScheduleRegistry
from chimera.capability_router import VALID_ROUTE_MODES
from chimera.gates import (
    QualityGateController,
    get_current_rss_mb,
    is_termux_environment,
)
from chimera.llm_client import LLMProviderConfig, LiveLLMClient
from chimera.runtime import ChimeraHarness
from chimera.types import TERMUX_DEFAULT_MAX_RSS_MB, TERMUX_MAX_WORKERS, utc_now_iso

__all__ = [
    "CronSchedule",
    "DaemonRunner",
    "cron_matches",
    "evaluate_due",
    "parse_cron_expression",
    "utc_minute_slot",
]

_T = TypeVar("_T")
_STATE_DIR_LOCKS_GUARD = threading.Lock()
_STATE_DIR_LOCKS: dict[Path, threading.RLock] = {}
_LIVE_TOKENS_LOCK = threading.Lock()
_LIVE_RUNNER_TOKENS: set[str] = set()


class _BoundedDaemonExecutor:
    """Bounded daemon-thread worker pool with interruptible shutdown."""

    def __init__(self, *, max_workers: int, thread_name_prefix: str = "chimera-sched") -> None:
        self._max_workers = max(1, int(max_workers))
        self._prefix = thread_name_prefix
        self._lock = threading.Lock()
        self._queue: queue.Queue[
            Optional[tuple[Future[Any], Callable[..., Any], tuple[Any, ...], dict[str, Any]]]
        ] = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._shutdown = False

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            fut, fn, args, kwargs = item
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                res = fn(*args, **kwargs)
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(res)

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        fut: Future[Any] = Future()
        with self._lock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._queue.put((fut, fn, args, kwargs))
            if len(self._threads) < self._max_workers:
                idx = len(self._threads)
                t = threading.Thread(
                    target=self._worker_loop,
                    name=f"{self._prefix}-{idx}",
                    daemon=True,
                )
                self._threads.append(t)
                t.start()
        return fut

    def _drain_cancel(self) -> None:
        sentinels = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                sentinels += 1
            else:
                item[0].cancel()
        for _ in range(sentinels):
            self._queue.put(None)

    def shutdown(
        self,
        wait: bool = True,
        *,
        cancel_futures: bool = False,
        timeout: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._shutdown = True
            threads = list(self._threads)
        if cancel_futures:
            self._drain_cancel()
        for _ in threads:
            self._queue.put(None)
        if wait:
            deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
            for t in threads:
                if t is threading.current_thread():
                    continue
                if deadline is None:
                    t.join()
                else:
                    t.join(timeout=max(0.0, deadline - time.monotonic()))

    def shutdown_interruptible(
        self,
        *,
        stop_event: threading.Event,
        on_stop: Optional[Callable[[], None]] = None,
        cancel_timeout: float = 1.5,
    ) -> None:
        with self._lock:
            self._shutdown = True
            threads = list(self._threads)
        if stop_event.is_set():
            if on_stop is not None:
                on_stop()
            self._drain_cancel()
            for _ in threads:
                self._queue.put(None)
            deadline = time.monotonic() + max(0.0, float(cancel_timeout))
            for t in threads:
                if t is threading.current_thread():
                    continue
                t.join(timeout=max(0.0, deadline - time.monotonic()))
            return

        for _ in threads:
            self._queue.put(None)
        for t in threads:
            if t is threading.current_thread():
                continue
            while t.is_alive():
                t.join(timeout=0.05)
                if t.is_alive() and stop_event.is_set():
                    if on_stop is not None:
                        on_stop()
                    self._drain_cancel()
                    for _ in threads:
                        self._queue.put(None)
                    deadline = time.monotonic() + max(0.0, float(cancel_timeout))
                    for rem_t in threads:
                        if rem_t is threading.current_thread():
                            continue
                        rem_t.join(timeout=max(0.0, deadline - time.monotonic()))
                    return


def _get_state_dir_lock(state_dir: Union[str, os.PathLike[str]]) -> threading.RLock:
    resolved = Path(state_dir).resolve()
    with _STATE_DIR_LOCKS_GUARD:
        lock = _STATE_DIR_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _STATE_DIR_LOCKS[resolved] = lock
        return lock


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _run_sqlite_with_retry(
    fn: Callable[[], _T],
    *,
    state_lock: Optional[threading.RLock] = None,
    max_attempts: int = 8,
    base_delay: float = 0.02,
    max_delay: float = 0.25,
) -> _T:
    last_exc: Optional[sqlite3.OperationalError] = None
    for attempt in range(max_attempts):
        try:
            if state_lock is not None:
                with state_lock:
                    return fn()
            return fn()
        except sqlite3.OperationalError as exc:
            if not _is_sqlite_lock_error(exc) or attempt >= max_attempts - 1:
                raise
            last_exc = exc
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(
                0.0, 0.025
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _wrap_sqlite_method(
    obj: Any,
    attr: str,
    state_lock: threading.RLock,
) -> None:
    orig = getattr(obj, attr, None)
    if not callable(orig) or getattr(orig, "__name__", None) == "_wrapped":
        return

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        return _run_sqlite_with_retry(
            lambda: orig(*args, **kwargs),
            state_lock=state_lock,
        )

    setattr(obj, attr, _wrapped)


@dataclass(frozen=True)
class CronSchedule:
    """Parsed representation of a standard 5-field cron expression."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    doms: frozenset[int]
    months: frozenset[int]
    dows: frozenset[int]
    dom_wildcard: bool
    dow_wildcard: bool


def _is_ascii_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def _parse_cron_field(
    token: str,
    min_val: int,
    max_val: int,
    *,
    normalize_sunday: bool = False,
) -> tuple[frozenset[int], bool]:
    if not token or any(ch.isspace() for ch in token):
        raise ValueError(f"Invalid empty or whitespace cron field: {token!r}")

    is_wildcard = token == "*"
    parts = token.split(",")
    values: set[int] = set()

    for part in parts:
        if not part:
            raise ValueError(f"Empty list item in cron field: {token!r}")
        step_segments = part.split("/")
        if len(step_segments) > 2:
            raise ValueError(f"Invalid step syntax in cron field: {part!r}")

        range_expr = step_segments[0]
        if len(step_segments) == 2:
            step_str = step_segments[1]
            if not _is_ascii_digits(step_str):
                raise ValueError(f"Cron step must be a positive integer, got {step_str!r}")
            step = int(step_str)
            if step <= 0:
                raise ValueError(f"Cron step must be > 0, got {step}")
        else:
            step = 1

        if range_expr == "*":
            start, end = min_val, max_val
        elif "-" in range_expr:
            bounds = range_expr.split("-")
            if (
                len(bounds) != 2
                or not _is_ascii_digits(bounds[0])
                or not _is_ascii_digits(bounds[1])
            ):
                raise ValueError(f"Invalid range in cron field: {range_expr!r}")
            start, end = int(bounds[0]), int(bounds[1])
            if start < min_val or end > max_val or start > end:
                raise ValueError(
                    f"Cron range {start}-{end} out of bounds [{min_val}, {max_val}]"
                )
        else:
            if not _is_ascii_digits(range_expr):
                raise ValueError(f"Invalid value in cron field: {range_expr!r}")
            start = int(range_expr)
            if start < min_val or start > max_val:
                raise ValueError(
                    f"Cron value {start} out of bounds [{min_val}, {max_val}]"
                )
            end = max_val if len(step_segments) == 2 else start

        for val in range(start, end + 1, step):
            if normalize_sunday and val == 7:
                values.add(0)
            else:
                values.add(val)

    if not values:
        raise ValueError(f"Cron field produced no matching values: {token!r}")
    return frozenset(values), is_wildcard


def parse_cron_expression(expr: str) -> CronSchedule:
    """Parse and validate a standard 5-field cron expression.

    Fields: ``minute (0-59) hour (0-23) dom (1-31) month (1-12) dow (0-6, 0/7=Sun)``.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Cron expression must be a non-empty string")
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Cron expression must have exactly 5 fields, got {expr!r}")

    minutes, _ = _parse_cron_field(fields[0], 0, 59)
    hours, _ = _parse_cron_field(fields[1], 0, 23)
    doms, dom_wild = _parse_cron_field(fields[2], 1, 31)
    months, _ = _parse_cron_field(fields[3], 1, 12)
    dows, dow_wild = _parse_cron_field(fields[4], 0, 7, normalize_sunday=True)

    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        doms=doms,
        months=months,
        dows=dows,
        dom_wildcard=dom_wild,
        dow_wildcard=dow_wild,
    )


def _normalize_utc(dt: Optional[datetime]) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def cron_matches(
    expr_or_spec: Union[str, CronSchedule],
    dt: Optional[datetime] = None,
) -> bool:
    """Return True if ``dt`` (UTC, default now) matches the 5-field cron schedule."""
    spec = (
        parse_cron_expression(expr_or_spec)
        if isinstance(expr_or_spec, str)
        else expr_or_spec
    )
    now = _normalize_utc(dt)
    if (
        now.minute not in spec.minutes
        or now.hour not in spec.hours
        or now.month not in spec.months
    ):
        return False

    cron_dow = (now.weekday() + 1) % 7
    dom_ok = now.day in spec.doms
    dow_ok = cron_dow in spec.dows

    if not spec.dom_wildcard and not spec.dow_wildcard:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def utc_minute_slot(dt: Optional[datetime] = None) -> str:
    """Return canonical UTC minute deduplication slot ``YYYY-MM-DDTHH:MM``."""
    return _normalize_utc(dt).strftime("%Y-%m-%dT%H:%M")


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _normalize_utc(parsed)


def evaluate_due(
    entry: Mapping[str, Any],
    now_utc: Optional[datetime] = None,
) -> tuple[bool, Optional[str]]:
    """Evaluate whether a schedule entry is due at ``now_utc``.

    Returns ``(is_due, run_slot)`` where ``run_slot`` is ``YYYY-MM-DDTHH:MM`` for
    cron schedules or ``"oneshot"`` for ``delay_seconds`` entries.
    """
    if entry.get("status") != "ACTIVE":
        return False, None
    if entry.get("last_status") == "RUNNING":
        return False, None

    prompt = entry.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return False, None

    now = _normalize_utc(now_utc)
    cron_expr = entry.get("cron")
    delay_seconds = entry.get("delay_seconds")

    if isinstance(cron_expr, str) and cron_expr.strip():
        try:
            spec = parse_cron_expression(cron_expr)
        except ValueError:
            return False, None
        slot = utc_minute_slot(now)
        if entry.get("last_run_slot") == slot:
            return False, None
        if cron_matches(spec, now):
            return True, slot
        return False, None

    if delay_seconds is not None and not isinstance(delay_seconds, bool):
        try:
            run_count = int(entry.get("run_count") or 0)
        except (TypeError, ValueError):
            run_count = 0
        if run_count > 0 or entry.get("last_run_slot") == "oneshot":
            return False, None
        try:
            delay_val = float(delay_seconds)
        except (TypeError, ValueError):
            return False, None
        if not math.isfinite(delay_val) or delay_val <= 0:
            return False, None
        created_dt = _parse_iso_utc(entry.get("created_at"))
        if created_dt is None:
            return False, None
        if now >= created_dt + timedelta(seconds=delay_val):
            return True, "oneshot"
        return False, None

    return False, None


class DaemonRunner:
    """Termux-bounded background scheduler daemon executing due schedules."""

    def __init__(
        self,
        state_dir: Union[str, os.PathLike[str]],
        managed_dir: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        schedules_file: Optional[Union[str, os.PathLike[str]]] = None,
        workspace: Optional[Union[str, os.PathLike[str]]] = None,
        poll_interval: float = 5.0,
        max_workers: int = TERMUX_MAX_WORKERS,
        max_rss_mb: float = float(TERMUX_DEFAULT_MAX_RSS_MB),
        max_turns: int = 10,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        llm_timeout: float = 60.0,
        max_tokens: int = 2048,
        route_mode: str = "heuristic",
        use_native_tools: bool = True,
        check_live_rss: bool = True,
        env: Optional[Mapping[str, str]] = None,
        is_termux: Optional[bool] = None,
        task_executor: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        on_tick: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        termux_mode = (
            is_termux_environment(env=env)
            if is_termux is None
            else bool(is_termux)
        )
        worker_cap = TERMUX_MAX_WORKERS if termux_mode else 32
        rss_cap = float(TERMUX_DEFAULT_MAX_RSS_MB) if termux_mode else 16384.0
        cap_label = " (Termux cap)" if termux_mode else ""

        if (
            isinstance(max_workers, bool)
            or not isinstance(max_workers, int)
            or not (1 <= max_workers <= worker_cap)
        ):
            raise ValueError(
                f"max_workers must be an integer in 1..{worker_cap}{cap_label}, got {max_workers!r}"
            )
        if (
            isinstance(max_rss_mb, bool)
            or not isinstance(max_rss_mb, (int, float))
            or not math.isfinite(float(max_rss_mb))
            or float(max_rss_mb) <= 0.0
            or float(max_rss_mb) > rss_cap
        ):
            raise ValueError(
                f"max_rss_mb must be in (0, {rss_cap:g}]{cap_label}, got {max_rss_mb!r}"
            )
        if (
            isinstance(poll_interval, bool)
            or not isinstance(poll_interval, (int, float))
            or not math.isfinite(float(poll_interval))
            or float(poll_interval) <= 0.0
        ):
            raise ValueError(f"poll_interval must be > 0, got {poll_interval!r}")
        if (
            isinstance(max_turns, bool)
            or not isinstance(max_turns, int)
            or not (1 <= max_turns <= 30)
        ):
            raise ValueError(f"max_turns must be in 1..30, got {max_turns!r}")
        if route_mode not in VALID_ROUTE_MODES:
            raise ValueError(
                f"route_mode must be one of {VALID_ROUTE_MODES}, got {route_mode!r}"
            )
        if (
            isinstance(llm_timeout, bool)
            or not isinstance(llm_timeout, (int, float))
            or not math.isfinite(float(llm_timeout))
            or float(llm_timeout) <= 0.0
        ):
            raise ValueError(f"llm_timeout must be > 0, got {llm_timeout!r}")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or not (1 <= max_tokens <= 32768)
        ):
            raise ValueError(f"max_tokens must be in 1..32768, got {max_tokens!r}")

        max_rss_int = (
            max(1, min(TERMUX_DEFAULT_MAX_RSS_MB, math.ceil(float(max_rss_mb))))
            if termux_mode
            else max(1, math.ceil(float(max_rss_mb)))
        )
        live_rss = get_current_rss_mb() if check_live_rss else 0.0
        ok_cfg, reasons = QualityGateController(
            max_workers=max_workers,
            max_rss_mb=max_rss_int,
            is_termux=termux_mode,
        ).validate_termux_deployment_config(current_rss_mb=live_rss)
        if not ok_cfg:
            raise ValueError("; ".join(reasons))
        if check_live_rss and live_rss > float(max_rss_mb):
            raise ValueError(
                f"Live process RSS ({live_rss:.2f} MB) exceeds max_rss_mb budget ({float(max_rss_mb)} MB)"
            )

        self.is_termux = termux_mode

        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir = (
            Path(managed_dir).resolve()
            if managed_dir is not None
            else (self.state_dir / "managed").resolve()
        )
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = (
            Path(workspace).resolve() if workspace is not None else self.state_dir
        )

        self.registry = ScheduleRegistry(self.state_dir, schedules_file=schedules_file)
        self.poll_interval = float(poll_interval)
        self.max_workers = max_workers
        self.max_rss_mb = float(max_rss_mb)
        self.max_rss_int = max_rss_int
        self.max_turns = max_turns
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.llm_timeout = float(llm_timeout)
        self.max_tokens = max_tokens
        self.route_mode = route_mode
        self.use_native_tools = bool(use_native_tools)
        self.env = dict(env) if env is not None else None
        self.task_executor = task_executor
        self.on_tick = on_tick

        self._stop_event = threading.Event()
        self._pool_lock = threading.Lock()
        self._teardown_lock = threading.Lock()
        self._teardown_done = False
        self._running_ids: set[str] = set()
        self._clients_lock = threading.Lock()
        self._active_clients: set[LiveLLMClient] = set()
        self._runner_token = uuid.uuid4().hex
        self._stale_recovered = False

        self._ticks_run = 0
        self._dispatched_count = 0
        self._completed_count = 0
        self._failed_count = 0
        self._skipped_rss_ticks = 0
        self._last_rss_mb = 0.0
        self._signal_stopped = False

    def request_stop(self) -> None:
        """Signal the daemon loop to exit cleanly."""
        self._stop_event.set()
        self._abort_active_clients()

    def _abort_active_clients(self) -> None:
        with self._clients_lock:
            clients = list(self._active_clients)
        for client in clients:
            try:
                client.cancel()
            except Exception:
                pass

    def _recover_stale_running(self) -> list[str]:
        with self._pool_lock:
            active_ids = set(self._running_ids)
        with _LIVE_TOKENS_LOCK:
            live_tokens = set(_LIVE_RUNNER_TOKENS)
        recovered = self.registry.recover_stale_running(
            active_ids=active_ids,
            live_tokens=live_tokens,
        )
        self._stale_recovered = True
        return recovered

    def _recover_interrupted_running(self) -> None:
        try:
            recovered = self.registry.recover_stale_running(
                only_owner_token=self._runner_token,
                error="Interrupted by daemon shutdown",
            )
            if recovered:
                with self._pool_lock:
                    for sid in recovered:
                        self._running_ids.discard(sid)
                        self._failed_count += 1
        except Exception:
            pass

    @staticmethod
    def _wrap_harness_sqlite(
        harness: ChimeraHarness,
        state_lock: threading.RLock,
    ) -> None:
        for attr in (
            "record_evidence",
            "get_evidence",
            "list_evidence",
            "read_retained_view",
            "read_retained_evidence",
            "search_fts",
        ):
            _wrap_sqlite_method(harness.evidence_store, attr, state_lock)
        for attr in ("log_event", "verify_chain", "list_events", "tail_hash", "count"):
            _wrap_sqlite_method(harness.audit_logger, attr, state_lock)
        for attr in ("ingest_fact", "get_fact", "list_facts", "count_facts"):
            _wrap_sqlite_method(harness.fact_extractor, attr, state_lock)
        for attr in (
            "build_obligation",
            "get_obligation",
            "list_obligations",
            "attach_evidence",
            "verify_reconstruction",
            "get_unknown",
            "list_unknowns",
            "mark_probing",
            "resolve_unknown",
            "evaluate_reconstruction_coverage",
        ):
            _wrap_sqlite_method(harness.obligation_ledger, attr, state_lock)
        unknown_machine = getattr(harness.obligation_ledger, "unknown_machine", None)
        if unknown_machine is not None:
            for attr in (
                "record_unknown",
                "get_unknown",
                "list_unknowns",
                "mark_probing",
                "resolve_unknown",
            ):
                _wrap_sqlite_method(unknown_machine, attr, state_lock)

    def _run_agent_task(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        client = LiveLLMClient(
            LLMProviderConfig(
                provider=self.provider or "auto",
                model=self.model,
                base_url=self.base_url,
                timeout_sec=self.llm_timeout,
                max_tokens=self.max_tokens,
            ),
            env=self.env,
            cancel_event=self._stop_event,
        )
        with self._clients_lock:
            self._active_clients.add(client)
        state_lock = _get_state_dir_lock(self.state_dir)
        harness = _run_sqlite_with_retry(
            lambda: ChimeraHarness(
                self.state_dir,
                self.managed_dir,
                max_rss_mb=self.max_rss_int,
                max_workers=self.max_workers,
                llm_client=client,
            ),
            state_lock=state_lock,
        )
        try:
            self._wrap_harness_sqlite(harness, state_lock)

            with AutonomousAgentLoop(
                harness,
                client,
                workspace=self.workspace,
                max_turns=self.max_turns,
                use_native_tools=self.use_native_tools,
                auto_route=self.route_mode,
            ) as loop:
                res = loop.run_turn(str(entry["prompt"]))
                ev_ids = res.get("evidence_ids")
                if not isinstance(ev_ids, list) or not ev_ids:
                    rec = harness.evidence_store.record_evidence(
                        payload={
                            "schedule_id": str(entry.get("schedule_id") or ""),
                            "prompt": str(entry.get("prompt") or ""),
                            "status": str(res.get("status") or "completed"),
                            "output": str(res.get("output") or "")[:4000],
                            "turns_used": int(res.get("turns_used") or 0),
                            "executed_at": utc_now_iso(),
                        },
                        authority="controlled-replay",
                        confidence="observed",
                        operation="daemon.schedule_run",
                        metadata={
                            "schedule_id": str(entry.get("schedule_id") or ""),
                        },
                    )
                    res["evidence_ids"] = [rec.evidence_id]
                return res
        finally:
            with self._clients_lock:
                self._active_clients.discard(client)
            with state_lock:
                harness.close()

    def _execute_one(
        self,
        entry: dict[str, Any],
        slot: str,
        is_oneshot: bool,
    ) -> None:
        sid = str(entry["schedule_id"])
        status = "FAILED"
        error_text: Optional[str] = None
        output_text: Optional[str] = None
        evidence_id: Optional[str] = None

        try:
            if self.task_executor is not None:
                res = self.task_executor(dict(entry))
                if not isinstance(res, Mapping):
                    res = {"output": str(res)}
                if res.get("ok") is False or res.get("error"):
                    status = "FAILED"
                    error_text = str(
                        res.get("error") or "Task executor reported failure"
                    )[:1000]
                    raw_out = res.get("output")
                    output_text = str(raw_out)[:4000] if raw_out is not None else None
                else:
                    status = "SUCCESS"
                    output_text = str(res.get("output") or "")[:4000]
                ev_ids = res.get("evidence_ids") or []
                if isinstance(ev_ids, list) and ev_ids:
                    evidence_id = str(ev_ids[-1])
                elif res.get("evidence_id"):
                    evidence_id = str(res.get("evidence_id"))
            else:
                res = self._run_agent_task(entry)
                status = "SUCCESS"
                output_text = str(res.get("output") or "")[:4000]
                ev_ids = res.get("evidence_ids") or []
                if isinstance(ev_ids, list) and ev_ids:
                    evidence_id = str(ev_ids[-1])
        except Exception as exc:
            status = "FAILED"
            error_text = f"{type(exc).__name__}: {exc}"[:1000]
        finally:
            recorded = False
            try:
                with self._teardown_lock:
                    if not self._teardown_done:
                        interrupted = (status != "SUCCESS") and self._stop_event.is_set()
                        self.registry.record_execution(
                            sid,
                            status=status,
                            run_slot=slot,
                            finished_at=utc_now_iso(),
                            error=error_text,
                            output=output_text,
                            evidence_id=evidence_id,
                            complete_oneshot=False if interrupted else is_oneshot,
                            increment_run_count=not interrupted,
                            restore_prev_slot=interrupted,
                        )
                        recorded = True
            finally:
                with self._pool_lock:
                    self._running_ids.discard(sid)
                    if not self._running_ids:
                        with _LIVE_TOKENS_LOCK:
                            _LIVE_RUNNER_TOKENS.discard(self._runner_token)
                    if recorded:
                        if status == "SUCCESS":
                            self._completed_count += 1
                        else:
                            self._failed_count += 1

    def _dispatch_on_pool(
        self,
        pool: Any,
        now: datetime,
    ) -> dict[str, Any]:
        if not self._stale_recovered:
            self._recover_stale_running()
        rss_mb = get_current_rss_mb()
        with self._pool_lock:
            self._ticks_run += 1
            tick_num = self._ticks_run
            self._last_rss_mb = rss_mb

        if rss_mb > self.max_rss_mb:
            with self._pool_lock:
                self._skipped_rss_ticks += 1
            return {
                "tick": tick_num,
                "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "rss_mb": round(rss_mb, 3),
                "max_rss_mb": self.max_rss_mb,
                "rss_exceeded": True,
                "evaluated": 0,
                "dispatched": [],
            }

        listing = self.registry.list_all()
        schedules = listing.get("schedules", [])
        dispatched: list[str] = []

        for entry in schedules:
            if not isinstance(entry, Mapping):
                continue
            sid = str(entry.get("schedule_id") or "")
            if not sid:
                continue

            if entry.get("status") == "ACTIVE" and entry.get("last_status") != "RUNNING":
                cron_expr = entry.get("cron")
                delay_val = entry.get("delay_seconds")
                if cron_expr is not None and (
                    not isinstance(cron_expr, str)
                    or bool(cron_expr.strip())
                    or delay_val is None
                ):
                    try:
                        if not isinstance(cron_expr, str):
                            raise ValueError(f"Cron expression must be a string, got {cron_expr!r}")
                        parse_cron_expression(cron_expr)
                    except ValueError as exc:
                        err_msg = f"Invalid cron expression {cron_expr!r}: {exc}"[:1000]
                        if (
                            entry.get("last_status") != "FAILED"
                            or entry.get("last_error") != err_msg
                        ):
                            self.registry.record_validation_failure(sid, error=err_msg)
                            with self._pool_lock:
                                self._failed_count += 1
                        continue

            due, slot = evaluate_due(entry, now)
            if not due or not slot:
                continue

            prev_status = entry.get("last_status")
            prev_run_slot = entry.get("last_run_slot")
            prev_run_at = entry.get("last_run_at")

            with self._pool_lock:
                if sid in self._running_ids:
                    continue
                claimed = self.registry.mark_running(
                    sid,
                    run_slot=slot,
                    owner_pid=os.getpid(),
                    owner_token=self._runner_token,
                )
                if not claimed.get("ok"):
                    continue
                self._running_ids.add(sid)
                with _LIVE_TOKENS_LOCK:
                    _LIVE_RUNNER_TOKENS.add(self._runner_token)

            is_oneshot = slot == "oneshot"
            try:
                pool.submit(
                    self._execute_one,
                    dict(claimed["schedule"]),
                    slot,
                    is_oneshot,
                )
            except Exception:
                with self._pool_lock:
                    self._running_ids.discard(sid)
                    if not self._running_ids:
                        with _LIVE_TOKENS_LOCK:
                            _LIVE_RUNNER_TOKENS.discard(self._runner_token)
                try:
                    self.registry.rollback_running(
                        sid,
                        prev_status=prev_status if isinstance(prev_status, str) else None,
                        prev_run_slot=prev_run_slot if isinstance(prev_run_slot, str) else None,
                        prev_run_at=prev_run_at if isinstance(prev_run_at, str) else None,
                    )
                except Exception:
                    pass
                raise

            with self._pool_lock:
                self._dispatched_count += 1
            dispatched.append(sid)

        return {
            "tick": tick_num,
            "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rss_mb": round(rss_mb, 3),
            "max_rss_mb": self.max_rss_mb,
            "rss_exceeded": False,
            "evaluated": len(schedules),
            "dispatched": dispatched,
        }

    def run_tick(
        self,
        now_utc: Optional[datetime] = None,
        *,
        executor: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Evaluate all schedules once at ``now_utc`` and dispatch any due entries."""
        now = _normalize_utc(now_utc)
        if executor is not None:
            return self._dispatch_on_pool(executor, now)

        local_pool = _BoundedDaemonExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="chimera-sched",
        )
        try:
            return self._dispatch_on_pool(local_pool, now)
        finally:
            local_pool.shutdown(wait=True)

    def run(
        self,
        *,
        once: bool = False,
        max_ticks: Optional[int] = None,
        on_started: Optional[Callable[["DaemonRunner"], None]] = None,
    ) -> dict[str, Any]:
        """Run the daemon polling loop until ``once``, ``max_ticks``, or stop signal."""
        if max_ticks is not None and (isinstance(max_ticks, bool) or max_ticks < 1):
            raise ValueError(f"max_ticks must be >= 1, got {max_ticks!r}")

        self._stop_event.clear()
        self._signal_stopped = False
        with self._teardown_lock:
            self._teardown_done = False

        installed_handlers: dict[int, Any] = {}
        is_main = threading.current_thread() is threading.main_thread()

        def _on_signal(_signum: int, _frame: Any) -> None:
            self._signal_stopped = True
            self._stop_event.set()

        if is_main:
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    installed_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _on_signal)
                except (ValueError, OSError):
                    pass

        with _LIVE_TOKENS_LOCK:
            _LIVE_RUNNER_TOKENS.add(self._runner_token)
        try:
            self._recover_stale_running()
            if on_started is not None:
                on_started(self)
            pool = _BoundedDaemonExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="chimera-sched",
            )
            try:
                while not self._stop_event.is_set():
                    tick_report = self.run_tick(executor=pool)
                    if self.on_tick is not None:
                        self.on_tick(tick_report)
                    if once:
                        break
                    if max_ticks is not None and self._ticks_run >= max_ticks:
                        break
                    if self._stop_event.wait(timeout=self.poll_interval):
                        break
            finally:
                pool.shutdown_interruptible(
                    stop_event=self._stop_event,
                    on_stop=self._abort_active_clients,
                    cancel_timeout=1.5,
                )
                with self._teardown_lock:
                    self._teardown_done = True
                    if self._stop_event.is_set():
                        self._recover_interrupted_running()
        finally:
            with _LIVE_TOKENS_LOCK:
                _LIVE_RUNNER_TOKENS.discard(self._runner_token)
            if is_main:
                for sig, prev in installed_handlers.items():
                    try:
                        signal.signal(sig, prev)
                    except (ValueError, OSError):
                        pass

        with self._pool_lock:
            return {
                "ok": True,
                "schedules_file": str(self.registry.path),
                "ticks": self._ticks_run,
                "dispatched": self._dispatched_count,
                "completed": self._completed_count,
                "failed": self._failed_count,
                "skipped_rss_ticks": self._skipped_rss_ticks,
                "last_rss_mb": round(self._last_rss_mb, 3),
                "max_rss_mb": self.max_rss_mb,
                "max_workers": self.max_workers,
                "stopped_by_signal": self._signal_stopped,
            }
