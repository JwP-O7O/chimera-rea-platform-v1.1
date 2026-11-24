"""Pure-stdlib Standalone Mobile Web UI & HTTP/SSE Server for Chimera (M12-B)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import random
import signal
import socket
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any, Optional, TypeVar, Union
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

from chimera.agent_loop import AutonomousAgentLoop
from chimera.agent_tools_ext import ArtifactStore
from chimera.capability_router import VALID_ROUTE_MODES
from chimera.gates import QualityGateController, get_current_rss_mb
from chimera.llm_client import (
    DEFAULT_PROVIDER_BASE_URLS,
    DEFAULT_PROVIDER_MODELS,
    LLMProviderConfig,
    LLMProviderError,
    LiveLLMClient,
    SUPPORTED_PROVIDERS,
    _validate_base_url,
    detect_available_providers,
)
from chimera.runtime import ChimeraHarness
from chimera.types import (
    EVIDENCE_ID_RE,
    TERMUX_DEFAULT_MAX_RSS_MB,
    TERMUX_MAX_WORKERS,
    utc_now_iso,
)

__all__ = [
    "ChimeraWebServer",
    "ChimeraWebSession",
    "MOBILE_SPA_HTML",
    "SSEEventHub",
]

_T = TypeVar("_T")
_VALID_STEP_STATUSES = frozenset({"pending", "in_progress", "done", "skipped", "failed"})
_MAX_REQUEST_BODY_BYTES = 1024 * 1024
_MAX_SSE_SUBSCRIBERS = 32
_MAX_EVENT_HISTORY = 500
_MAX_CHAT_TURNS_LOG = 200
_DEFAULT_MAX_CONNECTIONS = 64
_DEFAULT_REQUEST_TIMEOUT = 10.0
_DEFAULT_SSE_TIMEOUT = 15.0

_STATE_DIR_LOCKS_GUARD = threading.Lock()
_STATE_DIR_LOCKS: dict[Path, threading.RLock] = {}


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
    max_attempts: int = 10,
    base_delay: float = 0.02,
    max_delay: float = 0.35,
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
                0.0, 0.03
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


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, scratch_path = tempfile.mkstemp(prefix=".web_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.replace(scratch_path, path)
    except Exception:
        try:
            os.unlink(scratch_path)
        except OSError:
            pass
        raise


MOBILE_SPA_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Chimera Mobile Console</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--accent:#2f81f7;--ok:#3fb950;--warn:#d29922;--err:#f85149}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg);font-size:15px;line-height:1.45}
header{position:sticky;top:0;z-index:10;background:var(--card);border-bottom:1px solid var(--border);padding:10px 14px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
header h1{margin:0;font-size:16px;font-weight:700}
.badge{font-size:12px;padding:3px 8px;border-radius:999px;background:#1f2937;border:1px solid var(--border);color:var(--muted)}
.badge.ok{color:var(--ok);border-color:rgba(63,185,80,.45)}
.badge.err{color:var(--err);border-color:rgba(248,81,73,.45)}
nav{display:flex;gap:6px;padding:8px 12px;background:var(--bg);border-bottom:1px solid var(--border);overflow-x:auto}
nav button{background:var(--card);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:7px 12px;font-size:13px;cursor:pointer;white-space:nowrap}
nav button.active{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
main{max-width:960px;margin:0 auto;padding:12px;display:grid;gap:12px}
section.panel{display:none;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px}
section.panel.active{display:block}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
.col{display:flex;flex-direction:column;gap:6px;flex:1 1 180px}
label{font-size:12px;color:var(--muted)}
input,select,textarea{width:100%;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:9px 10px;font-size:14px;font-family:inherit}
textarea{min-height:74px;resize:vertical}
button.primary{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:9px 14px;font-weight:600;font-size:14px;cursor:pointer}
button.secondary{background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:8px 12px;font-size:13px;cursor:pointer}
button:disabled{opacity:.55;cursor:not-allowed}
.feed{max-height:360px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;margin-bottom:10px}
.msg{padding:9px 11px;border-radius:8px;border:1px solid var(--border);background:var(--bg);white-space:pre-wrap;word-break:break-word;font-size:14px}
.msg.user{border-left:3px solid var(--accent)}
.msg.assistant{border-left:3px solid var(--ok)}
.msg.error{border-left:3px solid var(--err);color:#ffb4ae}
.item{padding:8px 10px;border:1px solid var(--border);border-radius:8px;background:var(--bg);margin-bottom:6px;font-size:13px}
.item .meta{font-size:11px;color:var(--muted);margin-bottom:3px}
.status-pill{display:inline-block;padding:2px 7px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid var(--border);text-transform:uppercase}
.status-pending{color:var(--muted)}
.status-in_progress{color:var(--warn);border-color:rgba(210,153,34,.5)}
.status-done{color:var(--ok);border-color:rgba(63,185,80,.5)}
.status-skipped{color:#a5d6ff}
.status-failed{color:var(--err);border-color:rgba(248,81,73,.5)}
pre.viewer{background:#090c10;border:1px solid var(--border);border-radius:8px;padding:10px;overflow-x:auto;font-size:12px;max-height:280px;white-space:pre-wrap;word-break:break-word}
</style>
</head>
<body>
<header>
  <h1>Chimera Mobile Console</h1>
  <div class="row" style="margin:0">
    <span id="healthBadge" class="badge">Connecting...</span>
    <span id="sseBadge" class="badge">SSE: init</span>
  </div>
</header>
<nav id="tabs">
  <button type="button" data-tab="chat" class="active">Chat</button>
  <button type="button" data-tab="steps">Live Steps</button>
  <button type="button" data-tab="checklist">Checklist</button>
  <button type="button" data-tab="artifacts">Artifacts &amp; Evidence</button>
  <button type="button" data-tab="provider">Provider</button>
</nav>
<main>
  <section id="panel-chat" class="panel active">
    <div id="chatFeed" class="feed"></div>
    <div class="col">
      <label for="chatPrompt">Prompt</label>
      <textarea id="chatPrompt" placeholder="Ask Chimera to inspect, analyze, or schedule a task..."></textarea>
    </div>
    <div class="row" style="margin-top:8px">
      <button id="sendBtn" type="button" class="primary">Send</button>
      <button id="refreshChatBtn" type="button" class="secondary">Refresh History</button>
    </div>
  </section>

  <section id="panel-steps" class="panel">
    <div class="row">
      <strong style="flex:1">Real-Time Router &amp; Tool Steps</strong>
      <button id="refreshEventsBtn" type="button" class="secondary">Reload</button>
    </div>
    <div id="eventsFeed" class="feed"></div>
  </section>

  <section id="panel-checklist" class="panel">
    <div class="row">
      <strong style="flex:1">Task Checklist</strong>
      <button id="refreshChecklistBtn" type="button" class="secondary">Refresh</button>
    </div>
    <div id="checklistBox"></div>
  </section>

  <section id="panel-artifacts" class="panel">
    <div class="row">
      <strong style="flex:1">Artifacts &amp; Evidence</strong>
      <button id="refreshVaultBtn" type="button" class="secondary">Refresh</button>
    </div>
    <div class="row">
      <div class="col">
        <label>Artifacts</label>
        <div id="artifactsList"></div>
      </div>
      <div class="col">
        <label>Evidence Bundles</label>
        <div id="evidenceList"></div>
      </div>
    </div>
    <label>Inspector</label>
    <pre id="vaultViewer" class="viewer">Select an artifact or evidence item to inspect.</pre>
  </section>

  <section id="panel-provider" class="panel">
    <div class="row">
      <div class="col">
        <label for="providerSelect">Provider</label>
        <select id="providerSelect"></select>
      </div>
      <div class="col">
        <label for="routeModeSelect">Route Mode</label>
        <select id="routeModeSelect">
          <option value="heuristic">heuristic</option>
          <option value="ai">ai</option>
          <option value="off">off</option>
        </select>
      </div>
    </div>
    <div class="row">
      <div class="col">
        <label for="modelInput">Model</label>
        <input id="modelInput" type="text" placeholder="Model identifier">
      </div>
      <div class="col">
        <label for="baseUrlInput">Base URL (optional)</label>
        <input id="baseUrlInput" type="text" placeholder="https://... or http://127.0.0.1:...">
      </div>
    </div>
    <div class="row">
      <button id="applyProviderBtn" type="button" class="primary">Apply Provider Settings</button>
      <span id="providerStatus" class="badge"></span>
    </div>
  </section>
</main>
<script>
(function(){
  const $ = (id) => document.getElementById(id);
  const tabs = document.querySelectorAll('#tabs button');
  tabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      tabs.forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('section.panel').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      $('panel-' + btn.dataset.tab).classList.add('active');
    });
  });

  function el(tag, cls, text){
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  async function apiJson(url, opts){
    const res = await fetch(url, opts || {});
    const data = await res.json();
    return {status: res.status, data: data};
  }

  async function refreshHealth(){
    try {
      const r = await apiJson('/api/health');
      const d = r.data || {};
      const badge = $('healthBadge');
      badge.textContent = (d.ok ? 'OK' : 'WARN') + ' | ' + (d.provider || '') + ' | ' + (d.rss_mb || 0) + 'MB';
      badge.className = 'badge ' + (d.ok ? 'ok' : 'err');
    } catch (e) {
      $('healthBadge').textContent = 'Offline';
      $('healthBadge').className = 'badge err';
    }
  }

  function appendChatMsg(role, text){
    const feed = $('chatFeed');
    const div = el('div', 'msg ' + role);
    div.textContent = role.toUpperCase() + ': ' + text;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
  }

  async function refreshChatHistory(){
    const r = await apiJson('/api/chat/history');
    const feed = $('chatFeed');
    feed.textContent = '';
    ((r.data && r.data.messages) || []).forEach((m) => {
      appendChatMsg(m.role || 'assistant', m.content || '');
    });
  }

  function appendEventItem(ev){
    const feed = $('eventsFeed');
    const box = el('div', 'item');
    const meta = el('div', 'meta', '#' + (ev.id || '-') + ' ' + (ev.type || 'event') + ' @ ' + (ev.timestamp || ''));
    const body = el('div', '', JSON.stringify(ev));
    box.appendChild(meta);
    box.appendChild(body);
    feed.appendChild(box);
    feed.scrollTop = feed.scrollHeight;
  }

  async function refreshEventsHistory(){
    const r = await apiJson('/api/events/history');
    const feed = $('eventsFeed');
    feed.textContent = '';
    ((r.data && r.data.events) || []).forEach(appendEventItem);
  }

  function renderChecklist(steps){
    const box = $('checklistBox');
    box.textContent = '';
    if (!steps || !steps.length){
      box.appendChild(el('div', 'item', 'No checklist steps recorded yet.'));
      return;
    }
    steps.forEach((s) => {
      const row = el('div', 'item');
      const pill = el('span', 'status-pill status-' + (s.status || 'pending'), s.status || 'pending');
      const title = el('span', '', ' ' + (s.title || ''));
      row.appendChild(pill);
      row.appendChild(title);
      box.appendChild(row);
    });
  }

  async function refreshChecklist(){
    const r = await apiJson('/api/checklist');
    renderChecklist((r.data && r.data.steps) || []);
  }

  async function refreshVault(){
    const [arts, evs] = await Promise.all([apiJson('/api/artifacts'), apiJson('/api/evidence')]);
    const aBox = $('artifactsList');
    aBox.textContent = '';
    ((arts.data && arts.data.artifacts) || []).forEach((a) => {
      const btn = el('button', 'secondary', a.name + ' (' + a.bytes + ' B)');
      btn.type = 'button';
      btn.style.display = 'block';
      btn.style.width = '100%';
      btn.style.marginBottom = '6px';
      btn.addEventListener('click', async () => {
        const d = await apiJson('/api/artifacts/' + encodeURIComponent(a.name));
        $('vaultViewer').textContent = JSON.stringify(d.data, null, 2);
      });
      aBox.appendChild(btn);
    });
    const eBox = $('evidenceList');
    eBox.textContent = '';
    ((evs.data && evs.data.evidence) || []).forEach((ev) => {
      const btn = el('button', 'secondary', (ev.operation || 'ev') + ': ' + String(ev.evidence_id || '').slice(0, 18) + '...');
      btn.type = 'button';
      btn.style.display = 'block';
      btn.style.width = '100%';
      btn.style.marginBottom = '6px';
      btn.addEventListener('click', async () => {
        const d = await apiJson('/api/evidence/' + encodeURIComponent(ev.evidence_id));
        $('vaultViewer').textContent = JSON.stringify(d.data, null, 2);
      });
      eBox.appendChild(btn);
    });
  }

  async function refreshProviders(){
    const r = await apiJson('/api/providers');
    const d = r.data || {};
    const sel = $('providerSelect');
    sel.textContent = '';
    (d.supported_providers || []).forEach((p) => {
      const opt = el('option', '', p);
      opt.value = p;
      if (p === d.active_provider) opt.selected = true;
      sel.appendChild(opt);
    });
    $('routeModeSelect').value = d.route_mode || 'heuristic';
    $('modelInput').value = d.active_model || '';
    $('baseUrlInput').value = d.active_base_url || '';
    $('providerStatus').textContent = (d.active_provider || '') + ' / ' + (d.active_model || '');
  }

  $('sendBtn').addEventListener('click', async () => {
    const promptEl = $('chatPrompt');
    const text = promptEl.value.trim();
    if (!text) return;
    $('sendBtn').disabled = true;
    appendChatMsg('user', text);
    promptEl.value = '';
    try {
      const r = await apiJson('/api/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({prompt: text})
      });
      const d = r.data || {};
      if (d.ok) {
        appendChatMsg('assistant', d.answer || '');
      } else {
        appendChatMsg('error', d.error || ('HTTP ' + r.status));
      }
      await Promise.all([refreshChecklist(), refreshVault(), refreshHealth()]);
    } catch (e) {
      appendChatMsg('error', String(e));
    } finally {
      $('sendBtn').disabled = false;
    }
  });

  $('applyProviderBtn').addEventListener('click', async () => {
    const payload = {
      provider: $('providerSelect').value,
      route_mode: $('routeModeSelect').value
    };
    const m = $('modelInput').value.trim();
    const b = $('baseUrlInput').value.trim();
    if (m) payload.model = m;
    if (b) payload.base_url = b;
    const r = await apiJson('/api/provider', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const d = r.data || {};
    if (r.status === 200 && d.ok) {
      $('providerStatus').textContent = 'Updated: ' + d.active_provider + ' / ' + d.active_model;
      await refreshHealth();
    } else {
      $('providerStatus').textContent = 'Error: ' + (d.error || r.status);
    }
  });

  $('refreshChatBtn').addEventListener('click', refreshChatHistory);
  $('refreshEventsBtn').addEventListener('click', refreshEventsHistory);
  $('refreshChecklistBtn').addEventListener('click', refreshChecklist);
  $('refreshVaultBtn').addEventListener('click', refreshVault);

  function startSSE(){
    if (typeof EventSource === 'undefined') return;
    const es = new EventSource('/api/events');
    es.onopen = () => {
      $('sseBadge').textContent = 'SSE: live';
      $('sseBadge').className = 'badge ok';
    };
    es.onerror = () => {
      $('sseBadge').textContent = 'SSE: reconnecting';
      $('sseBadge').className = 'badge err';
    };
    const evTypes = [
      'capabilities_selected','turn_start','tool_call','tool_result',
      'steps_updated','capabilities_hot_mounted','promise_intercepted',
      'final_answer','chat_error','provider_changed'
    ];
    evTypes.forEach((t) => {
      es.addEventListener(t, (msg) => {
        try {
          const parsed = JSON.parse(msg.data);
          appendEventItem(parsed);
          if (t === 'steps_updated' && parsed.steps) renderChecklist(parsed.steps);
          if (t === 'provider_changed') refreshProviders();
        } catch (e) {}
      });
    });
  }

  refreshHealth();
  refreshProviders();
  refreshChatHistory();
  refreshEventsHistory();
  refreshChecklist();
  refreshVault();
  startSSE();
})();
</script>
</body>
</html>
"""


class _BoundedDaemonExecutor:
    """Bounded daemon-thread worker pool that never blocks interpreter exit."""

    def __init__(self, *, max_workers: int, thread_name_prefix: str = "chimera-web") -> None:
        self._max_workers = max(1, int(max_workers))
        self._prefix = thread_name_prefix
        self._lock = threading.Lock()
        self._queue: queue.Queue[Optional[tuple[Future[Any], Callable[..., Any], tuple[Any, ...], dict[str, Any]]]] = queue.Queue()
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
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    item[0].cancel()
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
                    rem = max(0.0, deadline - time.monotonic())
                    t.join(timeout=rem)


class SSEEventHub:
    """Thread-safe ring-buffered Server-Sent Events broadcaster."""

    def __init__(self, *, maxlen: int = _MAX_EVENT_HISTORY) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._closed = False
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max(1, min(1000, maxlen)))
        self._subscribers: dict[queue.Queue[Optional[dict[str, Any]]], None] = {}

    @staticmethod
    def format_sse_frame(event_dict: Mapping[str, Any]) -> bytes:
        seq = event_dict.get("id", "")
        ev_type = str(event_dict.get("type") or "message")
        data_json = json.dumps(
            dict(event_dict),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        return f"id: {seq}\nevent: {ev_type}\ndata: {data_json}\n\n".encode("utf-8")

    def publish(self, event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            ev = dict(payload)
            ev["id"] = self._seq
            ev["type"] = str(event_type or ev.get("type") or "event")
            ev.setdefault("timestamp", utc_now_iso())
            self._buffer.append(ev)
            subs = list(self._subscribers)

        for q in subs:
            try:
                q.put_nowait(ev)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass
        return dict(ev)

    def snapshot(self, *, since_id: Optional[int] = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._buffer)
        if since_id is None:
            return [dict(item) for item in items]
        return [dict(item) for item in items if int(item.get("id", 0)) > since_id]

    def subscribe(
        self,
        *,
        since_id: Optional[int] = None,
    ) -> tuple[queue.Queue[Optional[dict[str, Any]]], list[dict[str, Any]]]:
        sub_q: queue.Queue[Optional[dict[str, Any]]] = queue.Queue(maxsize=256)
        with self._lock:
            if self._closed:
                sub_q.put_nowait(None)
                return sub_q, []
            if len(self._subscribers) >= _MAX_SSE_SUBSCRIBERS:
                oldest = next(iter(self._subscribers))
                self._subscribers.pop(oldest, None)
                try:
                    oldest.put_nowait(None)
                except queue.Full:
                    try:
                        oldest.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        oldest.put_nowait(None)
                    except queue.Full:
                        pass
            self._subscribers[sub_q] = None
            if since_id is not None:
                replay = [
                    dict(item)
                    for item in self._buffer
                    if int(item.get("id", 0)) > since_id
                ]
            else:
                replay = []
        return sub_q, replay

    def unsubscribe(self, sub_q: queue.Queue[Optional[dict[str, Any]]]) -> None:
        with self._lock:
            self._subscribers.pop(sub_q, None)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            subs = list(self._subscribers)
            self._subscribers.clear()
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass


class ChimeraWebSession:
    """Long-lived thread-safe web session managing ChimeraHarness and AutonomousAgentLoop."""

    def __init__(
        self,
        state_dir: Union[str, os.PathLike[str]],
        managed_dir: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        workspace: Optional[Union[str, os.PathLike[str]]] = None,
        provider: str = "auto",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        route_mode: str = "heuristic",
        max_turns: int = 10,
        llm_timeout: float = 60.0,
        max_tokens: int = 2048,
        use_native_tools: bool = True,
        max_workers: int = TERMUX_MAX_WORKERS,
        max_rss_mb: float = float(TERMUX_DEFAULT_MAX_RSS_MB),
    ) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1 or max_workers > TERMUX_MAX_WORKERS:
            raise ValueError(
                f"max_workers must be in 1..{TERMUX_MAX_WORKERS} (Termux cap), got {max_workers!r}"
            )
        if (
            isinstance(max_rss_mb, bool)
            or not isinstance(max_rss_mb, (int, float))
            or not math.isfinite(float(max_rss_mb))
            or float(max_rss_mb) <= 0.0
            or float(max_rss_mb) > float(TERMUX_DEFAULT_MAX_RSS_MB)
        ):
            raise ValueError(
                f"max_rss_mb must be in (0, {TERMUX_DEFAULT_MAX_RSS_MB}] (Termux cap), got {max_rss_mb!r}"
            )
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1 or max_turns > 30:
            raise ValueError(f"max_turns must be in 1..30, got {max_turns!r}")

        norm_route = str(route_mode or "heuristic").strip().lower()
        if norm_route not in VALID_ROUTE_MODES:
            raise ValueError(f"Invalid route_mode {route_mode!r}; expected one of {VALID_ROUTE_MODES}")

        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir = (
            Path(managed_dir).resolve()
            if managed_dir is not None
            else (self.state_dir / "managed").resolve()
        )
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = (
            Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
        )
        self.max_workers = int(max_workers)
        self.max_rss_mb = float(max_rss_mb)
        self.max_rss_int = max(1, min(TERMUX_DEFAULT_MAX_RSS_MB, math.ceil(self.max_rss_mb)))
        self.default_max_turns = int(max_turns)
        self.llm_timeout = float(llm_timeout)
        self.max_tokens = int(max_tokens)
        self.use_native_tools = bool(use_native_tools)

        ok_cfg, reasons = QualityGateController(
            max_workers=self.max_workers,
            max_rss_mb=self.max_rss_int,
            is_termux=True,
        ).validate_termux_deployment_config()
        if not ok_cfg:
            raise ValueError("; ".join(reasons))

        live_rss = get_current_rss_mb()
        if live_rss > self.max_rss_mb:
            raise ValueError(
                f"Live process RSS ({live_rss:.2f} MB) exceeds max_rss_mb budget ({self.max_rss_mb} MB)"
            )

        self.sse_hub = SSEEventHub(maxlen=_MAX_EVENT_HISTORY)
        self._chat_lock = threading.Lock()
        self._meta_lock = threading.RLock()
        self._state_lock = _get_state_dir_lock(self.state_dir)
        self._cancel_event = threading.Event()
        self._closed = False
        self._turns: deque[dict[str, Any]] = deque(maxlen=_MAX_CHAT_TURNS_LOG)
        self._checklist_path = self.state_dir / "checklist.json"

        self.llm_client = LiveLLMClient(
            LLMProviderConfig(
                provider=(provider or "auto").strip().lower(),
                model=model,
                base_url=base_url,
                timeout_sec=self.llm_timeout,
                max_tokens=self.max_tokens,
            ),
            cancel_event=self._cancel_event,
        )
        self.harness = _run_sqlite_with_retry(
            lambda: ChimeraHarness(
                self.state_dir,
                self.managed_dir,
                max_rss_mb=self.max_rss_int,
                max_workers=self.max_workers,
                llm_client=self.llm_client,
            ),
            state_lock=self._state_lock,
        )
        try:
            self._wrap_harness_sqlite(self.harness, self._state_lock)
            self.loop = AutonomousAgentLoop(
                self.harness,
                self.llm_client,
                workspace=self.workspace,
                max_turns=self.default_max_turns,
                use_native_tools=self.use_native_tools,
                on_event=self._on_loop_event,
                auto_route=norm_route,
            )
            self.artifacts: ArtifactStore = self.loop.artifacts
            self._load_persisted_checklist()
            self._executor = _BoundedDaemonExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="chimera-web",
            )
        except Exception:
            with self._state_lock:
                self.harness.close()
            raise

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

    def _load_persisted_checklist(self) -> None:
        if not self._checklist_path.is_file():
            return
        try:
            raw = json.loads(self._checklist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        steps_raw = raw.get("steps") if isinstance(raw, Mapping) else raw
        if not isinstance(steps_raw, list):
            return
        cleaned: list[dict[str, str]] = []
        for item in steps_raw[:12]:
            if not isinstance(item, Mapping):
                continue
            title = str(item.get("title") or "").strip()
            status = str(item.get("status") or "pending").strip().lower()
            if title and status in _VALID_STEP_STATUSES:
                cleaned.append({"title": title, "status": status})
        if cleaned:
            self.loop.current_steps = cleaned

    def _persist_checklist(self, steps: list[dict[str, str]]) -> None:
        with self._meta_lock:
            _atomic_write_json(
                self._checklist_path,
                {"steps": [dict(s) for s in steps], "updated_at": utc_now_iso()},
            )

    def _on_loop_event(self, event: dict[str, Any]) -> None:
        ev_type = str(event.get("type") or "event")
        if ev_type == "steps_updated" and isinstance(event.get("steps"), list):
            cleaned: list[dict[str, str]] = []
            for item in event["steps"]:
                if isinstance(item, Mapping):
                    cleaned.append(
                        {
                            "title": str(item.get("title") or ""),
                            "status": str(item.get("status") or "pending"),
                        }
                    )
            try:
                self._persist_checklist(cleaned)
            except OSError:
                pass
        self.sse_hub.publish(ev_type, event)

    def get_health_payload(self, *, host: str, port: int) -> tuple[int, dict[str, Any]]:
        live_rss = get_current_rss_mb()
        exceeded = live_rss > self.max_rss_mb
        with self._meta_lock:
            provider = self.llm_client.provider
            model = self.llm_client.model
            route_mode = self.loop.auto_route
        payload: dict[str, Any] = {
            "ok": not exceeded,
            "host": host,
            "port": port,
            "rss_mb": round(live_rss, 3),
            "max_rss_mb": self.max_rss_mb,
            "rss_exceeded": exceeded,
            "max_workers": self.max_workers,
            "provider": provider,
            "model": model,
            "route_mode": route_mode,
        }
        if exceeded:
            payload["error"] = (
                f"Live process RSS ({live_rss:.2f} MB) exceeds max_rss_mb budget ({self.max_rss_mb} MB)"
            )
            return 503, payload
        return 200, payload

    def get_providers_payload(self) -> dict[str, Any]:
        det = detect_available_providers()
        with self._meta_lock:
            active_provider = self.llm_client.provider
            active_model = self.llm_client.model
            active_base_url = self.llm_client.base_url
            route_mode = self.loop.auto_route
        return {
            "ok": True,
            "selected_provider": det.get("selected_provider"),
            "active_provider": active_provider,
            "active_model": active_model,
            "active_base_url": active_base_url,
            "route_mode": route_mode,
            "supported_providers": list(SUPPORTED_PROVIDERS),
            "default_models": dict(DEFAULT_PROVIDER_MODELS),
            "ready_providers": list(det.get("ready_providers", [])),
            "providers": det.get("providers", {}),
        }

    def switch_provider(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, Mapping) or not payload:
            raise ValueError("Provider update body must be a non-empty JSON object")

        has_field = any(k in payload for k in ("provider", "model", "base_url", "route_mode"))
        if not has_field:
            raise ValueError(
                "Specify at least one of 'provider', 'model', 'base_url', or 'route_mode'"
            )

        req_provider: Optional[str] = None
        if "provider" in payload:
            raw_p = payload["provider"]
            if not isinstance(raw_p, str) or not raw_p.strip():
                raise ValueError("provider must be a non-empty string")
            req_provider = raw_p.strip().lower()
            if req_provider not in SUPPORTED_PROVIDERS:
                raise ValueError(
                    f"Unsupported provider {raw_p!r}; expected one of {SUPPORTED_PROVIDERS}"
                )

        req_route_mode: Optional[str] = None
        if "route_mode" in payload:
            raw_rm = payload["route_mode"]
            if not isinstance(raw_rm, str) or not raw_rm.strip():
                raise ValueError("route_mode must be a non-empty string")
            req_route_mode = raw_rm.strip().lower()
            if req_route_mode not in VALID_ROUTE_MODES:
                raise ValueError(
                    f"Invalid route_mode {raw_rm!r}; expected one of {VALID_ROUTE_MODES}"
                )

        req_model: Optional[str] = None
        if "model" in payload:
            raw_m = payload["model"]
            if not isinstance(raw_m, str) or not raw_m.strip():
                raise ValueError("model must be a non-empty string")
            req_model = raw_m.strip()

        req_base_url: Optional[str] = None
        if "base_url" in payload:
            raw_b = payload["base_url"]
            if not isinstance(raw_b, str) or not raw_b.strip():
                raise ValueError("base_url must be a non-empty URL string")
            req_base_url = _validate_base_url(raw_b)

        with self._chat_lock:
            with self._meta_lock:
                cur_provider = self.llm_client.provider
                cur_model = self.llm_client.model
                cur_base_url = self.llm_client.base_url
                cur_route_mode = self.loop.auto_route

                target_provider = req_provider if req_provider is not None else cur_provider
                provider_changed = target_provider != cur_provider

                if req_model is not None:
                    target_model: Optional[str] = req_model
                elif target_provider == "auto":
                    target_model = None
                elif provider_changed:
                    target_model = DEFAULT_PROVIDER_MODELS.get(target_provider)
                else:
                    target_model = cur_model

                if req_base_url is not None:
                    target_base_url: Optional[str] = req_base_url
                elif target_provider == "auto":
                    target_base_url = None
                elif provider_changed:
                    target_base_url = DEFAULT_PROVIDER_BASE_URLS.get(target_provider)
                else:
                    target_base_url = cur_base_url

                target_route_mode = (
                    req_route_mode if req_route_mode is not None else cur_route_mode
                )

                new_client = LiveLLMClient(
                    LLMProviderConfig(
                        provider=target_provider,
                        model=target_model,
                        base_url=target_base_url,
                        timeout_sec=self.llm_timeout,
                        max_tokens=self.max_tokens,
                    ),
                    cancel_event=self._cancel_event,
                )

                self.llm_client = new_client
                self.harness.llm_client = new_client
                self.loop.llm_client = new_client
                self.loop.router.llm_client = new_client
                self.loop.auto_route = target_route_mode

        self.sse_hub.publish(
            "provider_changed",
            {
                "provider": new_client.provider,
                "model": new_client.model,
                "base_url": new_client.base_url,
                "route_mode": target_route_mode,
            },
        )
        return self.get_providers_payload()

    def run_chat(
        self,
        prompt: str,
        *,
        max_turns: Optional[int] = None,
    ) -> tuple[int, dict[str, Any]]:
        if not isinstance(prompt, str) or not prompt.strip():
            return 400, {"ok": False, "error": "prompt must be a non-empty string"}
        if max_turns is not None:
            if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1 or max_turns > 30:
                return 400, {"ok": False, "error": "max_turns must be an integer in 1..30"}

        live_rss = get_current_rss_mb()
        if live_rss > self.max_rss_mb:
            err_msg = (
                f"Live process RSS ({live_rss:.2f} MB) exceeds max_rss_mb budget ({self.max_rss_mb} MB)"
            )
            self.sse_hub.publish(
                "chat_error",
                {
                    "error": err_msg,
                    "rss_mb": round(live_rss, 3),
                    "max_rss_mb": self.max_rss_mb,
                },
            )
            return 503, {
                "ok": False,
                "error": err_msg,
                "rss_mb": round(live_rss, 3),
                "max_rss_mb": self.max_rss_mb,
            }

        turn_id = f"turn_{uuid.uuid4().hex[:12]}"
        if self._closed or self._cancel_event.is_set():
            return 503, {"ok": False, "turn_id": turn_id, "error": "Server is shutting down"}
        with self._chat_lock:
            if self._closed or self._cancel_event.is_set():
                return 503, {"ok": False, "turn_id": turn_id, "error": "Server is shutting down"}
            live_rss_locked = get_current_rss_mb()
            if live_rss_locked > self.max_rss_mb:
                err_msg = (
                    f"Live process RSS ({live_rss_locked:.2f} MB) exceeds max_rss_mb budget ({self.max_rss_mb} MB)"
                )
                self.sse_hub.publish(
                    "chat_error",
                    {
                        "turn_id": turn_id,
                        "error": err_msg,
                        "rss_mb": round(live_rss_locked, 3),
                        "max_rss_mb": self.max_rss_mb,
                    },
                )
                return 503, {
                    "ok": False,
                    "turn_id": turn_id,
                    "error": err_msg,
                    "rss_mb": round(live_rss_locked, 3),
                    "max_rss_mb": self.max_rss_mb,
                }

            prev_msg_len = len(self.loop.messages)
            prev_max_turns = self.loop.max_turns
            if max_turns is not None:
                self.loop.max_turns = max_turns

            try:
                future = self._executor.submit(self.loop.run_turn, prompt)
                res = future.result()
            except Exception as exc:
                del self.loop.messages[prev_msg_len:]
                err_text = str(exc) or type(exc).__name__
                if isinstance(exc, LLMProviderError):
                    status_code = 401 if exc.status_code == 401 else 502
                elif isinstance(exc, ValueError) or type(exc).__name__ == "GateRejectedError":
                    status_code = 400
                else:
                    status_code = 500
                with self._meta_lock:
                    cur_provider = self.llm_client.provider
                    cur_model = self.llm_client.model
                self.sse_hub.publish(
                    "chat_error",
                    {
                        "turn_id": turn_id,
                        "error": err_text,
                        "provider": cur_provider,
                        "model": cur_model,
                    },
                )
                return status_code, {
                    "ok": False,
                    "turn_id": turn_id,
                    "error": err_text,
                    "provider": cur_provider,
                    "model": cur_model,
                }
            finally:
                self.loop.max_turns = prev_max_turns

            with self._meta_lock:
                cur_provider = self.llm_client.provider
                cur_model = self.llm_client.model
                cur_route_mode = self.loop.auto_route
                turn_summary = {
                    "turn_id": turn_id,
                    "prompt": prompt,
                    "answer": str(res.get("output") or ""),
                    "status": str(res.get("status") or "completed"),
                    "stop_reason": str(res.get("stop_reason") or "completed"),
                    "turns_used": int(res.get("turns_used") or 0),
                    "tool_calls_count": int(res.get("tool_calls_count") or 0),
                    "evidence_ids": list(res.get("evidence_ids") or []),
                    "provider": cur_provider,
                    "model": cur_model,
                    "route_mode": cur_route_mode,
                    "timestamp": utc_now_iso(),
                }
                self._turns.append(turn_summary)

            if self.loop.current_steps:
                try:
                    self._persist_checklist(list(self.loop.current_steps))
                except OSError:
                    pass

            return 200, {
                "ok": True,
                "turn_id": turn_id,
                "answer": str(res.get("output") or ""),
                "output": str(res.get("output") or ""),
                "status": str(res.get("status") or "completed"),
                "stop_reason": str(res.get("stop_reason") or "completed"),
                "turns_used": int(res.get("turns_used") or 0),
                "tool_calls_count": int(res.get("tool_calls_count") or 0),
                "routing": res.get("routing"),
                "checklist": [dict(s) for s in self.loop.current_steps],
                "evidence_ids": list(res.get("evidence_ids") or []),
                "tool_history": [dict(t) for t in self.loop.tool_history],
                "provider": cur_provider,
                "model": cur_model,
                "route_mode": cur_route_mode,
                "audit_chain_valid": res.get("audit_chain_valid"),
                "audit_event_count": res.get("audit_event_count"),
            }

    def get_chat_history(self) -> dict[str, Any]:
        messages = [dict(m) for m in list(self.loop.messages)]
        with self._meta_lock:
            turns = [dict(t) for t in self._turns]
        return {
            "ok": True,
            "messages": messages,
            "turns": turns,
        }

    def get_checklist(self) -> dict[str, Any]:
        steps = [dict(s) for s in list(self.loop.current_steps)]
        return {"ok": True, "steps": steps}

    def list_artifacts(self) -> dict[str, Any]:
        return self.artifacts.list_artifacts()

    def read_artifact(self, name: str) -> dict[str, Any]:
        return self.artifacts.read(name)

    def list_evidence(self, limit: int = 200) -> dict[str, Any]:
        recs = self.harness.evidence_store.list_evidence(limit=limit)
        return {
            "ok": True,
            "count": len(recs),
            "evidence": [r.to_dict() for r in recs],
        }

    def get_evidence(self, evidence_id: str) -> Optional[dict[str, Any]]:
        if not isinstance(evidence_id, str) or not EVIDENCE_ID_RE.match(evidence_id):
            raise ValueError(f"Invalid evidence_id: {evidence_id!r}")
        rec = self.harness.evidence_store.get_evidence(evidence_id)
        return rec.to_dict() if rec is not None else None

    def cancel_active(self) -> None:
        """Immediately signal cancellation and abort any active LLM HTTP request."""
        self._cancel_event.set()
        with self._meta_lock:
            client = self.llm_client
        try:
            client.cancel()
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.cancel_active()
        self.sse_hub.close()
        self._executor.shutdown(wait=True, cancel_futures=True, timeout=1.5)
        with self._state_lock:
            try:
                self.loop.close()
            finally:
                self.harness.close()


class _ChimeraHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler_class: type[BaseHTTPRequestHandler],
        *,
        session: ChimeraWebSession,
        stop_event: threading.Event,
        max_connections: int = _DEFAULT_MAX_CONNECTIONS,
        request_timeout: float = _DEFAULT_REQUEST_TIMEOUT,
        sse_timeout: float = _DEFAULT_SSE_TIMEOUT,
    ) -> None:
        self.chimera_session = session
        self.stop_event = stop_event
        self.max_connections = int(max_connections)
        self.request_timeout = float(request_timeout)
        self.sse_timeout = float(sse_timeout)
        self._conn_semaphore = threading.BoundedSemaphore(self.max_connections)
        self._active_lock = threading.Lock()
        self._active_requests: dict[int, tuple[socket.socket, threading.Thread]] = {}
        super().__init__(server_address, request_handler_class)

    def _reject_excess_connection(self, request: socket.socket) -> None:
        body = b'{"ok":false,"error":"Too many active connections"}'
        resp = (
            b"HTTP/1.1 503 Service Unavailable\r\n"
            b"Content-Type: application/json; charset=utf-8\r\n"
            + f"Content-Length: {len(body)}\r\n".encode("ascii")
            + b"Cache-Control: no-store\r\n"
            + b"Connection: close\r\n\r\n"
            + body
        )
        try:
            request.settimeout(0.05)
            request.sendall(resp)
        except OSError:
            pass
        finally:
            self.shutdown_request(request)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_semaphore.acquire(blocking=False):
            self._reject_excess_connection(request)
            return
        req_id = id(request)
        t = threading.Thread(
            target=self.process_request_thread,
            args=(request, client_address),
            name="chimera-http-worker",
            daemon=True,
        )
        with self._active_lock:
            self._active_requests[req_id] = (request, t)
        try:
            t.start()
        except BaseException:
            with self._active_lock:
                self._active_requests.pop(req_id, None)
            self._conn_semaphore.release()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        req_id = id(request)
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            with self._active_lock:
                self._active_requests.pop(req_id, None)
            try:
                self.shutdown_request(request)
            finally:
                self._conn_semaphore.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        _exc_type, exc, _tb = sys.exc_info()
        if isinstance(
            exc,
            (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError),
        ):
            return
        if isinstance(exc, OSError) and self.stop_event.is_set():
            return
        super().handle_error(request, client_address)

    def server_close(self) -> None:
        super().server_close()
        with self._active_lock:
            active = list(self._active_requests.values())
        for sock, _thread in active:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        deadline = time.monotonic() + 2.0
        for _sock, thread in active:
            if thread is threading.current_thread():
                continue
            rem = max(0.0, deadline - time.monotonic())
            thread.join(timeout=rem)


def _is_raw_traversal_suffix(raw_suffix: str) -> bool:
    if not raw_suffix:
        return True
    low = raw_suffix.lower()
    if (
        ".." in raw_suffix
        or "/" in raw_suffix
        or "\\" in raw_suffix
        or "\x00" in raw_suffix
        or "%2f" in low
        or "%5c" in low
        or "%2e" in low
        or "%00" in low
    ):
        return True
    decoded = unquote(raw_suffix)
    if (
        not decoded.strip()
        or ".." in decoded
        or "/" in decoded
        or "\\" in decoded
        or "\x00" in decoded
    ):
        return True
    return False


class _ChimeraRequestHandler(BaseHTTPRequestHandler):
    server: _ChimeraHTTPServer  # type: ignore[assignment]

    def setup(self) -> None:
        self.timeout = self.server.request_timeout
        super().setup()

    def finish(self) -> None:
        wfile = getattr(self, "wfile", None)
        rfile = getattr(self, "rfile", None)
        if wfile is not None and not getattr(wfile, "closed", True):
            try:
                wfile.flush()
            except OSError:
                pass
            try:
                wfile.close()
            except OSError:
                pass
        if rfile is not None and not getattr(rfile, "closed", True):
            try:
                rfile.close()
            except OSError:
                pass

    def log_message(self, format: str, *args: Any) -> None:
        return

    def send_error(
        self,
        code: int,
        message: Optional[str] = None,
        explain: Optional[str] = None,
    ) -> None:
        msg = message or HTTPStatus(code).phrase if code in HTTPStatus._value2member_map_ else str(code)
        self._send_json(code, {"ok": False, "error": msg}, send_body=(self.command != "HEAD"))

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
        send_body: bool = True,
    ) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if send_body and body:
            self.wfile.write(body)
        self.wfile.flush()

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
        send_body: bool = True,
    ) -> None:
        raw = json.dumps(
            payload, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            raw,
            extra_headers=extra_headers,
            send_body=send_body,
        )

    def _send_method_not_allowed(
        self,
        path: str,
        allowed: tuple[str, ...],
        *,
        send_body: bool = True,
    ) -> None:
        self._send_json(
            405,
            {"ok": False, "error": f"Method {self.command} not allowed for {path}"},
            extra_headers={"Allow": ", ".join(allowed)},
            send_body=send_body,
        )

    def _read_json_body(self) -> tuple[Optional[Any], Optional[tuple[int, str]]]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return None, (400, "Missing Content-Length header")
        try:
            length = int(raw_len.strip())
        except ValueError:
            return None, (400, "Invalid Content-Length header")
        if length < 0:
            return None, (400, "Invalid negative Content-Length")
        if length > _MAX_REQUEST_BODY_BYTES:
            return None, (413, "Request body exceeds 1 MiB limit")
        try:
            raw_bytes = self.rfile.read(length)
        except TimeoutError:
            return None, (408, "Request body read timed out")
        except OSError:
            return None, (400, "Failed to read request body")
        if len(raw_bytes) < length:
            return None, (400, "Truncated request body")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return None, (400, "Request body must be valid UTF-8")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, (400, f"Malformed JSON body: {exc.msg}")
        return parsed, None

    @staticmethod
    def _known_allowed_methods(raw_path: str) -> Optional[tuple[str, ...]]:
        if raw_path in (
            "/",
            "/api/health",
            "/api/providers",
            "/api/chat/history",
            "/api/events",
            "/api/events/history",
            "/api/checklist",
            "/api/artifacts",
            "/api/evidence",
        ):
            return ("GET", "HEAD")
        if raw_path in ("/api/provider", "/api/chat"):
            return ("POST",)
        if raw_path.startswith("/api/artifacts/") or raw_path.startswith("/api/evidence/"):
            return ("GET", "HEAD")
        return None

    def _safe_send_500(self, exc: BaseException, *, send_body: bool = True) -> None:
        try:
            self._send_json(
                500,
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                send_body=send_body,
            )
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            TimeoutError,
            OSError,
        ):
            self.close_connection = True

    def _handle_non_get(self, method: str) -> None:
        raw_path = urlsplit(self.path).path
        if method == "POST" and raw_path == "/api/provider":
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(err[0], {"ok": False, "error": err[1]})
                return
            try:
                updated = self.server.chimera_session.switch_provider(body)
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            self._send_json(200, updated)
            return

        if method == "POST" and raw_path == "/api/chat":
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(err[0], {"ok": False, "error": err[1]})
                return
            if not isinstance(body, Mapping):
                self._send_json(400, {"ok": False, "error": "JSON body must be an object"})
                return
            prompt = body.get("prompt")
            max_turns = body.get("max_turns")
            status, payload = self.server.chimera_session.run_chat(
                prompt, max_turns=max_turns
            )
            self._send_json(status, payload)
            return

        allowed = self._known_allowed_methods(raw_path)
        if allowed is not None:
            self._send_method_not_allowed(raw_path, allowed)
            return
        self._send_json(404, {"ok": False, "error": f"Not found: {raw_path}"})

    def _dispatch_non_get(self, method: str) -> None:
        try:
            self._handle_non_get(method)
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            TimeoutError,
        ):
            self.close_connection = True
            return
        except OSError as exc:
            if self.server.stop_event.is_set():
                self.close_connection = True
                return
            self._safe_send_500(exc)
        except Exception as exc:
            self._safe_send_500(exc)

    def do_POST(self) -> None:
        self._dispatch_non_get("POST")

    def do_PUT(self) -> None:
        self._dispatch_non_get("PUT")

    def do_DELETE(self) -> None:
        self._dispatch_non_get("DELETE")

    def do_PATCH(self) -> None:
        self._dispatch_non_get("PATCH")

    def _dispatch_get_or_head(self, *, head_only: bool) -> None:
        send_body = not head_only
        try:
            parsed = urlsplit(self.path)
            raw_path = parsed.path
            query = parse_qs(parsed.query)
            session = self.server.chimera_session

            if raw_path == "/":
                self._send_bytes(
                    200,
                    "text/html; charset=utf-8",
                    MOBILE_SPA_HTML.encode("utf-8"),
                    send_body=send_body,
                )
                return

            if raw_path == "/api/health":
                host = str(self.server.server_address[0])
                port = int(self.server.server_address[1])
                status, payload = session.get_health_payload(host=host, port=port)
                self._send_json(status, payload, send_body=send_body)
                return

            if raw_path == "/api/providers":
                self._send_json(200, session.get_providers_payload(), send_body=send_body)
                return

            if raw_path == "/api/chat/history":
                self._send_json(200, session.get_chat_history(), send_body=send_body)
                return

            if raw_path == "/api/events":
                if head_only:
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.flush()
                    return
                self._handle_sse(query)
                return

            if raw_path == "/api/events/history":
                events = session.sse_hub.snapshot()
                self._send_json(
                    200,
                    {"ok": True, "count": len(events), "events": events},
                    send_body=send_body,
                )
                return

            if raw_path == "/api/checklist":
                self._send_json(200, session.get_checklist(), send_body=send_body)
                return

            if raw_path == "/api/artifacts":
                self._send_json(200, session.list_artifacts(), send_body=send_body)
                return

            if raw_path.startswith("/api/artifacts/"):
                raw_suffix = raw_path[len("/api/artifacts/"):]
                if _is_raw_traversal_suffix(raw_suffix):
                    self._send_json(
                        400,
                        {"ok": False, "error": "Invalid artifact path"},
                        send_body=send_body,
                    )
                    return
                name = unquote(raw_suffix)
                try:
                    art = session.read_artifact(name)
                except ValueError as exc:
                    self._send_json(
                        400,
                        {"ok": False, "error": str(exc)},
                        send_body=send_body,
                    )
                    return
                except FileNotFoundError as exc:
                    self._send_json(
                        404,
                        {"ok": False, "error": str(exc)},
                        send_body=send_body,
                    )
                    return
                self._send_json(200, art, send_body=send_body)
                return

            if raw_path == "/api/evidence":
                self._send_json(200, session.list_evidence(), send_body=send_body)
                return

            if raw_path.startswith("/api/evidence/"):
                raw_suffix = raw_path[len("/api/evidence/"):]
                if _is_raw_traversal_suffix(raw_suffix):
                    self._send_json(
                        400,
                        {"ok": False, "error": "Invalid evidence_id"},
                        send_body=send_body,
                    )
                    return
                ev_id = unquote(raw_suffix)
                if not EVIDENCE_ID_RE.match(ev_id):
                    self._send_json(
                        404,
                        {"ok": False, "error": f"Evidence not found: {ev_id}"},
                        send_body=send_body,
                    )
                    return
                rec = session.get_evidence(ev_id)
                if rec is None:
                    self._send_json(
                        404,
                        {"ok": False, "error": f"Evidence not found: {ev_id}"},
                        send_body=send_body,
                    )
                    return
                self._send_json(200, {"ok": True, "evidence": rec}, send_body=send_body)
                return

            allowed = self._known_allowed_methods(raw_path)
            if allowed is not None:
                self._send_method_not_allowed(raw_path, allowed, send_body=send_body)
                return
            self._send_json(
                404,
                {"ok": False, "error": f"Not found: {raw_path}"},
                send_body=send_body,
            )
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            TimeoutError,
        ):
            self.close_connection = True
            return
        except OSError as exc:
            if self.server.stop_event.is_set():
                self.close_connection = True
                return
            self._safe_send_500(exc, send_body=send_body)
        except Exception as exc:
            self._safe_send_500(exc, send_body=send_body)

    def do_HEAD(self) -> None:
        self._dispatch_get_or_head(head_only=True)

    def do_GET(self) -> None:
        self._dispatch_get_or_head(head_only=False)

    def _handle_sse(self, query: Mapping[str, list[str]]) -> None:
        session = self.server.chimera_session
        hub = session.sse_hub
        once_vals = query.get("once", [])
        once = bool(once_vals and once_vals[0].strip().lower() in ("1", "true", "yes"))

        since_id: Optional[int] = None
        raw_since = self.headers.get("Last-Event-ID") or (
            query.get("since", [None])[0]
        )
        if raw_since is not None:
            try:
                since_id = int(str(raw_since).strip())
            except ValueError:
                since_id = None

        self.close_connection = True

        if once:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            snap = hub.snapshot(since_id=since_id)
            if not snap:
                self.wfile.write(b": empty\n\n")
            else:
                for ev in snap:
                    self.wfile.write(hub.format_sse_frame(ev))
            self.wfile.flush()
            return

        sub_q, replay = hub.subscribe(since_id=since_id)
        try:
            try:
                self.connection.settimeout(self.server.sse_timeout)
            except OSError:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            self.wfile.write(b": connected\n\n")
            for ev in replay:
                self.wfile.write(hub.format_sse_frame(ev))
            self.wfile.flush()

            while not self.server.stop_event.is_set():
                try:
                    item = sub_q.get(timeout=1.0)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if item is None:
                    break
                self.wfile.write(hub.format_sse_frame(item))
                self.wfile.flush()
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            TimeoutError,
            OSError,
        ):
            return
        finally:
            hub.unsubscribe(sub_q)


class ChimeraWebServer:
    """Lifecycle wrapper for Chimera's pure-stdlib HTTP/SSE Mobile Web UI server."""

    def __init__(
        self,
        state_dir: Union[str, os.PathLike[str]],
        managed_dir: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        workspace: Optional[Union[str, os.PathLike[str]]] = None,
        provider: str = "auto",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        route_mode: str = "heuristic",
        max_turns: int = 10,
        llm_timeout: float = 60.0,
        max_tokens: int = 2048,
        use_native_tools: bool = True,
        max_workers: int = TERMUX_MAX_WORKERS,
        max_rss_mb: float = float(TERMUX_DEFAULT_MAX_RSS_MB),
        max_connections: int = _DEFAULT_MAX_CONNECTIONS,
        request_timeout: float = _DEFAULT_REQUEST_TIMEOUT,
        sse_timeout: float = _DEFAULT_SSE_TIMEOUT,
    ) -> None:
        clean_host = str(host or "").strip()
        if not clean_host:
            raise ValueError("host must be non-empty")
        if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
            raise ValueError(f"port must be in 0..65535, got {port!r}")
        if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections < 1:
            raise ValueError(f"max_connections must be >= 1, got {max_connections!r}")
        if (
            isinstance(request_timeout, bool)
            or not isinstance(request_timeout, (int, float))
            or not math.isfinite(float(request_timeout))
            or float(request_timeout) <= 0.0
        ):
            raise ValueError(f"request_timeout must be > 0, got {request_timeout!r}")
        if (
            isinstance(sse_timeout, bool)
            or not isinstance(sse_timeout, (int, float))
            or not math.isfinite(float(sse_timeout))
            or float(sse_timeout) <= 0.0
        ):
            raise ValueError(f"sse_timeout must be > 0, got {sse_timeout!r}")

        self.stop_event = threading.Event()
        self.session = ChimeraWebSession(
            state_dir,
            managed_dir,
            workspace=workspace,
            provider=provider,
            model=model,
            base_url=base_url,
            route_mode=route_mode,
            max_turns=max_turns,
            llm_timeout=llm_timeout,
            max_tokens=max_tokens,
            use_native_tools=use_native_tools,
            max_workers=max_workers,
            max_rss_mb=max_rss_mb,
        )
        try:
            self.httpd = _ChimeraHTTPServer(
                (clean_host, port),
                _ChimeraRequestHandler,
                session=self.session,
                stop_event=self.stop_event,
                max_connections=max_connections,
                request_timeout=float(request_timeout),
                sse_timeout=float(sse_timeout),
            )
        except Exception:
            self.session.close()
            raise

        self.host: str = str(self.httpd.server_address[0])
        self.port: int = int(self.httpd.server_address[1])
        self.base_url: str = f"http://{self.host}:{self.port}"
        self._thread: Optional[threading.Thread] = None
        self._closed = False

    @property
    def provider(self) -> str:
        return self.session.llm_client.provider

    @property
    def model(self) -> str:
        return self.session.llm_client.model

    @property
    def route_mode(self) -> str:
        return self.session.loop.auto_route

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="chimera-httpd",
            daemon=True,
        )
        self._thread.start()

    def serve_forever(
        self,
        *,
        on_started: Optional[Callable[["ChimeraWebServer"], None]] = None,
    ) -> dict[str, Any]:
        prev_sigint: Any = None
        prev_sigterm: Any = None
        installed = False
        if threading.current_thread() is threading.main_thread():
            def _handle_sig(signum: int, frame: Any) -> None:
                self.stop_event.set()

            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)
            installed = True

        self.start()
        try:
            try:
                if on_started is not None:
                    on_started(self)
                while not self.stop_event.is_set():
                    self.stop_event.wait(timeout=0.25)
            finally:
                self.close()
        finally:
            if installed:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)

        return {
            "ok": True,
            "host": self.host,
            "port": self.port,
            "url": f"{self.base_url}/",
            "provider": self.provider,
            "model": self.model,
            "route_mode": self.route_mode,
            "max_workers": self.session.max_workers,
            "max_rss_mb": self.session.max_rss_mb,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        self.session.cancel_active()
        self.session.sse_hub.close()
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        try:
            self.httpd.server_close()
        finally:
            self.session.close()

    def __enter__(self) -> "ChimeraWebServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
