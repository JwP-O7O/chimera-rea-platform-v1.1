"""Pure-stdlib Standalone Mobile Web UI & HTTP/SSE Server for Chimera (M12-B)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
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
from chimera.gates import (
    QualityGateController,
    get_current_rss_mb,
    is_termux_environment,
)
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
_STATIC_ASSETS_DIR: Path = (Path(__file__).resolve().parent / "assets").resolve()
_STATIC_ASSET_MIME_TYPES: dict[str, str] = {
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}

_STATE_DIR_LOCKS_GUARD = threading.Lock()
_STATE_DIR_LOCKS: dict[Path, threading.RLock] = {}


def _is_loopback_bind_host(host: str) -> bool:
    clean = (host or "").strip().strip("[]").lower()
    if not clean:
        return False
    if clean in ("localhost", "ip6-localhost"):
        return True
    if "%" in clean:
        clean = clean.split("%", 1)[0]
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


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


MOBILE_SPA_HTML: str = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#000000">
<title>Chimera v2 · GrokBot Console</title>
<style>
@font-face{font-family:'XVF';font-style:normal;font-weight:400;font-display:swap;src:url('assets/fonts/xvf_regular.ttf') format('truetype')}
@font-face{font-family:'XVF';font-style:normal;font-weight:500;font-display:swap;src:url('assets/fonts/xvf_medium.ttf') format('truetype')}
@font-face{font-family:'XVF';font-style:normal;font-weight:600;font-display:swap;src:url('assets/fonts/xvf_semibold.ttf') format('truetype')}
@font-face{font-family:'XVF';font-style:normal;font-weight:700;font-display:swap;src:url('assets/fonts/xvf_bold.ttf') format('truetype')}
@font-face{font-family:'XVF';font-style:italic;font-weight:400;font-display:swap;src:url('assets/fonts/xvf_italic.ttf') format('truetype')}
@font-face{font-family:'XVF';font-style:italic;font-weight:600;font-display:swap;src:url('assets/fonts/xvf_semibold_italic.ttf') format('truetype')}
@font-face{font-family:'XVF Mono';font-style:normal;font-weight:400;font-display:swap;src:url('assets/fonts/xvf_mono_regular.ttf') format('truetype')}
@font-face{font-family:'XVF Mono';font-style:normal;font-weight:600;font-display:swap;src:url('assets/fonts/xvf_mono_semibold.ttf') format('truetype')}
:root,body[data-theme="oled"]{
  --bg:#000000;--fg:#ffffff;--card:#141414;--card2:#1F1F1F;--border:#fcfcfc14;--muted:#EBEBF599;
  --accent:var(--sand-link-text);--accent2:var(--sand-bubble-user-blue);--ok:#5cc984;--warn:rgb(var(--sand-awaiting-text-rgb));--err:var(--sand-red-text);--radius:16px;
  --radius-xs:8px;--radius-sm:10px;--radius-md:12px;--radius-lg:16px;--radius-xl:20px;--radius-xxl:30px;--radius-full:9999px;
  --sand-radius-xs:8px;--sand-radius-sm:10px;--sand-radius-md:12px;--sand-radius-lg:16px;--sand-radius-xl:20px;--sand-radius-xxl:30px;--sand-radius-full:9999px;
  --sand-font-body:"XVF",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --sand-font-mono:"XVF Mono",ui-monospace,Menlo,Consolas,monospace;
  --sand-type-large-title-size:40px;--sand-type-large-title-lh:1.15;--sand-type-large-title-weight:600;
  --sand-type-hero-title-size:27px;--sand-type-hero-title-lh:1.2;--sand-type-hero-title-weight:500;
  --sand-type-title-size:22px;--sand-type-title-lh:1.25;--sand-type-title-weight:600;
  --sand-type-title2-size:18px;--sand-type-title2-lh:1.25;--sand-type-title2-weight:600;
  --sand-type-headline-size:19px;--sand-type-headline-lh:1.25;--sand-type-headline-weight:600;
  --sand-type-nav-title-size:17px;--sand-type-nav-title-lh:22px;--sand-type-nav-title-weight:500;
  --sand-type-card-title-size:17px;--sand-type-card-title-lh:22px;--sand-type-card-title-weight:500;
  --sand-type-body-size:17px;--sand-type-body-lh:22px;--sand-type-body-weight:400;
  --sand-type-secondary-size:15px;--sand-type-secondary-lh:19px;--sand-type-secondary-weight:400;
  --sand-type-caption-size:14px;--sand-type-caption-lh:18px;--sand-type-caption-weight:400;
  --sand-type-tag-size:13px;--sand-type-tag-lh:16px;--sand-type-tag-weight:600;
  --sand-type-footnote-size:12px;--sand-type-footnote-lh:16px;--sand-type-footnote-weight:400;
  --sand-hairline:1px;--sand-content-gutter:16px;--sand-page-gutter:32px;
  --sand-hero-col-max:420px;--sand-hero-orbit-max:600px;--sand-message-col-max:640px;
  --sand-toolbar-h:44px;--sand-toolbar-h-sm:40px;--sand-toolbar-h-lg:48px;--sand-toolbar-h-xl:56px;
  --sand-header-edge-inset:18px;--sand-header-chrome-gap:8px;--sand-composer-margin:30px;
  --sand-list-avatar:48px;--sand-cover-avatar:96px;--sand-peer-avatar:24px;--sand-unread-dot:10px;
  --sand-bubble-radius:20px;--sand-bubble-tucked-radius:8px;--sand-bubble-pad-inline:14px;--sand-bubble-pad-block:9px;
  --sand-bubble-opposite-gutter:44px;--sand-bubble-max-w:90%;--sand-quote-max-w:80%;
  --sand-soft-shadow:0 4px 22px rgba(0,0,0,0.035);
  --sand-composer-max-h:240px;--sand-composer-input-lh:22px;--sand-composer-pad-y:10px;--sand-composer-pad-x:16px;
  --sand-composer-control-d:28px;--sand-composer-control-d-lg:32px;--sand-composer-footprint:36px;--sand-composer-footprint-lg:40px;
  --sand-composer-gap-resting:24px;--sand-composer-gap-open:8px;
  --sand-bg-editor:#141414;--sand-bg-grouped:#141414;--sand-bg-card:#f7eaea0e;--sand-bg-card-opaque:#202020;--sand-bg-elevated:#1F1F1F;
  --sand-bg-secondary:#7676803D;--sand-tag-fill:#7676802E;--sand-press-fill:#7676802E;--sand-hover-fill:#7676803D;--sand-selected-fill:#78788052;--sand-ghost-fill-shown:#7676802E;
  --sand-stroke:#54545899;--sand-divider:#fcfcfc14;--sand-stroke-soft:#fcfcfc0D;
  --sand-text-primary:#FFFFFF;--sand-text-secondary:#EBEBF599;--sand-text-tertiary:#EBEBF54D;--sand-text-quaternary:#EBEBF529;
  --sand-red:#e5484d;--sand-red-text:#ff9592;--sand-danger-subtle:#ff173f2d;
  --sand-green:#3FA266;--sand-green-text:#3FA266;--sand-green-subtle:rgba(63,162,102,0.12);
  --sand-blue-text:#80befe;--sand-link-text:#459ffe;--sand-badge:#1d9bf0;--sand-blue-stroke:#1084fe65;
  --sand-on-solid:#FFFFFF;--sand-media-scrim:#00000073;--sand-purple:#9386F2;--sand-purple-fill:#9159fe;
  --sand-awaiting:#b77400;--sand-warning:#ff9800;--sand-awaiting-emphasis:#9b6200;--sand-awaiting-subtle:rgba(183,116,0,0.22);
  --sand-shadow:#000000;--sand-document-paper:#FFFFFF;
  --sand-system-bg:#000000;--sand-chrome-rgb:30, 30, 30;--sand-chrome:#1E1E1E;
  --sand-grouped-card-rgb:44, 44, 46;--sand-grouped-card:#2C2C2E;--sand-disclosure:#828288;
  --sand-glass-fill:#2C2C2E;--sand-glass-stroke:#FCFCFC26;--sand-glass-stroke-shown:#FCFCFC7A;
  --sand-awaiting-text-rgb:219, 148, 30;--sand-scrim:#00000047;
  --sand-bubble-user:#5c5c5c;--sand-bubble-user-blue:#006ceb;--sand-outline-stroke:#fcfcfc1F;--sand-text-shimmer-base:#FFFFFF66;
  --sand-blue:#116dd2;--sand-blue-subtle:rgba(17,109,210,0.24)
}
body[data-theme="charcoal"],body[data-theme="dark"]{
  --bg:#141414;--fg:#ffffff;--card:#1F1F1F;--card2:#202020;--border:#fcfcfc14;--muted:#EBEBF599;
  --sand-bg-editor:#141414;--sand-bg-elevated:#1F1F1F;--sand-bg-card-opaque:#202020
}
body[data-theme="light"]{
  --bg:#fcfcfc;--fg:#000000;--card:#FFFFFF;--card2:#F2F2F2;--border:#14141414;--muted:#3C3C4399;
  --accent:var(--sand-link-text);--accent2:var(--sand-bubble-user-blue);--ok:var(--sand-green-text);--warn:rgb(var(--sand-awaiting-text-rgb));--err:#b81e24;
  --sand-bg-editor:#FCFCFC;--sand-bg-grouped:#FCFCFC;--sand-bg-card:#1010000b;--sand-bg-card-opaque:#F2F2F2;--sand-bg-elevated:#FFFFFF;
  --sand-bg-secondary:#7676801F;--sand-tag-fill:#74748014;--sand-press-fill:#74748014;--sand-hover-fill:#7676801F;--sand-selected-fill:#78788029;--sand-ghost-fill-shown:#74748014;
  --sand-stroke:#3C3C434A;--sand-divider:#14141414;--sand-stroke-soft:#1414140D;
  --sand-text-primary:#000000;--sand-text-secondary:#3C3C4399;--sand-text-tertiary:#3C3C434D;--sand-text-quaternary:#3C3C432E;
  --sand-red:#e5484d;--sand-red-text:#ce2c31;--sand-danger-subtle:#f3000d14;
  --sand-green:#3FA266;--sand-green-text:#007041;--sand-green-subtle:rgba(0,112,65,0.12);
  --sand-blue-text:#084382;--sand-link-text:#0c64c1;--sand-badge:#1d9bf0;--sand-blue-stroke:#1084fe2b;
  --sand-on-solid:#FFFFFF;--sand-media-scrim:#00000073;--sand-purple:#7565CC;--sand-purple-fill:#9159fe;
  --sand-awaiting:#b77400;--sand-warning:#ff9800;--sand-awaiting-emphasis:#9b6200;--sand-awaiting-subtle:rgba(183,116,0,0.14);
  --sand-shadow:#000000;--sand-document-paper:#FFFFFF;
  --sand-system-bg:#FFFFFF;--sand-chrome-rgb:247, 247, 247;--sand-chrome:#F7F7F7;
  --sand-grouped-card-rgb:255, 255, 255;--sand-grouped-card:#FFFFFF;--sand-disclosure:#A7A7AA;
  --sand-glass-fill:#FFFFFF;--sand-glass-stroke:#14141416;--sand-glass-stroke-shown:#14141459;
  --sand-awaiting-text-rgb:136, 90, 7;--sand-scrim:#00000030;
  --sand-bubble-user:#0b0b0b;--sand-bubble-user-blue:#006ceb;--sand-outline-stroke:#1414141F;--sand-text-shimmer-base:#00000066;
  --sand-blue:#1783f9;--sand-blue-subtle:rgba(23,131,249,0.10)
}
body[data-hue="gray"]{--user-bubble-bg:#5a5a5a}
body[data-hue="blue"]{--user-bubble-bg:#0c64c1}
body[data-hue="red"]{--user-bubble-bg:#c21d2e}
body[data-hue="orange"]{--user-bubble-bg:#c24e00}
body[data-hue="yellow"]{--user-bubble-bg:#c27400;--user-bubble-fg:#000000}
body[data-hue="green"]{--user-bubble-bg:#009957;--user-bubble-fg:#000000}
body[data-hue="cyan"]{--user-bubble-bg:#008f7e;--user-bubble-fg:#000000}
body[data-hue="purple"]{--user-bubble-bg:#6e44c1}
body[data-hue="magenta"]{--user-bubble-bg:#c22476}
body[data-hue="brown"]{--user-bubble-bg:#734f2e}
body[data-tint="bot"][data-hue="gray"]{--asst-bubble-bg:#181818}
body[data-tint="bot"][data-hue="blue"]{--asst-bubble-bg:#001728}
body[data-tint="bot"][data-hue="red"]{--asst-bubble-bg:#240007}
body[data-tint="bot"][data-hue="orange"]{--asst-bubble-bg:#210600}
body[data-tint="bot"][data-hue="yellow"]{--asst-bubble-bg:#1e1400}
body[data-tint="bot"][data-hue="green"]{--asst-bubble-bg:#001b08}
body[data-tint="bot"][data-hue="cyan"]{--asst-bubble-bg:#001b1f}
body[data-tint="bot"][data-hue="purple"]{--asst-bubble-bg:#251f41}
body[data-tint="bot"][data-hue="magenta"]{--asst-bubble-bg:#220018}
body[data-tint="bot"][data-hue="brown"]{--asst-bubble-bg:#201203}
body[data-theme="light"][data-tint="bot"][data-hue="gray"]{--asst-bubble-bg:#f4f4f4}
body[data-theme="light"][data-tint="bot"][data-hue="blue"]{--asst-bubble-bg:#ebf6fe}
body[data-theme="light"][data-tint="bot"][data-hue="red"]{--asst-bubble-bg:#fff0f2}
body[data-theme="light"][data-tint="bot"][data-hue="orange"]{--asst-bubble-bg:#fff1ea}
body[data-theme="light"][data-tint="bot"][data-hue="yellow"]{--asst-bubble-bg:#fff6e5}
body[data-theme="light"][data-tint="bot"][data-hue="green"]{--asst-bubble-bg:#e6feef}
body[data-theme="light"][data-tint="bot"][data-hue="cyan"]{--asst-bubble-bg:#e2fbfd}
body[data-theme="light"][data-tint="bot"][data-hue="purple"]{--asst-bubble-bg:#f4f3fe}
body[data-theme="light"][data-tint="bot"][data-hue="magenta"]{--asst-bubble-bg:#fff1f7}
body[data-theme="light"][data-tint="bot"][data-hue="brown"]{--asst-bubble-bg:#fbf2ec}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{height:100%}
body{margin:0;font-family:var(--sand-font-body);background:var(--bg);color:var(--sand-text-primary);font-size:16px;line-height:1.45;display:flex;flex-direction:column;height:100vh;height:100dvh;overflow:hidden}
code,pre,.msg code.inline,.codeblock pre,pre.viewer{font-family:var(--sand-font-mono)}
header{flex:0 0 auto;min-height:44px;background:rgba(var(--sand-chrome-rgb),0.92);-webkit-backdrop-filter:blur(18px);backdrop-filter:blur(18px);border-bottom:1px solid var(--sand-divider);padding:6px 18px 8px;padding-top:calc(6px + env(safe-area-inset-top));display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;position:sticky;top:0;z-index:10}
.agent-title-pill{display:inline-flex;align-items:center;gap:8px;min-width:0;flex-shrink:1}
.title-avatar-wrap{position:relative;width:24px;height:24px;border-radius:9999px;background:#252525;flex-shrink:0;display:inline-flex;align-items:center;justify-content:center}
.title-presence-dot{position:absolute;right:-1px;bottom:-1px;width:10px;height:10px;border-radius:9999px;background:var(--sand-awaiting);border:1.5px solid var(--sand-chrome);transition:background .2s}
.title-presence-dot.live{background:var(--sand-green)}
.title-presence-dot.busy{background:var(--sand-awaiting);animation:pulse 1.2s ease-in-out infinite}
.title-presence-dot.err{background:var(--sand-red)}
.nav-title{margin:0;font-size:var(--sand-type-nav-title-size);line-height:var(--sand-type-nav-title-lh);font-weight:var(--sand-type-nav-title-weight);color:var(--sand-text-primary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hdr-right{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.icon-btn{width:34px;height:34px;min-height:34px;padding:0;border-radius:9999px;border:1px solid var(--sand-stroke-soft);background:var(--sand-tag-fill);color:var(--sand-text-primary);display:inline-flex;align-items:center;justify-content:center;cursor:pointer;transition:opacity .15s}
.icon-btn:active{opacity:0.7}
.badge{font-size:12px;line-height:16px;font-weight:500;padding:3px 9px;border-radius:9999px;background:var(--sand-bg-secondary);border:1px solid var(--sand-stroke-soft);color:var(--sand-text-secondary);white-space:nowrap;max-width:44vw;overflow:hidden;text-overflow:ellipsis}
.badge.ok{color:var(--ok);background:var(--sand-green-subtle);border-color:transparent}
.badge.err{color:var(--err);background:var(--sand-danger-subtle);border-color:transparent}
.badge.accent{color:var(--sand-link-text);background:var(--sand-blue-subtle);border-color:var(--sand-blue-stroke)}
nav{flex:0 0 auto;display:flex;gap:6px;padding:6px 16px;background:rgba(var(--sand-chrome-rgb),0.92);-webkit-backdrop-filter:blur(18px);backdrop-filter:blur(18px);border-bottom:1px solid var(--sand-divider);overflow-x:auto;scrollbar-width:none}
nav::-webkit-scrollbar{display:none}
nav button{flex:0 0 auto;display:inline-flex;align-items:center;gap:6px;min-height:44px;background:var(--sand-bg-card);color:var(--sand-text-secondary);border:1px solid var(--sand-stroke-soft);border-radius:9999px;padding:8px 14px;font-size:14px;font-weight:500;cursor:pointer;white-space:nowrap;transition:background .15s,color .15s,opacity .15s}
nav button:active{opacity:0.7}
nav button svg{width:16px;height:16px;flex-shrink:0}
nav button.active{background:var(--sand-bubble-user-blue);border-color:var(--sand-bubble-user-blue);color:var(--sand-on-solid);font-weight:600}
nav .cnt{display:inline-block;min-width:20px;margin-left:2px;padding:0 6px;border-radius:9999px;background:var(--sand-tag-fill);color:inherit;font-size:11px;line-height:18px;text-align:center}
nav button.active .cnt{background:rgba(255,255,255,0.22);color:var(--sand-on-solid)}
main{flex:1 1 auto;min-height:0;width:100%;max-width:640px;margin:0 auto;padding:0;display:flex;flex-direction:column;position:relative}
section.panel{display:none;flex:1 1 auto;min-height:0;background:var(--sand-bg-editor);border:0;border-radius:0;padding:8px 16px 12px;flex-direction:column;overflow:hidden;position:relative}
section.panel.active{display:flex}
.chat-viewport{position:relative;flex:1 1 auto;min-height:0;display:flex;flex-direction:column;overflow:hidden}
.fade-top,.fade-bottom{position:absolute;left:0;right:0;pointer-events:none;z-index:5}
.fade-top{top:0;height:28px;background:linear-gradient(to bottom,var(--sand-bg-editor),transparent)}
.fade-bottom{bottom:0;height:24px;background:linear-gradient(to top,var(--sand-bg-editor),transparent)}
.scroll{flex:1 1 auto;min-height:0;overflow-y:auto;-webkit-overflow-scrolling:touch}
.chat-col{width:100%;max-width:640px;min-height:100%;display:flex;flex-direction:column;margin:0 auto;padding:12px 0 32px;position:relative}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
.col{display:flex;flex-direction:column;gap:5px;flex:1 1 200px}
.grow{flex:1;min-width:0}
label{font-size:13px;line-height:18px;font-weight:500;color:var(--sand-text-secondary)}
input,select,textarea{width:100%;min-height:44px;background:var(--sand-bg-editor);color:var(--sand-text-primary);border:1px solid var(--sand-outline-stroke);border-radius:12px;padding:10px 12px;font-size:16px;font-family:inherit}
input:focus,select:focus,textarea:focus,button:focus-visible{outline:2px solid var(--sand-link-text);outline-offset:1px}
textarea{resize:none;line-height:22px;max-height:240px}
button.primary{min-height:44px;background:var(--sand-bubble-user-blue);color:var(--sand-on-solid);border:0;border-radius:9999px;padding:10px 18px;font-weight:600;font-size:15px;cursor:pointer;transition:opacity .15s}
button.primary:active{opacity:0.75}
button.secondary{min-height:40px;background:var(--sand-tag-fill);color:var(--sand-text-primary);border:1px solid var(--sand-stroke-soft);border-radius:12px;padding:8px 14px;font-size:14px;font-weight:500;cursor:pointer;transition:opacity .15s}
button.secondary:active{opacity:0.7}
button.small{min-height:34px;padding:4px 12px;font-size:13px;border-radius:9999px}
button:disabled{opacity:.55;cursor:not-allowed}
.welcome{max-width:420px;margin:auto;padding:24px;display:flex;flex-direction:column;align-items:center;text-align:center;gap:12px;background:transparent;border:0}
.mascot-badge{width:64px;height:64px;border-radius:9999px;background:#252525;display:flex;align-items:center;justify-content:center;box-shadow:var(--sand-soft-shadow);flex-shrink:0}
.welcome-mascot{width:64px;height:64px;flex-shrink:0;display:block}
.welcome h2{margin:0;font-size:27px;line-height:1.2;font-weight:500;color:var(--sand-text-primary)}
.welcome p{margin:0;color:var(--sand-text-secondary);font-size:15px;line-height:19px}
.chips{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-top:4px}
.chip{min-height:40px;background:var(--sand-bg-card);color:var(--sand-text-primary);border:1px solid var(--sand-outline-stroke);border-radius:9999px;padding:8px 14px;font-size:13px;line-height:16px;font-weight:600;cursor:pointer;transition:opacity .15s,background .15s}
.chip:active{background:var(--sand-bubble-user-blue);border-color:var(--sand-bubble-user-blue);color:var(--sand-on-solid)}
.feed{display:flex;flex-direction:column;gap:4px;max-width:640px;width:100%;margin:0 auto;padding:4px 0 8px}
.msg{max-width:90%;padding:9px 14px;border-radius:20px;font-size:17px;line-height:22px;font-weight:400;word-break:break-word;background:var(--sand-bg-card);border:1px solid var(--sand-stroke-soft);color:var(--sand-text-primary);transition:opacity .15s}
.msg:active{opacity:0.85}
.msg.user{align-self:flex-end;margin-left:44px;background:var(--user-bubble-bg,var(--sand-bubble-user));border-color:transparent;color:var(--user-bubble-fg,var(--sand-on-solid));border-bottom-right-radius:8px;white-space:pre-wrap}
.msg.assistant{align-self:flex-start;margin-right:44px;background:var(--asst-bubble-bg,var(--sand-bg-card));border-bottom-left-radius:8px}
.msg.user.tuck-first{border-top-right-radius:20px;border-bottom-right-radius:8px}
.msg.user.tuck-middle{border-top-right-radius:8px;border-bottom-right-radius:8px}
.msg.user.tuck-last{border-top-right-radius:8px;border-bottom-right-radius:20px}
.msg.assistant.tuck-first{border-top-left-radius:20px;border-bottom-left-radius:8px}
.msg.assistant.tuck-middle{border-top-left-radius:8px;border-bottom-left-radius:8px}
.msg.assistant.tuck-last{border-top-left-radius:8px;border-bottom-left-radius:20px}
.msg.turn-break{margin-top:8px}
.msg.error{align-self:stretch;max-width:100%;background:var(--sand-danger-subtle);border-color:var(--err);color:var(--err)}
.msg .meta{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:12px;line-height:16px;color:var(--sand-text-secondary);margin-top:6px;opacity:1}
.msg.user .meta{color:var(--user-bubble-fg,var(--sand-on-solid));opacity:1}
.msg.assistant .meta{color:var(--sand-text-secondary);opacity:1}
.msg.error .meta{color:var(--err);opacity:1}
body[data-theme="light"] .msg.assistant .meta{color:#55555d}
.icon-mini-btn{min-height:26px;min-width:26px;padding:2px 8px;border-radius:9999px;background:var(--sand-tag-fill);color:var(--sand-text-secondary);border:0;display:inline-flex;align-items:center;gap:4px;font-size:12px;cursor:pointer}
.icon-mini-btn:active{opacity:0.7}
.msg p{margin:0 0 8px}
.msg p:last-child{margin-bottom:0}
.msg ul,.msg ol{margin:0 0 8px;padding-left:20px;display:flex;flex-direction:column;gap:4px}
.md-quote{display:flex;gap:8px;padding:2px 0 2px 10px;margin:4px 0 8px;border-left:2px solid var(--sand-text-tertiary);opacity:0.85}
.md-hr{border:0;height:1px;background:var(--sand-divider);opacity:0.4;margin:8px 0}
.msg code.inline{background:var(--sand-tag-fill);border:1px solid var(--sand-stroke-soft);border-radius:6px;padding:1px 5px;font-size:14px;font-family:var(--sand-font-mono)}
.codeblock{position:relative;margin:4px 0 8px}
.codeblock pre{margin:0;background:var(--sand-bg-card-opaque);color:var(--sand-text-primary);border:1px solid var(--sand-stroke-soft);border-radius:12px;padding:10px 44px 10px 12px;overflow-x:auto;font-size:13px;line-height:1.45;font-family:var(--sand-font-mono);white-space:pre}
.codeblock button{position:absolute;top:6px;right:6px;min-height:28px;min-width:28px;padding:4px 8px;border-radius:9999px;background:var(--sand-tag-fill);color:var(--sand-text-secondary);border:1px solid var(--sand-stroke-soft);display:inline-flex;align-items:center;gap:4px;font-size:11px;cursor:pointer}
.evchip{display:inline-flex;align-items:center;min-height:26px;background:var(--sand-blue-subtle);color:var(--sand-link-text);border:1px solid var(--sand-blue-stroke);border-radius:9999px;padding:1px 9px;font-size:12px;font-family:var(--sand-font-mono);cursor:pointer}
.unread-jump-pill{position:absolute;left:50%;bottom:12px;transform:translateX(-50%) scale(0.92);width:40px;height:40px;min-height:40px;padding:0;border-radius:9999px;background:var(--sand-glass-fill);border:1px solid var(--sand-glass-stroke);box-shadow:var(--sand-soft-shadow);color:var(--sand-text-primary);display:inline-flex;align-items:center;justify-content:center;opacity:0;pointer-events:none;transition:opacity .18s,transform .18s;z-index:15;cursor:pointer}
.unread-jump-pill.visible{opacity:1;pointer-events:auto;transform:translateX(-50%) scale(1)}
.unread-jump-pill:active{opacity:0.7}
.live{display:none;align-items:center;gap:12px;margin:4px 0;padding:6px 12px;border-radius:9999px;background:var(--sand-bg-card);border:1px solid var(--sand-stroke-soft);color:var(--sand-text-secondary);font-size:15px;line-height:19px}
.live.on{display:flex}
.activity-orb{width:28px;height:28px;border-radius:9999px;display:inline-flex;align-items:center;justify-content:center;background:var(--sand-awaiting-subtle);color:var(--sand-warning);flex-shrink:0;animation:pulse 1.4s ease-in-out infinite}
@keyframes pulse{50%{opacity:.4}}
.composer-shell{flex:0 0 auto;width:100%;max-width:640px;margin:6px auto 0;margin-bottom:calc(8px + env(safe-area-inset-bottom));border-radius:26px;background:var(--sand-glass-fill);border:1px solid var(--sand-glass-stroke);box-shadow:var(--sand-soft-shadow);display:flex;align-items:flex-end;gap:8px;padding:6px 8px 6px 10px;transition:border-color .15s}
.composer-shell:focus-within{border-color:var(--sand-glass-stroke-shown)}
.composer-shell textarea{flex:1;min-height:44px;max-height:240px;background:transparent;border:0;outline:0;padding:10px 4px;font-size:17px;line-height:22px;color:var(--sand-text-primary);resize:none}
.composer-shell textarea:focus{outline:none}
.composer-util{width:40px;height:40px;min-height:40px;flex:0 0 40px;padding:0;border:0;border-radius:9999px;background:var(--sand-tag-fill);color:var(--sand-text-primary);display:inline-flex;align-items:center;justify-content:center;cursor:pointer;margin-bottom:2px;transition:opacity .15s}
.composer-util:active{opacity:0.7}
#sendBtn{width:40px;height:40px;min-height:40px;flex:0 0 40px;padding:0;border:0;border-radius:9999px;background:transparent;display:inline-flex;align-items:center;justify-content:center;cursor:pointer;margin-bottom:2px}
#sendBtn .send-disc{width:32px;height:32px;border-radius:9999px;background:var(--sand-text-primary);color:var(--sand-bg-editor);display:inline-flex;align-items:center;justify-content:center;transition:opacity .15s,transform .12s}
#sendBtn.is-empty .send-disc{opacity:0.45}
#sendBtn:active .send-disc,#sendBtn:disabled .send-disc{opacity:0.7}
.card-chrome{border-radius:16px;background:var(--sand-bg-card);border:1px solid var(--sand-stroke-soft);padding:12px 14px;margin-bottom:10px}
.card-header-row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;flex-wrap:wrap}
.card-title{font-size:17px;line-height:22px;font-weight:500;color:var(--sand-text-primary);display:inline-flex;align-items:center;gap:6px}
.card-inset-group,.card-inset{background:var(--sand-bg-editor);border:1px solid var(--sand-divider);border-radius:12px;overflow:hidden;margin-top:6px}
.card-inset-group pre,.card-inset pre{margin:0;padding:10px 12px;font-size:12px;line-height:1.45;white-space:pre-wrap;word-break:break-word;color:var(--sand-text-secondary)}
.tool-group{display:flex;flex-direction:column;gap:4px}
.tools-disclosure summary{display:flex;align-items:center;gap:8px;padding:8px 4px;cursor:pointer;font-size:14px;line-height:18px;color:var(--sand-text-secondary);list-style:none;min-height:36px}
.tools-disclosure summary::-webkit-details-marker{display:none}
.item{padding:10px 14px;border:1px solid var(--sand-stroke-soft);border-radius:16px;background:var(--sand-bg-card);margin-bottom:8px;font-size:14px}
.item .meta{font-size:12px;line-height:16px;color:var(--sand-text-secondary);display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.approval-card{border-radius:16px;background:var(--sand-bg-card);border:1px solid var(--sand-stroke-soft);padding:12px 14px;margin-bottom:10px}
.approval-row{display:flex;align-items:center;gap:10px;padding:12px 14px;border-bottom:1px solid var(--sand-divider);font-size:15px;line-height:20px}
.approval-row:last-child{border-bottom:0}
.status-badge,.status-pill{display:inline-flex;align-items:center;gap:4px;padding:2px 8px;border-radius:9999px;font-size:13px;line-height:16px;font-weight:500;border:0;white-space:nowrap}
.status-pending{background:var(--sand-bg-secondary);color:#d6d6e0}
.status-in_progress{background:var(--sand-awaiting-subtle);color:rgb(var(--sand-awaiting-text-rgb))}
.status-done{background:var(--sand-green-subtle);color:var(--ok)}
.status-skipped{background:var(--sand-blue-subtle);color:var(--sand-link-text)}
.status-failed{background:var(--sand-danger-subtle);color:var(--err)}
.tag{display:inline-flex;align-items:center;gap:4px;padding:2px 8px;border-radius:9999px;font-size:12px;font-weight:600;background:var(--sand-bg-secondary);color:#d6d6e0}
.tag.router{color:#64afff;background:var(--sand-blue-subtle)}
.tag.tool{color:rgb(232,163,46);background:var(--sand-awaiting-subtle)}
.tag.ok{color:var(--ok);background:var(--sand-green-subtle)}
.tag.err{color:var(--err);background:var(--sand-danger-subtle)}
body[data-theme="light"] .status-pending,body[data-theme="light"] .tag{color:#4a4a52}
body[data-theme="light"] .status-done,body[data-theme="light"] .tag.ok{color:var(--sand-green-text)}
body[data-theme="light"] .tag.router{color:var(--sand-link-text)}
body[data-theme="light"] .tag.tool{color:rgb(var(--sand-awaiting-text-rgb))}
.filters{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.filters button{min-height:36px;background:var(--sand-bg-card);color:var(--sand-text-secondary);border:1px solid var(--sand-outline-stroke);border-radius:9999px;padding:4px 14px;font-size:13px;font-weight:600;cursor:pointer}
.filters button.active{background:var(--sand-bubble-user-blue);border-color:var(--sand-bubble-user-blue);color:var(--sand-on-solid)}
.progress{height:8px;border-radius:9999px;background:var(--sand-bg-secondary);overflow:hidden;margin-bottom:8px}
.progress div{height:100%;width:0;background:var(--sand-green);border-radius:9999px;transition:width .3s}
.inset-group{width:100%;border-radius:16px;background:rgb(var(--sand-grouped-card-rgb));border:1px solid var(--sand-stroke-soft);overflow:hidden;margin-bottom:14px}
.inset-group-pad{padding:14px 18px}
.inset-nav-row{display:flex;align-items:center;justify-content:space-between;gap:10px;width:100%;padding:12px 16px;border:0;border-bottom:1px solid var(--sand-divider);background:transparent;color:var(--sand-text-primary);text-align:left;font-size:14px;line-height:19px}
.inset-nav-row:last-child{border-bottom:0}
.vaultbtn{display:flex;align-items:center;justify-content:space-between;gap:10px;width:100%;min-height:44px;padding:12px 16px;border:0;border-bottom:1px solid var(--sand-divider);background:transparent;color:var(--sand-text-primary);text-align:left;font-size:14px;font-weight:500;cursor:pointer;border-radius:0}
.vaultbtn:last-child{border-bottom:0}
.vaultbtn:active,.inset-nav-row:active{opacity:0.7}
.bottom-sheet-scrim{display:none;position:fixed;inset:0;background:var(--sand-scrim);z-index:32}
.bottom-sheet-scrim.open{display:block}
.bottom-sheet.sheet-modal{flex:0 0 auto;background:var(--sand-bg-editor);border:1px solid var(--sand-divider);border-radius:16px 16px 12px 12px;margin-top:8px;overflow:hidden;transition:transform 420ms cubic-bezier(0.22,1,0.36,1),opacity 420ms cubic-bezier(0.22,1,0.36,1)}
.bottom-sheet.sheet-modal.expanded{position:fixed;left:50%;bottom:0;transform:translateX(-50%);width:min(704px,100vw);height:80dvh;max-height:85dvh;z-index:33;border-radius:16px 16px 0 0;box-shadow:var(--sand-soft-shadow);display:flex;flex-direction:column;margin-top:0}
.sheet-header{height:52px;padding:0 14px;display:flex;align-items:center;gap:8px;border-bottom:1px solid var(--sand-divider);flex-shrink:0}
pre.viewer{margin:0;background:var(--sand-bg-editor);color:var(--sand-text-primary);border:0;border-radius:0;padding:12px 14px;overflow:auto;font-size:12.5px;line-height:1.45;max-height:24vh;white-space:pre-wrap;word-break:break-word;font-family:var(--sand-font-mono)}
.bottom-sheet.sheet-modal.expanded pre.viewer{max-height:none;flex:1 1 auto}
.settings-stack{display:flex;flex-direction:column;gap:28px;padding:8px 0 24px}
.section-label{font-size:13px;line-height:16px;font-weight:600;color:var(--sand-text-secondary);text-transform:uppercase;letter-spacing:.4px;margin:0 0 8px 4px}
.theme-tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:12px 14px}
.theme-tile{height:80px;border-radius:16px;border:1px solid var(--sand-divider);background:transparent;color:var(--sand-text-primary);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;cursor:pointer;font-size:14px;font-weight:500;transition:opacity .15s,background .15s}
.theme-tile:active{opacity:0.7}
.theme-tile.selected{background:var(--sand-bg-secondary);border-color:var(--sand-stroke);font-weight:600}
.accent-swatches{display:flex;gap:10px;flex-wrap:wrap;align-items:center;padding:8px 14px 14px}
.accent-swatch{width:26px;height:26px;min-height:26px;border-radius:9999px;border:1px solid var(--sand-stroke-soft);padding:0;cursor:pointer;flex-shrink:0}
.accent-swatch.selected{outline:2px solid var(--sand-text-primary);outline-offset:2px}
.pills{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.empty{color:var(--sand-text-secondary);font-size:14px;padding:12px;text-align:center}
#toast{position:fixed;left:50%;bottom:calc(20px + env(safe-area-inset-bottom));transform:translateX(-50%) translateY(20px);background:var(--sand-bubble-user-blue);color:var(--sand-on-solid);border-radius:9999px;padding:10px 18px;font-size:14px;font-weight:600;opacity:0;pointer-events:none;transition:all .25s;z-index:50;max-width:90vw}
#toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
@media (min-width:700px){section.panel{padding:10px 20px 14px}}
</style>
</head>
<body data-theme="oled">
<header>
  <div class="agent-title-pill">
    <span class="title-avatar-wrap">
      <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 1024 1024" aria-hidden="true">
        <defs><radialGradient id="baby-grok-header" cx="0.6825233872501517" cy="0.28247709751216743" r="0.6880000000000001" fx="0.6825233872501517" fy="0.28247709751216743"><stop offset="0" stop-color="#ffffff"/><stop offset="0.52" stop-color="#d3d3d3"/><stop offset="1" stop-color="#8c8c8c"/></radialGradient></defs>
        <path d="M877.52 512C877.52 562.87 866.77 613.61 846.16 660.12C826.76 703.89 798.71 743.71 764.04 776.72C731.54 807.67 693.34 832.52 651.88 849.69C613.18 865.72 571.76 875.02 529.94 877.08C491.1 878.98 451.99 874.65 414.51 864.28C379.92 854.7 346.77 840.01 316.45 820.81C210.86 753.94 146.48 636.98 146.48 512C146.48 461.13 157.23 410.39 177.84 363.88C228.49 249.62 334.74 168.78 458.37 150.44C493.87 145.17 530.13 145.17 565.63 150.44C604.1 156.15 641.61 168.03 676.34 185.51C713.75 204.34 747.85 229.63 776.72 259.96C807.67 292.46 832.52 330.66 849.69 372.12C868.01 416.35 877.52 464.13 877.52 512ZM618.78 413.62C622.26 419.57 624.72 425.89 625.59 432.76C628.8 458.03 610.71 480.74 585.27 482.93C579.86 483.4 574.37 482.9 569.12 481.51C558.45 478.68 548.91 472.16 542.34 463.3C539.31 459.21 536.81 454.69 534.11 450.4C521.91 431.03 509.22 411.98 495.99 393.31C491.9 387.52 487.75 381.77 483.54 376.06C480.5 371.92 477.17 367.91 474.89 363.27C469.33 352 469.63 338.64 475.74 327.65C489.32 303.22 523.78 298.01 546.24 312.82C552.98 317.27 557.59 323.4 562.3 329.8C565.98 334.79 569.61 339.81 573.2 344.86C583.76 359.7 593.97 374.78 603.87 390.06C608.92 397.85 614.1 405.61 618.78 413.62ZM778.52 347.13C781.42 353.02 783.73 359.15 784.85 365.64C787.33 379.91 783.31 398.02 765.89 398.92C762.92 399.07 759.94 398.66 757.07 397.89C752.65 396.69 748.49 394.64 744.66 392.13C735.75 386.3 728.47 378 723.13 368.83C721.05 365.24 719.26 361.48 717.3 357.82C714.26 352.12 711.09 346.49 707.81 340.92C693.92 317.42 677.74 295.78 660 275.08C652.33 266.13 641.34 248.89 650.85 237.55C654.84 232.79 661.33 231.24 667.29 231.23C679.7 231.22 691.98 236.78 702.06 243.63C714.35 252 723.71 263.92 732.82 275.5C750.27 297.68 766.05 321.77 778.52 347.13Z" fill-rule="evenodd" fill="url(#baby-grok-header)"/>
      </svg>
      <span id="titlePresenceDot" class="title-presence-dot"></span>
    </span>
    <h1 class="nav-title">Chimera</h1>
  </div>
  <div class="hdr-right">
    <span id="providerChip" class="badge accent">provider: ...</span>
    <span id="healthBadge" class="badge">Connecting...</span>
    <span id="sseBadge" class="badge">SSE: init</span>
    <button id="themeQuickBtn" type="button" class="icon-btn" title="Cycle theme" aria-label="Cycle theme">
      <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM138 31Q108 34 83.5 50.5Q59 67 44.5 93Q30 119 30 150Q30 181 44.5 207Q59 233 83.5 249.5Q108 266 138 269ZM162 222L162 269Q187 266 208.5 254Q230 242 245 222ZM162 200L259 200Q267 181 269 161L162 161ZM162 139L269 139Q267 119 259 100L162 100ZM162 78L245 78Q230 58 208.5 45.5Q187 33 162 31Z"/></svg>
    </button>
  </div>
</header>
<nav id="tabs">
  <button type="button" data-tab="chat" class="active"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M155 7Q192 7 224 25.5Q256 44 274.5 76Q293 108 293 145.5Q293 183 274.5 214.5Q256 246 224 265Q192 284 155 284L28 284Q23 284 19.5 280.5Q16 277 16 272L16 145Q16 108 35 76Q54 44 85.5 25.5Q117 7 155 7ZM155 30Q124 30 97.5 45.5Q71 61 55.5 87.5Q40 114 40 145L40 260L155 260Q186 260 212.5 244.5Q239 229 254.5 203Q270 177 270 145.5Q270 114 254.5 87.5Q239 61 212.5 45.5Q186 30 155 30Z"/></svg>Chat</button>
  <button type="button" data-tab="steps"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M263 35Q275 35 284 44Q293 53 293 66L293 234Q293 247 284 256Q275 265 263 265L38 265Q25 265 16 256Q7 247 7 234L7 66Q7 53 16 44Q25 35 38 35ZM38 59Q35 59 32.5 61Q30 63 30 66L30 234Q30 237 32.5 239Q35 241 37 241L263 241Q265 241 267.5 239Q270 237 270 234L270 66Q270 63 267.5 61Q265 59 263 59ZM76 95Q80 91 84.5 91Q89 91 93 95L140 142Q143 145 143 150Q143 155 140 158L93 205Q89 209 84.5 209Q80 209 76.5 205.5Q73 202 73 197Q73 192 76 189L115 150L76 111Q73 108 73 103Q73 98 76 95ZM225 185Q230 185 233.5 188.5Q237 192 237 197Q237 202 233.5 205.5Q230 209 225 209L169 209Q164 209 160.5 205.5Q157 202 157 197Q157 192 160.5 188.5Q164 185 169 185Z"/></svg>Live Steps<span id="stepsCount" class="cnt">0</span></button>
  <button type="button" data-tab="checklist"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M81 207Q84 204 89 204Q94 204 97.5 207.5Q101 211 101 215.5Q101 220 97 224L58 263Q54 268 47 268Q40 268 35 263L15 243Q12 239 12 234.5Q12 230 15.5 226.5Q19 223 23.5 223Q28 223 32 226L47 241ZM272 232Q277 232 280.5 235.5Q284 239 284 244Q284 249 280.5 252Q277 255 272 255L141 255Q136 255 132.5 252Q129 249 129 244Q129 239 132.5 235.5Q136 232 141 232ZM81 114Q84 110 89 110Q94 110 97.5 113.5Q101 117 101 122Q101 127 97 130L58 169Q54 174 47 174Q40 174 35 169L15 149Q12 145 12 140.5Q12 136 15.5 132.5Q19 129 23.5 129Q28 129 32 132L47 147ZM272 138Q277 138 280.5 141.5Q284 145 284 150Q284 155 280.5 158.5Q277 162 272 162L141 162Q136 162 132.5 158.5Q129 155 129 150Q129 145 132.5 141.5Q136 138 141 138ZM81 20Q84 16 89 16Q94 16 97.5 19.5Q101 23 101 28Q101 33 97 36L58 75Q54 80 47 80Q40 80 35 75L15 55Q12 52 12 47Q12 42 15.5 38.5Q19 35 23.5 35Q28 35 32 39L47 54ZM272 45Q277 45 280.5 48Q284 51 284 56Q284 61 280.5 64.5Q277 68 272 68L141 68Q136 68 132.5 64.5Q129 61 129 56Q129 51 132.5 48Q136 45 141 45Z"/></svg>Checklist<span id="checklistCount" class="cnt">0</span></button>
  <button type="button" data-tab="artifacts"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M188 63Q200 63 209 72Q218 81 218 94L218 262Q218 275 209 284Q200 293 188 293L56 293Q44 293 35 284Q26 275 26 262L26 166Q26 145 40 131L93 78Q108 63 128 63ZM131 87Q128 87 126 89Q124 91 124 94L124 141Q124 153 115 162Q106 171 94 171L56 171Q53 171 51 173Q49 175 49 178L49 262Q49 265 51 267.5Q53 270 56 270L188 270Q190 270 192.5 267.5Q195 265 195 263L195 94Q195 91 192.5 89Q190 87 187 87ZM244 7Q256 7 265 16Q274 25 274 37L274 225Q274 230 270.5 233.5Q267 237 262.5 237Q258 237 254.5 233.5Q251 230 251 225L251 37Q251 35 249 32.5Q247 30 244 30L159 30Q155 30 151.5 27Q148 24 148 19Q148 14 151.5 10.5Q155 7 159 7ZM57 147Q57 147 57 147L56 148L94 148Q97 148 99 146Q101 144 101 141L101 103Z"/></svg>Vault<span id="vaultCount" class="cnt">0</span></button>
  <button type="button" data-tab="provider"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M164 8Q173 9 180 15Q187 21 190 30L194 46Q207 52 218 60L234 55Q244 53 253 57Q262 61 267 70L278 89Q283 97 282 107Q281 117 274 125L262 136Q262 143 262 150Q262 157 262 164L274 175Q281 183 282 193Q283 203 278 211L267 230Q262 240 252 243.5Q242 247 231 244L218 240Q207 248 194 254L191 267Q189 277 181.5 284Q174 291 164 292L139 292Q128 292 120 285Q112 278 109 267L106 254Q93 248 82 240L69 244Q58 247 48 243.5Q38 240 33 230L22 211Q17 202 18.5 191.5Q20 181 28 174L38 164Q37 157 37 150Q37 143 38 136L28 126Q20 119 18.5 108.5Q17 98 22 89L33 70Q38 60 48 56.5Q58 53 69 56L82 60Q93 52 106 46L109 33Q112 22 120 15Q128 8 139 8ZM139 32Q137 32 135 33.5Q133 35 132 37L128 57Q127 64 120 66Q105 71 92 82Q87 87 81 85L61 78Q59 77 56.5 78Q54 79 53 81L42 100Q41 102 41.5 104.5Q42 107 44 109L59 123Q64 127 62.5 134.5Q61 142 61 150Q61 158 62.5 165.5Q64 173 59 177L44 191Q42 193 41.5 195.5Q41 198 42 200L53 219Q55 223 60 222L82 215Q88 214 92 218Q105 228 120 234Q127 236 128 243L132 263Q133 265 135 266.5Q137 268 139 268L162 268Q167 267 168 263L172 241Q174 236 180 234Q195 228 208 218Q213 213 219 215L239 222Q241 222 243.5 221.5Q246 221 247 218L258 200Q260 195 257 192L241 177Q236 173 237.5 165.5Q239 158 239 150Q239 142 237.5 134.5Q236 127 241 123L257 108Q260 105 258 100L247 81Q244 77 240 78L219 85Q213 87 208 82Q195 72 180 66Q173 64 172 57L167 36Q166 33 162 32ZM150 96Q172 96 188 112Q204 128 204 150L204 156Q202 176 186.5 190Q171 204 149.5 204Q128 204 112 188Q96 172 96 150Q96 128 112 112Q128 96 150 96ZM150 120Q137 120 128.5 128.5Q120 137 120 150L120 153Q121 165 129.5 172.5Q138 180 150.5 180Q163 180 171.5 171.5Q180 163 180.5 150Q181 137 172 128.5Q163 120 150 120Z"/></svg>Settings</button>
</nav>
<main>
  <section id="panel-chat" class="panel active">
    <div class="chat-viewport">
      <div class="fade-top"></div>
      <div class="scroll chat-col" id="chatScroll">
        <div id="welcome" class="welcome">
          <div class="mascot-badge">
            <svg class="welcome-mascot" xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 1024 1024" aria-hidden="true">
              <defs><radialGradient id="baby-grok-welcome" cx="0.6825233872501517" cy="0.28247709751216743" r="0.6880000000000001" fx="0.6825233872501517" fy="0.28247709751216743"><stop offset="0" stop-color="#ffffff"/><stop offset="0.52" stop-color="#d3d3d3"/><stop offset="1" stop-color="#8c8c8c"/></radialGradient></defs>
              <path d="M877.52 512C877.52 562.87 866.77 613.61 846.16 660.12C826.76 703.89 798.71 743.71 764.04 776.72C731.54 807.67 693.34 832.52 651.88 849.69C613.18 865.72 571.76 875.02 529.94 877.08C491.1 878.98 451.99 874.65 414.51 864.28C379.92 854.7 346.77 840.01 316.45 820.81C210.86 753.94 146.48 636.98 146.48 512C146.48 461.13 157.23 410.39 177.84 363.88C228.49 249.62 334.74 168.78 458.37 150.44C493.87 145.17 530.13 145.17 565.63 150.44C604.1 156.15 641.61 168.03 676.34 185.51C713.75 204.34 747.85 229.63 776.72 259.96C807.67 292.46 832.52 330.66 849.69 372.12C868.01 416.35 877.52 464.13 877.52 512ZM618.78 413.62C622.26 419.57 624.72 425.89 625.59 432.76C628.8 458.03 610.71 480.74 585.27 482.93C579.86 483.4 574.37 482.9 569.12 481.51C558.45 478.68 548.91 472.16 542.34 463.3C539.31 459.21 536.81 454.69 534.11 450.4C521.91 431.03 509.22 411.98 495.99 393.31C491.9 387.52 487.75 381.77 483.54 376.06C480.5 371.92 477.17 367.91 474.89 363.27C469.33 352 469.63 338.64 475.74 327.65C489.32 303.22 523.78 298.01 546.24 312.82C552.98 317.27 557.59 323.4 562.3 329.8C565.98 334.79 569.61 339.81 573.2 344.86C583.76 359.7 593.97 374.78 603.87 390.06C608.92 397.85 614.1 405.61 618.78 413.62ZM778.52 347.13C781.42 353.02 783.73 359.15 784.85 365.64C787.33 379.91 783.31 398.02 765.89 398.92C762.92 399.07 759.94 398.66 757.07 397.89C752.65 396.69 748.49 394.64 744.66 392.13C735.75 386.3 728.47 378 723.13 368.83C721.05 365.24 719.26 361.48 717.3 357.82C714.26 352.12 711.09 346.49 707.81 340.92C693.92 317.42 677.74 295.78 660 275.08C652.33 266.13 641.34 248.89 650.85 237.55C654.84 232.79 661.33 231.24 667.29 231.23C679.7 231.22 691.98 236.78 702.06 243.63C714.35 252 723.71 263.92 732.82 275.5C750.27 297.68 766.05 321.77 778.52 347.13Z" fill-rule="evenodd" fill="url(#baby-grok-welcome)"/>
            </svg>
          </div>
          <h2>Chimera Autonomous Console</h2>
          <p>GrokBot UI + Chimera 7-Layer Harness. Tap a starter or type any task.</p>
          <div class="chips">
            <button type="button" class="chip" data-prompt="List the files in the workspace and summarize the project.">Inspect workspace</button>
            <button type="button" class="chip" data-prompt="Show which tools, skills and MCP capabilities you can use.">Capabilities</button>
            <button type="button" class="chip" data-prompt="Inspect the binary hardening of the system python3 binary with REA and summarize the result.">Inspect binary</button>
            <button type="button" class="chip" data-prompt="List my scheduled tasks and explain when they will run.">My schedules</button>
          </div>
        </div>
        <div id="chatFeed" class="feed"></div>
      </div>
      <div class="fade-bottom"></div>
      <button id="jumpBottomBtn" type="button" class="unread-jump-pill" title="Jump to latest" aria-label="Scroll to latest">
        <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M245 95Q248 91 253 91Q258 91 261.5 94.5Q265 98 265 103Q265 108 261 111L158 215Q155 218 150 218Q145 218 142 215L39 111Q35 108 35 103Q35 98 38.5 94.5Q42 91 47 91Q52 91 55 95L150 190Z"/></svg>
      </button>
    </div>
    <div id="liveActivity" class="live"><span id="liveOrb" class="activity-orb"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M188 11Q208 11 222.5 25.5Q237 40 237 60L237 65L239 65Q259 65 273.5 79Q288 93 288 114Q288 135 273 149Q288 164 288 185Q288 206 273.5 220Q259 234 239 234L237 234L237 239Q237 259 222.5 273.5Q208 288 188 288Q170 287 159 276Q153 270 150 264Q147 270 141 276Q129 287 112 288Q92 288 77.5 273.5Q63 259 63 239L63 234L61 234Q41 234 26.5 220Q12 206 12 185Q12 164 27 149Q12 135 12 114Q12 93 26.5 79Q41 65 61 65L63 65L63 60Q63 40 77.5 25.5Q92 11 112 11L115 11L112 11Q129 11 141 23Q147 29 150 35Q153 29 159 23Q171 11 188 11L185 11L187 11ZM113 35Q102 35 94.5 42.5Q87 50 87 59.5Q87 69 92 76Q95 80 95 84.5Q95 89 91.5 92Q88 95 84 95.5Q80 96 76 93Q69 88 61 88Q50 88 42.5 95.5Q35 103 35 114Q35 122 40 129Q45 136 53 138Q57 140 59 143Q61 146 61 149.5Q61 153 59 156Q57 159 53 161Q45 163 40 170Q35 177 35 185L35 188Q36 198 43.5 204.5Q51 211 60 211Q69 211 76 206Q80 203 84 203.5Q88 204 91.5 207Q95 210 95 214.5Q95 219 92 223Q87 230 87 239.5Q87 249 94.5 256.5Q102 264 112.5 264Q123 264 130.5 256.5Q138 249 138 239L138 201Q138 186 127.5 174.5Q117 163 102 161Q97 161 94 157Q91 153 91.5 148.5Q92 144 95.5 140.5Q99 137 104 138L108 138L105 138Q119 140 130 148Q136 153 138 157L138 157L138 60Q138 50 130.5 42.5Q123 35 113 35ZM188 35Q177 35 169.5 42.5Q162 50 162 60L162 157L165 153Q170 148 176 144Q185 139 195 138L192 138L196 138Q201 137 204.5 140Q208 143 208.5 148Q209 153 206 157Q203 161 198 161Q183 163 172.5 174.5Q162 186 162 201L162 239Q162 249 169.5 256.5Q177 264 187.5 264Q198 264 205.5 256.5Q213 249 213 239.5Q213 230 208 223Q205 219 205 214.5Q205 210 208.5 207Q212 204 216 203.5Q220 203 224 206Q231 211 240 211Q249 211 256.5 204.5Q264 198 265 188L265 185Q265 177 260 170Q255 163 247 161Q243 159 241 156Q239 153 239 149.5Q239 146 241 143Q243 140 247 138Q255 136 260 129Q265 122 265 114Q265 103 257.5 95.5Q250 88 239 88Q231 88 224 93Q220 96 216 95.5Q212 95 208.5 92Q205 89 205 84.5Q205 80 208 76Q213 69 213 59.5Q213 50 205.5 42.5Q198 35 187 35Z"/></svg></span><span id="liveText">Working...</span></div>
    <div class="composer composer-shell">
      <button id="newChatBtn" type="button" class="composer-util" title="New Chat" aria-label="New Chat">
        <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M131 16Q136 16 139.5 19.5Q143 23 143 28Q143 33 139.5 36.5Q136 40 131 40L56 40Q49 40 44.5 44.5Q40 49 40 56L40 244Q40 251 44.5 255.5Q49 260 56 260L244 260Q251 260 255.5 255.5Q260 251 260 244L260 169Q260 164 263.5 160.5Q267 157 272 157Q277 157 280.5 160.5Q284 164 284 169L284 244Q284 260 272 272Q260 284 244 284L56 284Q40 284 28 272Q16 260 16 244L16 56Q16 40 28 28Q40 16 56 16ZM211 20Q219 13 229.5 13Q240 13 248 20L280 52Q287 60 287 70.5Q287 81 280 89L166 202Q160 209 151 209L103 209Q98 209 94.5 205.5Q91 202 91 197L91 149Q91 140 98 134ZM115 150L115 185L150 185L220 115L185 80ZM231 37Q230 35 228 37L202 63L237 98L263 72Q265 70 263 69Z"/></svg>
      </button>
      <button id="refreshChatBtn" type="button" class="composer-util" title="Reload history" aria-label="Reload history">
        <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M34 169Q38 168 42.5 170.5Q47 173 48.5 178Q50 183 52 189Q62 214 82 231Q107 252 140 255Q173 258 202 242Q224 229 240 208L243 204L192 204Q187 204 183.5 200.5Q180 197 180 192Q180 187 183.5 183.5Q187 180 192 180L267 180Q272 180 275.5 183.5Q279 187 279 192L279 267Q279 272 275.5 275.5Q272 279 267 279Q262 279 258.5 275.5Q255 272 255 267L255 222Q240 248 213 262Q196 272 176.5 276Q157 280 137.5 278Q118 276 100 268.5Q82 261 67 248Q42 228 30 198Q28 191 25 183Q24 179 26.5 174.5Q29 170 34 169ZM85 39Q102 29 121.5 24.5Q141 20 160.5 21.5Q180 23 198.5 30.5Q217 38 233 51Q257 72 269 102Q272 109 275 117Q276 121 273.5 125.5Q271 130 266.5 131Q262 132 257.5 129.5Q253 127 251.5 121.5Q250 116 248 110Q238 86 218 69Q192 48 158.5 45Q125 42 97 59Q74 72 59 94L57 96L108 96Q113 96 116.5 99.5Q120 103 120 108Q120 113 116.5 116.5Q113 120 108 120L33 120Q28 120 24.5 116.5Q21 113 21 108L21 33Q21 28 24.5 24.5Q28 21 33 21Q38 21 41.5 24.5Q45 28 45 33L45 78Q60 53 85 39Z"/></svg>
      </button>
      <textarea id="chatPrompt" rows="1" placeholder="Ask Chimera anything..."></textarea>
      <button id="sendBtn" type="button" class="composer-send is-empty" title="Send" aria-label="Send">
        <span id="sendDisc" class="send-disc">
          <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M144 28Q147 25 151 25.5Q155 26 158 29L252 123Q255 126 255 131Q255 136 252 139.5Q249 143 244 143Q239 143 235 140L162 66L162 263Q162 267 158.5 270.5Q155 274 150 274Q145 274 141.5 270.5Q138 267 138 263L138 66L65 140Q61 143 56 143Q51 143 48 139.5Q45 136 45 131Q45 126 48 123Z"/></svg>
        </span>
      </button>
    </div>
  </section>

  <section id="panel-steps" class="panel">
    <div class="row">
      <strong class="card-title grow">Real-Time Router &amp; Tool Steps</strong>
      <button id="refreshEventsBtn" type="button" class="secondary small">Reload</button>
    </div>
    <div id="eventFilters" class="filters">
      <button type="button" data-filter="all" class="active">All</button>
      <button type="button" data-filter="router">Router</button>
      <button type="button" data-filter="tools">Tools</button>
      <button type="button" data-filter="errors">Errors</button>
    </div>
    <div id="eventsFeed" class="scroll"></div>
  </section>

  <section id="panel-checklist" class="panel">
    <div class="row">
      <strong class="card-title grow">Task Checklist</strong>
      <button id="refreshChecklistBtn" type="button" class="secondary small">Refresh</button>
    </div>
    <div class="progress"><div id="checklistBar"></div></div>
    <div id="checklistSummary" class="empty" style="text-align:left;padding:0 0 8px">No steps yet.</div>
    <div id="checklistBox" class="scroll"></div>
  </section>

  <section id="panel-artifacts" class="panel">
    <div class="row">
      <input id="vaultSearch" type="search" placeholder="Search artifacts &amp; evidence..." class="grow">
      <button id="refreshVaultBtn" type="button" class="secondary small">Refresh</button>
    </div>
    <div class="scroll">
      <p class="section-label">Artifacts</p>
      <div id="artifactsList" class="inset-group"></div>
      <p class="section-label">Evidence Bundles</p>
      <div id="evidenceList" class="inset-group"></div>
      <p class="section-label">Memory Facts</p>
      <div class="inset-group inset-group-pad">
        <div class="row">
          <input id="memKey" type="text" placeholder="Fact key" class="grow">
          <input id="memVal" type="text" placeholder="Fact value" class="grow">
          <button id="addMemBtn" type="button" class="secondary small">Save</button>
        </div>
        <div id="memoryList"></div>
      </div>
      <p class="section-label">Scheduled Automations</p>
      <div class="inset-group inset-group-pad">
        <div class="row">
          <input id="schedCron" type="text" placeholder="Cron (e.g. 0 9 * * *)" style="flex:1 1 130px">
          <input id="schedPrompt" type="text" placeholder="Task prompt" style="flex:2 1 180px">
          <button id="addSchedBtn" type="button" class="secondary small">Add</button>
        </div>
        <div id="schedulesList"></div>
      </div>
    </div>
    <div id="sheetScrim" class="bottom-sheet-scrim"></div>
    <div id="inspectorSheet" class="bottom-sheet sheet-modal">
      <div class="sheet-header">
        <strong id="vaultTitle" class="card-title grow">Inspector</strong>
        <button id="expandVaultBtn" type="button" class="secondary small" aria-label="Expand sheet">Expand</button>
        <button id="copyVaultBtn" type="button" class="secondary small">Copy</button>
      </div>
      <pre id="vaultViewer" class="viewer">Select an artifact or evidence item to inspect.</pre>
    </div>
  </section>

  <section id="panel-provider" class="panel">
    <div class="scroll">
      <div class="settings-stack">
        <div>
          <p class="section-label">Appearance</p>
          <div class="inset-group">
            <div id="themeTiles" class="theme-tiles">
              <button type="button" class="theme-tile selected" data-theme-tile="oled">
                <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M152 7Q159 8 161 15Q162 19 161 22.5Q160 26 157 28Q142 40 133 57Q124 74 124 94Q124 116 135 135Q146 154 165 165Q184 176 206 176Q226 176 243 167Q260 158 272 143L274 141Q277 139 281.5 138.5Q286 138 290 142L290 142Q293 145 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM119 35Q94 41 73.5 58Q53 75 41.5 99Q30 123 30 150Q30 182 46.5 209.5Q63 237 90.5 253.5Q118 270 150 270Q177 270 201 258.5Q225 247 242 226.5Q259 206 265 181Q239 199 206 199Q178 199 153.5 185Q129 171 115 146.5Q101 122 101 94Q101 61 119 35Z"/></svg>
                <span>OLED</span>
              </button>
              <button type="button" class="theme-tile" data-theme-tile="charcoal">
                <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM138 31Q108 34 83.5 50.5Q59 67 44.5 93Q30 119 30 150Q30 181 44.5 207Q59 233 83.5 249.5Q108 266 138 269ZM162 222L162 269Q187 266 208.5 254Q230 242 245 222ZM162 200L259 200Q267 181 269 161L162 161ZM162 139L269 139Q267 119 259 100L162 100ZM162 78L245 78Q230 58 208.5 45.5Q187 33 162 31Z"/></svg>
                <span>Charcoal</span>
              </button>
              <button type="button" class="theme-tile" data-theme-tile="light">
                <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 300 300" fill="currentColor" aria-hidden="true"><path d="M150 241Q155 241 158.5 244.5Q162 248 162 253L162 281Q162 286 158.5 289.5Q155 293 150 293Q145 293 141.5 289.5Q138 286 138 281L138 253Q138 248 141.5 244.5Q145 241 150 241ZM69 215Q72 211 77 211Q82 211 85.5 214.5Q89 218 89 223Q89 228 85 231L65 251Q62 254 57 254Q52 254 48.5 251Q45 248 45 243Q45 238 49 234ZM215 215Q218 211 223 211Q228 211 231 215L251 234Q255 238 255 243Q255 248 251.5 251Q248 254 243 254Q238 254 235 251L215 231Q211 228 211 223Q211 218 215 215ZM150 82Q168 82 184 91Q200 100 209 116Q218 132 218 150Q218 168 209 184Q200 200 184 209Q168 218 150 218Q132 218 116 209Q100 200 91 184Q82 168 82 150Q82 132 91 116Q100 100 116 91Q132 82 150 82ZM150 105Q132 105 118.5 118.5Q105 132 105 150Q105 168 118.5 181.5Q132 195 150 195Q168 195 181.5 181.5Q195 168 195 150Q195 132 181.5 118.5Q168 105 150 105ZM47 138Q52 138 55.5 141.5Q59 145 59 150Q59 155 55.5 158.5Q52 162 47 162L19 162Q14 162 10.5 158.5Q7 155 7 150Q7 145 10.5 141.5Q14 138 19 138ZM281 138Q286 138 289.5 141.5Q293 145 293 150Q293 155 289.5 158.5Q286 162 281 162L253 162Q248 162 245 158.5Q242 155 242 150Q242 145 245 141.5Q248 138 253 138ZM49 49Q53 45 57.5 45Q62 45 66 49L86 69Q89 72 89 77Q89 82 85.5 85.5Q82 89 77 89Q72 89 69 85L49 65Q46 62 46 57Q46 52 49 49ZM235 49Q238 45 243 45Q248 45 251.5 48.5Q255 52 255 57Q255 62 251 65L231 85Q228 89 223 89Q218 89 214.5 85.5Q211 82 211 77Q211 72 215 69ZM150 7Q155 7 158.5 10.5Q162 14 162 19L162 47Q162 52 158.5 55.5Q155 59 150 59Q145 59 141.5 55.5Q138 52 138 47L138 19Q138 14 141.5 10.5Q145 7 150 7Z"/></svg>
                <span>Light</span>
              </button>
            </div>
            <div class="inset-nav-row">
              <label for="themeSelect">Theme preset</label>
              <select id="themeSelect" style="width:auto;min-width:170px">
                <option value="oled">OLED Black (GrokBot)</option>
                <option value="charcoal">Charcoal</option>
                <option value="light">Light</option>
              </select>
            </div>
            <div class="inset-nav-row">
              <span>Bot Hue Accent</span>
              <button id="tintModeBtn" type="button" class="secondary small">Bubble Tint: User</button>
            </div>
            <div id="accentSwatches" class="accent-swatches">
              <button type="button" class="accent-swatch selected" data-hue="default" title="Default" aria-label="Default hue" style="background:#5c5c5c"></button>
              <button type="button" class="accent-swatch" data-hue="blue" title="Blue" aria-label="Blue hue" style="background:#1084FE"></button>
              <button type="button" class="accent-swatch" data-hue="purple" title="Violet" aria-label="Violet hue" style="background:#9159FE"></button>
              <button type="button" class="accent-swatch" data-hue="green" title="Green" aria-label="Green hue" style="background:#00C972"></button>
              <button type="button" class="accent-swatch" data-hue="cyan" title="Cyan" aria-label="Cyan hue" style="background:#00BCA6"></button>
              <button type="button" class="accent-swatch" data-hue="orange" title="Orange" aria-label="Orange hue" style="background:#FF6700"></button>
              <button type="button" class="accent-swatch" data-hue="red" title="Red" aria-label="Red hue" style="background:#FF263C"></button>
              <button type="button" class="accent-swatch" data-hue="yellow" title="Yellow" aria-label="Yellow hue" style="background:#FF9800"></button>
              <button type="button" class="accent-swatch" data-hue="magenta" title="Magenta" aria-label="Magenta hue" style="background:#FF309B"></button>
              <button type="button" class="accent-swatch" data-hue="brown" title="Brown" aria-label="Brown hue" style="background:#936439"></button>
              <button type="button" class="accent-swatch" data-hue="gray" title="Gray" aria-label="Gray hue" style="background:#777777"></button>
            </div>
          </div>
        </div>
        <div>
          <p class="section-label">Provider &amp; Routing</p>
          <div class="inset-group inset-group-pad">
            <div id="providerPills" class="pills"></div>
            <div class="row">
              <div class="col">
                <label for="providerSelect">Provider</label>
                <select id="providerSelect"></select>
              </div>
              <div class="col">
                <label for="routeModeSelect">Capability routing</label>
                <select id="routeModeSelect">
                  <option value="heuristic">heuristic (fast)</option>
                  <option value="ai">ai (AI picks tools)</option>
                  <option value="off">off (all tools)</option>
                </select>
              </div>
            </div>
            <div class="row">
              <div class="col">
                <label for="modelInput">Model</label>
                <input id="modelInput" type="text" placeholder="Model identifier" autocapitalize="off" autocomplete="off">
              </div>
              <div class="col">
                <label for="baseUrlInput">Base URL (optional)</label>
                <input id="baseUrlInput" type="text" placeholder="https://... or http://127.0.0.1:..." autocapitalize="off" autocomplete="off">
              </div>
            </div>
            <div class="row" style="margin-bottom:0">
              <button id="applyProviderBtn" type="button" class="primary">Apply settings</button>
              <span id="providerStatus" class="badge"></span>
            </div>
          </div>
        </div>
        <div>
          <p class="section-label">Web Access Token (Optional)</p>
          <div class="inset-group inset-group-pad">
            <div class="row" style="margin-bottom:0">
              <input id="webTokenInput" type="password" placeholder="CHIMERA_WEB_TOKEN (if enabled)" class="grow" autocomplete="off">
              <button id="saveTokenBtn" type="button" class="secondary small">Save Token</button>
            </div>
          </div>
        </div>
        <div>
          <p class="section-label">Custom Bot Instructions</p>
          <div class="inset-group inset-group-pad">
            <textarea id="instructionsInput" rows="2" placeholder="Optional extra system instructions for Chimera..."></textarea>
            <div class="row" style="margin:8px 0 0">
              <button id="saveInstructionsBtn" type="button" class="secondary small">Save Instructions</button>
            </div>
          </div>
        </div>
        <div>
          <p class="section-label">Capabilities Shelf (Tools, Skills &amp; 255 REA MCP)</p>
          <div class="inset-group">
            <div class="inset-group-pad" style="border-bottom:1px solid var(--sand-divider)">
              <input id="capSearch" type="search" placeholder="Filter capabilities...">
            </div>
            <div id="capList"></div>
          </div>
        </div>
      </div>
    </div>
  </section>
</main>
<div id="toast"></div>
<script>
(function(){
  const $ = (id) => document.getElementById(id);
  const tabs = document.querySelectorAll('#tabs button');
  let busy = false;
  let healthOk = false;
  let sseLive = false;
  let allEvents = [];
  let eventFilter = 'all';
  let artifactsData = [];
  let evidenceData = [];
  let providersInfo = {};
  let vaultCurrentText = '';
  let currentTheme = 'oled';
  let currentHue = 'default';
  let currentTint = 'accent';
  let sheetExpanded = false;
  let webToken = '';
  try {
    if (typeof location !== 'undefined' && location && location.hash) {
      const m = String(location.hash).match(/token=([^&]+)/);
      if (m && m[1]) {
        webToken = decodeURIComponent(m[1]);
        if (typeof sessionStorage !== 'undefined' && sessionStorage) sessionStorage.setItem('chimera_web_token', webToken);
        if (typeof history !== 'undefined' && history && history.replaceState) history.replaceState(null, '', (location.pathname || '/') + (location.search || ''));
      }
    }
    if (!webToken && typeof sessionStorage !== 'undefined' && sessionStorage) {
      webToken = sessionStorage.getItem('chimera_web_token') || '';
    }
  } catch (e) {}

  const ICONS = {
    'arrow-up': 'M144 28Q147 25 151 25.5Q155 26 158 29L252 123Q255 126 255 131Q255 136 252 139.5Q249 143 244 143Q239 143 235 140L162 66L162 263Q162 267 158.5 270.5Q155 274 150 274Q145 274 141.5 270.5Q138 267 138 263L138 66L65 140Q61 143 56 143Q51 143 48 139.5Q45 136 45 131Q45 126 48 123Z',
    'stop-circle-filled': 'M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM110 98Q105 98 101.5 101.5Q98 105 98 110L98 190Q98 195 101.5 198.5Q105 202 110 202L190 202Q195 202 198.5 198.5Q202 195 202 190L202 110Q202 105 198.5 101.5Q195 98 190 98Z',
    'pencil-square': 'M131 16Q136 16 139.5 19.5Q143 23 143 28Q143 33 139.5 36.5Q136 40 131 40L56 40Q49 40 44.5 44.5Q40 49 40 56L40 244Q40 251 44.5 255.5Q49 260 56 260L244 260Q251 260 255.5 255.5Q260 251 260 244L260 169Q260 164 263.5 160.5Q267 157 272 157Q277 157 280.5 160.5Q284 164 284 169L284 244Q284 260 272 272Q260 284 244 284L56 284Q40 284 28 272Q16 260 16 244L16 56Q16 40 28 28Q40 16 56 16ZM211 20Q219 13 229.5 13Q240 13 248 20L280 52Q287 60 287 70.5Q287 81 280 89L166 202Q160 209 151 209L103 209Q98 209 94.5 205.5Q91 202 91 197L91 149Q91 140 98 134ZM115 150L115 185L150 185L220 115L185 80ZM231 37Q230 35 228 37L202 63L237 98L263 72Q265 70 263 69Z',
    'arrows-ccw': 'M34 169Q38 168 42.5 170.5Q47 173 48.5 178Q50 183 52 189Q62 214 82 231Q107 252 140 255Q173 258 202 242Q224 229 240 208L243 204L192 204Q187 204 183.5 200.5Q180 197 180 192Q180 187 183.5 183.5Q187 180 192 180L267 180Q272 180 275.5 183.5Q279 187 279 192L279 267Q279 272 275.5 275.5Q272 279 267 279Q262 279 258.5 275.5Q255 272 255 267L255 222Q240 248 213 262Q196 272 176.5 276Q157 280 137.5 278Q118 276 100 268.5Q82 261 67 248Q42 228 30 198Q28 191 25 183Q24 179 26.5 174.5Q29 170 34 169ZM85 39Q102 29 121.5 24.5Q141 20 160.5 21.5Q180 23 198.5 30.5Q217 38 233 51Q257 72 269 102Q272 109 275 117Q276 121 273.5 125.5Q271 130 266.5 131Q262 132 257.5 129.5Q253 127 251.5 121.5Q250 116 248 110Q238 86 218 69Q192 48 158.5 45Q125 42 97 59Q74 72 59 94L57 96L108 96Q113 96 116.5 99.5Q120 103 120 108Q120 113 116.5 116.5Q113 120 108 120L33 120Q28 120 24.5 116.5Q21 113 21 108L21 33Q21 28 24.5 24.5Q28 21 33 21Q38 21 41.5 24.5Q45 28 45 33L45 78Q60 53 85 39Z',
    'copy': 'M28 91Q33 91 36.5 94.5Q40 98 40 103L40 253Q40 256 42 258Q44 260 47 260L197 260Q202 260 205.5 263.5Q209 267 209 272Q209 277 205.5 280.5Q202 284 197 284L47 284Q34 284 25 275Q16 266 16 253L16 103Q16 98 19.5 94.5Q23 91 28 91ZM253 16Q266 16 275 25Q284 34 284 47L284 197Q284 209 275 218Q266 227 253 227L103 227Q91 227 82 218Q73 209 73 197L73 47Q73 34 82 25Q91 16 103 16ZM103 40Q100 40 98 42Q96 44 96 47L96 197Q96 200 98 202Q100 204 103 204L253 204Q256 204 258 202Q260 200 260 197L260 47Q260 44 258 42Q256 40 253 40Z',
    'chevron-down': 'M245 95Q248 91 253 91Q258 91 261.5 94.5Q265 98 265 103Q265 108 261 111L158 215Q155 218 150 218Q145 218 142 215L39 111Q35 108 35 103Q35 98 38.5 94.5Q42 91 47 91Q52 91 55 95L150 190Z',
    'chevron-up': 'M150 82Q155 82 158 85L261 189Q265 192 265 197Q265 202 261.5 205.5Q258 209 253 209Q248 209 245 205L150 110L55 205Q52 209 47 209Q42 209 38.5 205.5Q35 202 35 197Q35 192 39 189L142 85Q145 82 150 82Z',
    'chevron-right': 'M95 39Q98 35 103 35Q108 35 111 39L215 142Q218 145 218 150Q218 155 215 158L111 261Q108 265 103 265Q98 265 94.5 261.5Q91 258 91 253Q91 248 95 245L190 150L95 55Q91 52 91 47Q91 42 95 39Z',
    'chevrons-up-down': 'M217 198Q220 195 225 195Q230 195 233.5 198Q237 201 237 206Q237 211 233 215L158 290Q155 293 150 293Q145 293 142 290L67 215Q63 211 63 206Q63 201 66.5 198Q70 195 75 195Q80 195 83 198L150 265ZM144 9Q147 7 151 7Q155 7 158 10L233 85Q237 89 237 94Q237 99 233.5 102Q230 105 225 105Q220 105 217 102L150 35L83 102Q80 105 75 105Q70 105 66.5 102Q63 99 63 94Q63 89 67 85Z',
    'chevrons-down-up': 'M142 179Q145 176 150 176Q155 176 158 179L233 254Q237 258 237 262.5Q237 267 233.5 270.5Q230 274 225 274Q220 274 217 271L150 204L83 271Q80 274 75 274Q70 274 66.5 270.5Q63 267 63 262.5Q63 258 67 254ZM217 29Q220 26 225 26Q230 26 233.5 29.5Q237 33 237 37.5Q237 42 233 46L156 122Q153 125 149 124.5Q145 124 142 121L67 46Q63 42 63 37.5Q63 33 66.5 29.5Q70 26 75 26Q80 26 83 29L150 96Z',
    'check': 'M250 76Q253 73 258 73Q263 73 266.5 76.5Q270 80 270 84.5Q270 89 266 93L132 227Q126 233 117 233Q108 233 102 227L34 158Q30 155 30 150Q30 145 33.5 141.5Q37 138 42 138Q47 138 50 142L117 208Z',
    'check-circle': 'M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM150 30Q118 30 90.5 46.5Q63 63 46.5 90.5Q30 118 30 150Q30 182 46.5 209.5Q63 237 90.5 253.5Q118 270 150 270Q182 270 209.5 253.5Q237 237 253.5 209.5Q270 182 270 150Q270 118 253.5 90.5Q237 63 209.5 46.5Q182 30 150 30ZM207 109Q211 105 215.5 105Q220 105 223.5 108.5Q227 112 227 117Q227 122 224 125L151 199Q145 205 136 205Q127 205 121 199L85 163Q82 160 82 155Q82 150 85.5 146.5Q89 143 94 143Q99 143 102 146L136 180Z',
    'clock': 'M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM150 30Q118 30 90.5 46.5Q63 63 46.5 90.5Q30 118 30 150Q30 182 46.5 209.5Q63 237 90.5 253.5Q118 270 150 270Q182 270 209.5 253.5Q237 237 253.5 209.5Q270 182 270 150Q270 118 253.5 90.5Q237 63 209.5 46.5Q182 30 150 30ZM150 73Q155 73 158.5 76.5Q162 80 162 84L162 150Q162 155 158.5 158.5Q155 162 150 162L84 162Q80 162 76.5 158.5Q73 155 73 150Q73 145 76.5 141.5Q80 138 84 138L138 138L138 84Q138 80 141.5 76.5Q145 73 150 73Z',
    'x-circle': 'M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 221.5Q255 254 222 273.5Q189 293 150 293Q111 293 78 273.5Q45 254 26 221.5Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM150 30Q118 30 90.5 46.5Q63 63 46.5 90.5Q30 118 30 150Q30 182 46.5 209.5Q63 237 90.5 253.5Q118 270 150 270Q182 270 209.5 253.5Q237 237 253.5 209.5Q270 182 270 150Q270 118 253.5 90.5Q237 63 209.5 46.5Q182 30 150 30ZM189 95Q192 91 197 91Q202 91 205.5 94.5Q209 98 209 103Q209 108 205 111L167 150L205 189Q209 192 209 197Q209 202 205.5 205.5Q202 209 197 209Q192 209 189 205L150 167L111 205Q108 209 103 209Q98 209 94.5 205.5Q91 202 91 197Q91 192 95 189L133 150L95 111Q91 108 91 103Q91 98 94.5 94.5Q98 91 103 91Q108 91 111 95L150 133Z',
    'exclamation-circle': 'M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM150 30Q118 30 90.5 46.5Q63 63 46.5 90.5Q30 118 30 150Q30 182 46.5 209.5Q63 237 90.5 253.5Q118 270 150 270Q182 270 209.5 253.5Q237 237 253.5 209.5Q270 182 270 150Q270 118 253.5 90.5Q237 63 209.5 46.5Q182 30 150 30ZM150 187Q158 187 163.5 192.5Q169 198 169 206Q169 214 163.5 219.5Q158 225 150 225Q142 225 136.5 219.5Q131 214 131 206Q131 198 136.5 192.5Q142 187 150 187ZM150 73Q155 73 158.5 76.5Q162 80 162 84L162 150Q162 155 158.5 158.5Q155 162 150 162Q145 162 141.5 158.5Q138 155 138 150L138 84Q138 80 141.5 76.5Q145 73 150 73Z',
    'list-checks': 'M81 207Q84 204 89 204Q94 204 97.5 207.5Q101 211 101 215.5Q101 220 97 224L58 263Q54 268 47 268Q40 268 35 263L15 243Q12 239 12 234.5Q12 230 15.5 226.5Q19 223 23.5 223Q28 223 32 226L47 241ZM272 232Q277 232 280.5 235.5Q284 239 284 244Q284 249 280.5 252Q277 255 272 255L141 255Q136 255 132.5 252Q129 249 129 244Q129 239 132.5 235.5Q136 232 141 232ZM81 114Q84 110 89 110Q94 110 97.5 113.5Q101 117 101 122Q101 127 97 130L58 169Q54 174 47 174Q40 174 35 169L15 149Q12 145 12 140.5Q12 136 15.5 132.5Q19 129 23.5 129Q28 129 32 132L47 147ZM272 138Q277 138 280.5 141.5Q284 145 284 150Q284 155 280.5 158.5Q277 162 272 162L141 162Q136 162 132.5 158.5Q129 155 129 150Q129 145 132.5 141.5Q136 138 141 138ZM81 20Q84 16 89 16Q94 16 97.5 19.5Q101 23 101 28Q101 33 97 36L58 75Q54 80 47 80Q40 80 35 75L15 55Q12 52 12 47Q12 42 15.5 38.5Q19 35 23.5 35Q28 35 32 39L47 54ZM272 45Q277 45 280.5 48Q284 51 284 56Q284 61 280.5 64.5Q277 68 272 68L141 68Q136 68 132.5 64.5Q129 61 129 56Q129 51 132.5 48Q136 45 141 45Z',
    'color-mode': 'M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM138 31Q108 34 83.5 50.5Q59 67 44.5 93Q30 119 30 150Q30 181 44.5 207Q59 233 83.5 249.5Q108 266 138 269ZM162 222L162 269Q187 266 208.5 254Q230 242 245 222ZM162 200L259 200Q267 181 269 161L162 161ZM162 139L269 139Q267 119 259 100L162 100ZM162 78L245 78Q230 58 208.5 45.5Q187 33 162 31Z',
    'sun': 'M150 241Q155 241 158.5 244.5Q162 248 162 253L162 281Q162 286 158.5 289.5Q155 293 150 293Q145 293 141.5 289.5Q138 286 138 281L138 253Q138 248 141.5 244.5Q145 241 150 241ZM69 215Q72 211 77 211Q82 211 85.5 214.5Q89 218 89 223Q89 228 85 231L65 251Q62 254 57 254Q52 254 48.5 251Q45 248 45 243Q45 238 49 234ZM215 215Q218 211 223 211Q228 211 231 215L251 234Q255 238 255 243Q255 248 251.5 251Q248 254 243 254Q238 254 235 251L215 231Q211 228 211 223Q211 218 215 215ZM150 82Q168 82 184 91Q200 100 209 116Q218 132 218 150Q218 168 209 184Q200 200 184 209Q168 218 150 218Q132 218 116 209Q100 200 91 184Q82 168 82 150Q82 132 91 116Q100 100 116 91Q132 82 150 82ZM150 105Q132 105 118.5 118.5Q105 132 105 150Q105 168 118.5 181.5Q132 195 150 195Q168 195 181.5 181.5Q195 168 195 150Q195 132 181.5 118.5Q168 105 150 105ZM47 138Q52 138 55.5 141.5Q59 145 59 150Q59 155 55.5 158.5Q52 162 47 162L19 162Q14 162 10.5 158.5Q7 155 7 150Q7 145 10.5 141.5Q14 138 19 138ZM281 138Q286 138 289.5 141.5Q293 145 293 150Q293 155 289.5 158.5Q286 162 281 162L253 162Q248 162 245 158.5Q242 155 242 150Q242 145 245 141.5Q248 138 253 138ZM49 49Q53 45 57.5 45Q62 45 66 49L86 69Q89 72 89 77Q89 82 85.5 85.5Q82 89 77 89Q72 89 69 85L49 65Q46 62 46 57Q46 52 49 49ZM235 49Q238 45 243 45Q248 45 251.5 48.5Q255 52 255 57Q255 62 251 65L231 85Q228 89 223 89Q218 89 214.5 85.5Q211 82 211 77Q211 72 215 69ZM150 7Q155 7 158.5 10.5Q162 14 162 19L162 47Q162 52 158.5 55.5Q155 59 150 59Q145 59 141.5 55.5Q138 52 138 47L138 19Q138 14 141.5 10.5Q145 7 150 7Z',
    'moon': 'M152 7Q159 8 161 15Q162 19 161 22.5Q160 26 157 28Q142 40 133 57Q124 74 124 94Q124 116 135 135Q146 154 165 165Q184 176 206 176Q226 176 243 167Q260 158 272 143L274 141Q277 139 281.5 138.5Q286 138 290 142L290 142Q293 145 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM119 35Q94 41 73.5 58Q53 75 41.5 99Q30 123 30 150Q30 182 46.5 209.5Q63 237 90.5 253.5Q118 270 150 270Q177 270 201 258.5Q225 247 242 226.5Q259 206 265 181Q239 199 206 199Q178 199 153.5 185Q129 171 115 146.5Q101 122 101 94Q101 61 119 35Z',
    'wrench': 'M197 7Q215 8 232 15Q238 18 239 24Q240 30 236 34L196 74Q190 80 190 89Q190 98 196 104L196 104Q202 110 211 110Q220 110 226 104L267 64Q271 60 276.5 61Q282 62 285 68Q293 87 293 108Q293 134 280 157Q267 180 245.5 193.5Q224 207 197 208L192 209Q176 209 160 203L88 275Q75 289 56.5 289Q38 289 24 275L24 275Q11 262 11 243.5Q11 225 24 212L97 140Q91 124 91 108Q91 80 105 57Q119 34 142 20.5Q165 7 192 7ZM192 30Q171 30 153.5 40.5Q136 51 125.5 69Q115 87 115 108Q115 124 121 138Q122 142 121.5 145.5Q121 149 119 151L41 229Q35 235 35 244Q35 253 41 259Q47 265 56 265Q65 265 71 259L150 180Q156 176 162 179Q176 185 192 185L196 185Q216 184 233 173.5Q250 163 260 145.5Q270 128 270 108Q270 101 268 95L243 121Q230 134 211 134Q192 134 179 121L179 121Q166 108 166 89Q166 70 179 57L205 32Z',
    'terminal': 'M10 39Q14 35 19 35Q24 35 27 39L130 142Q134 145 134 150Q134 155 130 158L27 261Q24 265 19 265Q14 265 10.5 261.5Q7 258 7 253Q7 248 10 245L105 150L10 55Q7 52 7 47Q7 42 10 39ZM281 241Q286 241 289.5 244.5Q293 248 293 253Q293 258 289.5 261.5Q286 265 281 265L159 265Q155 265 151.5 261.5Q148 258 148 253Q148 248 151.5 244.5Q155 241 159 241Z',
    'globe': 'M150 7Q189 7 222 26Q255 45 274 78Q293 111 293 150Q293 189 274 222Q255 255 222 274Q189 293 150 293Q111 293 78 274Q45 255 26 222Q7 189 7 150Q7 111 26 78Q45 45 78 26Q111 7 150 7ZM106 162Q107 192 113 216.5Q119 241 129 255.5Q139 270 150 270Q161 270 171 255.5Q181 241 187 216.5Q193 192 194 162ZM31 162Q34 200 57.5 229Q81 258 115 269Q101 252 92.5 223.5Q84 195 82 162ZM218 162Q216 195 207.5 223.5Q199 252 185 269Q219 258 242.5 229Q266 200 269 162ZM115 31Q81 42 57.5 71Q34 100 31 138L82 138Q84 105 92.5 76.5Q101 48 115 31ZM150 30Q139 30 129 44.5Q119 59 113 83.5Q107 108 106 138L194 138Q193 108 187 83.5Q181 59 171 44.5Q161 30 150 30ZM185 31Q199 48 207.5 76.5Q216 105 218 138L269 138Q266 100 242.5 71Q219 42 185 31Z',
    'brain': 'M188 11Q208 11 222.5 25.5Q237 40 237 60L237 65L239 65Q259 65 273.5 79Q288 93 288 114Q288 135 273 149Q288 164 288 185Q288 206 273.5 220Q259 234 239 234L237 234L237 239Q237 259 222.5 273.5Q208 288 188 288Q170 287 159 276Q153 270 150 264Q147 270 141 276Q129 287 112 288Q92 288 77.5 273.5Q63 259 63 239L63 234L61 234Q41 234 26.5 220Q12 206 12 185Q12 164 27 149Q12 135 12 114Q12 93 26.5 79Q41 65 61 65L63 65L63 60Q63 40 77.5 25.5Q92 11 112 11L115 11L112 11Q129 11 141 23Q147 29 150 35Q153 29 159 23Q171 11 188 11L185 11L187 11ZM113 35Q102 35 94.5 42.5Q87 50 87 59.5Q87 69 92 76Q95 80 95 84.5Q95 89 91.5 92Q88 95 84 95.5Q80 96 76 93Q69 88 61 88Q50 88 42.5 95.5Q35 103 35 114Q35 122 40 129Q45 136 53 138Q57 140 59 143Q61 146 61 149.5Q61 153 59 156Q57 159 53 161Q45 163 40 170Q35 177 35 185L35 188Q36 198 43.5 204.5Q51 211 60 211Q69 211 76 206Q80 203 84 203.5Q88 204 91.5 207Q95 210 95 214.5Q95 219 92 223Q87 230 87 239.5Q87 249 94.5 256.5Q102 264 112.5 264Q123 264 130.5 256.5Q138 249 138 239L138 201Q138 186 127.5 174.5Q117 163 102 161Q97 161 94 157Q91 153 91.5 148.5Q92 144 95.5 140.5Q99 137 104 138L108 138L105 138Q119 140 130 148Q136 153 138 157L138 157L138 60Q138 50 130.5 42.5Q123 35 113 35ZM188 35Q177 35 169.5 42.5Q162 50 162 60L162 157L165 153Q170 148 176 144Q185 139 195 138L192 138L196 138Q201 137 204.5 140Q208 143 208.5 148Q209 153 206 157Q203 161 198 161Q183 163 172.5 174.5Q162 186 162 201L162 239Q162 249 169.5 256.5Q177 264 187.5 264Q198 264 205.5 256.5Q213 249 213 239.5Q213 230 208 223Q205 219 205 214.5Q205 210 208.5 207Q212 204 216 203.5Q220 203 224 206Q231 211 240 211Q249 211 256.5 204.5Q264 198 265 188L265 185Q265 177 260 170Q255 163 247 161Q243 159 241 156Q239 153 239 149.5Q239 146 241 143Q243 140 247 138Q255 136 260 129Q265 122 265 114Q265 103 257.5 95.5Q250 88 239 88Q231 88 224 93Q220 96 216 95.5Q212 95 208.5 92Q205 89 205 84.5Q205 80 208 76Q213 69 213 59.5Q213 50 205.5 42.5Q198 35 187 35Z',
    'sparkles': 'M111 62Q115 54 122.5 51Q130 48 137.5 50Q145 52 149 59L179 121L238 149Q247 153 249.5 161Q252 169 249.5 177Q247 185 238 189L179 216L151 276Q147 284 139 287Q131 290 123 287Q115 284 111 276L84 216L24 189Q16 185 13 177Q10 169 13 161Q16 153 24 149L84 121ZM103 135Q101 139 97 141L37 169L99 198Q102 200 103 203L131 263L160 201Q162 198 165 197L225 169L165 141Q161 139 159 135L131 75ZM232 8Q234 3 239 3Q244 3 246 8L260 40L292 54Q297 56 297 61Q297 66 292 68L260 82L246 115Q243 119 238.5 118.5Q234 118 232 114L218 82L186 68Q181 66 181 61Q181 56 186 54L218 40ZM235 47Q232 54 225 57L217 61L227 65Q233 69 235 75L239 83L244 73Q247 67 253 65L261 61L253 57Q246 54 243 47L239 39Z',
    'close-legacy': 'M150 163L218 232L232 218L163 150L232 82L218 68L150 137L82 68L68 82L137 150L68 218L82 232Z'
  };

  function svgIcon(name, size, cls){
    const ns = 'http://www.w3.org/2000/svg';
    const mk = (t) => (document.createElementNS ? document.createElementNS(ns, t) : document.createElement(t));
    const svg = mk('svg');
    const px = String(size || 16);
    svg.setAttribute('width', px);
    svg.setAttribute('height', px);
    svg.setAttribute('viewBox', '0 0 300 300');
    svg.setAttribute('fill', 'currentColor');
    svg.setAttribute('aria-hidden', 'true');
    if (cls) svg.setAttribute('class', cls);
    const p = mk('path');
    p.setAttribute('d', ICONS[name] || ICONS.sparkles);
    svg.appendChild(p);
    return svg;
  }

  function el(tag, cls, text){
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function toast(text){
    const t = $('toast');
    t.textContent = text;
    t.classList.add('show');
    clearTimeout(toast._h);
    toast._h = setTimeout(() => t.classList.remove('show'), 1800);
  }

  function updatePresenceDot(){
    const dot = $('titlePresenceDot');
    if (!dot) return;
    dot.className = 'title-presence-dot';
    if (busy) dot.classList.add('busy');
    else if (!healthOk && !sseLive) dot.classList.add('err');
    else if (healthOk || sseLive) dot.classList.add('live');
  }

  function applyTheme(theme){
    const raw = String(theme || '').trim().toLowerCase();
    const t = raw === 'dark' ? 'charcoal' : (['oled', 'charcoal', 'light'].indexOf(raw) !== -1 ? raw : 'oled');
    currentTheme = t;
    document.body.setAttribute('data-theme', t);
    if ($('themeSelect')) $('themeSelect').value = t;
    const mc = document.querySelector && document.querySelector('meta[name="theme-color"]');
    if (mc && mc.setAttribute) mc.setAttribute('content', t === 'oled' ? '#000000' : (t === 'light' ? '#FCFCFC' : '#141414'));
    document.querySelectorAll('.theme-tile').forEach((btn) => {
      btn.classList.toggle('selected', btn.dataset && btn.dataset.themeTile === t);
    });
    try { localStorage.setItem('chimera_theme', t); } catch (e) {}
  }

  function applyHue(hue, tint){
    currentHue = hue || 'default';
    currentTint = tint || 'accent';
    if (currentHue === 'default') document.body.setAttribute('data-hue', '');
    else document.body.setAttribute('data-hue', currentHue);
    document.body.setAttribute('data-tint', currentTint);
    document.querySelectorAll('.accent-swatch').forEach((btn) => {
      btn.classList.toggle('selected', btn.dataset && btn.dataset.hue === currentHue);
    });
    if ($('tintModeBtn')) {
      $('tintModeBtn').textContent = currentTint === 'bot' ? 'Bubble Tint: Bot + User' : 'Bubble Tint: User';
    }
    try {
      localStorage.setItem('chimera_hue', currentHue);
      localStorage.setItem('chimera_tint', currentTint);
    } catch (e) {}
  }

  try { applyTheme(localStorage.getItem('chimera_theme') || 'oled'); } catch (e) { applyTheme('oled'); }
  try {
    applyHue(localStorage.getItem('chimera_hue') || 'default', localStorage.getItem('chimera_tint') || 'accent');
  } catch (e) { applyHue('default', 'accent'); }

  if ($('themeSelect')) {
    $('themeSelect').addEventListener('change', () => {
      applyTheme($('themeSelect').value);
      toast('Theme: ' + currentTheme);
    });
  }
  document.querySelectorAll('.theme-tile').forEach((btn) => {
    btn.addEventListener('click', () => {
      const val = (btn.dataset && btn.dataset.themeTile) || 'oled';
      applyTheme(val);
      toast('Theme: ' + val);
    });
  });
  if ($('themeQuickBtn')) {
    $('themeQuickBtn').addEventListener('click', () => {
      const order = ['oled', 'charcoal', 'light'];
      const next = order[(order.indexOf(currentTheme) + 1) % order.length];
      applyTheme(next);
      toast('Theme: ' + next);
    });
  }
  document.querySelectorAll('.accent-swatch').forEach((btn) => {
    btn.addEventListener('click', () => {
      const h = (btn.dataset && btn.dataset.hue) || 'default';
      applyHue(h, currentTint);
      toast('Accent: ' + h);
    });
  });
  if ($('tintModeBtn')) {
    $('tintModeBtn').addEventListener('click', () => {
      applyHue(currentHue, currentTint === 'bot' ? 'accent' : 'bot');
    });
  }

  async function copyText(text){
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement('textarea');
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      toast('Copied');
    } catch (e) {
      toast('Copy failed');
    }
  }

  function switchTab(name){
    tabs.forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    document.querySelectorAll('section.panel').forEach((p) => p.classList.remove('active'));
    $('panel-' + name).classList.add('active');
  }
  tabs.forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  async function apiJson(url, opts){
    const nextOpts = Object.assign({}, opts || {});
    const hdrs = Object.assign({}, nextOpts.headers || {});
    if (webToken && !hdrs.Authorization) hdrs.Authorization = 'Bearer ' + webToken;
    if (Object.keys(hdrs).length) nextOpts.headers = hdrs;
    const res = await fetch(url, nextOpts);
    let data = {};
    try { data = await res.json(); } catch (e) { data = {error: 'Invalid server response'}; }
    return {status: res.status, data: data};
  }

  /* ---------- Safe markdown renderer (DOM nodes only) ---------- */
  const INLINE_RE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|ev_[a-f0-9]{64})/g;

  function renderInline(parent, text){
    let last = 0;
    let m;
    INLINE_RE.lastIndex = 0;
    while ((m = INLINE_RE.exec(text)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const tok = m[0];
      if (tok.startsWith('`')) {
        parent.appendChild(el('code', 'inline', tok.slice(1, -1)));
      } else if (tok.startsWith('**')) {
        parent.appendChild(el('strong', '', tok.slice(2, -2)));
      } else {
        const b = el('button', 'evchip', tok.slice(0, 15) + '...');
        b.type = 'button';
        b.title = tok;
        b.addEventListener('click', () => openEvidence(tok));
        parent.appendChild(b);
      }
      last = m.index + tok.length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function renderMarkdown(container, text){
    const lines = String(text || '').split('\n');
    let i = 0;
    let list = null;
    let listTag = '';
    while (i < lines.length) {
      const line = lines[i];
      if (line.trim().startsWith('```')) {
        const buf = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith('```')) { buf.push(lines[i]); i += 1; }
        i += 1;
        const wrap = el('div', 'codeblock');
        const pre = el('pre', '', buf.join('\n'));
        const cb = el('button', '', '');
        cb.type = 'button';
        cb.title = 'Copy code';
        cb.appendChild(svgIcon('copy', 13));
        cb.addEventListener('click', () => copyText(buf.join('\n')));
        wrap.appendChild(pre);
        wrap.appendChild(cb);
        container.appendChild(wrap);
        list = null;
        listTag = '';
        continue;
      }
      if (/^\s*(?:---|\*\*\*)\s*$/.test(line)) {
        list = null;
        listTag = '';
        container.appendChild(el('hr', 'md-hr'));
        i += 1;
        continue;
      }
      const quote = line.match(/^\s*>\s?(.*)$/);
      if (quote) {
        list = null;
        listTag = '';
        const bq = el('blockquote', 'md-quote');
        renderInline(bq, quote[1]);
        container.appendChild(bq);
        i += 1;
        continue;
      }
      const bullet = line.match(/^\s*[-*]\s+(.*)$/);
      if (bullet) {
        if (!list || listTag !== 'ul') { list = el('ul'); listTag = 'ul'; container.appendChild(list); }
        const li = el('li');
        renderInline(li, bullet[1]);
        list.appendChild(li);
        i += 1;
        continue;
      }
      const ordered = line.match(/^\s*\d+\.\s+(.*)$/);
      if (ordered) {
        if (!list || listTag !== 'ol') { list = el('ol'); listTag = 'ol'; container.appendChild(list); }
        const li = el('li');
        renderInline(li, ordered[1]);
        list.appendChild(li);
        i += 1;
        continue;
      }
      list = null;
      listTag = '';
      if (line.trim() === '') { i += 1; continue; }
      const heading = line.match(/^#{1,6}\s+(.*)$/);
      const p = el('p');
      if (heading) {
        const s = el('strong');
        renderInline(s, heading[1]);
        p.appendChild(s);
      } else {
        renderInline(p, line);
      }
      container.appendChild(p);
      i += 1;
    }
  }

  /* ---------- Health ---------- */
  async function refreshHealth(){
    try {
      const r = await apiJson('/api/health');
      const d = r.data || {};
      healthOk = Boolean(d.ok);
      const badge = $('healthBadge');
      badge.textContent = (d.ok ? 'OK' : 'WARN') + ' | ' + (d.rss_mb || 0) + ' MB';
      badge.className = 'badge ' + (d.ok ? 'ok' : 'err');
      $('providerChip').textContent = (d.provider || '?') + ' / ' + (d.model || '?');
    } catch (e) {
      healthOk = false;
      $('healthBadge').textContent = 'Offline';
      $('healthBadge').className = 'badge err';
    }
    updatePresenceDot();
  }

  /* ---------- Chat ---------- */
  function updateWelcome(){
    $('welcome').style.display = $('chatFeed').children.length ? 'none' : 'flex';
  }

  function updateBubbleShapes(){
    const feed = $('chatFeed');
    const kids = feed.children || [];
    const msgs = [];
    for (let i = 0; i < kids.length; i++) {
      const k = kids[i];
      if (k && k.classList && k.classList.contains('msg')) {
        msgs.push(k);
      }
    }
    for (let i = 0; i < msgs.length; i++) {
      const cur = msgs[i];
      const role = cur.dataset ? cur.dataset.role : '';
      const isErr = cur.classList.contains('error') || role === 'error';
      const prevSame = i > 0 && msgs[i - 1].dataset && msgs[i - 1].dataset.role === role;
      const nextSame = i + 1 < msgs.length && msgs[i + 1].dataset && msgs[i + 1].dataset.role === role;
      cur.classList.remove('tuck-first', 'tuck-middle', 'tuck-last', 'turn-break');
      if (isErr) {
        if (i > 0 && !prevSame) cur.classList.add('turn-break');
        continue;
      }
      if (prevSame && nextSame) cur.classList.add('tuck-middle');
      else if (!prevSame && nextSame) cur.classList.add('tuck-first');
      else if (prevSame && !nextSame) cur.classList.add('tuck-last');
      if (i > 0 && !prevSame) cur.classList.add('turn-break');
    }
  }

  function updateJumpPill(){
    const sc = $('chatScroll');
    const btn = $('jumpBottomBtn');
    if (!sc || !btn) return;
    const ch = sc.clientHeight || 0;
    const sh = sc.scrollHeight || 0;
    const st = sc.scrollTop || 0;
    const away = ch > 0 && (sh - st - ch) > 48;
    btn.classList.toggle('visible', away);
  }

  function appendChatMsg(role, text){
    const feed = $('chatFeed');
    const div = el('div', 'msg ' + role);
    if (div.dataset) div.dataset.role = role;
    if (role === 'assistant') {
      renderMarkdown(div, text);
    } else {
      div.appendChild(document.createTextNode(text));
    }
    const meta = el('div', 'meta');
    const who = role === 'user' ? 'You' : (role === 'error' ? 'Error' : 'Chimera');
    meta.appendChild(el('span', '', who + ' · ' + new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})));
    if (role === 'assistant') {
      const cb = el('button', 'icon-mini-btn', '');
      cb.type = 'button';
      cb.title = 'Copy reply';
      cb.appendChild(svgIcon('copy', 12));
      cb.appendChild(el('span', '', 'Copy'));
      cb.addEventListener('click', () => copyText(text));
      meta.appendChild(cb);
    }
    div.appendChild(meta);
    feed.appendChild(div);
    updateBubbleShapes();
    updateWelcome();
    const sc = $('chatScroll');
    sc.scrollTop = sc.scrollHeight;
    updateJumpPill();
  }

  async function refreshChatHistory(){
    const r = await apiJson('/api/chat/history');
    $('chatFeed').textContent = '';
    ((r.data && r.data.messages) || []).forEach((m) => {
      appendChatMsg(m.role || 'assistant', m.content || '');
    });
    updateWelcome();
    updateJumpPill();
  }

  function setLive(text, iconName){
    const box = $('liveActivity');
    const orb = $('liveOrb');
    if (text) {
      $('liveText').textContent = text;
      if (orb) {
        orb.textContent = '';
        orb.appendChild(svgIcon(iconName || 'brain', 16));
      }
      box.classList.add('on');
    } else {
      box.classList.remove('on');
    }
    updatePresenceDot();
  }

  function syncSendIcon(){
    const disc = $('sendDisc');
    if (!disc) return;
    disc.textContent = '';
    disc.appendChild(svgIcon(busy ? 'stop-circle-filled' : 'arrow-up', 18));
  }

  function autoGrow(){
    const ta = $('chatPrompt');
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 240) + 'px';
    if ($('sendBtn')) {
      $('sendBtn').classList.toggle('is-empty', !String(ta.value || '').trim());
    }
  }

  async function sendPrompt(text){
    if (busy) return;
    const clean = String(text || '').trim();
    if (!clean) return;
    busy = true;
    $('sendBtn').disabled = true;
    syncSendIcon();
    appendChatMsg('user', clean);
    $('chatPrompt').value = '';
    autoGrow();
    setLive('Thinking...', 'brain');
    try {
      const r = await apiJson('/api/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({prompt: clean})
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
      busy = false;
      $('sendBtn').disabled = false;
      syncSendIcon();
      setLive('');
    }
  }

  $('newChatBtn').addEventListener('click', async () => {
    if (busy) return;
    await apiJson('/api/chat/reset', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
    $('chatFeed').textContent = '';
    updateWelcome();
    updateJumpPill();
    renderChecklist([]);
    toast('New chat started');
  });

  if ($('chatScroll')) $('chatScroll').addEventListener('scroll', updateJumpPill);
  if ($('jumpBottomBtn')) {
    $('jumpBottomBtn').addEventListener('click', () => {
      const sc = $('chatScroll');
      if (!sc) return;
      if (sc.scrollTo) sc.scrollTo({top: sc.scrollHeight, behavior: 'smooth'});
      else sc.scrollTop = sc.scrollHeight;
      updateJumpPill();
    });
  }

  $('sendBtn').addEventListener('click', () => sendPrompt($('chatPrompt').value));
  $('chatPrompt').addEventListener('input', autoGrow);
  $('chatPrompt').addEventListener('keydown', (e) => {
    const coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || (!e.shiftKey && !coarse))) {
      e.preventDefault();
      sendPrompt($('chatPrompt').value);
    }
  });
  document.querySelectorAll('.chip').forEach((c) => {
    c.addEventListener('click', () => sendPrompt(c.dataset.prompt || ''));
  });

  /* ---------- Live steps ---------- */
  function eventCategory(ev){
    const t = ev.type || '';
    if (t === 'chat_error' || (t === 'tool_result' && ev.ok === false)) return 'errors';
    if (t === 'tool_call' || t === 'tool_result') return 'tools';
    if (t === 'capabilities_selected' || t === 'capabilities_hot_mounted' || t === 'turn_start' || t === 'promise_intercepted' || t === 'provider_changed') return 'router';
    return 'other';
  }

  function eventSummary(ev){
    const t = ev.type || 'event';
    const n = (a) => (Array.isArray(a) ? a.length : 0);
    if (t === 'capabilities_selected') return 'Router picked ' + n(ev.selected_tools) + ' tools, ' + n(ev.selected_skills) + ' skills, ' + n(ev.selected_mcp) + ' MCP (' + (ev.execution_mode || 'solo') + ')';
    if (t === 'capabilities_hot_mounted') return 'Hot-mounted +' + n(ev.tools) + ' tools, +' + n(ev.skills) + ' skills, +' + n(ev.mcp) + ' MCP';
    if (t === 'turn_start') return 'Turn ' + (ev.step || '?') + '/' + (ev.max_turns || '?') + ' on ' + (ev.provider || '') + '/' + (ev.model || '');
    if (t === 'tool_call') return 'Calling ' + (ev.tool || '?');
    if (t === 'tool_result') return (ev.tool || '?') + (ev.ok === false ? ' failed' : ' finished');
    if (t === 'steps_updated') return 'Checklist updated (' + n(ev.steps) + ' steps)';
    if (t === 'final_answer') return 'Final answer ready';
    if (t === 'chat_error') return 'Error: ' + (ev.error || 'unknown');
    if (t === 'promise_intercepted') return 'Forced tool execution (unfulfilled promise)';
    if (t === 'provider_changed') return 'Provider -> ' + (ev.provider || '') + ' / ' + (ev.model || '');
    return t;
  }

  function buildEventItem(ev){
    const box = el('div', 'item card-chrome tool-group');
    const hdr = el('div', 'card-header-row');
    const meta = el('div', 'meta');
    const cat = eventCategory(ev);
    let badgeCls = 'status-badge';
    let tagCls = 'tag';
    if (cat === 'router') { badgeCls += ' status-skipped'; tagCls += ' router'; }
    else if (cat === 'tools') { badgeCls += ' status-in_progress'; tagCls += ' tool'; }
    else if (cat === 'errors') { badgeCls += ' status-failed'; tagCls += ' err'; }
    else { badgeCls += ' status-done'; tagCls += ' ok'; }
    meta.appendChild(el('span', badgeCls + ' ' + tagCls, ev.type || 'event'));
    meta.appendChild(el('span', '', '#' + (ev.id || '-') + ' · ' + (ev.timestamp || '')));
    hdr.appendChild(meta);
    box.appendChild(hdr);
    box.appendChild(el('div', '', eventSummary(ev)));
    const det = el('details', 'tools-disclosure');
    const sum = el('summary');
    sum.appendChild(svgIcon('chevron-down', 14));
    sum.appendChild(el('span', '', 'Raw data'));
    det.appendChild(sum);
    const inset = el('div', 'card-inset-group');
    inset.appendChild(el('pre', '', JSON.stringify(ev, null, 2)));
    det.appendChild(inset);
    box.appendChild(det);
    return box;
  }

  function renderEvents(){
    const feed = $('eventsFeed');
    feed.textContent = '';
    const shown = allEvents.filter((ev) => eventFilter === 'all' || eventCategory(ev) === eventFilter);
    if (!shown.length) {
      feed.appendChild(el('div', 'empty', 'No events yet. Send a chat message to see live router and tool steps.'));
    }
    shown.slice(-300).forEach((ev) => feed.appendChild(buildEventItem(ev)));
    feed.scrollTop = feed.scrollHeight;
    $('stepsCount').textContent = String(allEvents.length);
  }

  function pushEvent(ev){
    allEvents.push(ev);
    if (allEvents.length > 500) allEvents.shift();
    renderEvents();
  }

  async function refreshEventsHistory(){
    const r = await apiJson('/api/events/history');
    allEvents = (r.data && r.data.events) || [];
    renderEvents();
  }

  document.querySelectorAll('#eventFilters button').forEach((b) => {
    b.addEventListener('click', () => {
      eventFilter = b.dataset.filter || 'all';
      document.querySelectorAll('#eventFilters button').forEach((x) => x.classList.toggle('active', x === b));
      renderEvents();
    });
  });

  function liveFromEvent(ev){
    if (!busy) return;
    const t = ev.type;
    if (t === 'capabilities_selected') setLive('Router: ' + (ev.selected_tools || []).length + ' tools selected', 'sparkles');
    else if (t === 'turn_start') setLive('Step ' + ev.step + '/' + ev.max_turns + ' thinking...', 'brain');
    else if (t === 'tool_call') {
      const tn = String(ev.tool || '');
      const ic = tn.indexOf('shell') !== -1 || tn.indexOf('run') !== -1 ? 'terminal' : (tn.indexOf('web') !== -1 || tn.indexOf('search') !== -1 ? 'globe' : 'wrench');
      setLive('Running ' + ev.tool + '...', ic);
    }
    else if (t === 'tool_result') setLive((ev.tool || 'tool') + (ev.ok === false ? ' failed' : ' done'), ev.ok === false ? 'exclamation-circle' : 'check-circle');
    else if (t === 'capabilities_hot_mounted') setLive('Mounted extra capabilities', 'sparkles');
  }

  /* ---------- Checklist ---------- */
  const STATUS_ICON_NAME = {done: 'check-circle', in_progress: 'clock', pending: 'clock', skipped: 'chevron-right', failed: 'x-circle'};

  function renderChecklist(steps){
    const box = $('checklistBox');
    box.textContent = '';
    const list = steps || [];
    $('checklistCount').textContent = String(list.length);
    if (!list.length) {
      $('checklistBar').style.width = '0%';
      $('checklistSummary').textContent = 'No steps yet.';
      const emptyCard = el('div', 'approval-card card-chrome');
      emptyCard.appendChild(el('div', 'empty', 'No checklist steps recorded yet.'));
      box.appendChild(emptyCard);
      return;
    }
    const done = list.filter((s) => s.status === 'done').length;
    $('checklistBar').style.width = Math.round((done / list.length) * 100) + '%';
    $('checklistSummary').textContent = done + ' of ' + list.length + ' done';

    const card = el('div', 'approval-card card-chrome');
    const hdr = el('div', 'card-header-row');
    const ttl = el('div', 'card-title');
    ttl.appendChild(svgIcon('list-checks', 18));
    ttl.appendChild(el('span', '', 'Execution Steps'));
    hdr.appendChild(ttl);
    hdr.appendChild(el('span', 'status-badge ' + (done === list.length ? 'status-done' : 'status-in_progress'), done + '/' + list.length));
    card.appendChild(hdr);

    const group = el('div', 'card-inset-group');
    list.forEach((s) => {
      const row = el('div', 'approval-row');
      const st = s.status || 'pending';
      const badge = el('span', 'status-pill status-' + st);
      badge.appendChild(svgIcon(STATUS_ICON_NAME[st] || 'clock', 13));
      badge.appendChild(el('span', '', st.replace('_', ' ')));
      row.appendChild(badge);
      row.appendChild(el('span', 'grow', s.title || ''));
      group.appendChild(row);
    });
    card.appendChild(group);
    box.appendChild(card);
  }

  async function refreshChecklist(){
    const r = await apiJson('/api/checklist');
    renderChecklist((r.data && r.data.steps) || []);
  }

  /* ---------- Vault, Memory, Schedules & BottomSheetModal ---------- */
  function toggleSheet(open){
    sheetExpanded = typeof open === 'boolean' ? open : !sheetExpanded;
    if ($('inspectorSheet')) $('inspectorSheet').classList.toggle('expanded', sheetExpanded);
    if ($('sheetScrim')) $('sheetScrim').classList.toggle('open', sheetExpanded);
    if ($('expandVaultBtn')) {
      $('expandVaultBtn').textContent = '';
      $('expandVaultBtn').appendChild(svgIcon(sheetExpanded ? 'close-legacy' : 'chevrons-up-down', 14));
      $('expandVaultBtn').appendChild(el('span', '', sheetExpanded ? ' Close' : ' Expand'));
    }
  }
  if ($('expandVaultBtn')) $('expandVaultBtn').addEventListener('click', () => toggleSheet());
  if ($('sheetScrim')) $('sheetScrim').addEventListener('click', () => toggleSheet(false));
  if (typeof document.addEventListener === 'function') {
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && sheetExpanded) toggleSheet(false);
    });
  }

  function vaultText(data){
    if (data && typeof data.content === 'string') return data.content;
    if (data && typeof data.payload_text === 'string') return data.payload_text;
    return JSON.stringify(data, null, 2);
  }

  async function inspect(title, url){
    $('vaultTitle').textContent = title;
    $('vaultViewer').textContent = 'Loading...';
    const d = await apiJson(url);
    vaultCurrentText = vaultText(d.data);
    $('vaultViewer').textContent = vaultCurrentText;
  }

  async function openEvidence(id){
    switchTab('artifacts');
    await inspect('Evidence ' + id.slice(0, 18) + '...', '/api/evidence/' + encodeURIComponent(id));
    toggleSheet(true);
  }

  function renderVault(){
    const q = $('vaultSearch').value.trim().toLowerCase();
    const aBox = $('artifactsList');
    aBox.textContent = '';
    const arts = artifactsData.filter((a) => !q || String(a.name || '').toLowerCase().includes(q));
    if (!arts.length) aBox.appendChild(el('div', 'empty', 'No artifacts'));
    arts.forEach((a) => {
      const btn = el('button', 'vaultbtn inset-nav-row');
      btn.type = 'button';
      btn.appendChild(el('span', 'grow', a.name + ' (' + a.bytes + ' B)'));
      btn.appendChild(svgIcon('chevron-right', 14));
      btn.addEventListener('click', () => inspect(a.name, '/api/artifacts/' + encodeURIComponent(a.name)));
      aBox.appendChild(btn);
    });
    const eBox = $('evidenceList');
    eBox.textContent = '';
    const evs = evidenceData.filter((ev) => !q || (String(ev.operation || '') + ' ' + String(ev.evidence_id || '')).toLowerCase().includes(q));
    if (!evs.length) eBox.appendChild(el('div', 'empty', 'No evidence'));
    evs.forEach((ev) => {
      const btn = el('button', 'vaultbtn inset-nav-row');
      btn.type = 'button';
      btn.appendChild(el('span', 'grow', (ev.operation || 'ev') + ': ' + String(ev.evidence_id || '').slice(0, 18) + '...'));
      btn.appendChild(svgIcon('chevron-right', 14));
      btn.addEventListener('click', () => inspect('Evidence ' + String(ev.evidence_id || '').slice(0, 18) + '...', '/api/evidence/' + encodeURIComponent(ev.evidence_id)));
      eBox.appendChild(btn);
    });
    $('vaultCount').textContent = String(artifactsData.length + evidenceData.length);
  }

  async function refreshMemory(){
    const r = await apiJson('/api/memory');
    const box = $('memoryList');
    box.textContent = '';
    const facts = (r.data && r.data.facts) || [];
    if (!facts.length) { box.appendChild(el('div', 'empty', 'No memory facts')); return; }
    facts.slice(0, 20).forEach((f) => {
      const it = el('div', 'inset-nav-row');
      const wrap = el('span', 'grow');
      wrap.appendChild(el('strong', '', f.key + ': '));
      wrap.appendChild(document.createTextNode(String(f.value || '')));
      it.appendChild(wrap);
      box.appendChild(it);
    });
  }

  async function refreshSchedules(){
    const r = await apiJson('/api/schedules');
    const box = $('schedulesList');
    box.textContent = '';
    const list = (r.data && r.data.schedules) || [];
    if (!list.length) { box.appendChild(el('div', 'empty', 'No schedules')); return; }
    list.forEach((s) => {
      const it = el('div', 'inset-nav-row');
      const st = s.status || 'ACTIVE';
      it.appendChild(el('span', 'status-badge ' + (st === 'ACTIVE' ? 'status-done' : 'status-pending'), st));
      it.appendChild(el('span', 'grow', (s.cron || (s.delay_seconds + 's')) + ' · ' + (s.prompt || '')));
      if (s.status === 'ACTIVE') {
        const cb = el('button', 'secondary small', 'Cancel');
        cb.type = 'button';
        cb.addEventListener('click', async () => {
          await apiJson('/api/schedules', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({action: 'cancel', schedule_id: s.schedule_id})
          });
          refreshSchedules();
          toast('Schedule cancelled');
        });
        it.appendChild(cb);
      }
      box.appendChild(it);
    });
  }

  async function refreshVault(){
    const [arts, evs] = await Promise.all([apiJson('/api/artifacts'), apiJson('/api/evidence')]);
    artifactsData = (arts.data && arts.data.artifacts) || [];
    evidenceData = (evs.data && evs.data.evidence) || [];
    renderVault();
    refreshMemory();
    refreshSchedules();
  }

  $('addMemBtn').addEventListener('click', async () => {
    const k = $('memKey').value.trim();
    const v = $('memVal').value.trim();
    if (!k || !v) return;
    await apiJson('/api/memory', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({key: k, value: v})
    });
    $('memKey').value = '';
    $('memVal').value = '';
    refreshMemory();
    toast('Fact saved');
  });

  $('addSchedBtn').addEventListener('click', async () => {
    const cron = $('schedCron').value.trim();
    const prompt = $('schedPrompt').value.trim();
    if (!cron || !prompt) return;
    const r = await apiJson('/api/schedules', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action: 'create', cron: cron, prompt: prompt})
    });
    if (r.status === 200 && r.data.ok) {
      $('schedCron').value = '';
      $('schedPrompt').value = '';
      refreshSchedules();
      toast('Schedule added');
    } else {
      toast('Error: ' + ((r.data && r.data.error) || r.status));
    }
  });

  $('vaultSearch').addEventListener('input', renderVault);
  $('copyVaultBtn').addEventListener('click', () => { if (vaultCurrentText) copyText(vaultCurrentText); });

  /* ---------- Provider, Instructions & Capabilities ---------- */
  async function refreshProviders(){
    const r = await apiJson('/api/providers');
    const d = r.data || {};
    providersInfo = d;
    const sel = $('providerSelect');
    sel.textContent = '';
    (d.supported_providers || []).forEach((p) => {
      const opt = el('option', '', p);
      opt.value = p;
      if (p === d.active_provider) opt.selected = true;
      sel.appendChild(opt);
    });
    const pills = $('providerPills');
    pills.textContent = '';
    const ready = d.ready_providers || [];
    (d.supported_providers || []).filter((p) => p !== 'auto').forEach((p) => {
      const isReady = ready.indexOf(p) !== -1;
      pills.appendChild(el('span', 'status-badge ' + (isReady ? 'status-done' : 'status-pending'), p + (isReady ? ' · ready' : ' · no key')));
    });
    $('routeModeSelect').value = d.route_mode || 'heuristic';
    $('modelInput').value = d.active_model || '';
    $('baseUrlInput').value = d.active_base_url || '';
    $('providerStatus').textContent = (d.active_provider || '') + ' / ' + (d.active_model || '');
    $('providerChip').textContent = (d.active_provider || '?') + ' / ' + (d.active_model || '?');
  }

  async function refreshInstructions(){
    const r = await apiJson('/api/instructions');
    if (r.data && typeof r.data.instructions === 'string') {
      $('instructionsInput').value = r.data.instructions;
    }
  }

  async function refreshCapabilities(){
    const q = $('capSearch').value.trim();
    const r = await apiJson('/api/capabilities?q=' + encodeURIComponent(q));
    const d = r.data || {};
    const box = $('capList');
    box.textContent = '';
    const cnt = d.counts || {};
    box.appendChild(el('div', 'inset-nav-row', 'Catalog: ' + (cnt.tools || 0) + ' tools · ' + (cnt.skills || 0) + ' skills · ' + (cnt.mcp || 0) + ' REA MCP'));
    (d.tools || []).slice(0, 12).forEach((t) => {
      const it = el('div', 'inset-nav-row');
      it.appendChild(el('span', 'tag router', 'tool'));
      it.appendChild(el('span', 'grow', t.name + ' — ' + t.description));
      it.appendChild(svgIcon('chevron-right', 14));
      box.appendChild(it);
    });
    (d.skills || []).slice(0, 8).forEach((s) => {
      const it = el('div', 'inset-nav-row');
      it.appendChild(el('span', 'tag ok', 'skill'));
      it.appendChild(el('span', 'grow', s.name + ' — ' + s.description));
      it.appendChild(svgIcon('chevron-right', 14));
      box.appendChild(it);
    });
    (d.mcp || []).slice(0, 10).forEach((m) => {
      const it = el('div', 'inset-nav-row');
      it.appendChild(el('span', 'tag tool', 'mcp'));
      it.appendChild(el('span', 'grow', m.name + ' — ' + m.description));
      it.appendChild(svgIcon('chevron-right', 14));
      box.appendChild(it);
    });
  }

  $('capSearch').addEventListener('input', refreshCapabilities);
  $('saveInstructionsBtn').addEventListener('click', async () => {
    const r = await apiJson('/api/instructions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({instructions: $('instructionsInput').value})
    });
    toast(r.status === 200 ? 'Instructions saved' : 'Save failed');
  });

  $('providerSelect').addEventListener('change', () => {
    const p = $('providerSelect').value;
    const dm = (providersInfo.default_models || {})[p];
    $('modelInput').value = dm || '';
    $('baseUrlInput').value = '';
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
      toast('Provider updated');
      await Promise.all([refreshHealth(), refreshProviders()]);
    } else {
      $('providerStatus').textContent = 'Error: ' + (d.error || r.status);
      toast('Provider update failed');
    }
  });

  $('refreshChatBtn').addEventListener('click', refreshChatHistory);
  $('refreshEventsBtn').addEventListener('click', refreshEventsHistory);
  $('refreshChecklistBtn').addEventListener('click', refreshChecklist);
  $('refreshVaultBtn').addEventListener('click', refreshVault);

  let activeES = null;
  function startSSE(){
    if (typeof EventSource === 'undefined') return;
    if (activeES && typeof activeES.close === 'function') {
      try { activeES.close(); } catch (e) {}
    }
    const sseUrl = webToken ? ('/api/events' + '?token=' + encodeURIComponent(webToken)) : '/api/events';
    const es = new EventSource(sseUrl);
    activeES = es;
    es.onopen = () => {
      sseLive = true;
      $('sseBadge').textContent = 'SSE: live';
      $('sseBadge').className = 'badge ok';
      updatePresenceDot();
    };
    es.onerror = () => {
      sseLive = false;
      $('sseBadge').textContent = 'SSE: reconnecting';
      $('sseBadge').className = 'badge err';
      updatePresenceDot();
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
          pushEvent(parsed);
          liveFromEvent(parsed);
          if (t === 'steps_updated' && parsed.steps) renderChecklist(parsed.steps);
          if (t === 'provider_changed') refreshProviders();
        } catch (e) {}
      });
    });
  }

  if ($('webTokenInput')) $('webTokenInput').value = webToken;
  if ($('saveTokenBtn')) {
    $('saveTokenBtn').addEventListener('click', async () => {
      webToken = ($('webTokenInput') ? $('webTokenInput').value : '').trim();
      try {
        if (typeof sessionStorage !== 'undefined' && sessionStorage) {
          if (webToken) sessionStorage.setItem('chimera_web_token', webToken);
          else sessionStorage.removeItem('chimera_web_token');
        }
      } catch (e) {}
      toast(webToken ? 'Token saved' : 'Token cleared');
      startSSE();
      await Promise.all([refreshHealth(), refreshProviders(), refreshInstructions(), refreshCapabilities(), refreshChatHistory(), refreshEventsHistory(), refreshChecklist(), refreshVault()]);
    });
  }

  refreshHealth();
  refreshProviders();
  refreshInstructions();
  refreshCapabilities();
  refreshChatHistory();
  refreshEventsHistory();
  refreshChecklist();
  refreshVault();
  startSSE();
  setInterval(refreshHealth, 15000);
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
        is_termux: Optional[bool] = None,
    ) -> None:
        termux_mode = is_termux_environment() if is_termux is None else bool(is_termux)
        worker_cap = TERMUX_MAX_WORKERS if termux_mode else 32
        rss_cap = float(TERMUX_DEFAULT_MAX_RSS_MB) if termux_mode else 16384.0
        cap_label = " (Termux cap)" if termux_mode else ""

        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1 or max_workers > worker_cap:
            raise ValueError(
                f"max_workers must be in 1..{worker_cap}{cap_label}, got {max_workers!r}"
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
        self.is_termux = termux_mode
        self.max_workers = int(max_workers)
        self.max_rss_mb = float(max_rss_mb)
        self.max_rss_int = (
            max(1, min(TERMUX_DEFAULT_MAX_RSS_MB, math.ceil(self.max_rss_mb)))
            if termux_mode
            else max(1, math.ceil(self.max_rss_mb))
        )
        self.default_max_turns = int(max_turns)
        self.llm_timeout = float(llm_timeout)
        self.max_tokens = int(max_tokens)
        self.use_native_tools = bool(use_native_tools)

        ok_cfg, reasons = QualityGateController(
            max_workers=self.max_workers,
            max_rss_mb=self.max_rss_int,
            is_termux=termux_mode,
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

    def reset_chat(self) -> dict[str, Any]:
        with self._chat_lock:
            self.loop.reset()
            with self._meta_lock:
                self._turns.clear()
            try:
                self._persist_checklist([])
            except OSError:
                pass
        self.sse_hub.publish("chat_reset", {"messages": []})
        return {"ok": True, "messages": []}

    def get_capabilities_payload(self, *, query: str = "") -> dict[str, Any]:
        q = (query or "").strip().lower()
        idx = self.loop.router.index
        tools = [
            {"name": e.name, "description": e.description[:140]}
            for e in sorted(idx.tools.values(), key=lambda x: x.name)
            if not q or q in e.name.lower() or q in e.description.lower()
        ]
        skills = [
            {"name": e.name, "description": e.description[:140]}
            for e in sorted(idx.skills.values(), key=lambda x: x.name)
            if not q or q in e.name.lower() or q in e.description.lower()
        ]
        mcp = [
            {"name": e.name, "description": e.description[:140]}
            for e in sorted(idx.mcp_tools.values(), key=lambda x: x.name)
            if not q or q in e.name.lower() or q in e.description.lower()
        ]
        return {
            "ok": True,
            "query": query,
            "counts": idx.counts(),
            "tools": tools[:60],
            "skills": skills[:60],
            "mcp": mcp[:80],
        }

    def list_memory_facts(self) -> dict[str, Any]:
        facts = self.harness.fact_extractor.list_facts()
        return {"ok": True, "count": len(facts), "facts": facts}

    def save_memory_fact(self, payload: Any) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, Mapping):
            return 400, {"ok": False, "error": "JSON body must be an object"}
        key = str(payload.get("key") or "").strip()
        val = str(payload.get("value") or "").strip()
        if not key or not val:
            return 400, {"ok": False, "error": "key and value are required"}
        res = self.harness.fact_extractor.ingest_fact(key, val, provenance="user_direct")
        return 200, {"ok": bool(res.get("stored", True)), **res}

    def list_schedules_payload(self) -> dict[str, Any]:
        return self.loop.schedules.list_all()

    def mutate_schedule(self, payload: Any) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, Mapping):
            return 400, {"ok": False, "error": "JSON body must be an object"}
        act = str(payload.get("action") or "create").strip().lower()
        try:
            if act == "create":
                res = self.loop.schedules.create(
                    str(payload.get("prompt") or ""),
                    cron=payload.get("cron"),
                    delay_seconds=payload.get("delay_seconds"),
                )
                return 200, res
            if act == "cancel":
                sid = str(payload.get("schedule_id") or "").strip()
                if not sid:
                    return 400, {"ok": False, "error": "schedule_id is required"}
                res = self.loop.schedules.cancel(sid)
                return (200 if res.get("ok") else 404), res
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        return 400, {"ok": False, "error": f"Unknown schedule action: {act!r}"}

    def get_instructions_payload(self) -> dict[str, Any]:
        with self._meta_lock:
            return {"ok": True, "instructions": self.loop.system_prompt_extra or ""}

    def update_instructions(self, payload: Any) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, Mapping) or "instructions" not in payload:
            return 400, {"ok": False, "error": "instructions field is required"}
        raw = str(payload.get("instructions") or "").strip()
        if len(raw) > 4000:
            raw = raw[:4000]
        with self._meta_lock:
            self.loop.system_prompt_extra = raw or None
        return 200, {"ok": True, "instructions": raw}

    def get_health_payload(
        self,
        *,
        host: str,
        port: int,
        auth_required: Optional[bool] = None,
    ) -> tuple[int, dict[str, Any]]:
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
        if auth_required is not None:
            payload["auth_required"] = bool(auth_required)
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
                    target_model = (
                        os.environ.get("HERMES_API_MODEL", "").strip() or None
                        if target_provider == "hermes"
                        else DEFAULT_PROVIDER_MODELS.get(target_provider)
                    ) or DEFAULT_PROVIDER_MODELS.get(target_provider)
                else:
                    target_model = cur_model

                if req_base_url is not None:
                    target_base_url: Optional[str] = req_base_url
                elif target_provider == "auto":
                    target_base_url = None
                elif provider_changed:
                    target_base_url = (
                        os.environ.get("HERMES_API_BASE_URL", "").strip() or None
                        if target_provider == "hermes"
                        else DEFAULT_PROVIDER_BASE_URLS.get(target_provider)
                    ) or DEFAULT_PROVIDER_BASE_URLS.get(target_provider)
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
        auth_token: Optional[str] = None,
    ) -> None:
        self.chimera_session = session
        self.stop_event = stop_event
        self.max_connections = int(max_connections)
        self.request_timeout = float(request_timeout)
        self.sse_timeout = float(sse_timeout)
        self.auth_token: Optional[str] = (auth_token or "").strip() or None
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


def _resolve_static_asset_path(
    raw_suffix: str,
    assets_root: Path = _STATIC_ASSETS_DIR,
) -> tuple[Optional[Path], Optional[tuple[int, str]]]:
    if not raw_suffix:
        return None, (404, "Asset not found")
    low = raw_suffix.lower()
    if (
        raw_suffix.startswith("/")
        or raw_suffix.endswith("/")
        or "//" in raw_suffix
        or ".." in raw_suffix
        or "\\" in raw_suffix
        or "\x00" in raw_suffix
        or "%2e" in low
        or "%2f" in low
        or "%5c" in low
        or "%00" in low
        or "%25" in low
    ):
        return None, (400, "Invalid asset path")
    decoded = unquote(raw_suffix)
    if (
        not decoded
        or decoded.startswith("/")
        or decoded.endswith("/")
        or "//" in decoded
        or ".." in decoded
        or "\\" in decoded
        or "\x00" in decoded
    ):
        return None, (400, "Invalid asset path")
    segments = decoded.split("/")
    for seg in segments:
        if _is_raw_traversal_suffix(seg) or seg.startswith("."):
            return None, (400, "Invalid asset path")
    root_resolved = assets_root.resolve()
    cur = root_resolved
    for seg in segments:
        cur = cur / seg
        if cur.is_symlink():
            return None, (403, "Symlink asset path not allowed")
    try:
        resolved = cur.resolve()
        common = os.path.commonpath([str(root_resolved), str(resolved)])
    except (OSError, ValueError):
        return None, (403, "Invalid asset path")
    if common != str(root_resolved) or resolved == root_resolved:
        return None, (403, "Asset path escaped assets root")
    if resolved.suffix.lower() not in _STATIC_ASSET_MIME_TYPES or not resolved.is_file():
        return None, (404, f"Asset not found: {decoded}")
    return resolved, None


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
        cache_control: str = "no-store",
        extra_headers: Optional[Mapping[str, str]] = None,
        send_body: bool = True,
    ) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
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
            "/index.html",
            "/ui",
            "/chat",
            "/favicon.ico",
            "/api/health",
            "/api/providers",
            "/api/chat/history",
            "/api/events",
            "/api/events/history",
            "/api/checklist",
            "/api/artifacts",
            "/api/evidence",
            "/api/capabilities",
        ):
            return ("GET", "HEAD")
        if raw_path in ("/api/provider", "/api/chat", "/api/chat/reset"):
            return ("POST",)
        if raw_path in ("/api/memory", "/api/schedules", "/api/instructions"):
            return ("GET", "HEAD", "POST")
        if (
            raw_path.startswith("/api/artifacts/")
            or raw_path.startswith("/api/evidence/")
            or raw_path.startswith("/assets/")
        ):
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

    def _is_authorized(self, raw_path: str, query: Mapping[str, list[str]]) -> bool:
        expected = getattr(self.server, "auth_token", None)
        if not expected:
            return True
        candidate: Optional[str] = None
        auth_hdr = self.headers.get("Authorization")
        if isinstance(auth_hdr, str):
            parts = auth_hdr.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                candidate = parts[1].strip()
        if not candidate:
            x_hdr = self.headers.get("X-Chimera-Token")
            if isinstance(x_hdr, str) and x_hdr.strip():
                candidate = x_hdr.strip()
        if not candidate and raw_path == "/api/events":
            tok_vals = query.get("token")
            if tok_vals and isinstance(tok_vals[0], str) and tok_vals[0].strip():
                candidate = tok_vals[0].strip()
        if not candidate:
            return False
        return hmac.compare_digest(
            candidate.encode("utf-8"), expected.encode("utf-8")
        )

    def _send_unauthorized(self, *, send_body: bool = True) -> None:
        self._send_json(
            401,
            {"ok": False, "error": "Unauthorized"},
            extra_headers={"WWW-Authenticate": 'Bearer realm="chimera"'},
            send_body=send_body,
        )

    def _handle_non_get(self, method: str) -> None:
        parsed = urlsplit(self.path)
        raw_path = parsed.path
        query = parse_qs(parsed.query)
        if not self._is_authorized(raw_path, query):
            self._send_unauthorized()
            return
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

        if method == "POST" and raw_path == "/api/chat/reset":
            self._send_json(200, self.server.chimera_session.reset_chat())
            return

        if method == "POST" and raw_path == "/api/memory":
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(err[0], {"ok": False, "error": err[1]})
                return
            st, pl = self.server.chimera_session.save_memory_fact(body)
            self._send_json(st, pl)
            return

        if method == "POST" and raw_path == "/api/schedules":
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(err[0], {"ok": False, "error": err[1]})
                return
            st, pl = self.server.chimera_session.mutate_schedule(body)
            self._send_json(st, pl)
            return

        if method == "POST" and raw_path == "/api/instructions":
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(err[0], {"ok": False, "error": err[1]})
                return
            st, pl = self.server.chimera_session.update_instructions(body)
            self._send_json(st, pl)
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

            if raw_path in ("/", "/index.html", "/ui", "/chat"):
                self._send_bytes(
                    200,
                    "text/html; charset=utf-8",
                    MOBILE_SPA_HTML.encode("utf-8"),
                    send_body=send_body,
                )
                return

            if raw_path == "/favicon.ico":
                self._send_bytes(204, "image/x-icon", b"", send_body=False)
                return

            if raw_path == "/assets/":
                self._send_json(
                    404,
                    {"ok": False, "error": "Asset not found"},
                    send_body=send_body,
                )
                return

            if raw_path.startswith("/assets/"):
                raw_suffix = raw_path[len("/assets/"):]
                asset_path, err = _resolve_static_asset_path(raw_suffix)
                if err is not None:
                    self._send_json(
                        err[0],
                        {"ok": False, "error": err[1]},
                        send_body=send_body,
                    )
                    return
                assert asset_path is not None
                mime = _STATIC_ASSET_MIME_TYPES[asset_path.suffix.lower()]
                data = asset_path.read_bytes()
                self._send_bytes(
                    200,
                    mime,
                    data,
                    cache_control="public, max-age=31536000, immutable",
                    send_body=send_body,
                )
                return

            if raw_path == "/api/health":
                host = str(self.server.server_address[0])
                port = int(self.server.server_address[1])
                status, payload = session.get_health_payload(
                    host=host,
                    port=port,
                    auth_required=bool(getattr(self.server, "auth_token", None)),
                )
                self._send_json(status, payload, send_body=send_body)
                return

            if raw_path.startswith("/api/") and not self._is_authorized(raw_path, query):
                self._send_unauthorized(send_body=send_body)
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
                    self.send_header("X-Content-Type-Options", "nosniff")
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

            if raw_path == "/api/capabilities":
                q_val = (query.get("q") or [""])[0]
                self._send_json(200, session.get_capabilities_payload(query=q_val), send_body=send_body)
                return

            if raw_path == "/api/memory":
                self._send_json(200, session.list_memory_facts(), send_body=send_body)
                return

            if raw_path == "/api/schedules":
                self._send_json(200, session.list_schedules_payload(), send_body=send_body)
                return

            if raw_path == "/api/instructions":
                self._send_json(200, session.get_instructions_payload(), send_body=send_body)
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
            self.send_header("X-Content-Type-Options", "nosniff")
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
            self.send_header("X-Content-Type-Options", "nosniff")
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
        auth_token: Optional[str] = None,
        is_termux: Optional[bool] = None,
    ) -> None:
        clean_host = str(host or "").strip()
        if not clean_host:
            raise ValueError("host must be non-empty")
        raw_token = (
            os.environ.get("CHIMERA_WEB_TOKEN", "")
            if auth_token is None
            else str(auth_token)
        )
        resolved_token: Optional[str] = raw_token.strip() or None
        if not _is_loopback_bind_host(clean_host) and not resolved_token:
            raise ValueError(
                f"Refusing to bind non-loopback host {clean_host!r} without CHIMERA_WEB_TOKEN set"
            )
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

        self._auth_token: Optional[str] = resolved_token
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
            is_termux=is_termux,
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
                auth_token=resolved_token,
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
        if self._thread is not None:
            if self._thread.is_alive():
                try:
                    self.httpd.shutdown()
                except Exception:
                    pass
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
