"""Portable opaque-box CLI, HTTP, Loopback OpenAI, and SSH clients for Hermes+Chimera E2E."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Optional, Sequence
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HARNESS_BIN = PROJECT_ROOT / "chimera_harness.py"

DEFAULT_SSH_HOST = os.environ.get("CHIMERA_E2E_SSH_HOST", "root@2.31.30.14")
DEFAULT_SSH_KEY = os.environ.get(
    "CHIMERA_E2E_SSH_KEY",
    str(Path.home() / ".ssh" / "id_ed25519"),
)

EVIDENCE_ID_RE = re.compile(r"^ev_[a-f0-9]{64}$")
OBLIGATION_ID_RE = re.compile(r"^obl_[a-f0-9]{8,64}$")
UNKNOWN_ID_RE = re.compile(r"^unk_[a-f0-9]{64}$")
SHA256_HEX_RE = re.compile(r"^[a-f0-9]{64}$")

BUNDLED_FONT_NAMES: tuple[str, ...] = (
    "xvf_bold.ttf",
    "xvf_italic.ttf",
    "xvf_medium.ttf",
    "xvf_mono_regular.ttf",
    "xvf_mono_semibold.ttf",
    "xvf_regular.ttf",
    "xvf_semibold.ttf",
    "xvf_semibold_italic.ttf",
)

STATELESS_SUBCOMMANDS: frozenset[str] = frozenset(
    {"--version", "--help", "ingress", "sanitize-output", "llm"}
)
MANAGED_SUBCOMMANDS: frozenset[str] = frozenset(
    {"tools", "skills", "run", "e2e-verify", "capabilities", "daemon", "serve"}
)


def is_termux_host() -> bool:
    """Portably detect whether local host is running inside Android Termux."""
    return bool(
        os.environ.get("TERMUX_VERSION")
        or "com.termux" in os.environ.get("PREFIX", "")
        or "com.termux" in sys.prefix
    )


def _reap_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate and reap an entire child process group cleanly."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


@dataclass(frozen=True)
class CLIResponse:
    cmd: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_sec: float
    json_data: Optional[dict[str, Any]]
    json_error: Optional[str]


@dataclass(frozen=True)
class HTTPResponseData:
    status: int
    headers: dict[str, str]
    body_bytes: bytes
    body_text: str
    json_data: Optional[dict[str, Any]]


@dataclass
class LocalServeProcess:
    proc: subprocess.Popen[str]
    url: str
    host: str
    port: int
    banner: dict[str, Any]
    stdout_lines: list[str]
    stderr_lines: list[str]

    def stop(self) -> tuple[int, str, str]:
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                out, err = self.proc.communicate(timeout=5.0)
            except subprocess.TimeoutExpired:
                _reap_process_group(self.proc)
                out, err = self.proc.communicate()
        else:
            out, err = self.proc.communicate()
        full_out = "\n".join(self.stdout_lines) + ("\n" + out if out else "")
        full_err = "\n".join(self.stderr_lines) + ("\n" + err if err else "")
        return int(self.proc.returncode or 0), full_out, full_err


class LoopbackOpenAIServer:
    """Ephemeral 127.0.0.1:0 OpenAI-compatible HTTP server for opaque-box LLM & daemon tests."""

    def __init__(
        self,
        *,
        reply_text: str = "OK: loopback-hermes-response",
        model_id: str = "hermes-loopback-model",
        force_status: int = 200,
        echo_auth_on_error: bool = False,
    ) -> None:
        self.reply_text = reply_text
        self.model_id = model_id
        self.force_status = force_status
        self.echo_auth_on_error = echo_auth_on_error
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0
        self.base_url: str = ""

    def start(self) -> "LoopbackOpenAIServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                with parent._lock:
                    parent.requests.append(
                        {
                            "method": "GET",
                            "path": self.path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": "",
                        }
                    )
                if self.path.rstrip("/") in ("/v1/models", "/models"):
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": parent.model_id,
                                    "object": "model",
                                    "owned_by": "hermes-loopback",
                                }
                            ],
                        },
                    )
                    return
                self._send_json(200, {"status": "ok"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b""
                body_text = raw_body.decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(body_text) if body_text else None
                except json.JSONDecodeError:
                    parsed = None
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.requests.append(
                        {
                            "method": "POST",
                            "path": self.path,
                            "headers": headers_lower,
                            "body": body_text,
                            "json": parsed,
                        }
                    )
                if parent.force_status != 200:
                    err_msg = "Simulated upstream failure"
                    if parent.echo_auth_on_error:
                        err_msg = f"Upstream error auth={headers_lower.get('authorization', '')}"
                    self._send_json(
                        parent.force_status,
                        {"error": {"message": err_msg, "type": "server_error"}},
                    )
                    return
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-loopback-001",
                        "object": "chat.completion",
                        "model": (parsed or {}).get("model", parent.model_id),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": parent.reply_text,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 8,
                            "total_tokens": 20,
                        },
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True,
            name="loopback-openai",
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


class LocalHarnessClient:
    """Opaque-box subprocess & HTTP client for local Chimera + packaging checks."""

    def __init__(
        self,
        state_dir: Path,
        managed_dir: Path,
        harness_bin: Optional[Path] = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.managed_dir = Path(managed_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.harness_bin = Path(harness_bin) if harness_bin else DEFAULT_HARNESS_BIN

    def _build_env(
        self,
        env_overrides: Optional[Mapping[str, str]] = None,
        env_unset: Optional[Sequence[str]] = None,
    ) -> dict[str, str]:
        env = os.environ.copy()
        if env_unset:
            for key in env_unset:
                env.pop(key, None)
        if env_overrides:
            env.update({str(k): str(v) for k, v in env_overrides.items()})
        return env

    def _harness_cmd_prefix(self, harness_bin: Optional[Path] = None) -> list[str]:
        target = Path(harness_bin) if harness_bin else self.harness_bin
        if target.suffix == ".py":
            return [sys.executable, str(target)]
        return [str(target)]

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
        env_unset: Optional[Sequence[str]] = None,
        harness_bin: Optional[Path] = None,
    ) -> CLIResponse:
        final_args: list[str] = [str(a) for a in args]
        if subcommand not in STATELESS_SUBCOMMANDS:
            if auto_state_dir and "--state-dir" not in final_args:
                final_args.extend(["--state-dir", str(self.state_dir)])
            use_managed = (
                auto_managed_dir
                if auto_managed_dir is not None
                else (subcommand in MANAGED_SUBCOMMANDS)
            )
            if use_managed and "--managed-dir" not in final_args:
                final_args.extend(["--managed-dir", str(self.managed_dir)])
        if subcommand not in ("--version", "--help") and auto_json and "--json" not in final_args:
            final_args.append("--json")

        eff_timeout = float(timeout) if timeout is not None else (
            50.0 if subcommand in ("rea", "run", "e2e-verify") else 30.0
        )
        cmd = [*self._harness_cmd_prefix(harness_bin), subcommand, *final_args]
        env = self._build_env(env_overrides, env_unset)

        t0 = time.monotonic()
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
            stdout, stderr = proc.communicate(timeout=eff_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _reap_process_group(proc)
            stdout, stderr = proc.communicate()

        dur = time.monotonic() - t0
        exit_code = int(proc.returncode if proc.returncode is not None else -9)
        json_data, json_error = self._parse_json_output(stdout)
        return CLIResponse(
            cmd=cmd,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_sec=dur,
            json_data=json_data,
            json_error=json_error,
        )

    def run_python_probe(
        self,
        script_src: str,
        *,
        cwd: Optional[Path] = None,
        env_overrides: Optional[Mapping[str, str]] = None,
        env_unset: Optional[Sequence[str]] = None,
        python_bin: Optional[Path] = None,
        timeout: float = 30.0,
    ) -> CLIResponse:
        py = str(python_bin) if python_bin else sys.executable
        cmd = [py, "-c", script_src]
        env = self._build_env(env_overrides, env_unset)
        t0 = time.monotonic()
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
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _reap_process_group(proc)
            stdout, stderr = proc.communicate()
        dur = time.monotonic() - t0
        exit_code = int(proc.returncode if proc.returncode is not None else -9)
        json_data, json_error = self._parse_json_output(stdout)
        return CLIResponse(
            cmd=cmd,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_sec=dur,
            json_data=json_data,
            json_error=json_error,
        )

    def start_serve(
        self,
        *args: str,
        env_overrides: Optional[Mapping[str, str]] = None,
        env_unset: Optional[Sequence[str]] = None,
        harness_bin: Optional[Path] = None,
        cwd: Optional[Path] = None,
        timeout: float = 15.0,
    ) -> LocalServeProcess:
        final_args: list[str] = [str(a) for a in args]
        if "--port" not in final_args:
            final_args.extend(["--port", "0"])
        if "--state-dir" not in final_args:
            final_args.extend(["--state-dir", str(self.state_dir)])
        if "--managed-dir" not in final_args:
            final_args.extend(["--managed-dir", str(self.managed_dir)])
        if "--json" not in final_args:
            final_args.append("--json")

        cmd = [*self._harness_cmd_prefix(harness_bin), "serve", *final_args]
        env = self._build_env(env_overrides, env_unset)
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
        q: queue.Queue[tuple[str, Optional[str]]] = queue.Queue()

        def _reader(stream: Any, tag: str) -> None:
            try:
                for line in iter(stream.readline, ""):
                    q.put((tag, line.rstrip("\r\n")))
            finally:
                q.put((f"{tag}_eof", None))

        threading.Thread(target=_reader, args=(proc.stdout, "out"), daemon=True).start()
        threading.Thread(target=_reader, args=(proc.stderr, "err"), daemon=True).start()

        out_lines: list[str] = []
        err_lines: list[str] = []
        banner: Optional[dict[str, Any]] = None
        deadline = time.monotonic() + timeout
        eof_out = False
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            try:
                tag, line = q.get(timeout=min(0.25, rem))
            except queue.Empty:
                if proc.poll() is not None and eof_out:
                    break
                continue
            if tag == "out" and line is not None:
                out_lines.append(line)
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict) and parsed.get("event") == "started":
                        banner = parsed
                        break
                except json.JSONDecodeError:
                    pass
            elif tag == "err" and line is not None:
                err_lines.append(line)
            elif tag == "out_eof":
                eof_out = True
                if proc.poll() is not None:
                    break

        if banner is None:
            _reap_process_group(proc)
            raise RuntimeError(
                f"serve failed to start (rc={proc.returncode}): "
                f"stdout={out_lines!r}, stderr={err_lines!r}"
            )
        return LocalServeProcess(
            proc=proc,
            url=str(banner["url"]).rstrip("/"),
            host=str(banner["host"]),
            port=int(banner["port"]),
            banner=banner,
            stdout_lines=out_lines,
            stderr_lines=err_lines,
        )

    def http_request(
        self,
        url: str,
        *,
        method: str = "GET",
        headers: Optional[Mapping[str, str]] = None,
        json_body: Any = None,
        raw_body: Optional[bytes] = None,
        timeout: float = 15.0,
    ) -> HTTPResponseData:
        hdrs: dict[str, str] = {}
        if headers:
            hdrs.update({str(k): str(v) for k, v in headers.items()})
        data_bytes: Optional[bytes] = raw_body
        if json_body is not None:
            data_bytes = json.dumps(json_body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = Request(url, data=data_bytes, headers=hdrs, method=method.upper())
        try:
            with urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                status = int(resp.status)
        except HTTPError as exc:
            body = exc.read()
            resp_headers = {k.lower(): v for k, v in exc.headers.items()}
            status = int(exc.code)
        body_text = body.decode("utf-8", errors="replace")
        parsed_json: Optional[dict[str, Any]] = None
        try:
            obj = json.loads(body_text)
            if isinstance(obj, dict):
                parsed_json = obj
        except json.JSONDecodeError:
            pass
        return HTTPResponseData(
            status=status,
            headers=resp_headers,
            body_bytes=body,
            body_text=body_text,
            json_data=parsed_json,
        )

    def build_isolated_venv(self, venv_dir: Path) -> Path:
        """Create isolated venv and install PROJECT_ROOT into it; returns venv bin dir."""
        venv_dir = Path(venv_dir)
        uv_bin = shutil.which("uv")
        if uv_bin:
            mk = subprocess.run(
                [uv_bin, "venv", str(venv_dir), "--python", sys.executable],
                capture_output=True,
                text=True,
                timeout=60.0,
            )
            if mk.returncode != 0:
                raise RuntimeError(f"uv venv failed: {mk.stderr or mk.stdout}")
            venv_py = venv_dir / "bin" / "python"
            inst = subprocess.run(
                [uv_bin, "pip", "install", "--python", str(venv_py), "--no-deps", str(PROJECT_ROOT)],
                capture_output=True,
                text=True,
                timeout=120.0,
            )
            if inst.returncode != 0:
                raise RuntimeError(f"uv pip install failed: {inst.stderr or inst.stdout}")
            return venv_dir / "bin"

        mk = subprocess.run(
            [sys.executable, "-m", "venv", str(venv_dir)],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"python -m venv failed: {mk.stderr or mk.stdout}")
        venv_py = venv_dir / "bin" / "python"
        inst = subprocess.run(
            [str(venv_py), "-m", "pip", "install", "--no-deps", str(PROJECT_ROOT)],
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if inst.returncode != 0:
            raise RuntimeError(f"pip install failed: {inst.stderr or inst.stdout}")
        return venv_dir / "bin"

    @staticmethod
    def _parse_json_output(stdout: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        raw = stdout.strip()
        if not raw:
            return None, "empty stdout"
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed, None
            return {"_value": parsed}, None
        except json.JSONDecodeError as exc:
            return None, str(exc)


_REMOTE_SNAPSHOT_SCRIPT = r"""
import json, os, pathlib, re, shutil, sqlite3, subprocess, urllib.error, urllib.request

def run(cmd, env=None, timeout=20):
    e = os.environ.copy()
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout, env=e)
        return {"rc": p.returncode, "out": p.stdout.strip(), "err": p.stderr.strip()}
    except Exception as exc:
        return {"rc": -1, "out": "", "err": str(exc)}

def http_get(url, headers=None, timeout=6):
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(16384).decode("utf-8", errors="replace")
            return {"status": r.status, "body": body, "headers": {k.lower(): v for k, v in r.headers.items()}}
    except urllib.error.HTTPError as e:
        body = e.read(8192).decode("utf-8", errors="replace")
        return {"status": e.code, "body": body, "headers": {k.lower(): v for k, v in e.headers.items()}}
    except Exception as e:
        return {"status": 0, "error": str(e), "body": "", "headers": {}}

def parse_env_file(path):
    res = {}
    p = pathlib.Path(path)
    if not p.is_file():
        return res
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        res[k.strip()] = v.strip().strip('"').strip("'")
    return res

snap = {}
snap["os_release"] = pathlib.Path("/etc/os-release").read_text(encoding="utf-8", errors="replace") if pathlib.Path("/etc/os-release").exists() else ""
snap["uname_m"] = run(["uname", "-m"])["out"]
snap["id"] = run(["id"])["out"]
snap["path"] = os.environ.get("PATH", "")
snap["which"] = {b: shutil.which(b) for b in ("hermes", "rea", "node", "uv", "systemctl", "ss", "ufw", "nginx")}
snap["hermes_version"] = run(["hermes", "--version"]) if snap["which"]["hermes"] else {"rc": 127, "out": "", "err": "missing"}
snap["node_version"] = run(["node", "--version"]) if snap["which"]["node"] else {"rc": 127, "out": "", "err": "missing"}
snap["rea_version"] = run(["rea", "--version"]) if snap["which"]["rea"] else {"rc": 127, "out": "", "err": "missing"}
snap["rea_doctor"] = run(["rea", "doctor", "--json"]) if snap["which"]["rea"] else {"rc": 127, "out": "", "err": "missing"}
snap["ufw_status"] = run(["ufw", "status"])
snap["ss_tulpn"] = run(["ss", "-tulpn"])
snap["nginx_t"] = run(["nginx", "-t"])

sys_units = {}
for u in (
    "agency-swarm.service",
    "openclaw-portal.service",
    "nginx.service",
    "snap.ollama.listener.service",
    "chimera-serve.service",
    "chimera-daemon.service",
    "chimera-serve-dev.service",
    "chimera-daemon-dev.service",
    "hermes-gateway-dev.service",
):
    act = run(["systemctl", "is-active", u])
    show = run(["systemctl", "show", u, "-p", "ActiveState", "-p", "SubState", "-p", "MainPID", "-p", "Restart", "-p", "UnitFileState"])
    sys_units[u] = {"active_rc": act["rc"], "active_out": act["out"], "show": show["out"]}
snap["system_units"] = sys_units

user_units = {}
uenv = {"XDG_RUNTIME_DIR": "/run/user/0"}
for u in ("hermes-gateway.service", "hermes-gateway-dev.service"):
    act = run(["systemctl", "--user", "is-active", u], env=uenv)
    show = run(["systemctl", "--user", "show", u, "-p", "ActiveState", "-p", "SubState", "-p", "MainPID", "-p", "Restart"], env=uenv)
    user_units[u] = {"active_rc": act["rc"], "active_out": act["out"], "show": show["out"]}
snap["user_units"] = user_units

snap["empire"] = {
    "8000_root": http_get("http://127.0.0.1:8000/"),
    "8000_caps": http_get("http://127.0.0.1:8000/hub/capabilities"),
    "8000_health": http_get("http://127.0.0.1:8000/health"),
    "8899_root": http_get("http://127.0.0.1:8899/"),
    "11434_ollama": http_get("http://127.0.0.1:11434/"),
}

snap["hermes_agent_git"] = {
    "porcelain": run(["git", "-C", "/root/.hermes/hermes-agent", "status", "--porcelain"]),
    "head": run(["git", "-C", "/root/.hermes/hermes-agent", "rev-parse", "HEAD"]),
    "describe": run(["git", "-C", "/root/.hermes/hermes-agent", "describe", "--tags", "--always"]),
}

dev_hermes_candidates = ["/opt/chimera-hermes/dev/hermes_home", "/root/.hermes/profiles/dev"]
dev_hermes_home = next((d for d in dev_hermes_candidates if pathlib.Path(d).is_dir()), dev_hermes_candidates[0])
prod_hermes_home = "/root/.hermes"

snap["dev"] = {
    "dir_exists": pathlib.Path("/opt/chimera-hermes/dev/chimera_harness_design").is_dir(),
    "git_branch": run(["git", "-C", "/opt/chimera-hermes/dev/chimera_harness_design", "rev-parse", "--abbrev-ref", "HEAD"]),
    "venv_python": run(["/opt/chimera-hermes/dev/venv/bin/python", "--version"]),
    "venv_chimera_help": run(["/opt/chimera-hermes/dev/venv/bin/chimera-harness", "--help"]),
    "hermes_home": dev_hermes_home,
    "hermes_home_exists": pathlib.Path(dev_hermes_home).is_dir(),
    "plugins_list": run(["hermes", "plugins", "list", "--plain", "--no-bundled"], env={"HERMES_HOME": dev_hermes_home}) if snap["which"]["hermes"] else {"rc": 127, "out": "", "err": ""},
}

snap["prod"] = {
    "dir_exists": pathlib.Path("/opt/chimera-hermes/prod/chimera_harness_design").is_dir(),
    "git_status": run(["git", "-C", "/opt/chimera-hermes/prod/chimera_harness_design", "status", "--porcelain"]),
    "git_head": run(["git", "-C", "/opt/chimera-hermes/prod/chimera_harness_design", "rev-parse", "HEAD"]),
    "venv_python": run(["/opt/chimera-hermes/prod/venv/bin/python", "--version"]),
    "venv_chimera_help": run(["/opt/chimera-hermes/prod/venv/bin/chimera-harness", "--help"]),
    "hermes_home": prod_hermes_home,
    "memories_exists": pathlib.Path(prod_hermes_home, "memories").is_dir(),
    "cron_exists": pathlib.Path(prod_hermes_home, "cron").is_dir(),
    "plugins_list": run(["hermes", "plugins", "list", "--plain", "--no-bundled"], env={"HERMES_HOME": prod_hermes_home}) if snap["which"]["hermes"] else {"rc": 127, "out": "", "err": ""},
    "profile_list": run(["hermes", "profile", "list"]) if snap["which"]["hermes"] else {"rc": 127, "out": "", "err": ""},
    "hermes_doctor": run(["hermes", "doctor"], env={"HERMES_HOME": prod_hermes_home}) if snap["which"]["hermes"] else {"rc": 127, "out": "", "err": ""},
    "config_yaml": pathlib.Path(prod_hermes_home, "config.yaml").read_text(encoding="utf-8", errors="replace") if pathlib.Path(prod_hermes_home, "config.yaml").is_file() else "",
}

state_db = pathlib.Path(prod_hermes_home, "state.db")
if state_db.is_file():
    try:
        con = sqlite3.connect(str(state_db))
        cnt = con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        con.close()
        snap["prod"]["state_db_sessions"] = cnt
    except Exception as exc:
        snap["prod"]["state_db_error"] = str(exc)

prod_env_vars = {}
for p in ("/root/.hermes/.env", "/opt/chimera-hermes/prod/.env", "/opt/chimera-hermes/prod/chimera.env"):
    prod_env_vars.update(parse_env_file(p))
dev_env_vars = {}
for p in (f"{dev_hermes_home}/.env", "/opt/chimera-hermes/dev/.env", "/opt/chimera-hermes/dev/chimera.env"):
    dev_env_vars.update(parse_env_file(p))

dev_api_key = dev_env_vars.get("API_SERVER_KEY", "")
prod_api_key = prod_env_vars.get("API_SERVER_KEY", "")
dev_web_tok = dev_env_vars.get("CHIMERA_WEB_TOKEN", "")
prod_web_tok = prod_env_vars.get("CHIMERA_WEB_TOKEN", "")

dev_api_hdrs = {"Authorization": f"Bearer {dev_api_key}"} if dev_api_key else {}
prod_api_hdrs = {"Authorization": f"Bearer {prod_api_key}"} if prod_api_key else {}
prod_web_hdrs = {"Authorization": f"Bearer {prod_web_tok}"} if prod_web_tok else {}
dev_web_hdrs = {"Authorization": f"Bearer {dev_web_tok}"} if dev_web_tok else {}

snap["endpoints"] = {
    "dev_hermes_health": http_get("http://127.0.0.1:18642/health"),
    "dev_hermes_models_auth": http_get("http://127.0.0.1:18642/v1/models", headers=dev_api_hdrs),
    "dev_chimera_health": http_get("http://127.0.0.1:18765/api/health"),
    "dev_chimera_ui": http_get("http://127.0.0.1:18765/"),
    "dev_chimera_font": http_get("http://127.0.0.1:18765/assets/fonts/xvf_regular.ttf"),
    "dev_chimera_providers": http_get("http://127.0.0.1:18765/api/providers", headers=dev_web_hdrs),
    "prod_hermes_health": http_get("http://127.0.0.1:8642/health"),
    "prod_hermes_detailed": http_get("http://127.0.0.1:8642/health/detailed", headers=prod_api_hdrs),
    "prod_hermes_models": http_get("http://127.0.0.1:8642/v1/models", headers=prod_api_hdrs),
    "prod_hermes_caps": http_get("http://127.0.0.1:8642/v1/capabilities", headers=prod_api_hdrs),
    "prod_hermes_skills": http_get("http://127.0.0.1:8642/v1/skills", headers=prod_api_hdrs),
    "prod_chimera_health": http_get("http://127.0.0.1:8765/api/health"),
    "prod_chimera_ui": http_get("http://127.0.0.1:8765/"),
    "prod_chimera_font": http_get("http://127.0.0.1:8765/assets/fonts/xvf_regular.ttf"),
    "prod_chimera_providers_auth": http_get("http://127.0.0.1:8765/api/providers", headers=prod_web_hdrs),
    "prod_chimera_providers_unauth": http_get("http://127.0.0.1:8765/api/providers"),
    "dev_api_key_set": bool(dev_api_key),
    "prod_api_key_set": bool(prod_api_key),
    "keys_distinct": bool(dev_api_key and prod_api_key and dev_api_key != prod_api_key),
    "prod_web_token_set": bool(prod_web_tok),
}
print(json.dumps(snap))
"""


class RemoteSSHClient:
    """Real non-interactive SSH client + cached batched snapshot for root@2.31.30.14."""

    _cached_snapshot: Optional[dict[str, Any]] = None
    _cached_key: Optional[tuple[str, str]] = None

    def __init__(
        self,
        ssh_host: Optional[str] = None,
        ssh_key: Optional[str] = None,
    ) -> None:
        self.ssh_host = ssh_host or os.environ.get("CHIMERA_E2E_SSH_HOST", DEFAULT_SSH_HOST)
        self.ssh_key = ssh_key or os.environ.get("CHIMERA_E2E_SSH_KEY", DEFAULT_SSH_KEY)

    def _base_ssh_cmd(self, extra_opts: Sequence[str] = ()) -> list[str]:
        ssh_bin = shutil.which("ssh") or "ssh"
        return [
            ssh_bin,
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-i",
            str(self.ssh_key),
            *extra_opts,
            self.ssh_host,
        ]

    def ssh_run(
        self,
        remote_cmd: str,
        *,
        timeout: float = 45.0,
        ssh_opts: Sequence[str] = (),
        ssh_key_override: Optional[str] = None,
    ) -> CLIResponse:
        if ssh_key_override is not None:
            ssh_bin = shutil.which("ssh") or "ssh"
            cmd = [
                ssh_bin,
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-i",
                str(ssh_key_override),
                *ssh_opts,
                self.ssh_host,
                remote_cmd,
            ]
        else:
            cmd = [*self._base_ssh_cmd(ssh_opts), remote_cmd]
        t0 = time.monotonic()
        timed_out = False
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _reap_process_group(proc)
            stdout, stderr = proc.communicate()
        dur = time.monotonic() - t0
        exit_code = int(proc.returncode if proc.returncode is not None else -9)
        json_data, json_error = LocalHarnessClient._parse_json_output(stdout)
        return CLIResponse(
            cmd=cmd,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_sec=dur,
            json_data=json_data,
            json_error=json_error,
        )

    def ssh_python(self, py_script: str, *, timeout: float = 45.0) -> CLIResponse:
        cmd = [*self._base_ssh_cmd(), "python3", "-"]
        t0 = time.monotonic()
        timed_out = False
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=py_script, timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _reap_process_group(proc)
            stdout, stderr = proc.communicate()
        dur = time.monotonic() - t0
        exit_code = int(proc.returncode if proc.returncode is not None else -9)
        json_data, json_error = LocalHarnessClient._parse_json_output(stdout)
        return CLIResponse(
            cmd=cmd,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_sec=dur,
            json_data=json_data,
            json_error=json_error,
        )

    def get_snapshot(self, *, refresh: bool = False) -> dict[str, Any]:
        key = (self.ssh_host, self.ssh_key)
        if not refresh and RemoteSSHClient._cached_snapshot is not None and RemoteSSHClient._cached_key == key:
            return RemoteSSHClient._cached_snapshot
        res = self.ssh_python(_REMOTE_SNAPSHOT_SCRIPT, timeout=60.0)
        if res.exit_code != 0 or res.json_data is None:
            raise RuntimeError(
                f"Remote snapshot failed (rc={res.exit_code}, err={res.stderr!r}, out={res.stdout[:400]!r})"
            )
        RemoteSSHClient._cached_snapshot = res.json_data
        RemoteSSHClient._cached_key = key
        return res.json_data

    def probe_tcp_closed(self, host: str, port: int, timeout: float = 2.5) -> bool:
        """Return True if TCP connection from local host to remote port fails/refuses/times out."""
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return False
        except OSError:
            return True


class MergeE2ETestCase(unittest.TestCase):
    """Isolated base TestCase for local & remote opaque-box Hermes+Chimera E2E tests."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp_ctx = tempfile.TemporaryDirectory(prefix="chimera_hermes_e2e_")
        self.addCleanup(self._tmp_ctx.cleanup)
        self.tmp_dir = Path(self._tmp_ctx.name).resolve()
        self.state_dir = self.tmp_dir / "state"
        self.managed_dir = self.tmp_dir / "managed"
        self.fixtures_dir = self.tmp_dir / "fixtures"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.fixtures_dir.mkdir(parents=True, exist_ok=True)
        self.local = LocalHarnessClient(
            state_dir=self.state_dir,
            managed_dir=self.managed_dir,
        )
        self.ssh = RemoteSSHClient()

    def write_fixture_text(self, rel_name: str, content: str) -> Path:
        target = self.fixtures_dir / rel_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def write_fixture_json(self, rel_name: str, payload: Any) -> Path:
        return self.write_fixture_text(rel_name, json.dumps(payload, indent=2))

    def start_loopback_openai(self, **kwargs: Any) -> LoopbackOpenAIServer:
        srv = LoopbackOpenAIServer(**kwargs).start()
        self.addCleanup(srv.stop)
        return srv

    def start_local_serve(self, *args: str, **kwargs: Any) -> LocalServeProcess:
        srv = self.local.start_serve(*args, **kwargs)
        self.addCleanup(srv.stop)
        return srv

    def assert_no_traceback(self, resp: CLIResponse) -> None:
        combined = f"{resp.stdout}\n{resp.stderr}"
        self.assertNotIn("Traceback (most recent call last):", combined)

    def assert_ok_json(self, resp: CLIResponse) -> dict[str, Any]:
        self.assertFalse(resp.timed_out, f"Command timed out: {resp.cmd}")
        self.assert_no_traceback(resp)
        self.assertEqual(
            resp.exit_code,
            0,
            f"Expected exit 0 for {resp.cmd}, got {resp.exit_code}; stderr={resp.stderr!r}; stdout={resp.stdout[:400]!r}",
        )
        self.assertIsNotNone(resp.json_data, f"Invalid JSON ({resp.json_error}): {resp.stdout[:400]!r}")
        assert resp.json_data is not None
        return resp.json_data

    def assert_graceful_error(self, resp: CLIResponse, expected_exit: int = 2) -> None:
        self.assertFalse(resp.timed_out, f"Command timed out: {resp.cmd}")
        self.assert_no_traceback(resp)
        if expected_exit is not None:
            self.assertEqual(resp.exit_code, expected_exit, f"cmd={resp.cmd} out={resp.stdout!r} err={resp.stderr!r}")
        else:
            self.assertNotEqual(resp.exit_code, 0)
        combined = f"{resp.stdout}\n{resp.stderr}".strip()
        self.assertTrue(len(combined) > 0, "Expected non-empty error output")

    def sanitized_non_termux_env(self) -> tuple[dict[str, str], list[str]]:
        empty_home = self.tmp_dir / "empty_home"
        empty_home.mkdir(parents=True, exist_ok=True)
        overrides = {
            "HOME": str(empty_home),
            "CHIMERA_STATE_DIR": str(self.state_dir),
            "CHIMERA_MANAGED_DIR": str(self.managed_dir),
            "CHIMERA_REA_MCP_DIR": str(self.tmp_dir / "missing_rea_mcp"),
        }
        unset = [
            "TERMUX_VERSION",
            "TERMUX_APK_RELEASE",
            "PREFIX",
            "ANDROID_ROOT",
            "ANDROID_DATA",
            "CHIMERA_SOUL_PATH",
            "CHIMERA_SKILL_ROOTS",
            "CHIMERA_WEB_TOKEN",
            "VENICE_API_KEY",
            "API_SERVER_KEY",
            "HERMES_API_KEY",
        ]
        return overrides, unset
