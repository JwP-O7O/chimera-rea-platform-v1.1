"""Pure-stdlib Live LLM Provider Client for Chimera Layer 3 (Solo, Gauntlet & Coach).

Supports:
- ``gemini``: Google GenAI Interactions API v1beta (``POST /v1beta/interactions``, zero legacy endpoints)
- ``nim``: NVIDIA NIM OpenAI-compatible Chat Completions (with ``~/.openjarvis/cloud-keys.env`` fallback)
- ``openrouter``: OpenRouter OpenAI-compatible Chat Completions
- ``openai``: OpenAI / local OpenAI-compatible (Ollama, llama.cpp, vLLM) Chat Completions
- ``anthropic``: Anthropic Messages API (``POST /v1/messages``)
- ``venice``: Venice AI OpenAI-compatible Chat Completions (``https://api.venice.ai/api/v1``)
- ``hermes``: Hermes Agent local API Server OpenAI-compatible Chat Completions (``http://127.0.0.1:8642/v1``)
- ``auto``: Deterministic provider auto-detection across environment & local key stores

100% Python stdlib, bounded memory (<2MB response cap), secret-redacted errors,
and Layer 7 transient retry classification.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import http.client
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPHandler, HTTPSHandler, Request, build_opener

from chimera.layer7_resilience import classify_error

__all__ = [
    "SUPPORTED_PROVIDERS",
    "DEFAULT_PROVIDER_MODELS",
    "DEFAULT_PROVIDER_BASE_URLS",
    "DEFAULT_SYSTEM_PROMPT",
    "MAX_LLM_RESPONSE_BYTES",
    "LLMProviderError",
    "LLMProviderConfig",
    "LLMResponse",
    "LiveLLMClient",
    "detect_available_providers",
]

SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "auto",
    "gemini",
    "nim",
    "openrouter",
    "openai",
    "anthropic",
    "venice",
    "hermes",
)

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "nim": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "openrouter": "nousresearch/hermes-4-70b",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-3-7-sonnet-latest",
    "venice": "glm-5-3-flash-uncensored",
    "hermes": "hermes-agent",
}

DEFAULT_PROVIDER_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com",
    "nim": "https://integrate.api.nvidia.com",
    "openrouter": "https://openrouter.ai/api",
    "openai": "https://api.openai.com",
    "anthropic": "https://api.anthropic.com",
    "venice": "https://api.venice.ai/api/v1",
    "hermes": "http://127.0.0.1:8642/v1",
}

PROVIDER_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "nim": ("NIM_API_KEY", "NVIDIA_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "venice": ("VENICE_API_KEY",),
    "hermes": ("API_SERVER_KEY", "HERMES_API_KEY"),
}

DEFAULT_SYSTEM_PROMPT: str = (
    "You are Chimera, an autonomous technical engineering assistant. "
    "Respond directly with zero conversational filler, no moralizing disclaimers, "
    "and concrete, verifiable technical output."
)

MAX_LLM_RESPONSE_BYTES: int = 2 * 1024 * 1024  # 2 MiB Termux RSS safety cap


class LLMProviderError(RuntimeError):
    """Sanitized error raised when a live LLM provider call fails."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        status_code: Optional[int] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


def _redact_secret(text: str, secret: Optional[str]) -> str:
    if not secret:
        return text
    return text.replace(secret, "<REDACTED>")


def _validate_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid LLM base URL: {url!r}")
    return cleaned


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return values
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        if "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        key = k.strip()
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and val:
            values[key] = val
    return values


def _resolve_hermes_dotenv_dir(
    *,
    env: Optional[Mapping[str, str]] = None,
    hermes_home: Optional[Path] = None,
) -> Optional[Path]:
    if hermes_home is not None:
        return Path(hermes_home)
    environ = os.environ if env is None else env
    raw_hh = environ.get("HERMES_HOME", "").strip()
    if raw_hh:
        return Path(raw_hh).expanduser()
    raw_home = environ.get("HOME", "").strip()
    if raw_home:
        return Path(raw_home).expanduser() / ".hermes"
    if env is None:
        return Path.home() / ".hermes"
    return None


def _resolve_api_key(
    provider: str,
    *,
    explicit_key: Optional[str] = None,
    api_key_env: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    openjarvis_dir: Optional[Path] = None,
    hermes_home: Optional[Path] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Return ``(api_key, source_label)`` without ever logging the key itself."""
    if explicit_key is not None and explicit_key.strip():
        return explicit_key.strip(), "explicit"

    environ = os.environ if env is None else env
    if api_key_env:
        val = environ.get(api_key_env, "").strip()
        if val:
            return val, f"env:{api_key_env}"

    for env_name in PROVIDER_KEY_ENVS.get(provider, ()):
        val = environ.get(env_name, "").strip()
        if val:
            return val, f"env:{env_name}"

    if provider == "nim":
        oj_dir = openjarvis_dir or (Path.home() / ".openjarvis")
        cloud_env = _parse_env_file(oj_dir / "cloud-keys.env")
        for env_name in PROVIDER_KEY_ENVS["nim"]:
            val = cloud_env.get(env_name, "").strip()
            if val:
                return val, f"file:{oj_dir / 'cloud-keys.env'}:{env_name}"
        key_txt = oj_dir / "nvidia-key.txt"
        if key_txt.is_file():
            try:
                val = key_txt.read_text(encoding="utf-8", errors="ignore").strip()
                if val:
                    return val, f"file:{key_txt}"
            except OSError:
                pass

    if provider in ("venice", "hermes"):
        h_dir = _resolve_hermes_dotenv_dir(env=env, hermes_home=hermes_home)
        if h_dir is not None:
            dotenv_path = h_dir / ".env"
            dotenv_vals = _parse_env_file(dotenv_path)
            for env_name in PROVIDER_KEY_ENVS.get(provider, ()):
                val = dotenv_vals.get(env_name, "").strip()
                if val:
                    return val, f"file:{dotenv_path}:{env_name}"

    return None, None


def detect_available_providers(
    *,
    env: Optional[Mapping[str, str]] = None,
    openjarvis_dir: Optional[Path] = None,
    hermes_home: Optional[Path] = None,
) -> dict[str, Any]:
    """Inspect available LLM providers without exposing any secret material."""
    environ = os.environ if env is None else env
    providers_info: dict[str, dict[str, Any]] = {}
    detected_order: list[str] = []

    for prov in ("gemini", "nim", "openrouter", "openai", "anthropic", "venice", "hermes"):
        key, source = _resolve_api_key(
            prov, env=env, openjarvis_dir=openjarvis_dir, hermes_home=hermes_home
        )
        base_url = DEFAULT_PROVIDER_BASE_URLS[prov]
        if prov == "openai" and environ.get("CHIMERA_LLM_BASE_URL"):
            base_url = environ["CHIMERA_LLM_BASE_URL"].strip().rstrip("/")
        elif prov == "hermes" and environ.get("HERMES_API_BASE_URL"):
            base_url = environ["HERMES_API_BASE_URL"].strip().rstrip("/")
        ready = bool(key) or (prov == "openai" and _is_loopback_url(base_url))
        default_model = (
            environ.get("HERMES_API_MODEL", "").strip() or DEFAULT_PROVIDER_MODELS[prov]
            if prov == "hermes"
            else DEFAULT_PROVIDER_MODELS[prov]
        )
        providers_info[prov] = {
            "ready": ready,
            "key_present": bool(key),
            "key_source": source,
            "default_model": default_model,
            "base_url": base_url,
            "api_standard": (
                "gemini-interaction-api-v1beta"
                if prov == "gemini"
                else ("anthropic-messages-v1" if prov == "anthropic" else "openai-chat-completions-v1")
            ),
        }
        if ready:
            detected_order.append(prov)

    env_pref = environ.get("CHIMERA_LLM_PROVIDER", "").strip().lower()
    selected: Optional[str] = None
    if env_pref and env_pref in providers_info and providers_info[env_pref]["ready"]:
        selected = env_pref
    elif detected_order:
        selected = detected_order[0]

    return {
        "selected_provider": selected,
        "ready_providers": detected_order,
        "providers": providers_info,
    }


@dataclass(frozen=True)
class LLMProviderConfig:
    provider: str = "auto"
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    timeout_sec: float = 60.0
    max_tokens: int = 1024
    max_retries: int = 1
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prov = self.provider.strip().lower()
        if prov not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported LLM provider {self.provider!r}; expected one of {SUPPORTED_PROVIDERS}"
            )
        if (
            isinstance(self.timeout_sec, bool)
            or not isinstance(self.timeout_sec, (int, float))
            or not math.isfinite(self.timeout_sec)
            or self.timeout_sec <= 0
        ):
            raise ValueError(f"timeout_sec must be a finite positive number, got {self.timeout_sec!r}")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens <= 0
            or self.max_tokens > 32768
        ):
            raise ValueError(f"max_tokens must be in 1..32768, got {self.max_tokens!r}")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
            or self.max_retries > 5
        ):
            raise ValueError(f"max_retries must be in 0..5, got {self.max_retries!r}")


@dataclass(frozen=True)
class LLMResponse:
    provider: str
    model: str
    content: str
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)
    raw_id: Optional[str] = None
    tool_calls: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "content": self.content,
            "latency_ms": self.latency_ms,
            "usage": dict(self.usage),
            "raw_id": self.raw_id,
        }
        if self.tool_calls:
            out["tool_calls"] = [dict(tc) for tc in self.tool_calls]
        return out


class LiveLLMClient:
    """Pure-stdlib multi-provider LLM client for Chimera Layer 3 execution."""

    def __init__(
        self,
        config: Optional[LLMProviderConfig] = None,
        *,
        api_key: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        openjarvis_dir: Optional[Path] = None,
        hermes_home: Optional[Path] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self.config = config or LLMProviderConfig()
        self._explicit_key = api_key
        self._env = env
        self._openjarvis_dir = openjarvis_dir
        self._hermes_home = hermes_home
        self._cancel_event: threading.Event = cancel_event if cancel_event is not None else threading.Event()
        self._conn_lock = threading.Lock()
        self._active_conns: set[Any] = set()
        self._active_resps: set[Any] = set()
        self._opener = self._build_cancelable_opener()

        detection = detect_available_providers(
            env=self._env,
            openjarvis_dir=self._openjarvis_dir,
            hermes_home=self._hermes_home,
        )
        req_prov = self.config.provider.strip().lower()
        if req_prov == "auto":
            if detection["selected_provider"]:
                resolved_prov = detection["selected_provider"]
            elif self.config.base_url and _is_loopback_url(self.config.base_url):
                resolved_prov = "openai"
            else:
                resolved_prov = "gemini"
        else:
            resolved_prov = req_prov
        self.provider: str = resolved_prov

        environ = os.environ if self._env is None else self._env
        raw_base = (
            self.config.base_url
            or environ.get("CHIMERA_LLM_BASE_URL")
            or (
                environ.get("HERMES_API_BASE_URL")
                if self.provider == "hermes"
                else None
            )
            or DEFAULT_PROVIDER_BASE_URLS[self.provider]
        )
        self.base_url: str = _validate_base_url(raw_base)

        self.model: str = (
            self.config.model
            or environ.get("CHIMERA_LLM_MODEL")
            or (
                environ.get("HERMES_API_MODEL")
                if self.provider == "hermes"
                else None
            )
            or DEFAULT_PROVIDER_MODELS[self.provider]
        ).strip()
        if not self.model:
            raise ValueError("LLM model name must be non-empty")

        self._api_key, self.key_source = _resolve_api_key(
            self.provider,
            explicit_key=self._explicit_key,
            api_key_env=self.config.api_key_env,
            env=self._env,
            openjarvis_dir=self._openjarvis_dir,
            hermes_home=self._hermes_home,
        )

    def __repr__(self) -> str:
        return (
            f"LiveLLMClient(provider={self.provider!r}, model={self.model!r}, "
            f"base_url={self.base_url!r}, key_present={bool(self._api_key)})"
        )

    def status(self) -> dict[str, Any]:
        det = detect_available_providers(
            env=self._env,
            openjarvis_dir=self._openjarvis_dir,
            hermes_home=self._hermes_home,
        )
        return {
            "active_provider": self.provider,
            "active_model": self.model,
            "base_url": self.base_url,
            "key_present": bool(self._api_key),
            "key_source": self.key_source,
            "ready": bool(self._api_key) or _is_loopback_url(self.base_url),
            "detection": det,
        }

    def _require_key_if_remote(self) -> Optional[str]:
        if self._api_key:
            return self._api_key
        if self.provider in ("openai", "hermes") and _is_loopback_url(self.base_url):
            return None
        envs = ", ".join(PROVIDER_KEY_ENVS.get(self.provider, ()))
        raise LLMProviderError(
            f"No API key configured for provider '{self.provider}'. "
            f"Set one of [{envs}] or pass --provider with a configured backend.",
            provider=self.provider,
            status_code=401,
            retryable=False,
        )

    def _build_request(
        self,
        prompt: str,
        *,
        model: str,
        system_prompt: str,
        autotune: Optional[Mapping[str, Any]],
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        api_key = self._require_key_if_remote()
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Chimera-Harness/1.0",
        }
        headers.update(self.config.extra_headers)

        temp = None
        top_p = None
        if isinstance(autotune, Mapping):
            raw_t = autotune.get("temperature")
            if raw_t is None:
                raw_t = autotune.get("temp")
            if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and math.isfinite(raw_t):
                temp = max(0.0, min(2.0, float(raw_t)))
            raw_p = autotune.get("top_p")
            if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool) and math.isfinite(raw_p):
                top_p = max(0.01, min(1.0, float(raw_p)))

        if self.provider == "gemini":
            # Google GenAI Interactions API v1beta (Zero Legacy generateContent)
            url = f"{self.base_url}/v1beta/interactions"
            if api_key:
                headers["x-goog-api-key"] = api_key
            gen_cfg: dict[str, Any] = {"max_output_tokens": max_tokens}
            if temp is not None:
                gen_cfg["temperature"] = temp
            if top_p is not None:
                gen_cfg["top_p"] = top_p
            body: dict[str, Any] = {
                "model": model,
                "input": prompt,
                "system_instruction": system_prompt,
                "generation_config": gen_cfg,
            }
            return url, headers, body

        if self.provider == "anthropic":
            url = f"{self.base_url}/v1/messages"
            if api_key:
                headers["x-api-key"] = api_key
            headers.setdefault("anthropic-version", "2023-06-01")
            body = {
                "model": model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": [{"role": "user", "content": prompt}],
            }
            if temp is not None:
                body["temperature"] = min(1.0, temp)
            if top_p is not None:
                body["top_p"] = top_p
            return url, headers, body

        # OpenAI-compatible: nim, openrouter, openai, local endpoints
        if self.base_url.endswith("/v1"):
            url = f"{self.base_url}/chat/completions"
        else:
            url = f"{self.base_url}/v1/chat/completions"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if self.provider == "openrouter":
            headers.setdefault("HTTP-Referer", "https://chimera.local")
            headers.setdefault("X-Title", "Chimera Harness")
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temp is not None:
            body["temperature"] = temp
        if top_p is not None:
            body["top_p"] = top_p
        return url, headers, body

    @staticmethod
    def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
        if isinstance(raw_args, Mapping):
            return dict(raw_args)
        if isinstance(raw_args, str):
            stripped = raw_args.strip()
            if not stripped:
                return {}
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, Mapping):
                    return dict(parsed)
                return {"value": parsed}
            except json.JSONDecodeError:
                return {"raw": raw_args}
        return {}

    @staticmethod
    def _extract_response(
        provider: str,
        model: str,
        payload: Mapping[str, Any],
        latency_ms: float,
    ) -> LLMResponse:
        text = ""
        tool_calls_out: list[dict[str, Any]] = []
        raw_id = payload.get("id") if isinstance(payload.get("id"), str) else None
        usage = dict(payload.get("usage")) if isinstance(payload.get("usage"), Mapping) else {}

        if provider == "gemini":
            outputs = payload.get("outputs")
            parts_out: list[str] = []
            if isinstance(outputs, list):
                for idx, item in enumerate(outputs):
                    if not isinstance(item, Mapping):
                        continue
                    item_type = str(item.get("type") or "").lower()
                    if item_type in ("function_call", "tool_call") or isinstance(item.get("function_call"), Mapping):
                        fc = item.get("function_call") if isinstance(item.get("function_call"), Mapping) else item
                        name = str(fc.get("name") or "").strip()
                        if name:
                            tool_calls_out.append(
                                {
                                    "id": str(fc.get("id") or f"call_{idx}"),
                                    "name": name,
                                    "arguments": LiveLLMClient._parse_tool_args(
                                        fc.get("arguments", fc.get("args", {}))
                                    ),
                                }
                            )
                    if isinstance(item.get("text"), str) and item["text"]:
                        parts_out.append(item["text"])
                    elif isinstance(item.get("content"), str) and item["content"]:
                        parts_out.append(item["content"])
                    elif isinstance(item.get("parts"), list):
                        for p in item["parts"]:
                            if isinstance(p, Mapping) and isinstance(p.get("text"), str):
                                parts_out.append(p["text"])
            if not parts_out and isinstance(payload.get("text"), str):
                parts_out.append(payload["text"])
            text = "\n".join(parts_out).strip()
            if isinstance(payload.get("usage_metadata"), Mapping) and not usage:
                usage = dict(payload["usage_metadata"])
        elif provider == "anthropic":
            content_blocks = payload.get("content")
            parts_out = []
            if isinstance(content_blocks, list):
                for idx, blk in enumerate(content_blocks):
                    if not isinstance(blk, Mapping):
                        continue
                    btype = blk.get("type")
                    if btype == "text":
                        t = blk.get("text")
                        if isinstance(t, str):
                            parts_out.append(t)
                    elif btype == "tool_use":
                        name = str(blk.get("name") or "").strip()
                        if name:
                            tool_calls_out.append(
                                {
                                    "id": str(blk.get("id") or f"call_{idx}"),
                                    "name": name,
                                    "arguments": LiveLLMClient._parse_tool_args(blk.get("input", {})),
                                }
                            )
            text = "\n".join(parts_out).strip()
        else:
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, Mapping):
                    msg = first.get("message")
                    if isinstance(msg, Mapping):
                        c = msg.get("content")
                        if isinstance(c, str):
                            text = c.strip()
                        elif isinstance(c, list):
                            text = "\n".join(
                                str(item.get("text", ""))
                                for item in c
                                if isinstance(item, Mapping) and item.get("text")
                            ).strip()
                        raw_tcs = msg.get("tool_calls")
                        if isinstance(raw_tcs, list):
                            for idx, tc in enumerate(raw_tcs):
                                if not isinstance(tc, Mapping):
                                    continue
                                fn_obj = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                                name = str(fn_obj.get("name") or "").strip()
                                if name:
                                    tool_calls_out.append(
                                        {
                                            "id": str(tc.get("id") or f"call_{idx}"),
                                            "name": name,
                                            "arguments": LiveLLMClient._parse_tool_args(
                                                fn_obj.get("arguments", {})
                                            ),
                                        }
                                    )
                    elif isinstance(first.get("text"), str):
                        text = first["text"].strip()

        if not text and not tool_calls_out:
            raise LLMProviderError(
                f"Provider '{provider}' returned empty text content for model '{model}'",
                provider=provider,
                retryable=False,
            )

        resp_model = (
            payload.get("model")
            if isinstance(payload.get("model"), str) and payload.get("model")
            else model
        )
        return LLMResponse(
            provider=provider,
            model=resp_model,
            content=text,
            latency_ms=round(latency_ms, 2),
            usage=usage,
            raw_id=raw_id,
            tool_calls=tuple(tool_calls_out),
        )

    def _build_chat_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        system_prompt: str,
        autotune: Optional[Mapping[str, Any]],
        max_tokens: int,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        api_key = self._require_key_if_remote()
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Chimera-Harness/1.0",
        }
        headers.update(self.config.extra_headers)

        temp = None
        top_p = None
        if isinstance(autotune, Mapping):
            raw_t = autotune.get("temperature")
            if raw_t is None:
                raw_t = autotune.get("temp")
            if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and math.isfinite(raw_t):
                temp = max(0.0, min(2.0, float(raw_t)))
            raw_p = autotune.get("top_p")
            if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool) and math.isfinite(raw_p):
                top_p = max(0.01, min(1.0, float(raw_p)))

        if self.provider == "gemini":
            url = f"{self.base_url}/v1beta/interactions"
            if api_key:
                headers["x-goog-api-key"] = api_key
            turns_input: list[dict[str, Any]] = []
            for m in messages:
                role = str(m.get("role", "user")).lower()
                content = str(m.get("content", ""))
                mapped_role = "model" if role == "assistant" else "user"
                turns_input.append({"role": mapped_role, "content": content})
            gen_cfg: dict[str, Any] = {"max_output_tokens": max_tokens}
            if temp is not None:
                gen_cfg["temperature"] = temp
            if top_p is not None:
                gen_cfg["top_p"] = top_p
            body: dict[str, Any] = {
                "model": model,
                "input": turns_input,
                "system_instruction": system_prompt,
                "generation_config": gen_cfg,
            }
            if tools:
                body["tools"] = [
                    {
                        "type": "function",
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    }
                    for t in tools
                ]
            return url, headers, body

        if self.provider == "anthropic":
            url = f"{self.base_url}/v1/messages"
            if api_key:
                headers["x-api-key"] = api_key
            headers.setdefault("anthropic-version", "2023-06-01")
            anth_msgs: list[dict[str, Any]] = []
            for m in messages:
                role = str(m.get("role", "user")).lower()
                content = str(m.get("content", ""))
                mapped_role = "assistant" if role == "assistant" else "user"
                anth_msgs.append({"role": mapped_role, "content": content})
            body = {
                "model": model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": anth_msgs,
            }
            if temp is not None:
                body["temperature"] = min(1.0, temp)
            if top_p is not None:
                body["top_p"] = top_p
            if tools:
                body["tools"] = [
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
                    }
                    for t in tools
                ]
            return url, headers, body

        # OpenAI-compatible (nim, openrouter, openai, local)
        if self.base_url.endswith("/v1"):
            url = f"{self.base_url}/chat/completions"
        else:
            url = f"{self.base_url}/v1/chat/completions"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if self.provider == "openrouter":
            headers.setdefault("HTTP-Referer", "https://chimera.local")
            headers.setdefault("X-Title", "Chimera Harness")

        oai_msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            role = str(m.get("role", "user")).lower()
            content = str(m.get("content", ""))
            if role == "tool":
                oai_msgs.append({"role": "user", "content": content})
            elif role in ("user", "assistant", "system"):
                oai_msgs.append({"role": role, "content": content})
            else:
                oai_msgs.append({"role": "user", "content": content})
        body = {
            "model": model,
            "messages": oai_msgs,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temp is not None:
            body["temperature"] = temp
        if top_p is not None:
            body["top_p"] = top_p
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                for t in tools
            ]
            body["tool_choice"] = "auto"
        return url, headers, body

    def _build_cancelable_opener(self) -> Any:
        cancel_event = self._cancel_event
        conn_lock = self._conn_lock
        active_conns = self._active_conns

        class _CancelHTTPHandler(HTTPHandler):
            def http_open(self, req: Request) -> Any:
                created: list[Any] = []

                class _TrackedHTTPConn(http.client.HTTPConnection):
                    def __init__(self, *args: Any, **kwargs: Any) -> None:
                        super().__init__(*args, **kwargs)
                        created.append(self)

                    def connect(self) -> None:
                        with conn_lock:
                            active_conns.add(self)
                        if cancel_event.is_set():
                            raise OSError("LLM request cancelled")
                        try:
                            super().connect()
                        except BaseException:
                            self.close()
                            raise
                        if cancel_event.is_set():
                            self.close()
                            raise OSError("LLM request cancelled")

                    def close(self) -> None:
                        try:
                            super().close()
                        finally:
                            with conn_lock:
                                active_conns.discard(self)

                try:
                    return self.do_open(_TrackedHTTPConn, req)
                finally:
                    if created:
                        with conn_lock:
                            for conn in created:
                                active_conns.discard(conn)

        class _CancelHTTPSHandler(HTTPSHandler):
            def https_open(self, req: Request) -> Any:
                created: list[Any] = []

                class _TrackedHTTPSConn(http.client.HTTPSConnection):
                    def __init__(self, *args: Any, **kwargs: Any) -> None:
                        super().__init__(*args, **kwargs)
                        created.append(self)

                    def connect(self) -> None:
                        with conn_lock:
                            active_conns.add(self)
                        if cancel_event.is_set():
                            raise OSError("LLM request cancelled")
                        try:
                            http.client.HTTPConnection.connect(self)
                            if cancel_event.is_set():
                                self.close()
                                raise OSError("LLM request cancelled")
                            server_hostname = (
                                self._tunnel_host if self._tunnel_host else self.host
                            )
                            ssl_sock = self._context.wrap_socket(
                                self.sock,
                                server_hostname=server_hostname,
                                do_handshake_on_connect=False,
                            )
                            self.sock = ssl_sock
                            if cancel_event.is_set():
                                self.close()
                                raise OSError("LLM request cancelled")
                            ssl_sock.do_handshake()
                        except BaseException:
                            self.close()
                            raise
                        if cancel_event.is_set():
                            self.close()
                            raise OSError("LLM request cancelled")

                    def close(self) -> None:
                        try:
                            super().close()
                        finally:
                            with conn_lock:
                                active_conns.discard(self)

                try:
                    return self.do_open(_TrackedHTTPSConn, req, context=self._context)
                finally:
                    if created:
                        with conn_lock:
                            for conn in created:
                                active_conns.discard(conn)

        return build_opener(_CancelHTTPHandler(), _CancelHTTPSHandler())

    def cancel(self) -> None:
        """Immediately abort any in-flight HTTP request or retry backoff."""
        self._cancel_event.set()
        with self._conn_lock:
            conns = list(self._active_conns)
            resps = list(self._active_resps)
        for conn in conns:
            sock = getattr(conn, "sock", None)
            if sock is not None:
                try:
                    if isinstance(sock, socket.socket):
                        socket.socket.shutdown(sock, socket.SHUT_RDWR)
                    else:
                        sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        for resp in resps:
            fp = getattr(resp, "fp", None)
            raw = getattr(fp, "raw", None)
            sock = getattr(raw, "_sock", None)
            if sock is not None:
                try:
                    if isinstance(sock, socket.socket):
                        socket.socket.shutdown(sock, socket.SHUT_RDWR)
                    else:
                        sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _send_json_request(
        self,
        url: str,
        headers: dict[str, str],
        body: Mapping[str, Any],
        use_model: str,
    ) -> LLMResponse:
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")

        last_err: Optional[LLMProviderError] = None
        for attempt in range(self.config.max_retries + 1):
            if self._cancel_event.is_set():
                raise LLMProviderError(
                    f"LLM request cancelled for provider '{self.provider}' ({use_model})",
                    provider=self.provider,
                    retryable=False,
                )
            t0 = time.monotonic()
            req = Request(url, data=encoded, headers=headers, method="POST")
            try:
                with self._opener.open(req, timeout=self.config.timeout_sec) as resp:
                    with self._conn_lock:
                        self._active_resps.add(resp)
                    try:
                        if self._cancel_event.is_set():
                            raise OSError("LLM request cancelled")
                        raw = resp.read(MAX_LLM_RESPONSE_BYTES + 1)
                        if self._cancel_event.is_set():
                            raise OSError("LLM request cancelled")
                    finally:
                        with self._conn_lock:
                            self._active_resps.discard(resp)
                    if len(raw) > MAX_LLM_RESPONSE_BYTES:
                        raise LLMProviderError(
                            f"LLM response exceeded {MAX_LLM_RESPONSE_BYTES} byte safety cap",
                            provider=self.provider,
                            retryable=False,
                        )
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    parsed = json.loads(raw.decode("utf-8", errors="replace"))
                    if not isinstance(parsed, Mapping):
                        raise LLMProviderError(
                            f"Provider '{self.provider}' returned non-object JSON payload",
                            provider=self.provider,
                            retryable=False,
                        )
                    return self._extract_response(
                        self.provider, use_model, parsed, elapsed_ms
                    )
            except HTTPError as exc:
                err_body = ""
                resp_fp = getattr(exc, "fp", None)
                cancelled = self._cancel_event.is_set()
                try:
                    if not cancelled:
                        if resp_fp is not None:
                            with self._conn_lock:
                                self._active_resps.add(resp_fp)
                        try:
                            if self._cancel_event.is_set():
                                cancelled = True
                            else:
                                try:
                                    err_body = exc.read(1024).decode(
                                        "utf-8", errors="replace"
                                    )
                                except Exception:
                                    pass
                                if self._cancel_event.is_set():
                                    cancelled = True
                        finally:
                            if resp_fp is not None:
                                with self._conn_lock:
                                    self._active_resps.discard(resp_fp)
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass
                    if resp_fp is not None and hasattr(resp_fp, "close"):
                        try:
                            resp_fp.close()
                        except Exception:
                            pass
                if cancelled or self._cancel_event.is_set():
                    raise LLMProviderError(
                        f"LLM request cancelled for provider '{self.provider}' ({use_model})",
                        provider=self.provider,
                        retryable=False,
                    ) from None
                err_body = _redact_secret(err_body, self._api_key)
                diag = classify_error(
                    err_body or str(exc),
                    status_code=exc.code,
                    attempt=attempt,
                )
                retryable = bool(diag.get("retryable", False))
                last_err = LLMProviderError(
                    f"HTTP {exc.code} from provider '{self.provider}' ({use_model}): {err_body[:240]}",
                    provider=self.provider,
                    status_code=exc.code,
                    retryable=retryable,
                )
                if retryable and attempt < self.config.max_retries and not self._cancel_event.is_set():
                    delay = min(float(diag.get("backoff_sec", 0.25)), 1.0)
                    if self._cancel_event.wait(timeout=delay):
                        raise LLMProviderError(
                            f"LLM request cancelled for provider '{self.provider}' ({use_model})",
                            provider=self.provider,
                            retryable=False,
                        ) from None
                    continue
                raise last_err from None
            except json.JSONDecodeError as exc:
                raise LLMProviderError(
                    f"Invalid JSON from provider '{self.provider}': {exc}",
                    provider=self.provider,
                    retryable=False,
                ) from None
            except (ValueError, AttributeError):
                if self._cancel_event.is_set():
                    raise LLMProviderError(
                        f"LLM request cancelled for provider '{self.provider}' ({use_model})",
                        provider=self.provider,
                        retryable=False,
                    ) from None
                raise
            except (URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                if self._cancel_event.is_set():
                    raise LLMProviderError(
                        f"LLM request cancelled for provider '{self.provider}' ({use_model})",
                        provider=self.provider,
                        retryable=False,
                    ) from None
                msg = _redact_secret(str(exc), self._api_key)
                diag = classify_error(msg, attempt=attempt)
                retryable = bool(diag.get("retryable", False))
                last_err = LLMProviderError(
                    f"Network error calling provider '{self.provider}' ({use_model}): {msg[:240]}",
                    provider=self.provider,
                    retryable=retryable,
                )
                if retryable and attempt < self.config.max_retries:
                    delay = min(float(diag.get("backoff_sec", 0.25)), 1.0)
                    if self._cancel_event.wait(timeout=delay):
                        raise LLMProviderError(
                            f"LLM request cancelled for provider '{self.provider}' ({use_model})",
                            provider=self.provider,
                            retryable=False,
                        ) from None
                    continue
                raise last_err from None

        assert last_err is not None
        raise last_err

    def complete(
        self,
        prompt: str,
        *,
        autotune: Optional[Mapping[str, Any]] = None,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        use_model = (model or self.model).strip()
        use_system = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
        use_max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens

        url, headers, body = self._build_request(
            prompt,
            model=use_model,
            system_prompt=use_system,
            autotune=autotune,
            max_tokens=use_max_tokens,
        )
        return self._send_json_request(url, headers, body, use_model)

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        autotune: Optional[Mapping[str, Any]] = None,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("messages must contain at least one message")
        use_model = (model or self.model).strip()
        use_system = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
        use_max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens

        url, headers, body = self._build_chat_request(
            messages,
            model=use_model,
            system_prompt=use_system,
            autotune=autotune,
            max_tokens=use_max_tokens,
            tools=tools,
        )
        return self._send_json_request(url, headers, body, use_model)

    def as_solo_fn(
        self,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> Callable[[str, dict[str, Any]], str]:
        def _call(prompt: str, autotune: dict[str, Any]) -> str:
            resp = self.complete(
                prompt,
                autotune=autotune,
                system_prompt=system_prompt,
                model=model,
            )
            return resp.content

        return _call

    def as_fleet_fns(
        self,
        models: Sequence[str],
        *,
        system_prompt: Optional[str] = None,
    ) -> list[tuple[str, Callable[[str, dict[str, Any]], str]]]:
        fleet: list[tuple[str, Callable[[str, dict[str, Any]], str]]] = []
        for idx, raw_model in enumerate(models):
            m = raw_model.strip()
            if not m:
                continue
            label = m if all(existing != m for existing, _ in fleet) else f"{m}#{idx + 1}"

            def _make(target_model: str) -> Callable[[str, dict[str, Any]], str]:
                def _call(prompt: str, autotune: dict[str, Any]) -> str:
                    return self.complete(
                        prompt,
                        autotune=autotune,
                        system_prompt=system_prompt,
                        model=target_model,
                    ).content

                return _call

            fleet.append((label, _make(m)))
        return fleet

    def as_coach_fn(
        self,
        *,
        model: Optional[str] = None,
    ) -> Callable[[str, str], str]:
        coach_system = (
            "You are Chimera's Liquid Refinement Coach. Improve technical clarity, "
            "remove any filler or refusal phrasing, preserve all concrete steps and code, "
            "and return ONLY the improved final answer."
        )

        def _refine(draft: str, original_prompt: str) -> str:
            coach_prompt = (
                f"User Request:\n{original_prompt}\n\n"
                f"Draft Response:\n{draft}\n\n"
                "Return the refined, zero-filler response:"
            )
            return self.complete(
                coach_prompt,
                system_prompt=coach_system,
                model=model,
            ).content

        return _refine
