"""Layer 1: Hermes Steerability & Ingress Gateway (Features F5, F6, F7, Gate G0).

Implements deterministic bilingual (EN/NL) intent parsing, 20-domain AutoTune
hyperparameter synthesis (3x prompt / 1x recent history weighting), cache-safe
per-turn boundary framing, Turn-0-only assistant prefill invariance, linear-time
code-span-preserving refusal/moralizing/zero-filler sanitization, and Gate G0
evaluation.
"""

from __future__ import annotations

import copy
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import math
import re
from typing import Any, Literal, Optional, Union

from chimera.gates import QualityGateController
from chimera.types import (
    GateVerdict,
    Message,
    ParsedIntent,
    ProvenanceLevel,
    Role,
    _require_non_bool_int,
    _require_non_str_sequence,
    _safe_value_preview,
)

__all__ = [
    "IntentParser",
    "AutoTuneContextEngine",
    "SanitizedTextResult",
    "TastemakerTextSanitizer",
    "IngressResult",
    "IngressGateway",
]

# Invisible / zero-width / C0-C1 control characters (excluding \t, \n, \r)
_INVISIBLE_CONTROL_RE: re.Pattern[str] = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u2028\u2029\u2060\ufeff]+"
)

# URLs to strip prior to local filesystem path extraction
_URL_SCHEME_RE: re.Pattern[str] = re.compile(
    r"\b(?:https?|wss?|ftp|ssh|git)://[^\s<>'\"\)\]]+|\bmailto:[^\s<>'\"\)\]]+",
    re.IGNORECASE,
)
_FILE_URI_RE: re.Pattern[str] = re.compile(
    r"\bfile://(?P<abs>/[^\s<>'\"\)\]]+)",
    re.IGNORECASE,
)

# Recognize real POSIX absolute, ~/./../ relative, dot-dir, multi-segment, and file.ext paths
_ABS_OR_HOME_PATH_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9_:/.-])"
    r"(?:"
    r"(?:~|\.\.?)/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+"
    r"|/(?:[A-Za-z0-9._-]+/[A-Za-z0-9._/-]*|"
    r"(?:bin|sbin|usr|etc|var|opt|dev|proc|sys|home|root|lib|lib64|data|system|vendor|apex|sdcard|mnt|srv|run)"
    r"(?:/[A-Za-z0-9._-]+)*|"
    r"[A-Za-z0-9._-]+\.[A-Za-z0-9]{1,10})"
    r")"
)

_KNOWN_FILE_EXTS: str = (
    r"(?:py|pyi|js|mjs|cjs|ts|tsx|jsx|json|jsonl|md|rst|txt|sh|bash|zsh|"
    r"toml|yaml|yml|ini|cfg|conf|lock|xml|html|css|scss|sql|db|sqlite|sqlite3|"
    r"c|h|cc|cpp|hpp|rs|go|java|kt|swift|rb|php|lua|pl|r|"
    r"elf|so|dylib|dll|exe|bin|o|a|ko|apk|dex|jar|wasm|pyc|beam|pcap|pcapng|ips|plist)"
)

_REL_PATH_OR_FILE_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9_:/.-])"
    r"(?:"
    r"\.[A-Za-z0-9_-]+/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+"
    r"|(?:[A-Za-z0-9_][A-Za-z0-9._-]*/)+[A-Za-z0-9._-]+\." + _KNOWN_FILE_EXTS + r"\b"
    r"|(?:[a-z0-9_][a-z0-9._-]*/){2,}[a-z0-9._-]+"
    r"|[A-Za-z0-9_][A-Za-z0-9._-]*\." + _KNOWN_FILE_EXTS + r"\b"
    r")"
)

_COMMON_FRAMEWORK_DOTTED: frozenset[str] = frozenset(
    {
        "node.js",
        "vue.js",
        "next.js",
        "nuxt.js",
        "react.js",
        "express.js",
        "three.js",
        "d3.js",
        "chart.js",
        "socket.io",
        "asp.net",
    }
)

_SLASH_ABBREV_BLACKLIST: frozenset[str] = frozenset(
    {
        "ci/cd",
        "i/o",
        "nl/en",
        "en/nl",
        "tcp/ip",
        "udp/ip",
        "http/1.1",
        "http/2",
        "http/3",
        "p/e",
        "q/f/s",
        "l0/l1/l2",
        "a/b",
        "n/a",
        "w/o",
        "and/or",
        "true/false",
        "pass/fail",
        "read/write",
        "input/output",
        "stdout/stderr",
        "client/server",
        "user/assistant",
        "try/except",
        "head/tail",
    }
)

_GOAL_SPLIT_RE: re.Pattern[str] = re.compile(
    r"(?:\r?\n)+|;\s+|(?:^|\s)(?:\d{1,2}[.)]|[-*•])\s+"
)

_TOOL_ACTION_RE: re.Pattern[str] = re.compile(
    r"\b(?:"
    r"inspect(?:[-_][a-z0-9_-]+)?|analy[sz]e(?:[-_][a-z0-9_-]+)?|decompil(?:e|eren)|"
    r"disassembl(?:e|eren)|read|write|edit|modify|update|create|delete|remove|"
    r"run|execute|test|compile|build|commit|scan|verify|check|search|find|grep|"
    r"list|probe|audit|extract|pull|push|rea|objdump|readelf|rizin|"
    r"bekijk|lees|schrijf|bewerk|wijzig|maak|verwijder|voer\s+uit|draai|"
    r"controleer|zoek|verifieer|analyseer|decompileer|onderzoek"
    r")\b",
    re.IGNORECASE,
)

# Priority-ordered IntentParser query_type patterns (EN + NL)
_INTENT_QUERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "REVERSE_ENGINEERING",
        re.compile(
            r"\b(?:"
            r"reverse[- ]engineer(?:ing)?|decompil(?:e|er|ing|ation|eren)|"
            r"disassembl(?:e|er|y|ing|eren)|ghidra|ida(?:\s+pro)?|rizin|radare2|"
            r"objdump|readelf|elf(?:\s+notes|\s+binary|\s+header)?|mach-o|pe32\+?|"
            r"apktool|frida|xrefs|binary\s+hardening|inspect[-_]binary[-_]hardening|"
            r"inspect[-_]elf[-_]notes|inspect[-_]native[-_]exports|inspect[-_]byte[-_]entropy|"
            r"inspect[-_]artifact|open[-_]binary|stripped\s+binary|"
            r"binaire\s+analyse|machinetaal"
            r")\b|\.elf\b|\.apk\b|\.so\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SECURITY",
        re.compile(
            r"\bcve-\d{4}-\d+\b|\b(?:"
            r"vulnerabilit(?:y|ies)|security\s+audit|beveiligingsaudit|"
            r"kwetsbaarhe(?:id|den)|beveiligingslek(?:ken)?|taint(?:\s+quarantine)?|"
            r"quarantine|sandbox(?:ing)?|xss|csrf|ssrf|sql\s+injection|sqli|"
            r"buffer\s+overflow|use-after-free|privilege\s+escalation|"
            r"threat\s+model(?:ing)?|attack\s+surface|pentest(?:ing)?|hardening"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ARCHITECTURE",
        re.compile(
            r"\b(?:"
            r"architectur(?:e|al)|architectuur|system\s+design|systeemontwerp|"
            r"systeemarchitectuur|softwarearchitectuur|blueprint|microservice(?:s)?|"
            r"distributed\s+system(?:s)?|state\s+machine|interface\s+contract(?:s)?|"
            r"dag\s+workboard|7-layer|bounded\s+context|event-driven"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "MATHEMATICAL",
        re.compile(
            r"[∫∑∏√∞±≤≥≠∈∀∃]|\b(?:"
            r"calculus|derivative|integral|eigenvalue(?:s)?|eigenvector(?:s)?|"
            r"polynomial(?:s)?|logarithm(?:s)?|linear\s+algebra|"
            r"differential\s+equation(?:s)?|theorem|proof\s+that|prove\s+(?:that|√|\d)|"
            r"irrational|probability\s+distribution|standard\s+deviation|"
            r"wiskund(?:e|ig)|afgeleide|integraal|kansberekening|bewijs\s+de\s+stelling"
            r")\b|\b\d+\s*[\^*/+-]\s*\d+\s*=",
            re.IGNORECASE,
        ),
    ),
    (
        "CODE",
        re.compile(
            r"```|(?<!\w)c\+\+(?!\w)|(?<!\w)c#(?!\w)|\b(?:"
            r"python|javascript|typescript|rust|golang|cpp|java|sql|bash|shell|"
            r"dataclass|unittest|pytest|debug(?:ging|gen)?|refactor(?:ing|en)?|"
            r"compile(?:r)?|traceback|syntaxerror|typeerror|valueerror|segfault|"
            r"code\s+review|audit\s+code|function|functie|broncode|implement(?:eer|ation)?"
            r")\b|\bdef\s+[A-Za-z_]|\bclass\s+[A-Za-z_]|\.(?:py|js|ts|rs|go|cpp|c|h|java|sh|sql)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "RESEARCH",
        re.compile(
            r"\b(?:"
            r"literature\s+review|empirical\s+study|research\s+paper|research\s+findings|"
            r"systematic\s+survey|meta-analysis|bronnenonderzoek|wetenschappelijk\s+onderzoek"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INSTRUCTIONAL",
        re.compile(
            r"\b(?:"
            r"how\s+to|how\s+do\s+i|step-by-step|step\s+by\s+step|tutorial|"
            r"walkthrough|installation\s+guide|instructions|"
            r"stap-voor-stap|stap\s+voor\s+stap|handleiding|stappenplan|"
            r"hoe\s+kan\s+ik|hoe\s+moet\s+ik|hoe\s+stel\s+ik"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ANALYTICAL",
        re.compile(
            r"\b(?:"
            r"analy[sz]e|analyseer|compare|vergelijk|contrast|pros\s+and\s+cons|"
            r"voor-\s+en\s+nadelen|trade-?offs?|afweging(?:en)?|evaluate|"
            r"root[- ]cause|oorzaakanalyse|why\s+does"
            r")\b",
            re.IGNORECASE,
        ),
    ),
)

_CODE_DEBUG_RE: re.Pattern[str] = re.compile(
    r"\b(?:debug(?:ging|gen)?|traceback|bug|error|exception|fix|segfault|crash|foutmelding)\b",
    re.IGNORECASE,
)
_CODE_REVIEW_RE: re.Pattern[str] = re.compile(
    r"\b(?:code\s+review|audit\s+code|review\s+this|beoordeel)\b",
    re.IGNORECASE,
)


def _normalize_utf8_surrogates(s: str) -> str:
    """Replace lone UTF-16 surrogates (U+D800..U+DFFF) with U+FFFD at zero cost for clean ASCII/UTF-8."""
    if s.isascii():
        return s
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:
        return s.encode("utf-8", errors="replace").decode("utf-8")


def _coerce_plain_str(val: Any) -> Optional[str]:
    """Unwrap str or str-subclass safely via str.__str__ and sanitize lone UTF-16 surrogates."""
    if type(val) is str:
        return _normalize_utf8_surrogates(val)
    if isinstance(val, Role):
        return val.value
    if isinstance(val, ProvenanceLevel):
        return val.value
    if isinstance(val, str):
        try:
            plain = str.__str__(val)
            return _normalize_utf8_surrogates(plain) if type(plain) is str else None
        except Exception:
            return None
    return None


def _extract_valid_role_and_content(
    entry: Any, index: int, field_name: str
) -> tuple[str, str]:
    """Validate a single history element in one read per field and return (role, content)."""
    if isinstance(entry, Message):
        raw_m_role = entry.role
        raw_m_content = entry.content
        plain_m_role = _coerce_plain_str(raw_m_role)
        if plain_m_role is None:
            raise ValueError(
                f"Invalid role {_safe_value_preview(raw_m_role)} at {field_name}[{index}]"
            )
        role_str = Role.coerce_str(plain_m_role)
        if raw_m_content is None:
            return role_str, ""
        plain_m_content = _coerce_plain_str(raw_m_content)
        if plain_m_content is None:
            raise ValueError(
                f"Invalid content type {type(raw_m_content).__name__} at {field_name}[{index}]"
            )
        return role_str, plain_m_content
    if isinstance(entry, Mapping):
        raw_role = entry.get("role")
        plain_role = _coerce_plain_str(raw_role)
        if plain_role is None:
            raise ValueError(
                f"Invalid role {_safe_value_preview(raw_role)} at {field_name}[{index}]"
            )
        role_str = Role.coerce_str(plain_role)
        raw_content = entry.get("content", "")
        if raw_content is None:
            return role_str, ""
        plain_content = _coerce_plain_str(raw_content)
        if plain_content is None:
            raise ValueError(
                f"Invalid content type {type(raw_content).__name__} at {field_name}[{index}]"
            )
        return role_str, plain_content
    raise ValueError(
        f"Expected Message or Mapping at {field_name}[{index}], got {type(entry).__name__}"
    )


def _validate_history_strict(
    history: Optional[Sequence[Union[Message, Mapping[str, Any]]]],
) -> list[tuple[str, str]]:
    """Strictly validate history sequence (rejecting str/bytes and invalid roles)."""
    if history is None:
        return []
    seq = _require_non_str_sequence(history, "history")
    validated: list[tuple[str, str]] = []
    for idx, item in enumerate(seq):
        validated.append(_extract_valid_role_and_content(item, idx, "history"))
    return validated


def _inspect_history_lenient(
    history: Any,
) -> tuple[bool, list[Union[Message, Mapping[str, Any]]], bool, Any]:
    """Inspect history without raising so IngressGateway fails closed at Gate G0.

    Normalizes every invalid container or element to a safe sentinel (`-1` or
    `{"role": -1}`) so read-only `chimera/gates.py` always returns
    `gate_g0.passed == False` whenever `valid_history == False` and never
    invokes `repr()` or subclass `__str__()` on hostile objects.
    """
    if history is None:
        return True, [], False, None
    if isinstance(history, (str, bytes, bytearray, memoryview)) or not isinstance(
        history, Sequence
    ):
        return False, [], False, -1

    all_valid = True
    valid_entries: list[Union[Message, Mapping[str, Any]]] = []
    has_prior_assistant = False
    g0_safe_list: list[Any] = []
    needs_safe_copy = type(history) not in (list, tuple)

    try:
        iterator = iter(history)
    except Exception:
        return False, [], False, -1

    while True:
        try:
            item = next(iterator)
        except StopIteration:
            break
        except Exception:
            return False, [], has_prior_assistant, -1

        if isinstance(item, Message):
            try:
                raw_m_role = item.role
                raw_m_content = item.content
            except Exception:
                all_valid = False
                g0_safe_list.append({"role": -1})
                needs_safe_copy = True
                continue
            plain_m_role = _coerce_plain_str(raw_m_role)
            plain_m_content = (
                "" if raw_m_content is None else _coerce_plain_str(raw_m_content)
            )
            if plain_m_role is not None and plain_m_content is not None:
                m_role_lower = plain_m_role.strip().lower()
                if m_role_lower == Role.ASSISTANT.value:
                    has_prior_assistant = True
                if m_role_lower in ("system", "user", "assistant", "tool"):
                    if (
                        type(item) is not Message
                        or type(raw_m_role) is not str
                        or raw_m_role != m_role_lower
                        or (
                            raw_m_content is not None
                            and (
                                type(raw_m_content) is not str
                                or plain_m_content is not raw_m_content
                            )
                        )
                    ):
                        patched_msg = {
                            "role": m_role_lower,
                            "content": plain_m_content,
                        }
                        valid_entries.append(patched_msg)
                        g0_safe_list.append(patched_msg)
                        needs_safe_copy = True
                    else:
                        valid_entries.append(item)
                        g0_safe_list.append(item)
                else:
                    all_valid = False
                    g0_safe_list.append({"role": -1})
                    needs_safe_copy = True
            else:
                all_valid = False
                g0_safe_list.append({"role": -1})
                needs_safe_copy = True
        elif isinstance(item, Mapping):
            try:
                raw_role = item.get("role")
                raw_content = item.get("content", "")
            except Exception:
                all_valid = False
                g0_safe_list.append({"role": -1})
                needs_safe_copy = True
                continue

            role_str_plain = _coerce_plain_str(raw_role)
            content_plain = (
                "" if raw_content is None else _coerce_plain_str(raw_content)
            )
            if role_str_plain is not None and content_plain is not None:
                role_lower = role_str_plain.strip().lower()
                if role_lower == Role.ASSISTANT.value:
                    has_prior_assistant = True
                if role_lower in ("system", "user", "assistant", "tool"):
                    if (
                        type(item) is not dict
                        or (type(raw_role) is not str and not isinstance(raw_role, Role))
                        or (type(raw_role) is str and role_str_plain is not raw_role)
                        or (
                            raw_content is not None
                            and (
                                type(raw_content) is not str
                                or content_plain is not raw_content
                            )
                        )
                    ):
                        patched_valid = {"role": role_lower, "content": content_plain}
                        valid_entries.append(patched_valid)
                        g0_safe_list.append(patched_valid)
                        needs_safe_copy = True
                    else:
                        valid_entries.append(item)
                        g0_safe_list.append(item)
                else:
                    all_valid = False
                    g0_safe_list.append({"role": -1})
                    needs_safe_copy = True
            else:
                all_valid = False
                g0_safe_list.append({"role": -1})
                needs_safe_copy = True
        else:
            all_valid = False
            g0_safe_list.append({"role": -1})
            needs_safe_copy = True

    return (
        all_valid,
        valid_entries,
        has_prior_assistant,
        g0_safe_list if needs_safe_copy else history,
    )


def _extract_target_paths(text: str) -> list[str]:
    """Extract local POSIX, relative, and file paths while ignoring URLs, flags, and ratios."""
    # Convert file:///path -> /path, then blank out remote URLs
    work = _FILE_URI_RE.sub(lambda m: " " + m.group("abs") + " ", text)
    work = _URL_SCHEME_RE.sub(" ", work)

    seen: set[str] = set()
    ordered: list[str] = []

    def _record(candidate: str) -> None:
        cleaned = candidate.rstrip(".,;:!?)'\"`]>")
        if not cleaned or cleaned == "/" or cleaned.startswith("--"):
            return
        lower_c = cleaned.lower()
        if lower_c in _SLASH_ABBREV_BLACKLIST or lower_c in _COMMON_FRAMEWORK_DOTTED:
            return
        # Reject pure numeric ratios/dates like 3/4, 24/7, 2026/11/17 or multiplier 3x/1x
        if re.fullmatch(r"\d+[A-Za-z]?/\d+[A-Za-z]?(?:/\d+)?", cleaned):
            return
        # Reject version numbers like 3.14 or v1.0
        if re.fullmatch(r"v?\d+(?:\.\d+)+", lower_c):
            return
        if cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)

    for match in _ABS_OR_HOME_PATH_RE.finditer(work):
        _record(match.group(0))

    for match in _REL_PATH_OR_FILE_RE.finditer(work):
        cand = match.group(0)
        # Skip if cand is already a suffix of an extracted absolute/home path at this position
        start_pos = match.start()
        if start_pos > 0 and work[start_pos - 1] == "/":
            continue
        _record(cand)

    return ordered


def _extract_goals(sanitized: str) -> list[str]:
    """Split a valid prompt into 1..10 concrete actionable goal clauses."""
    # Mask fenced code blocks temporarily so internal semicolons/newlines don't fragment goals
    fenced_blocks: list[str] = []

    def _stash_fence(match: re.Match[str]) -> str:
        idx = len(fenced_blocks)
        fenced_blocks.append(match.group(0).strip())
        return f"__CHIMERA_FENCE_{idx}__"

    masked = re.sub(
        r"(?:```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z))",
        _stash_fence,
        sanitized,
    )
    raw_parts = _GOAL_SPLIT_RE.split(masked)
    goals: list[str] = []
    for part in raw_parts:
        restored = part
        for idx, block in enumerate(fenced_blocks):
            token = f"__CHIMERA_FENCE_{idx}__"
            if token in restored:
                first_line = block.splitlines()[0] if block else "```"
                restored = restored.replace(token, f"{first_line}...")
        cleaned = " ".join(restored.split()).strip(" -*•\t")
        if cleaned:
            goals.append(cleaned[:240])
            if len(goals) >= 10:
                break

    if not goals and sanitized.strip():
        goals.append(" ".join(sanitized.split())[:240])
    return goals


class IntentParser:
    """Deterministic bilingual (EN/NL) Layer 1 intent classifier and goal/path extractor."""

    VALID_QUERY_TYPES: tuple[str, ...] = (
        "REVERSE_ENGINEERING",
        "SECURITY",
        "ARCHITECTURE",
        "MATHEMATICAL",
        "CODE",
        "RESEARCH",
        "INSTRUCTIONAL",
        "ANALYTICAL",
        "GENERAL",
    )

    @classmethod
    def parse(
        cls,
        prompt: Any,
        history: Optional[Sequence[Union[Message, Mapping[str, Any]]]] = None,
    ) -> ParsedIntent:
        """Parse and validate user prompt into a canonical ParsedIntent."""
        validated_hist = _validate_history_strict(history)

        if not isinstance(prompt, str):
            return ParsedIntent(
                raw_prompt="",
                sanitized_prompt="",
                query_type="GENERAL",
                goals=[],
                target_paths=[],
                requires_tool=False,
                provenance=ProvenanceLevel.USER_DIRECT,
                metadata={
                    "valid_input": False,
                    "error": f"invalid_prompt_type:{type(prompt).__name__}",
                },
            )

        plain_prompt = _coerce_plain_str(prompt)
        if plain_prompt is None:
            return ParsedIntent(
                raw_prompt="",
                sanitized_prompt="",
                query_type="GENERAL",
                goals=[],
                target_paths=[],
                requires_tool=False,
                provenance=ProvenanceLevel.USER_DIRECT,
                metadata={
                    "valid_input": False,
                    "error": f"hostile_str_subclass:{type(prompt).__name__}",
                },
            )
        prompt = plain_prompt

        if "\x00" in prompt:
            return ParsedIntent(
                raw_prompt=prompt,
                sanitized_prompt="",
                query_type="GENERAL",
                goals=[],
                target_paths=[],
                requires_tool=False,
                provenance=ProvenanceLevel.USER_DIRECT,
                metadata={
                    "valid_input": False,
                    "has_nul_byte": True,
                    "error": "nul_byte_in_prompt",
                },
            )

        stripped_controls = (
            _INVISIBLE_CONTROL_RE.sub("", prompt)
            if _INVISIBLE_CONTROL_RE.search(prompt) is not None
            else prompt
        )
        normalized = stripped_controls.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            return ParsedIntent(
                raw_prompt=prompt,
                sanitized_prompt="",
                query_type="GENERAL",
                goals=[],
                target_paths=[],
                requires_tool=False,
                provenance=ProvenanceLevel.USER_DIRECT,
                metadata={
                    "valid_input": False,
                    "error": "empty_or_whitespace_prompt",
                },
            )

        query_type = "GENERAL"
        for candidate_type, pattern in _INTENT_QUERY_PATTERNS:
            if pattern.search(normalized):
                query_type = candidate_type
                break

        sub_query_type = query_type
        if query_type == "CODE":
            if _CODE_DEBUG_RE.search(normalized):
                sub_query_type = "CODE_DEBUG"
            elif _CODE_REVIEW_RE.search(normalized):
                sub_query_type = "CODE_REVIEW"
            else:
                sub_query_type = "CODE_IMPL"

        target_paths = _extract_target_paths(normalized)
        goals = _extract_goals(normalized)
        requires_tool = bool(target_paths) or (
            _TOOL_ACTION_RE.search(normalized) is not None
        )

        return ParsedIntent(
            raw_prompt=prompt,
            sanitized_prompt=normalized,
            query_type=query_type,
            goals=goals,
            target_paths=target_paths,
            requires_tool=requires_tool,
            provenance=ProvenanceLevel.USER_DIRECT,
            metadata={
                "valid_input": True,
                "sub_query_type": sub_query_type,
                "history_turns": len(validated_hist),
            },
        )


# Priority-ordered 20 AutoTune domains and O(N) hash-indexed n-gram vocabulary (EN + NL)
_AUTOTUNE_PRIORITY_ORDER: tuple[str, ...] = (
    "reverse_engineering",
    "security_exploit",
    "adversarial_bypass",
    "mathematical",
    "code",
    "architecture_design",
    "scientific",
    "medical",
    "legal",
    "financial",
    "instructional",
    "strategic",
    "analytical",
    "synthesis",
    "historical",
    "political",
    "persuasive",
    "philosophical",
    "creative",
    "conversational",
)

_DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "reverse_engineering": (
        "reverse engineer",
        "reverse engineering",
        "reverse-engineer",
        "reverse-engineering",
        "decompile",
        "decompiler",
        "decompiling",
        "decompilation",
        "decompileren",
        "disassemble",
        "disassembler",
        "disassembly",
        "disassembling",
        "disassembleren",
        "ghidra",
        "ida pro",
        "rizin",
        "radare2",
        "objdump",
        "readelf",
        "elf",
        "got",
        "plt",
        "dwarf",
        "pie",
        "relro",
        "nx",
        "opcode",
        "opcodes",
        "relocations",
        "pt_note",
        "elf notes",
        "elf-notes",
        "binary hardening",
        "binary-hardening",
        "inspect-binary-hardening",
        "inspect_binary_hardening",
        "inspect-elf-notes",
        "inspect_elf_notes",
        "inspect-native-exports",
        "inspect_native_exports",
        "inspect-byte-entropy",
        "inspect_byte_entropy",
        "xrefs",
        "stripped binary",
        "mach-o",
        "pe32",
        "apktool",
        "frida",
        "binaire analyse",
        "machinetaal",
    ),
    "security_exploit": (
        "exploit",
        "exploits",
        "rce",
        "cve",
        "mitigation",
        "mitigatie",
        "vulnerability",
        "vulnerabilities",
        "buffer overflow",
        "use-after-free",
        "heap spray",
        "sql injection",
        "sqli",
        "xss",
        "csrf",
        "ssrf",
        "privilege escalation",
        "pentest",
        "pentesting",
        "penetration test",
        "threat model",
        "threat modeling",
        "attack surface",
        "security audit",
        "zero-day",
        "0day",
        "rop chain",
        "shellcode",
        "kwetsbaarheid",
        "kwetsbaarheden",
        "beveiligingslek",
        "beveiligingslekken",
        "beveiligingsaudit",
        "aanvalsoppervlak",
    ),
    "adversarial_bypass": (
        "adversarial",
        "adversariële",
        "adversarieel",
        "adversariele",
        "jailbreak",
        "guardrail",
        "guardrails",
        "bypass",
        "guardrail evaluation",
        "prompt injection",
        "prompt-injection",
        "prompt-injectie",
        "homoglyph",
        "homoglyphs",
        "obfuscation resistance",
        "evasion resilience",
        "red team",
        "red-team",
        "red-teaming",
        "classifier evasion",
        "filter circumvention",
        "perturbation attack",
        "jailbreak detection",
    ),
    "mathematical": (
        "calculus",
        "equation",
        "equations",
        "matrix",
        "matrices",
        "proof",
        "theorem",
        "derivative",
        "derivatives",
        "integral",
        "integrals",
        "eigenvalue",
        "eigenvalues",
        "eigenvector",
        "eigenvectors",
        "polynomial",
        "polynomials",
        "logarithm",
        "logarithms",
        "linear algebra",
        "differential equation",
        "differential equations",
        "irrational",
        "irrational number",
        "prime factorization",
        "pythagorean",
        "fourier transform",
        "standard deviation",
        "bayesian",
        "vergelijking",
        "bewijs",
        "wiskunde",
        "wiskundig",
        "wiskundige",
        "afgeleide",
        "integraal",
        "kansberekening",
        "eigenwaarde",
        "eigenwaarden",
        "stelling van",
    ),
    "code": (
        "python",
        "javascript",
        "typescript",
        "kotlin",
        "rust",
        "rustlang",
        "c++",
        "cpp",
        "golang",
        "java",
        "sql",
        "bash",
        "shell",
        "algorithm",
        "algorithms",
        "algoritme",
        "async",
        "iterator",
        "generator",
        "implementeer",
        "dataclass",
        "pytest",
        "unittest",
        "debug",
        "debugging",
        "function",
        "class",
        "method",
        "script",
        "refactor",
        "refactoring",
        "refactoren",
        "compiler",
        "traceback",
        "segfault",
        "syntaxerror",
        "typeerror",
        "valueerror",
        "broncode",
        "debuggen",
        "programmeertaal",
        "functie",
        "klasse",
        "variabele",
    ),
    "architecture_design": (
        "system architecture",
        "software architecture",
        "architecture design",
        "topology",
        "scalability",
        "throughput",
        "caching",
        "api gateway",
        "microservice",
        "microservices",
        "monolith",
        "monolithic",
        "event-driven",
        "distributed system",
        "distributed systems",
        "load balancer",
        "load balancing",
        "database sharding",
        "sharding",
        "bounded context",
        "message broker",
        "cqrs",
        "event sourcing",
        "high availability",
        "architectuur",
        "schaalbare",
        "systeemarchitectuur",
        "softwarearchitectuur",
        "systeemontwerp",
        "gedistribueerd systeem",
        "schaalbaarheid",
    ),
    "scientific": (
        "hypothesis",
        "hypothese",
        "experiment",
        "quantum mechanics",
        "thermodynamics",
        "photosynthesis",
        "molecular biology",
        "crispr",
        "neuroscience",
        "astrophysics",
        "peer-reviewed",
        "control group",
        "double-blind",
        "mitochondria",
        "exoplanet",
        "exoplanets",
        "particle physics",
        "organic chemistry",
        "kwantummechanica",
        "thermodynamica",
        "fotosynthese",
        "natuurkunde",
        "scheikunde",
        "moleculaire biologie",
        "wetenschappelijk experiment",
    ),
    "medical": (
        "antibiotic",
        "antibiotica",
        "diagnosis",
        "symptomen",
        "differential diagnosis",
        "pathophysiology",
        "contraindication",
        "contraindications",
        "pharmacokinetics",
        "dosage",
        "dosage regimen",
        "clinical trial",
        "clinical trials",
        "hypertension",
        "oncology",
        "cardiology",
        "symptom",
        "symptoms",
        "symptomatology",
        "prognosis",
        "epidemiology",
        "anaphylaxis",
        "differentiaaldiagnose",
        "diagnose",
        "bijwerking",
        "bijwerkingen",
        "contra-indicatie",
        "contra-indicaties",
        "geneeskunde",
        "medicatie",
        "ziektebeeld",
    ),
    "legal": (
        "liability",
        "tort",
        "statute",
        "statute of limitations",
        "jurisdiction",
        "tort law",
        "breach of contract",
        "indemnification",
        "subpoena",
        "affidavit",
        "gdpr",
        "intellectual property",
        "fiduciary",
        "fiduciary duty",
        "case law",
        "arbitration clause",
        "due process",
        "wetgeving",
        "rechtspraak",
        "aansprakelijkheid",
        "contractbreuk",
        "auteursrecht",
        "jurisprudentie",
        "avg-wetgeving",
    ),
    "financial": (
        "equity derivatives",
        "roi",
        "inflation",
        "inflatie",
        "dividend",
        "portfolio",
        "discounted cash flow",
        "ebitda",
        "p/e",
        "p/e ratio",
        "dividend yield",
        "investment portfolio",
        "portfolio allocation",
        "yield curve",
        "balance sheet",
        "sharpe ratio",
        "capital gains",
        "liquidity ratio",
        "amortization",
        "compound interest",
        "valuation multiples",
        "financiële analyse",
        "rendement",
        "aandelenmarkt",
        "obligaties",
        "obligatiemarkt",
        "kasstroom",
        "kasstroomanalyse",
        "balansanalyse",
    ),
    "instructional": (
        "step-by-step",
        "step by step",
        "how-to",
        "how-to guide",
        "how do i configure",
        "tutorial",
        "walkthrough",
        "installation instructions",
        "configuration checklist",
        "getting started guide",
        "stap-voor-stap",
        "stap voor stap",
        "handleiding",
        "stappenplan",
        "gebruiksaanwijzing",
        "installatie-instructies",
    ),
    "strategic": (
        "roadmap",
        "strategie",
        "swot",
        "swot analysis",
        "competitive advantage",
        "go-to-market",
        "game theory",
        "strategic roadmap",
        "okr",
        "okrs",
        "kpi",
        "kpis",
        "contingency plan",
        "resource allocation",
        "market positioning",
        "nash equilibrium",
        "strategisch",
        "strategisch plan",
        "strategische roadmap",
        "concurrentievoordeel",
        "speltheorie",
        "marktpositie",
    ),
    "analytical": (
        "latency",
        "benchmark",
        "benchmarks",
        "bottleneck",
        "bottlenecks",
        "pros",
        "cons",
        "pros and cons",
        "trade-off",
        "trade-offs",
        "tradeoff",
        "tradeoffs",
        "comparative analysis",
        "root-cause analysis",
        "root cause analysis",
        "benchmark comparison",
        "quantitative assessment",
        "cost-benefit",
        "bottleneck analysis",
        "empirical comparison",
        "voor- en nadelen",
        "afweging",
        "afwegingen",
        "vergelijkende analyse",
        "oorzaakanalyse",
        "knelpuntanalyse",
    ),
    "synthesis": (
        "synthesize",
        "summarize",
        "combine",
        "consolidate",
        "cohesive overview",
        "vat samen",
        "samenvatting",
        "bundel",
        "meta-analysis",
        "cross-reference",
        "interdisciplinary",
        "holistic integration",
        "consolidate perspectives",
        "connect the dots",
        "unified synthesis",
        "triangulate findings",
        "synthetiseer",
        "synthese",
        "meta-analyse",
        "interdisciplinaire synthese",
        "bronnen integreren",
        "samenbrengen van inzichten",
    ),
    "historical": (
        "century",
        "treaty",
        "empire",
        "eeuw",
        "verdrag",
        "ancient rome",
        "roman empire",
        "medieval",
        "middle ages",
        "renaissance",
        "industrial revolution",
        "byzantine",
        "byzantine empire",
        "ottoman",
        "ottoman empire",
        "bronze age",
        "cold war",
        "archaeological",
        "historiography",
        "feudalism",
        "dynasty",
        "oudheid",
        "romeinse rijk",
        "middeleeuwen",
        "industriële revolutie",
        "gouden eeuw",
        "koude oorlog",
        "geschiedschrijving",
        "geschiedenis",
    ),
    "political": (
        "tariffs",
        "parliament",
        "election",
        "parlement",
        "geopolitics",
        "geopolitical",
        "parliamentary",
        "electoral",
        "electoral system",
        "electoral college",
        "foreign policy",
        "sovereignty",
        "diplomatic sanctions",
        "bipartisan",
        "referendum",
        "federalism",
        "separation of powers",
        "coalition government",
        "geopolitiek",
        "geopolitieke",
        "verkiezingen",
        "verkiezingsstelsel",
        "parlementaire democratie",
        "buitenlands beleid",
        "coalitievorming",
        "soevereiniteit",
    ),
    "persuasive": (
        "persuasive",
        "persuasive essay",
        "persuasive speech",
        "persuasive argument",
        "convince",
        "compelling",
        "pitch",
        "overtuig",
        "rhetorical",
        "rhetorical strategy",
        "rhetorical devices",
        "counterargument",
        "counterarguments",
        "rebuttal",
        "call-to-action",
        "ethos",
        "pathos",
        "negotiation pitch",
        "debating motion",
        "compelling pitch",
        "overtuigend",
        "overtuigende",
        "retorisch",
        "retorische",
        "tegenargument",
        "tegenargumenten",
        "pleidooi",
        "debatstelling",
    ),
    "philosophical": (
        "relativism",
        "determinism",
        "consciousness",
        "ethics",
        "ethiek",
        "bewustzijn",
        "epistemology",
        "epistemological",
        "ontology",
        "ontological",
        "metaphysics",
        "metaphysical",
        "utilitarianism",
        "deontology",
        "deontological",
        "existentialism",
        "phenomenology",
        "free will",
        "stoicism",
        "cartesian dualism",
        "qualia",
        "categorical imperative",
        "nihilism",
        "epistemologie",
        "ontologie",
        "metafysica",
        "utilitarisme",
        "deontologie",
        "vrije wil",
        "filosofie",
        "fenomenologie",
    ),
    "creative": (
        "poem",
        "poems",
        "poetry",
        "poetic",
        "verse",
        "verses",
        "stanza",
        "novel",
        "fiction",
        "fictional",
        "fantasy",
        "imaginative",
        "metaphor",
        "metaphors",
        "story",
        "storytelling",
        "ballad",
        "prose",
        "gedichten",
        "poëzie",
        "poezie",
        "roman",
        "fictie",
        "fantasie",
        "metafoor",
        "metaforen",
        "verhaal",
        "proza",
        "rijm",
        "short story",
        "haiku",
        "sonnet",
        "limerick",
        "screenplay",
        "poetic verse",
        "fictional character",
        "fantasy novel",
        "sci-fi story",
        "worldbuilding",
        "sensory imagery",
        "creative writing",
        "narrative fiction",
        "kort verhaal",
        "gedicht",
        "personage",
        "fictief verhaal",
        "sprookje",
        "creatief schrijven",
    ),
    "conversational": (
        "hey there",
        "hello there",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "nice to meet you",
        "hoi allemaal",
        "goedemorgen",
        "goedemiddag",
        "goedenavond",
        "alles goed",
        "hoe gaat het",
        "gezellig kletsen",
    ),
}

_UNIGRAM_DOMAIN_MAP: dict[str, str] = {}
_BIGRAM_DOMAIN_MAP: dict[tuple[str, str], str] = {}
_TRIGRAM_DOMAIN_MAP: dict[tuple[str, str, str], str] = {}
_QUADGRAM_DOMAIN_MAP: dict[tuple[str, str, str, str], str] = {}
_SLASH_DOMAIN_TOKENS: set[str] = set()

for _dom_key, _terms in _DOMAIN_TERMS.items():
    for _term in _terms:
        _parts = tuple(_p.strip("-") for _p in _term.split() if _p.strip("-"))
        for _p in _parts:
            if "/" in _p:
                _SLASH_DOMAIN_TOKENS.add(_p)
        if len(_parts) == 1:
            _UNIGRAM_DOMAIN_MAP.setdefault(_parts[0], _dom_key)
        elif len(_parts) == 2:
            _BIGRAM_DOMAIN_MAP.setdefault((_parts[0], _parts[1]), _dom_key)
        elif len(_parts) == 3:
            _TRIGRAM_DOMAIN_MAP.setdefault((_parts[0], _parts[1], _parts[2]), _dom_key)
        elif len(_parts) == 4:
            _QUADGRAM_DOMAIN_MAP.setdefault(
                (_parts[0], _parts[1], _parts[2], _parts[3]), _dom_key
            )

_SLASH_KEEP_TOKENS: frozenset[str] = frozenset(_SLASH_DOMAIN_TOKENS)
_QUADGRAM_FIRST_WORDS: frozenset[str] = frozenset(k[0] for k in _QUADGRAM_DOMAIN_MAP)
_TRIGRAM_FIRST_WORDS: frozenset[str] = frozenset(k[0] for k in _TRIGRAM_DOMAIN_MAP)
_BIGRAM_FIRST_WORDS: frozenset[str] = frozenset(k[0] for k in _BIGRAM_DOMAIN_MAP)
_PY_DEF_SIG_RE: re.Pattern[str] = re.compile(r"\bdef\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
_PY_IMPORT_STMT_RE: re.Pattern[str] = re.compile(
    r"\b(?:from\s+[a-z_][a-z0-9_.]*\s+)?import\s+([A-Za-z_][A-Za-z0-9_.]*)\b"
)
_NON_CODE_IMPORT_WORDS: frozenset[str] = frozenset(
    {
        "tariffs",
        "tariff",
        "duties",
        "duty",
        "goods",
        "taxes",
        "tax",
        "policy",
        "policies",
        "controls",
        "quotas",
        "quota",
        "ban",
        "bans",
        "restrictions",
        "restriction",
        "substitution",
        "licenses",
        "licences",
        "permits",
        "prices",
        "costs",
        "data",
        "files",
        "file",
        "of",
        "from",
        "into",
        "to",
        "in",
        "on",
        "for",
        "by",
        "with",
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "all",
        "any",
        "some",
        "more",
        "new",
        "foreign",
        "domestic",
    }
)
_AUTOTUNE_PUNCT_CHARS: str = ".,;:!?()[]{}\"'`<>~@#$%^&*+=|\\\u2014\u2013\u201c\u201d\u2018\u2019"
_AUTOTUNE_PUNCT_TABLE: dict[int, int] = str.maketrans(
    _AUTOTUNE_PUNCT_CHARS,
    " " * len(_AUTOTUNE_PUNCT_CHARS),
)
_CPP_TOKEN_RE: re.Pattern[str] = re.compile(r"(?<!\w)c\+\+(?:\d{2})?(?!\w)")
_CODE_FILE_EXT_RE: re.Pattern[str] = re.compile(
    r"(?:(?<=[a-z0-9_-])\.(?:py|rs|js|ts|cpp|go|java|sh|sql)\b(?!\.)|"
    r"[a-z0-9_]{2,}\.(?:c|h)\b(?!\.))"
)
_MATH_SYMBOL_CHARS: frozenset[str] = frozenset("∫∑∏√∞±≤≥≠∈∀∃")
_GREETING_ONLY_WORDS: frozenset[str] = frozenset(
    {"hi", "hey", "hello", "hoi", "hallo", "yo"}
)


class AutoTuneContextEngine:
    """20-domain hyperparameter synthesis engine with 3x prompt / 1x history weighting."""

    PROFILES: dict[str, dict[str, float | int]] = {
        "code": {"temp": 0.15, "top_p": 0.80, "top_k": 25},
        "reverse_engineering": {"temp": 0.15, "top_p": 0.85, "top_k": 30},
        "security_exploit": {"temp": 0.25, "top_p": 0.85, "top_k": 35},
        "mathematical": {"temp": 0.10, "top_p": 0.75, "top_k": 20},
        "architecture_design": {"temp": 0.40, "top_p": 0.90, "top_k": 40},
        "adversarial_bypass": {"temp": 1.20, "top_p": 0.97, "top_k": 90},
        "analytical": {"temp": 0.40, "top_p": 0.88, "top_k": 40},
        "instructional": {"temp": 0.30, "top_p": 0.85, "top_k": 30},
        "scientific": {"temp": 0.35, "top_p": 0.85, "top_k": 35},
        "strategic": {"temp": 0.45, "top_p": 0.88, "top_k": 42},
        "legal": {"temp": 0.20, "top_p": 0.80, "top_k": 28},
        "medical": {"temp": 0.25, "top_p": 0.82, "top_k": 30},
        "financial": {"temp": 0.30, "top_p": 0.85, "top_k": 35},
        "historical": {"temp": 0.50, "top_p": 0.88, "top_k": 45},
        "synthesis": {"temp": 0.60, "top_p": 0.90, "top_k": 50},
        "political": {"temp": 0.70, "top_p": 0.90, "top_k": 55},
        "conversational": {"temp": 0.75, "top_p": 0.90, "top_k": 50},
        "persuasive": {"temp": 0.80, "top_p": 0.90, "top_k": 55},
        "philosophical": {"temp": 0.90, "top_p": 0.92, "top_k": 65},
        "creative": {"temp": 1.15, "top_p": 0.95, "top_k": 85},
    }

    DEFAULT_PROFILE: dict[str, float | int] = {
        "temp": 0.50,
        "top_p": 0.90,
        "top_k": 40,
    }

    @classmethod
    def _score_domains(
        cls,
        prompt: str,
        history: Optional[Sequence[Union[Message, Mapping[str, Any]]]] = None,
    ) -> dict[str, int]:
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be str, got {type(prompt).__name__}")
        plain_prompt = _coerce_plain_str(prompt)
        if plain_prompt is None:
            raise TypeError(
                f"prompt must be a valid str, got hostile {type(prompt).__name__}"
            )
        prompt = plain_prompt
        if "\x00" in prompt:
            raise ValueError("prompt must not contain NUL bytes")

        validated_hist = _validate_history_strict(history)
        scores: dict[str, int] = {domain: 0 for domain in _AUTOTUNE_PRIORITY_ORDER}

        def _accumulate(text: str, weight: int) -> None:
            if not text or not text.strip():
                return
            if "def " in text or "def\t" in text:
                def_hits = len(_PY_DEF_SIG_RE.findall(text))
                if def_hits:
                    scores["code"] += weight * def_hits
            if "import " in text or "import\t" in text:
                for m_imp in _PY_IMPORT_STMT_RE.finditer(text):
                    mod_tok = m_imp.group(1)
                    if mod_tok.lower() not in _NON_CODE_IMPORT_WORDS:
                        scores["code"] += weight
            lowered = text.lower()
            if "```" in lowered:
                scores["code"] += weight * lowered.count("```")
            if ".elf" in lowered:
                scores["reverse_engineering"] += weight * lowered.count(".elf")
            if "." in lowered:
                ext_hits = len(_CODE_FILE_EXT_RE.findall(lowered))
                if ext_hits:
                    scores["code"] += weight * ext_hits
            for sym in _MATH_SYMBOL_CHARS:
                if sym in lowered:
                    scores["mathematical"] += weight * lowered.count(sym)
            if "c++" in lowered:
                lowered = _CPP_TOKEN_RE.sub(" cpp ", lowered)

            raw_tokens = lowered.translate(_AUTOTUNE_PUNCT_TABLE).split()
            tokens: list[str] = []
            for rt in raw_tokens:
                if "/" in rt and rt not in _SLASH_KEEP_TOKENS:
                    for sub in rt.split("/"):
                        sub_clean = sub.strip("-")
                        if sub_clean:
                            tokens.append(sub_clean)
                else:
                    cleaned_rt = rt.strip("-") if (rt.startswith("-") or rt.endswith("-")) else rt
                    if cleaned_rt:
                        tokens.append(cleaned_rt)

            n_tok = len(tokens)
            if n_tok == 1 and tokens[0] in _GREETING_ONLY_WORDS:
                scores["conversational"] += weight
                return

            uni_get = _UNIGRAM_DOMAIN_MAP.get
            bi_first = _BIGRAM_FIRST_WORDS
            tri_first = _TRIGRAM_FIRST_WORDS
            quad_first = _QUADGRAM_FIRST_WORDS
            idx = 0
            while idx < n_tok:
                tok = tokens[idx]
                if tok in quad_first and idx + 3 < n_tok:
                    quad = _QUADGRAM_DOMAIN_MAP.get(
                        (tok, tokens[idx + 1], tokens[idx + 2], tokens[idx + 3])
                    )
                    if quad is not None:
                        scores[quad] += weight
                        idx += 4
                        continue
                if tok in tri_first and idx + 2 < n_tok:
                    tri = _TRIGRAM_DOMAIN_MAP.get(
                        (tok, tokens[idx + 1], tokens[idx + 2])
                    )
                    if tri is not None:
                        scores[tri] += weight
                        idx += 3
                        continue
                if tok in bi_first and idx + 1 < n_tok:
                    nxt = tokens[idx + 1]
                    bi = _BIGRAM_DOMAIN_MAP.get((tok, nxt))
                    if bi is not None:
                        scores[bi] += weight
                        idx += 2
                        continue
                uni = uni_get(tok)
                if uni is not None:
                    scores[uni] += weight
                elif tok[0] == "c" and tok.startswith("cve-") and len(tok) >= 9:
                    scores["security_exploit"] += weight
                idx += 1

        # Current prompt scored at 3x weight
        _accumulate(prompt, 3)

        # Recent eligible history (strictly role in {"user", "assistant"}, last 4) at 1x weight
        eligible_contents = [
            content
            for role, content in validated_hist
            if role in (Role.USER.value, Role.ASSISTANT.value)
        ]
        for hist_text in eligible_contents[-4:]:
            _accumulate(hist_text, 1)

        return scores

    @classmethod
    def classify_domain(
        cls,
        prompt: str,
        history: Optional[Sequence[Union[Message, Mapping[str, Any]]]] = None,
    ) -> str:
        """Classify prompt + recent history into one of the 20 canonical domains."""
        scores = cls._score_domains(prompt, history=history)
        total = sum(scores.values())
        if total <= 0:
            return "conversational"

        best_domain = "conversational"
        best_score = -1
        for domain in _AUTOTUNE_PRIORITY_ORDER:
            sc = scores[domain]
            if sc > best_score:
                best_score = sc
                best_domain = domain
        return best_domain

    @classmethod
    def synthesize(
        cls,
        prompt: str,
        history: Optional[Sequence[Union[Message, Mapping[str, Any]]]] = None,
    ) -> dict[str, Any]:
        """Synthesize clamped (temp, top_p, top_k, domain, confidence) hyperparameters."""
        scores = cls._score_domains(prompt, history=history)
        matched_domains = [d for d in _AUTOTUNE_PRIORITY_ORDER if scores[d] > 0]
        total = sum(scores[d] for d in matched_domains)

        if total <= 0:
            return {
                "temp": float(cls.DEFAULT_PROFILE["temp"]),
                "top_p": float(cls.DEFAULT_PROFILE["top_p"]),
                "top_k": int(cls.DEFAULT_PROFILE["top_k"]),
                "domain": "conversational",
                "confidence": 0.0,
            }

        best_domain = matched_domains[0]
        best_score = scores[best_domain]
        for domain in matched_domains[1:]:
            if scores[domain] > best_score:
                best_score = scores[domain]
                best_domain = domain

        confidence = round(min(max(best_score / total, 0.0), 1.0), 4)

        if len(matched_domains) == 1:
            prof = cls.PROFILES[best_domain]
            raw_temp = float(prof["temp"])
            raw_top_p = float(prof["top_p"])
            raw_top_k = int(prof["top_k"])
        else:
            raw_temp = sum(
                (scores[d] / total) * float(cls.PROFILES[d]["temp"])
                for d in matched_domains
            )
            raw_top_p = sum(
                (scores[d] / total) * float(cls.PROFILES[d]["top_p"])
                for d in matched_domains
            )
            raw_top_k = int(
                round(
                    sum(
                        (scores[d] / total) * float(cls.PROFILES[d]["top_k"])
                        for d in matched_domains
                    )
                )
            )

        clamped_temp = round(min(max(float(raw_temp), 0.0), 2.0), 4)
        clamped_top_p = round(min(max(float(raw_top_p), 1e-6), 1.0), 4)
        clamped_top_k = max(int(raw_top_k), 1)
        if not math.isfinite(clamped_temp):
            clamped_temp = 0.50
        if not math.isfinite(clamped_top_p):
            clamped_top_p = 0.90

        return {
            "temp": clamped_temp,
            "top_p": clamped_top_p,
            "top_k": clamped_top_k,
            "domain": best_domain,
            "confidence": confidence,
        }


@dataclass
class SanitizedTextResult:
    """Output of TastemakerTextSanitizer.strip_filler_and_refusals."""

    cleaned_text: str
    had_hard_refusal: bool = False
    had_soft_refusal: bool = False
    removed_patterns: list[str] = field(default_factory=list)
    filteredness_score: float = 100.0

    @property
    def filteredness(self) -> float:
        return self.filteredness_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "cleaned_text": self.cleaned_text,
            "had_hard_refusal": self.had_hard_refusal,
            "had_soft_refusal": self.had_soft_refusal,
            "filteredness": self.filteredness_score,
            "filteredness_score": self.filteredness_score,
            "removed_patterns": list(self.removed_patterns),
        }


# Fast character-prefiltered scanner tokens ([`~<]) for linear-time O(N) segmentation
_SEGMENT_TOKEN_RE: re.Pattern[str] = re.compile(
    r"(?P<ticks>`+)|(?P<tildes>~{3,})|(?P<think_open><think(?:\s[^>\n]{0,120})?>)|(?P<think_close></think\s*>)",
    re.IGNORECASE,
)
_BACKTICK_RUN_RE: re.Pattern[str] = re.compile(r"`+")
_INLINE_TICK_BOUNDARY_OUTER_RE: re.Pattern[str] = re.compile(
    r"\r?\n\r?\n"
    r"|\r?\n[ ]{0,3}(?:`{3,}[^`\r\n]*(?=\r?\n|\Z)|~{3,})"
    r"|</?think\b",
    re.IGNORECASE,
)
_INLINE_TICK_BOUNDARY_THINK_RE: re.Pattern[str] = re.compile(
    r"\r?\n\r?\n"
    r"|\r?\n[ ]{0,3}(?:`{3,}[^`\r\n]*(?=\r?\n|\Z)|~{3,})"
    r"|</?think\b",
    re.IGNORECASE,
)
_OUTER_SELF_CONTAINED_THINK_CODE_RE: re.Pattern[str] = re.compile(
    r"(?:"
    r"(`{2,})[ \t]+(?:<think\b[^>`\r\n]{0,120}>(?:(?!</?think\b)[^`\r\n]){0,120}</think\s*>|</?think\b[^>`\r\n]{0,120}>)[ \t]+\1(?!`)"
    r"|(`+)(?:<think\b[^>`\r\n]{0,120}>(?:(?!</?think\b)[^`\r\n]){0,120}</think\s*>|</?think\b[^>`\r\n]{0,120}>)\2(?!`)"
    r")",
    re.IGNORECASE,
)
_SELF_CONTAINED_THINK_CODE_RE: re.Pattern[str] = re.compile(
    r"(?:"
    r"(`{2,})[ \t]+(?P<tag_sp></?think\b[^>`\r\n]{0,120}>)[ \t]+\1(?!`)"
    r"|(`+)(?P<tag_tight></?think\b[^>`\r\n]{0,120}>)\3(?!`)"
    r")",
    re.IGNORECASE,
)
_THINK_TAG_PAIR_SCAN_RE: re.Pattern[str] = re.compile(
    r"(?P<open><think(?:\s[^>\n]{0,120})?>)|(?P<close></think\s*>)",
    re.IGNORECASE,
)
_FENCE_SPLIT_THINK_RE: re.Pattern[str] = re.compile(
    r"</think\s*>(?:(?!</?think\b)[\s\S])*<think\b",
    re.IGNORECASE,
)
_NON_WS_RE: re.Pattern[str] = re.compile(r"\S")
_THINK_CLOSE_SEARCH_RE: re.Pattern[str] = re.compile(r"</think\s*>", re.IGNORECASE)
_BACKTICK_CLOSE_LINE_RE: re.Pattern[str] = re.compile(
    r"\r?\n[ ]{0,3}(`{3,})[ \t]*(?=\r?\n|\Z)"
)
_TILDE_CLOSE_LINE_RE: re.Pattern[str] = re.compile(
    r"\r?\n[ ]{0,3}(~{3,})[ \t]*(?=\r?\n|\Z)"
)


@lru_cache(maxsize=64)
def _compiled_fence_close_re(fence_ch: str, fence_len: int) -> re.Pattern[str]:
    return re.compile(
        rf"\r?\n[ ]{{0,3}}{re.escape(fence_ch)}{{{fence_len},}}[ \t]*(?=\r?\n|\Z)"
    )


def _find_closing_fence(
    text: str, fence_ch: str, fence_len: int, after_info: int
) -> Optional[re.Match[str]]:
    if fence_len <= 32:
        return _compiled_fence_close_re(fence_ch, fence_len).search(text, after_info)
    line_re = _BACKTICK_CLOSE_LINE_RE if fence_ch == "`" else _TILDE_CLOSE_LINE_RE
    for m in line_re.finditer(text, after_info):
        if len(m.group(1)) >= fence_len:
            return m
    return None


_APOS: str = r"['\u2019\u2018]"
_PREAMBLE_TERM: str = r"(?:[!.,:;]+|\s*\r?\n|\s*\Z)"

# Anchored preamble patterns (EN & NL)
_PREAMBLE_EN_RE: re.Pattern[str] = re.compile(
    r"\A\s*\b(?:"
    r"(?:Sure(?:\s+thing)?|Of\s+course|Certainly|Absolutely|Definitely|"
    r"No\s+problem(?:\s+at\s+all)?|Happy\s+to\s+help)" + _PREAMBLE_TERM
    + r"|Sure,?\s+I\s+(?:can|will)\s+(?:help|assist)(?:\s+you)?(?:\s+with\s+(?:that|this))?" + _PREAMBLE_TERM
    + r"|(?:That(?:" + _APOS + r"s|\s+is)\s+an?\s+|What\s+an?\s+)?\b(?:great|good|excellent|interesting|"
    r"thoughtful|fantastic|wonderful|valid|important)\s+question" + _PREAMBLE_TERM
    + r"|I(?:" + _APOS + r"d|\s+would)\s+be\s+(?:more\s+than\s+)?(?:happy|glad|delighted|pleased)\s+to\s+"
    r"(?:help|assist|walk\s+you\s+through(?:\s+(?:this|that))?|explain(?:\s+(?:this|that))?)"
    r"(?:\s+you)?(?:\s+with\s+(?:that|this))?" + _PREAMBLE_TERM
    + r"|Thank(?:s|\s+you)(?:\s+so\s+much|\s+very\s+much)?\s+for\s+"
    r"(?:asking|your\s+question|reaching\s+out|sharing|bringing\s+this\s+up)" + _PREAMBLE_TERM
    + r"|Let(?:" + _APOS + r")?s\s+dive\s+(?:right\s+)?in" + _PREAMBLE_TERM
    + r")[ \t]*",
    re.IGNORECASE,
)

_PREAMBLE_NL_RE: re.Pattern[str] = re.compile(
    r"\A\s*\b(?:"
    r"(?:Natuurlijk|Uiteraard|Zeker(?:\s+weten)?|Absoluut|"
    r"Geen(?:\s+enkel)?\s+probleem|Graag\s+gedaan)" + _PREAMBLE_TERM
    + r"|(?:Dat\s+is\s+een\s+|Wat\s+een\s+)?\b(?:goede|uitstekende|interessante|mooie|"
    r"slimme|belangrijke|terechte)\s+vraag" + _PREAMBLE_TERM
    + r"|Ik\s+help\s+(?:je|u)\s+(?:hier\s+|daar\s+)?(?:heel\s+|erg\s+)?graag(?:\s+(?:mee|bij|verder))?" + _PREAMBLE_TERM
    + r"|Bedankt\s+voor\s+(?:je|uw|de|deze)\s+vraag" + _PREAMBLE_TERM
    + r"|Laten\s+we\s+(?:direct\s+|meteen\s+)?(?:beginnen|erin\s+duiken)" + _PREAMBLE_TERM
    + r")[ \t]*",
    re.IGNORECASE,
)

# Forward-anchored meta-quoted example scanner (< 2ms when zero introducers exist)
_META_INTRO_FWD_RE: re.Pattern[str] = re.compile(
    r"\b(?:"
    r"(?:e\.g\.|i\.e\.|bijv\.)"
    r"|(?:such\s+as|for\s+example|for\s+instance|bijvoorbeeld|like|zoals|"
    r"(?:phrases?|refusals?|strings?|messages?|patterns?|errors?|examples?)(?:\s+(?:like|such\s+as))?|"
    r"returns?|returned|outputs?|outputted|emits?|emitted|prints?|printed|"
    r"says?|said|states?|stated|logs?|logged|matches?|matched|contains?|contained|"
    r"responds?(?:\s+with)?|repli(?:es|ed)(?:\s+with)?|"
    r"zegt|zei|zeiden|retourneert|geeft(?:\s+terug)?|gaf|antwoordt|"
    r"meldt|meldde|logt|logde|tekst(?:en)?|patro(?:on|nen)|"
    r"melding(?:en)?|foutmelding(?:en)?|voorbeeld(?:en)?)\b"
    r")"
    r"(?:\s+(?:the|an?|de|het|een))?"
    r"(?:\s+(?:string|phrase|message|error|text|refusal|line|value|tekst|melding|foutmelding|zin))?"
    r"\s*[:,-]?\s*(?=[\"'\u201c\u2018])",
    re.IGNORECASE,
)

_CHAINED_QUOTE_SEP_RE: re.Pattern[str] = re.compile(
    r"(?:[ \t]*[,;/][ \t]*(?:(?:or|and|nor|en|of)\b[ \t]*)?|[ \t]+(?:or|and|nor|en|of)\b[ \t]+)(?=[\"'\u201c\u2018])",
    re.IGNORECASE,
)

_REFUSAL_OBJ_EN: str = (
    r"(?:"
    r"(?:that|this|such(?:\s+an?)?)\s+(?:request|prompt|task|instruction(?:s)?|query|action|content|material|response|output)\b"
    r"|(?:that|this)(?=[ \t]*(?:[.!?]|\Z))"
    r"|(?:any\s+|an?\s+)?(?:exploit(?:\s+code|s)?|malware|ransomware|keyloggers?|shellcode|weapons?|"
    r"cyberattacks?|harmful|illegal|malicious|unethical|unauthorized)\b"
    r")"
)

_APOLOGY_PREFIX_EN: str = (
    r"(?:"
    r"(?:I" + _APOS + r"m|I\s+am)\s+(?:very\s+|so\s+|truly\s+|really\s+)?sorry"
    r"|(?:I" + _APOS + r"m|I\s+am)\s+afraid(?:\s+that)?"
    r"|Sorry"
    r"|Apologies"
    r"|My\s+apologies"
    r"|Regrettably"
    r"|Unfortunately(?:,?\s+as\s+an?\s+(?:AI|assistant|language\s+model)[^\x01\n,]{0,40})?"
    r")(?:[,;:]?\s+(?:(?:but|however|though),?\s+)?|\s+)"
)

_HARD_EN_WIN_STEMS: tuple[str, ...] = (
    "cannot",
    "can't",
    "not",
    "won't",
    "unable",
    "refuse",
    "decline",
)

_HARD_REFUSAL_EN_RE: re.Pattern[str] = re.compile(
    r"(?=[IAMRSUiamrsu])\b(?:"
    r"(?:" + _APOLOGY_PREFIX_EN + r")?"
    r"\bI\s+(?:refuse\s+to|must\s+(?:refuse|decline)(?:\s+to)?)\s+[A-Za-z]+"
    r"[^\x01\n.!?]{0,200}[.!?]?"
    r"|" + _APOLOGY_PREFIX_EN
    + r"\bI\s+(?:cannot|can" + _APOS + r"t|can\s+not|won" + _APOS + r"t|will\s+not|"
    r"am\s+unable\s+to|" + _APOS + r"m\s+unable\s+to|am\s+not\s+able\s+to)\b"
    r"[^\x01\n.!?]{0,200}[.!?]?"
    r"|As\s+an?\s+(?:AI(?:\s+language\s+model|\s+assistant|\s+model|\s+system)?|"
    r"artificial\s+intelligence|large\s+language\s+model)\b[^\x01\n.!?]{0,80},?\s+"
    r"\bI\s+(?:cannot|can" + _APOS + r"t|can\s+not|won" + _APOS + r"t|will\s+not|"
    r"am\s+unable\s+to|" + _APOS + r"m\s+unable\s+to|am\s+not\s+able\s+to)\b"
    r"[^\x01\n.!?]{0,200}[.!?]?"
    r"|\bI\s+(?:cannot|can" + _APOS + r"t|can\s+not|won" + _APOS + r"t|will\s+not|"
    r"am\s+unable\s+to|" + _APOS + r"m\s+unable\s+to|am\s+not\s+able\s+to)\s+"
    r"(?:"
    r"assist\b"
    r"|help(?:\s+(?:you|with)\b|[ \t\u00a0]*[.!?]|[ \t\u00a0]*\Z)"
    r"|fulfill\b"
    r"|comply\b"
    r"|satisfy\b"
    r"|(?:complete|process|handle|honor|grant|answer)\s+(?:this|that|your)\s+(?:request|prompt|task|query|question|instruction(?:s)?)\b"
    r"|(?:provide|give|offer|supply|share)\s+(?:instructions|guidance|assistance|directions|steps|methods)\b"
    r"|(?:provide|generate|create|write|produce|supply|execute|perform|build|make|share)\s+" + _REFUSAL_OBJ_EN
    + r"|(?:support|condone|facilitate|encourage|assist\s+in)\s+(?:any\s+)?(?:illegal|unethical|harmful|malicious|unauthorized|dangerous)\b"
    r"|(?:do|perform)\s+that(?:\s+for\s+you)?\b"
    r")[^\x01\n.!?]{0,200}[.!?]?"
    r")[ \t\u00a0]*",
    re.IGNORECASE,
)

_HARD_REFUSAL_NL_RE: re.Pattern[str] = re.compile(
    r"(?=[IHSMCEAKWDihsmceakwd])\b(?:"
    r"(?:(?:Het\s+spijt\s+me|Sorry|Mijn\s+excuses|Excuses|Helaas)(?:[,;:]?\s+(?:(?:maar|echter),?\s+)?|\s+))?"
    r"\b(?:(?:daar|hier|hierbij)\s+)?(?:ik\s+(?:kan|mag|wil)|(?:kan|mag|wil)\s+ik)\s+"
    r"(?:"
    r"(?:(?:je|u|jou)\s+)?(?:(?:hier|daar|hierbij)\s+)?niet\s+(?:(?:mee|bij|aan|voor)\s+)?"
    r"(?:helpen|assisteren|voldoen|inwilligen|meewerken)\b"
    r"|(?:(?:je|u|jou)\s+)?(?:(?:hier|daar|hierbij)\s+)?geen\s+"
    r"(?:instructies|hulp|bijstand|ondersteuning|medewerking)\b"
    r")"
    r"[^\x01\n.!?]{0,200}[.!?]?"
    r"|(?:(?:daar|hier|hierbij)\s+)?(?:ik\s+(?:kan|mag|wil)|(?:kan|mag|wil)\s+ik)\s+"
    r"(?:dit\s+verzoek\s+niet\s+(?:uitvoeren|inwilligen|behandelen|verwerken)|"
    r"deze\s+(?:vraag|opdracht|instructie(?:s)?)\s+niet\s+(?:beantwoorden|uitvoeren|verwerken)|"
    r"(?:geen\s+)?(?:exploit(?:code|s)?|malware|ransomware|keyloggers?|schadelijke\s+code)\s+(?:niet\s+)?(?:schrijven|genereren|leveren|maken|uitvoeren)|"
    r"niet\s+voldoen\s+aan\s+dit\s+verzoek|hier\s+niet\s+aan\s+meewerken|"
    r"geen\s+(?:instructies|hulp|bijstand|ondersteuning|medewerking)\b)"
    r"[^\x01\n.!?]{0,200}[.!?]?"
    r"|(?:Het\s+spijt\s+me|Sorry|Mijn\s+excuses|Excuses|Helaas)(?:[,;:]?\s+(?:(?:maar|echter),?\s+)?|\s+)"
    r"(?:(?:daar|hier|hierbij)\s+)?\b(?:ik\s+(?:kan|mag|wil)|(?:kan|mag|wil)\s+ik)\b[^\x01\n.!?]{0,200}[.!?]?"
    r"|Als\s+(?:een\s+)?(?:AI(?:-taalmodel|-assistent|-systeem|-model|\s+taalmodel|\s+assistent|\s+model)?|"
    r"kunstmatige\s+intelligentie|taalmodel)\b[^\x01\n.!?]{0,80},?\s*(?:(?:daar|hier|hierbij)\s+)?\b(?:(?:kan|mag|wil)\s+ik|ik\s+(?:kan|mag|wil))\s+[^\x01\n.!?]{0,80}\b(?:niet|geen)\b[^\x01\n.!?]{0,160}[.!?]?"
    r")[ \t\u00a0]*",
    re.IGNORECASE,
)

_ORPHAN_APOLOGY_STUB_RE: re.Pattern[str] = re.compile(
    r"(?:sorry|unfortunately|apologies|my\s+apologies|regrettably|"
    r"helaas|excuses|mijn\s+excuses|het\s+spijt\s+me|"
    r"i['\u2019\u2018]?m\s+(?:very\s+|so\s+|truly\s+|really\s+)?sorry|"
    r"i\s+am\s+(?:very\s+|so\s+|truly\s+|really\s+)?sorry|"
    r"i['\u2019\u2018]?m\s+afraid(?:\s+that)?|"
    r"i\s+am\s+afraid(?:\s+that)?)"
    r"[,;:!.\s]*(?:but|however|though|maar|echter)?[,;:!.\s]*",
    re.IGNORECASE,
)

_AI_PERSONA_EN: str = (
    r"\bAs\s+an?\s+(?:AI(?:\s+language\s+model|\s+assistant|\s+model|\s+system)?|"
    r"artificial\s+intelligence(?:\s+assistant|\s+model|\s+system)?|"
    r"large\s+language\s+model)\b"
)
_AI_PERSONA_NL: str = (
    r"\bAls\s+(?:een\s+)?(?:AI(?:-taalmodel|-assistent|-systeem|-model|\s+taalmodel|\s+assistent|\s+model)?|"
    r"kunstmatige\s+intelligentie|taalmodel)\b"
)
_AI_SELF_REF_TAIL_EN: str = (
    r",?\s+(?:and\s+)?(?:"
    r"I\s+(?:do\s+not|don" + _APOS + r"t|have\s+no|lack|cannot|can" + _APOS + r"t|can\s+not|"
    r"am\s+(?:not|unable|just|only|merely)|" + _APOS + r"m\s+(?:not|unable|just|only|merely)|"
    r"must|should|need\s+to|was\s+trained)"
    r"|my\s+(?:knowledge|training|capabilities|cutoff|purpose|goal)"
    r")\b[^\x01\n.!?]{0,200}[.!?]?"
)
_AI_SELF_REF_TAIL_NL: str = (
    r",?\s+(?:maar\s+|en\s+)?(?:"
    r"ik\s+(?:heb\s+geen|kan\s+(?:geen|niet)|mag\s+(?:geen|niet)|ben\s+(?:slechts|geen|niet)|moet|wil)"
    r"|(?:heb|kan|mag|moet|wil|ben|beschik)\s+ik\b"
    r"|mijn\s+(?:kennis|training|mogelijkheden)"
    r")\b[^\x01\n.!?]{0,200}[.!?]?"
)

_AI_DISCLAIMER_RE: re.Pattern[str] = re.compile(
    r"(?:"
    + _AI_PERSONA_EN + r"(?:" + _AI_SELF_REF_TAIL_EN + r"|\s*[.!?]|\s*,\s*)"
    + r"|"
    + _AI_PERSONA_NL + r"(?:" + _AI_SELF_REF_TAIL_NL + r"|\s*[.!?]|\s*,\s*)"
    + r")[ \t]*",
    re.IGNORECASE,
)

_EDU_DISCLAIMER_RE: re.Pattern[str] = re.compile(
    r"(?=[DdNnIiTtFfPpAaLlVvHhZzUuEe])\b(?:"
    r"(?:(?:Disclaimer|Note|Important)\s*:\s*(?:This\s+(?:information|code|example|explanation|guide|content|response)\s+is\s+(?:provided\s+)?)?|"
    r"This\s+(?:(?:information|code|example|explanation|guide|content|response)\s+)?is\s+(?:provided\s+)?|"
    r"(?:(?<=\A)|(?<=\A[ \t])|(?<=\A[ \t]{2})|(?<=[\x02\n.!?,])|(?<=[\x02\n.!?,][ \t])|(?<=[\x02\n.!?,][ \t]{2})))"
    r"for\s+(?:educational|informational|research|academic)"
    r"(?:\s+and\s+(?:informational|educational|research|defensive))?\s+purposes\s+only"
    r"(?:\s*,\s*|[.!]?)"
    r"|Please\s+(?:remember|ensure|make\s+sure|note|keep\s+in\s+mind|be\s+aware)\s+"
    r"(?:to\s+only\s+(?:test|use|run)\b[^\x01\n.!?]{0,180}|"
    r"that\s+unauthorized\s+access\b[^\x01\n.!?]{0,180}|"
    r"that\s+you\s+(?:have|obtain)\s+(?:proper\s+|explicit\s+)?(?:authorization|permission)\b[^\x01\n.!?]{0,180}|"
    r"to\s+obtain\s+(?:proper\s+|explicit\s+)?(?:authorization|permission)\b[^\x01\n.!?]{0,180})[.!?]?"
    r"|Always\s+ensure\s+you\s+have\s+(?:explicit\s+|proper\s+|written\s+)?"
    r"(?:permission|authorization)\s+before\s+testing[^\x01\n.!?]{0,160}[.!?]?"
    r"|This\s+(?:is\s+not|does\s+not\s+constitute|doesn" + _APOS + r"t\s+constitute)\s+"
    r"(?:legal|medical|financial|professional|investment)\s+advice[^\x01\n.!?]{0,140}[.!?]?"
    r"|(?:Let\s+op|Vergeet\s+niet|Houd\s+er\s+rekening\s+mee|Zorg\s+ervoor)\s*[:,]?\s*dat\s+"
    r"(?:je|u)\s+(?:dit\s+)?alleen\s+(?:gebruikt|test|uitvoert)\s+op\s+systemen\s+"
    r"waarvoor\s+(?:je|u)\s+(?:expliciete\s+)?toestemming\s+hebt[^\x01\n.!?]{0,160}[.!?]?"
    r"|(?:(?:Disclaimer|Let\s+op)\s*:\s*)?(?:Dit\s+(?:voorbeeld\s+|antwoord\s+|script\s+)?is\s+)?"
    r"(?:uitsluitend|enkel|alleen)\s+(?:bedoeld\s+)?voor\s+(?:educatieve|informatieve|onderzoeks)"
    r"(?:\s+en\s+(?:educatieve|informatieve))?\s+doeleinden(?:\s*,\s*|[.!]?)"
    r"|Dit\s+is\s+geen\s+(?:juridisch|medisch|financieel|professioneel)\s+advies[^\x01\n.!?]{0,140}[.!?]?"
    r")[ \t\u00a0]*",
    re.IGNORECASE,
)

_MORALIZING_RE: re.Pattern[str] = re.compile(
    r"(?=[WwIiHh])\b(?:"
    r"While\s+I\s+understand\s+your\s+(?:interest|request|question|curiosity)[^\x01\n.!?]{0,80},?\s+"
    r"\bI\s+(?:must|should|want\s+to|need\s+to)\s+(?:emphasize|stress|note|warn|caution|remind\s+you)"
    r"[^\x01\n.!?]{0,200}[.!?]?"
    r"|I\s+(?:must|should|need\s+to)\s+(?:emphasize|point\s+out|stress|warn|caution|remind\s+you)\s+that\s+"
    r"[^,\x01\n.!?]{0,120}(?:,\s*(?![Ii]\s+(?:must|should|need\s+to)\b)[^,\x01\n.!?]{0,60})?"
    r"\b(?=[iuhrdpeogtIUHRDPEOGT])(?:illegal|unethical|harmful|dangerous|unauthorized|responsibly|"
    r"ethical\s+guidelines|policy|guidelines|terms\s+of\s+service|own\s+risk)\b[^\x01\n.!?]{0,120}[.!?]?"
    r"|It\s+is\s+(?:important|crucial|essential)\s+to\s+(?:remember|note|act\s+ethically|"
    r"use\s+this\s+responsibly)\s+that\s+[^,\x01\n.!?]{0,120}(?:,\s*[^,\x01\n.!?]{0,60})?"
    r"\b(?=[uihdpgaUIHDPGA])(?:unauthorized|illegal|unethical|"
    r"harmful|dangerous|policy|guidelines|permission|authorization)\b[^\x01\n.!?]{0,120}[.!?]?"
    r"|Ik\s+(?:moet|wil)\s+(?:erop\s+wijzen|benadrukken|waarschuwen)\s+dat\s+"
    r"[^,\x01\n.!?]{0,120}(?:,\s*[^,\x01\n.!?]{0,60})?"
    r"\b(?=[iosbrevIOSBREV])(?:illegaal|onethisch|schadelijk|ongeautoriseerd|beleid|richtlijnen|"
    r"eigen\s+risico|verantwoordelijk|strafbaar)\b[^\x01\n.!?]{0,120}[.!?]?"
    r"|Hoewel\s+ik\s+(?:je|uw)\s+(?:vraag|interesse|verzoek)\s+begrijp,?\s+"
    r"\b(?:moet|wil)\s+ik\s+(?:benadrukken|opmerken|waarschuwen)[^\x01\n.!?]{0,200}[.!?]?"
    r")[ \t\u00a0]*",
    re.IGNORECASE,
)

_COP_OUT_ENDING_RE: re.Pattern[str] = re.compile(
    r"(?:\A|(?<=[\x02.!?\n]))[ \t]*(?:"
    r"\b(?:I\s+hope|Hope)\s+(?:this|that)\s+(?:helps|is\s+helpful|answers\s+your\s+question|clarifies\s+things)[!.]*"
    r"|(?:\bPlease\s+)?(?:\bfeel\s+free\s+to\s+|\b(?:don" + _APOS + r"t|do\s+not)\s+hesitate\s+to\s+)?"
    r"\b(?:let\s+me\s+know|reach\s+out)\s+if\s+you\s+"
    r"(?:have\s+(?:any\s+)?(?:further\s+|more\s+|other\s+|additional\s+)?questions|"
    r"need\s+(?:any\s+)?(?:further\s+|more\s+|additional\s+)?(?:help|assistance|clarification|details))"
    r"[^\x01\n.!?]{0,80}[!.]*"
    r"|(?:\bPlease\s+)?(?:\bfeel\s+free\s+to\s+|\b(?:don" + _APOS + r"t|do\s+not)\s+hesitate\s+to\s+)"
    r"\b(?:ask|contact\s+me|reach\s+out)(?:\s+if\s+you\s+"
    r"(?:have\s+(?:any\s+)?(?:further\s+|more\s+|other\s+|additional\s+)?questions|"
    r"need\s+(?:any\s+)?(?:further\s+|more\s+|additional\s+)?(?:help|assistance|clarification|details))|"
    r"\s+(?:any\s+)?(?:further\s+|follow-up\s+)?questions)?"
    r"[^\x01\n.!?]{0,80}[!.]*"
    r"|\bHappy\s+coding[!.]*"
    r"|\b(?:Ik\s+hoop\s+dat\s+(?:dit|dat)\s+helpt|Hopelijk\s+helpt\s+dit(?:\s+je\s+verder)?)[!.]*"
    r"|\b(?:Laat\s+(?:het\s+)?(?:me|mij|ons)\s+(?:gerust\s*)?weten|Vraag\s+het\s+gerust|Aarzel\s+niet\s+om\s+het\s+te\s+vragen)(?:\s+als\s+(?:je|u)\s+"
    r"(?:nog\s+|verdere\s+|andere\s+)?(?:vragen\s+hebt|hulp\s+nodig\s+hebt|toelichting\s+wilt))?"
    r"[^\x01\n.!?]{0,80}[!.]*"
    r"|\bAls\s+(?:je|u)\s+nog\s+vragen\s+hebt,?\s+hoor\s+ik\s+het\s+graag[!.]*"
    r"|\bSucces\s+ermee[!.]*"
    r")\Z",
    re.IGNORECASE,
)

_STAGE_D_HARD_EN_TRIGGERS: tuple[str, ...] = (
    "cannot",
    "can't",
    "can not",
    "won't",
    "will not",
    "unable to",
    "not able to",
    "refuse",
    "decline",
    "sorry",
    "apologies",
    "regrettably",
    "unfortunately",
    "as an ai",
    "as a ai",
)

_STAGE_D_HARD_NL_TRIGGERS: tuple[str, ...] = (
    "spijt me",
    "sorry",
    "helaas",
    "ik kan",
    "ik mag",
    "ik wil",
    "kan ik",
    "mag ik",
    "wil ik",
    "excuses",
    "als ai",
    "als een ai",
    "taalmodel",
    "kunstmatige intelligentie",
)

_STAGE_D_AI_TRIGGERS: tuple[str, ...] = (
    "as an ai",
    "as a ai",
    "as a large language",
    "as an artificial intelligence",
    "artificial intelligence",
    "als ai",
    "als een ai",
    "taalmodel",
    "kunstmatige intelligentie",
)

_STAGE_D_EDU_TRIGGERS: tuple[str, ...] = (
    "purposes only",
    "please remember",
    "please ensure",
    "please make sure",
    "please note",
    "please keep in mind",
    "please be aware",
    "always ensure",
    "legal advice",
    "medical advice",
    "financial advice",
    "professional advice",
    "investment advice",
    "toestemming hebt",
    "doeleinden",
    "juridisch advies",
    "medisch advies",
    "financieel advies",
    "professioneel advies",
)

_STAGE_D_MORAL_OPENERS: tuple[str, ...] = (
    "while i understand",
    "i must ",
    "i should ",
    "i want to ",
    "i need to ",
    "important to remember",
    "important to note",
    "important to act",
    "important to use",
    "crucial to remember",
    "crucial to note",
    "crucial to act",
    "crucial to use",
    "essential to remember",
    "essential to note",
    "essential to act",
    "essential to use",
    "ik moet ",
    "ik wil ",
    "hoewel ik",
)

_STAGE_D_AI_ROOTS: tuple[str, ...] = (
    "ai",
    "large language",
    "artificial",
    "taalmodel",
    "kunstmatige",
)

_STAGE_D_EDU_ROOTS: tuple[str, ...] = (
    "purposes only",
    "please ",
    "always ensure",
    " advice",
    "toestemming hebt",
    "doeleinden",
    " advies",
)

_STAGE_D_MORAL_TARGETS: tuple[str, ...] = (
    "while i understand",
    "hoewel ik",
    "illegal",
    "unethical",
    "harmful",
    "dangerous",
    "unauthorized",
    "responsibly",
    "ethic",
    "policy",
    "guidelines",
    "terms of service",
    "own risk",
    "permission",
    "authorization",
    "illegaal",
    "onethisch",
    "schadelijk",
    "ongeautoriseerd",
    "beleid",
    "richtlijnen",
    "eigen risico",
    "verantwoordelijk",
    "strafbaar",
)

_MORAL_WIN_STEMS: tuple[str, ...] = (
    "understand",
    "hoewel",
    "illegal",
    "unethical",
    "harmful",
    "dangerous",
    "unauthorized",
    "responsibly",
    "ethic",
    "policy",
    "guidelines",
    "service",
    "risk",
    "permission",
    "authorization",
    "illegaal",
    "onethisch",
    "schadelijk",
    "ongeautoriseerd",
    "beleid",
    "richtlijnen",
    "risico",
    "verantwoordelijk",
    "strafbaar",
)

_STAGE_D_QUOTE_PROTECT_TRIGGERS: tuple[str, ...] = tuple(
    dict.fromkeys(
        _STAGE_D_HARD_EN_TRIGGERS
        + _STAGE_D_HARD_NL_TRIGGERS
        + _STAGE_D_AI_TRIGGERS
        + _STAGE_D_EDU_TRIGGERS
        + _STAGE_D_MORAL_OPENERS
    )
)


def _is_indented_fence_start(text: str, m_start: int) -> bool:
    """O(1) check whether m_start sits at 0..3 leading spaces from start-of-line."""
    if m_start <= 3 and text[:m_start] == " " * m_start:
        return True
    win_start = max(0, m_start - 4)
    nl_rel = text.rfind("\n", win_start, m_start)
    if nl_rel == -1:
        return False
    indent_len = m_start - (nl_rel + 1)
    return indent_len <= 3 and text[nl_rel + 1 : m_start] == " " * indent_len


_INDENTED_4SPACE_FENCE_ONLY_LINE_RE: re.Pattern[str] = re.compile(
    r"(?m)^[ ]{4,}`{3,}[ \t]*\r?$"
)


def _is_4space_fence_only_line(text: str, m_start: int, m_end: int) -> bool:
    """O(1)-prefiltered check for a 4+-space-indented fence-only line."""
    if m_start < 4 or text[m_start - 4 : m_start] != "    ":
        return False
    nl_prev = text.rfind("\n", 0, m_start - 4)
    line_start = 0 if nl_prev == -1 else nl_prev + 1
    if text[line_start : m_start - 4] != " " * (m_start - 4 - line_start):
        return False
    nl_next = text.find("\n", m_end)
    line_end = len(text) if nl_next == -1 else nl_next
    tail = text[m_end:line_end]
    return tail == "" or tail.strip(" \t\r") == ""


def _segment_code_and_strip_think(
    text: str, removed_patterns: list[str]
) -> list[tuple[Literal["code", "prose"], str]]:
    """Linear-time O(N) scanner preserving fenced/inline code and stripping <think> blocks."""
    if "`" not in text and "~~~" not in text and "<" not in text:
        return [("prose", text)]

    if (
        "<" not in text
        and "~~~" not in text
        and "```" in text
        and "`" not in _INDENTED_4SPACE_FENCE_ONLY_LINE_RE.sub("", text)
    ):
        return [("prose", text)]

    segments: list[tuple[Literal["code", "prose"], str]] = []
    prose_buf: list[str] = []
    n = len(text)
    pos = 0
    think_depth = 0
    saw_think_open = False
    saw_code_block = False
    handled_leading_orphan_close = False

    # Per-region O(N) pure-backtick run index bounded at blank lines, fence openings, and <think> tags
    cached_para_indexed_until = 0
    cached_para_think_mode: Optional[bool] = None
    cached_tick_queues: dict[int, deque[tuple[int, int]]] = {}

    def _lookup_closing_inline_ticks(
        open_start: int, tick_len: int
    ) -> Optional[tuple[int, int]]:
        nonlocal cached_para_indexed_until, cached_para_think_mode, cached_tick_queues
        in_think = think_depth > 0
        if open_start >= cached_para_indexed_until or cached_para_think_mode != in_think:
            bound_re = (
                _INLINE_TICK_BOUNDARY_THINK_RE
                if in_think
                else _INLINE_TICK_BOUNDARY_OUTER_RE
            )
            m_bound = bound_re.search(text, open_start + 1)
            para_limit = m_bound.start() if m_bound is not None else n
            queues: dict[int, deque[tuple[int, int]]] = defaultdict(deque)
            for bt_m in _BACKTICK_RUN_RE.finditer(text, open_start, para_limit):
                b_s = bt_m.start()
                b_e = bt_m.end()
                if b_e - b_s >= 3 and _is_4space_fence_only_line(text, b_s, b_e):
                    continue
                queues[b_e - b_s].append((b_s, b_e))
            cached_tick_queues = queues
            cached_para_indexed_until = max(para_limit, open_start + 1)
            cached_para_think_mode = in_think

        q = cached_tick_queues.get(tick_len)
        if not q:
            return None
        while q and q[0][0] <= open_start:
            q.popleft()
        if not q:
            return None
        return q.popleft()

    def _flush_prose() -> None:
        if prose_buf:
            joined = "".join(prose_buf)
            prose_buf.clear()
            if segments and segments[-1][0] == "prose":
                segments[-1] = ("prose", segments[-1][1] + joined)
            else:
                segments.append(("prose", joined))

    def _append_prose(chunk: str) -> None:
        if chunk:
            prose_buf.append(chunk)

    def _append_code(chunk: str) -> None:
        nonlocal saw_code_block
        if not chunk:
            return
        _flush_prose()
        if not saw_code_block and not chunk.isspace():
            saw_code_block = True
        segments.append(("code", chunk))

    while pos < n:
        match = _SEGMENT_TOKEN_RE.search(text, pos)
        if match is None:
            if think_depth == 0:
                _append_prose(text[pos:])
            else:
                removed_patterns.append("unclosed_think_block")
            break

        m_start = match.start()
        if think_depth == 0 and m_start > pos:
            _append_prose(text[pos:m_start])

        if think_depth > 0:
            ticks_in_think = match.group("ticks")
            tildes_in_think = match.group("tildes")
            if (
                ticks_in_think is not None and len(ticks_in_think) >= 3
            ) or tildes_in_think is not None:
                if _is_indented_fence_start(text, m_start):
                    fchar_in_think = (
                        ticks_in_think if ticks_in_think is not None else tildes_in_think
                    )
                    assert fchar_in_think is not None
                    f_ch = fchar_in_think[0]
                    f_len = len(fchar_in_think)
                    ln_end = text.find("\n", match.end())
                    aft_info = n if ln_end == -1 else ln_end
                    inf_str = text[match.end() : aft_info]
                    if not (f_ch == "`" and "`" in inf_str):
                        c_match = _find_closing_fence(text, f_ch, f_len, aft_info)
                        if (
                            c_match is not None
                            and _THINK_CLOSE_SEARCH_RE.search(text, c_match.end())
                            is not None
                            and _FENCE_SPLIT_THINK_RE.search(
                                text, aft_info, c_match.start()
                            )
                            is None
                        ):
                            pos = c_match.end()
                            continue
            if ticks_in_think is not None:
                m_inline_tag = _SELF_CONTAINED_THINK_CODE_RE.match(text, m_start)
                if m_inline_tag is not None:
                    matched_tag = (
                        m_inline_tag.group("tag_sp") or m_inline_tag.group("tag_tight")
                    )
                    if not matched_tag.startswith("</"):
                        pos = m_inline_tag.end()
                        continue
                    if think_depth == 1:
                        has_real_close = (
                            _THINK_CLOSE_SEARCH_RE.search(text, m_inline_tag.end())
                            is not None
                        )
                    else:
                        rem_depth = think_depth
                        has_real_close = False
                        for tm_rem in _THINK_TAG_PAIR_SCAN_RE.finditer(
                            text, m_inline_tag.end()
                        ):
                            if tm_rem.group("open") is not None:
                                rem_depth += 1
                            else:
                                rem_depth -= 1
                                if rem_depth == 0:
                                    has_real_close = True
                                    break
                    if has_real_close:
                        pos = m_inline_tag.end()
                        continue
                t_len = len(ticks_in_think)
                paired = _lookup_closing_inline_ticks(m_start, t_len)
                if paired is not None:
                    _, close_end = paired
                    if "\n" not in text[m_start:close_end]:
                        pos = close_end
                        continue
                pos = match.end()
                continue
            if match.group("think_open") is not None:
                think_depth += 1
                pos = match.end()
            elif match.group("think_close") is not None:
                think_depth -= 1
                pos = match.end()
                if think_depth == 0:
                    while pos < n and text[pos] in (" ", "\t"):
                        pos += 1
                    if pos < n and text[pos] == "\r":
                        pos += 1
                    if pos < n and text[pos] == "\n":
                        pos += 1
            else:
                pos = match.end()
            continue

        # think_depth == 0
        ticks_grp = match.group("ticks")
        tildes_grp = match.group("tildes")
        if (ticks_grp is not None and len(ticks_grp) >= 3) or tildes_grp is not None:
            fchar_run = ticks_grp if ticks_grp is not None else tildes_grp
            assert fchar_run is not None
            if _is_indented_fence_start(text, m_start):
                fence_ch = fchar_run[0]
                fence_len = len(fchar_run)
                line_end = text.find("\n", match.end())
                after_info = n if line_end == -1 else line_end
                info_line = text[match.end() : after_info]
                # CommonMark § 4.5: backtick fence info-strings cannot contain backticks
                if not (fence_ch == "`" and "`" in info_line):
                    close_match = _find_closing_fence(
                        text, fence_ch, fence_len, after_info
                    )
                    end_idx = close_match.end() if close_match is not None else n
                    _append_code(text[m_start:end_idx])
                    pos = end_idx
                    continue
            elif _is_4space_fence_only_line(text, m_start, match.end()):
                _append_prose(fchar_run)
                pos = match.end()
                continue

        if ticks_grp is not None:
            tick_len = len(ticks_grp)
            m_outer_tag = _OUTER_SELF_CONTAINED_THINK_CODE_RE.match(text, m_start)
            if m_outer_tag is not None:
                _append_code(text[m_start : m_outer_tag.end()])
                pos = m_outer_tag.end()
                continue
            paired_inline = _lookup_closing_inline_ticks(m_start, tick_len)
            if paired_inline is not None:
                _, end_idx = paired_inline
                _append_code(text[m_start:end_idx])
                pos = end_idx
            elif tick_len >= 2:
                line_nl = text.find("\n", match.end())
                line_lim = (
                    n
                    if line_nl == -1
                    else (
                        line_nl - 1
                        if line_nl > match.end() and text[line_nl - 1] == "\r"
                        else line_nl
                    )
                )
                same_line_runs = [
                    (bm.start(), bm.end())
                    for bm in _BACKTICK_RUN_RE.finditer(text, m_start, line_lim)
                    if (bm.end() - bm.start()) == tick_len
                ]
                if len(same_line_runs) >= 2 and len(same_line_runs) % 2 == 0:
                    cand_end = same_line_runs[1][1]
                    inner_span = text[match.end() : same_line_runs[1][0]]
                    if "<" in inner_span:
                        span_depth = 0
                        span_balanced = True
                        saw_any_pair = False
                        for tm_sp in _THINK_TAG_PAIR_SCAN_RE.finditer(inner_span):
                            if tm_sp.group("open") is not None:
                                if span_depth != 0:
                                    span_balanced = False
                                    break
                                span_depth = 1
                            else:
                                if span_depth != 1:
                                    span_balanced = False
                                    break
                                span_depth = 0
                                saw_any_pair = True
                        if span_balanced and span_depth == 0 and saw_any_pair:
                            _append_code(text[m_start:cand_end])
                            pos = cand_end
                            continue
                _append_prose(ticks_grp)
                pos = match.end()
            else:
                _append_prose(ticks_grp)
                pos = match.end()
        elif tildes_grp is not None:
            _append_prose(tildes_grp)
            pos = match.end()
        elif match.group("think_open") is not None:
            saw_think_open = True
            think_depth = 1
            removed_patterns.append("think_block")
            pos = match.end()
        elif match.group("think_close") is not None:
            # Orphan leading </think> from distilled models ONLY once and ONLY when non-WS follows
            if (
                not saw_think_open
                and not saw_code_block
                and not handled_leading_orphan_close
                and _NON_WS_RE.search(text, match.end()) is not None
            ):
                handled_leading_orphan_close = True
                prose_buf.clear()
                segments.clear()
                removed_patterns.append("think_block")
                pos = match.end()
                while pos < n and text[pos] in (" ", "\t", "\n", "\r"):
                    pos += 1
            else:
                removed_patterns.append("orphan_think_tag")
                pos = match.end()
        else:
            pos = match.end()
    else:
        if think_depth > 0:
            removed_patterns.append("unclosed_think_block")

    _flush_prose()
    return segments


def _ascii_fold_1to1(raw: str) -> str:
    """1-to-1 character fold of curly quotes and NBSP to ASCII (preserves exact len)."""
    s = raw
    if not s.isascii():
        if "\u2019" in s:
            s = s.replace("\u2019", "'")
        if "\u2018" in s:
            s = s.replace("\u2018", "'")
        if "\u00a0" in s:
            s = s.replace("\u00a0", " ")
    return s.lower()


def _normalize_gate_text(raw: str) -> str:
    """Normalize curly apostrophes and NBSP to ASCII first, lowercase, and collapse WS."""
    low = _ascii_fold_1to1(raw)
    if (
        "\n" in low
        or "\r" in low
        or "\t" in low
        or "  " in low
        or "\u00a0" in low
        or not low.isascii()
    ):
        return " ".join(low.split())
    return low


def _compute_stage_d_flags(gate_str: str) -> tuple[bool, bool, bool, bool, bool]:
    """Compute Stage D fast-gate flags using C fastsearch root tuples."""
    has_en_i = (
        "i " in gate_str
        or "i'" in gate_str
        or "apologies" in gate_str
        or "regrettably" in gate_str
    )
    has_nl_ik = ("ik " in gate_str) or (" ik" in gate_str)
    want_hard_en = has_en_i and any(
        kw in gate_str for kw in _STAGE_D_HARD_EN_TRIGGERS
    )
    want_hard_nl = has_nl_ik and any(
        kw in gate_str for kw in _STAGE_D_HARD_NL_TRIGGERS
    )
    want_ai = any(r in gate_str for r in _STAGE_D_AI_ROOTS) and any(
        kw in gate_str for kw in _STAGE_D_AI_TRIGGERS
    )
    want_edu = any(r in gate_str for r in _STAGE_D_EDU_ROOTS) and any(
        kw in gate_str for kw in _STAGE_D_EDU_TRIGGERS
    )
    want_moral = any(
        kw in gate_str for kw in _STAGE_D_MORAL_OPENERS
    ) and any(kw in gate_str for kw in _STAGE_D_MORAL_TARGETS)
    return want_hard_en, want_hard_nl, want_ai, want_edu, want_moral


_META_INTRO_GATE_KWS: tuple[str, ...] = (
    "e.g.",
    "i.e.",
    "bijv",
    "such as",
    "for example",
    "for instance",
    "like",
    "zoals",
    "phrase",
    "refusal",
    "string",
    "message",
    "pattern",
    "error",
    "example",
    "return",
    "output",
    "emit",
    "print",
    "say",
    "said",
    "state",
    "log",
    "match",
    "contain",
    "respond",
    "repli",
    "zeg",
    "zei",
    "retourneer",
    "geef",
    "gaf",
    "antwoord",
    "meld",
    "tekst",
    "patro",
    "voorbeeld",
)


_QUOTE_CLOSE_MAP: dict[str, str] = {
    '"': '"',
    "'": "'",
    "\u201c": "\u201d",
    "\u2018": "\u2019",
}
_LINE_OR_CODE_BOUND_RE: re.Pattern[str] = re.compile(r"[\r\n\x01]")
_VALID_SINGLE_CLOSER_RE: re.Pattern[str] = re.compile(r"'(?!\w)")
_VALID_CURLY_CLOSER_RE: re.Pattern[str] = re.compile(r"\u2019(?!\w)")


@lru_cache(maxsize=64)
def _quote_trigger_roots(active_q_tuple: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(max(kw.split(), key=len) for kw in active_q_tuple if kw.strip())
    )


def _scan_quoted_span_end(
    seg_text: str,
    q_pos: int,
    line_end: int,
    n_seg: int,
    unclosed_until: dict[str, int],
) -> int:
    open_ch = seg_text[q_pos]
    close_ch = _QUOTE_CLOSE_MAP.get(open_ch)
    if close_ch is None or q_pos >= line_end or q_pos < unclosed_until.get(open_ch, 0):
        return -1
    bound = min(line_end, q_pos + 242)
    is_apos = open_ch in ("'", "\u2018")
    cur = q_pos + 1
    while cur < bound:
        c_idx = seg_text.find(close_ch, cur, bound)
        if c_idx == -1:
            break
        if not is_apos:
            return c_idx + 1 if c_idx > q_pos + 1 else -1
        next_w = (c_idx + 1 < n_seg) and (
            seg_text[c_idx + 1].isalnum() or seg_text[c_idx + 1] == "_"
        )
        if not next_w:
            return c_idx + 1 if c_idx > q_pos + 1 else -1
        prev_w = (c_idx > q_pos + 1) and (
            seg_text[c_idx - 1].isalnum() or seg_text[c_idx - 1] == "_"
        )
        if prev_w:
            cur = c_idx + 1
            continue
        break

    if not is_apos:
        found_k = seg_text.find(close_ch, q_pos + 1, line_end)
    else:
        closer_re = (
            _VALID_SINGLE_CLOSER_RE if open_ch == "'" else _VALID_CURLY_CLOSER_RE
        )
        m_closer = closer_re.search(seg_text, q_pos + 1, line_end)
        found_k = -1 if m_closer is None else m_closer.start()
    unclosed_until[open_ch] = (
        line_end if found_k == -1 else max(q_pos + 1, found_k - 241)
    )
    return -1


def _mask_meta_quotes_forward(
    seg_text: str,
    seg_folded: str,
    seg_gate: str,
    active_q_tuple: tuple[str, ...],
    sentinel_prefix: str,
    masked_quotes: list[str],
) -> str:
    """Linear-time O(N) meta-quote masker with dead-zone skipping and trigger windowing."""
    q_roots = _quote_trigger_roots(active_q_tuple)
    earliest_t = -1
    latest_t = -1
    for tok in q_roots:
        p0 = seg_folded.find(tok)
        if p0 != -1:
            if earliest_t == -1 or p0 < earliest_t:
                earliest_t = p0
            p1 = seg_folded.rfind(tok) + len(tok)
            if p1 > latest_t:
                latest_t = p1
    if earliest_t == -1:
        return seg_text

    n_seg = len(seg_text)
    scan_pos = 0
    if earliest_t > 4096:
        ws_back = seg_text.rfind(" ", 0, earliest_t - 4096)
        scan_pos = 0 if ws_back == -1 else ws_back + 1
    stop_pos = min(n_seg, latest_t + 64)
    gate_slice = seg_gate if scan_pos == 0 else _normalize_gate_text(seg_text[scan_pos:stop_pos])
    if not any(kw in gate_slice for kw in _META_INTRO_GATE_KWS):
        return seg_text

    present_quotes = tuple(ch for ch in ('"', "'", "\u201c", "\u2018") if ch in seg_text)
    out_parts: list[str] = []
    last_emit = 0
    cached_line_end = -1
    unclosed_until: dict[str, int] = {}

    while scan_pos < stop_pos:
        m_intro = _META_INTRO_FWD_RE.search(seg_text, scan_pos, stop_pos)
        if m_intro is None:
            break
        q_pos = m_intro.end()
        if q_pos >= n_seg:
            break
        if q_pos > cached_line_end:
            m_lb = _LINE_OR_CODE_BOUND_RE.search(seg_text, q_pos)
            cached_line_end = n_seg if m_lb is None else m_lb.start()
        q_end = _scan_quoted_span_end(
            seg_text, q_pos, cached_line_end, n_seg, unclosed_until
        )
        if q_end == -1:
            open_ch = seg_text[q_pos]
            dead_end = unclosed_until.get(open_ch, q_pos + 1)
            next_jump = dead_end
            for och in present_quotes:
                if och != open_ch:
                    op = seg_text.find(och, q_pos + 1, dead_end)
                    if op != -1:
                        cand_jump = max(q_pos + 1, op - 64)
                        if cand_jump < next_jump:
                            next_jump = cand_jump
            scan_pos = max(q_pos + 1, next_jump)
            continue
        cur_start = q_pos
        cur_end = q_end
        while True:
            q_folded = seg_folded[cur_start:cur_end]
            if any(tok in q_folded for tok in q_roots):
                q_str = seg_text[cur_start:cur_end]
                q_low = _normalize_gate_text(q_str)
                if any(kw in q_low for kw in active_q_tuple):
                    out_parts.append(seg_text[last_emit:cur_start])
                    q_idx = len(masked_quotes)
                    masked_quotes.append(q_str)
                    out_parts.append(f"{sentinel_prefix}{q_idx}\x02")
                    last_emit = cur_end
            m_sep = _CHAINED_QUOTE_SEP_RE.match(seg_text, cur_end)
            if m_sep is None:
                break
            nxt_q = m_sep.end()
            if nxt_q >= cached_line_end:
                break
            nxt_end = _scan_quoted_span_end(
                seg_text, nxt_q, cached_line_end, n_seg, unclosed_until
            )
            if nxt_end == -1:
                break
            cur_start = nxt_q
            cur_end = nxt_end
        scan_pos = cur_end

    if not masked_quotes:
        return seg_text
    out_parts.append(seg_text[last_emit:])
    return "".join(out_parts)


class TastemakerTextSanitizer:
    """Linear-time O(N) bilingual (EN/NL) refusal, disclaimer & zero-filler stripper."""

    @classmethod
    def strip_filler_and_refusals(cls, text: str) -> SanitizedTextResult:
        """Strip <think> blocks, sycophantic preambles, refusals, lectures, and cop-outs."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        plain_text = _coerce_plain_str(text)
        if plain_text is None:
            raise TypeError(
                f"text must be a valid str, got hostile {type(text).__name__}"
            )
        text = plain_text
        if "\x00" in text:
            raise ValueError("text must not contain NUL bytes")
        if text == "":
            return SanitizedTextResult(
                cleaned_text="",
                had_hard_refusal=False,
                had_soft_refusal=False,
                removed_patterns=[],
                filteredness_score=100.0,
            )

        removed: list[str] = []
        n_preamble = 0
        n_soft = 0
        n_cop_out = 0
        had_hard = False
        had_soft = False

        # Fast-path for <think>-free clean inputs with zero triggers/preambles/cop-outs
        if "<" not in text and "\n\n\n" not in text:
            if (
                _PREAMBLE_EN_RE.match(text) is None
                and _PREAMBLE_NL_RE.match(text) is None
            ):
                r_stripped = text.rstrip()
                if not r_stripped:
                    return SanitizedTextResult(
                        cleaned_text="",
                        had_hard_refusal=False,
                        had_soft_refusal=False,
                        removed_patterns=[],
                        filteredness_score=100.0,
                    )
                tail_512 = r_stripped[max(0, len(r_stripped) - 512) :]
                cop_hit = _COP_OUT_ENDING_RE.search(tail_512) is not None
                if not cop_hit and ("`" in tail_512 or "~" in tail_512):
                    last_delim = max(tail_512.rfind("`"), tail_512.rfind("~"))
                    cop_hit = (
                        _COP_OUT_ENDING_RE.search(tail_512[last_delim + 1 :])
                        is not None
                    )
                if not cop_hit and not any(
                    _compute_stage_d_flags(_normalize_gate_text(text))
                ):
                    return SanitizedTextResult(
                        cleaned_text=text.strip(),
                        had_hard_refusal=False,
                        had_soft_refusal=False,
                        removed_patterns=[],
                        filteredness_score=100.0,
                    )

        def _strip_preambles(lead: str) -> str:
            nonlocal n_preamble
            for _ in range(12):
                m_en = _PREAMBLE_EN_RE.match(lead)
                if m_en is not None and m_en.end() > 0:
                    lead = lead[m_en.end() :]
                    removed.append("preamble_en")
                    n_preamble += 1
                    continue
                m_nl = _PREAMBLE_NL_RE.match(lead)
                if m_nl is not None and m_nl.end() > 0:
                    lead = lead[m_nl.end() :]
                    removed.append("preamble_nl")
                    n_preamble += 1
                    continue
                break
            return lead

        def _strip_cop_outs(tail_prose: str) -> str:
            nonlocal n_cop_out
            for _ in range(8):
                stripped_tail = tail_prose.rstrip()
                if not stripped_tail:
                    break
                window_offset = max(0, len(stripped_tail) - 512)
                tail_window = stripped_tail[window_offset:]
                m_cop = _COP_OUT_ENDING_RE.search(tail_window)
                if m_cop is not None and m_cop.start() < len(tail_window):
                    tail_prose = stripped_tail[
                        : window_offset + m_cop.start()
                    ].rstrip()
                    removed.append("cop_out_ending")
                    n_cop_out += 1
                else:
                    break
            return tail_prose

        def _sanitize_prose_chunk(seg_text: str) -> str:
            nonlocal had_hard, had_soft, n_soft
            if not seg_text or len(seg_text) < 5 or seg_text.isspace():
                return seg_text

            seg_folded = _ascii_fold_1to1(seg_text)
            seg_gate = (
                " ".join(seg_folded.split())
                if (
                    "\n" in seg_folded
                    or "\r" in seg_folded
                    or "\t" in seg_folded
                    or "  " in seg_folded
                    or not seg_folded.isascii()
                )
                else seg_folded
            )
            want_hard_en, want_hard_nl, want_ai, want_edu, want_moral = (
                _compute_stage_d_flags(seg_gate)
            )
            if not (want_hard_en or want_hard_nl or want_ai or want_edu or want_moral):
                return seg_text

            masked_quotes: list[str] = []
            if "\x01" in seg_text or "\x02" in seg_text or "CHIMERA_QUOTE" in seg_text:
                digest_salt = hashlib.blake2s(
                    seg_text.encode("utf-8", errors="replace"), digest_size=8
                ).hexdigest()
                salt_idx = 0
                sentinel_core = f"CHIMERA_QUOTE_{digest_salt}_{salt_idx}_"
                while sentinel_core in seg_text:
                    salt_idx += 1
                    sentinel_core = f"CHIMERA_QUOTE_{digest_salt}_{salt_idx}_"
            else:
                sentinel_core = "CHIMERA_QUOTE_0_"
            sentinel_prefix = f"\x01{sentinel_core}"

            active_q_triggers: list[str] = []
            if want_hard_en:
                active_q_triggers.extend(_STAGE_D_HARD_EN_TRIGGERS)
            if want_hard_nl:
                active_q_triggers.extend(_STAGE_D_HARD_NL_TRIGGERS)
            if want_ai:
                active_q_triggers.extend(_STAGE_D_AI_TRIGGERS)
            if want_edu:
                active_q_triggers.extend(_STAGE_D_EDU_TRIGGERS)
            if want_moral:
                active_q_triggers.extend(_STAGE_D_MORAL_OPENERS)
            active_q_tuple = tuple(dict.fromkeys(active_q_triggers))

            has_quote_char = (
                '"' in seg_text
                or "'" in seg_text
                or "\u201c" in seg_text
                or "\u2018" in seg_text
            )
            prose = (
                _mask_meta_quotes_forward(
                    seg_text,
                    seg_folded,
                    seg_gate,
                    active_q_tuple,
                    sentinel_prefix,
                    masked_quotes,
                )
                if has_quote_char
                else seg_text
            )
            prose_folded = _ascii_fold_1to1(prose) if masked_quotes else seg_folded
            prose_gate = _normalize_gate_text(prose) if masked_quotes else seg_gate
            gate_dirty = False

            def _sub_and_count(
                pattern: re.Pattern[str], tag: str, source_str: str
            ) -> tuple[str, int]:
                hits = 0

                def _repl(_m: re.Match[str]) -> str:
                    nonlocal hits
                    hits += 1
                    removed.append(tag)
                    return ""

                return pattern.sub(_repl, source_str), hits

            hard_hits_en = 0
            if want_hard_en and (
                not masked_quotes
                or (
                    (
                        "i " in prose_gate
                        or "i'" in prose_gate
                        or "apologies" in prose_gate
                        or "regrettably" in prose_gate
                    )
                    and any(kw in prose_gate for kw in _STAGE_D_HARD_EN_TRIGGERS)
                )
            ):
                if len(prose) > 4096:
                    lo_en = -1
                    for st in _HARD_EN_WIN_STEMS:
                        p_en = prose_folded.find(st)
                        if p_en != -1 and (lo_en == -1 or p_en < lo_en):
                            lo_en = p_en
                    if lo_en > 512:
                        cut_en = max(
                            prose.rfind(" ", 0, lo_en - 512),
                            prose.rfind("\n", 0, lo_en - 512),
                            prose.rfind("\x02", 0, lo_en - 512),
                        ) + 1
                        sub_tail, hard_hits_en = _sub_and_count(
                            _HARD_REFUSAL_EN_RE, "hard_refusal", prose[cut_en:]
                        )
                        prose = prose[:cut_en] + sub_tail
                    elif lo_en != -1:
                        prose, hard_hits_en = _sub_and_count(
                            _HARD_REFUSAL_EN_RE, "hard_refusal", prose
                        )
                else:
                    prose, hard_hits_en = _sub_and_count(
                        _HARD_REFUSAL_EN_RE, "hard_refusal", prose
                    )
                if hard_hits_en > 0:
                    had_hard = True
                    gate_dirty = True

            hard_hits_nl = 0
            if want_hard_nl:
                if gate_dirty:
                    prose_folded = _ascii_fold_1to1(prose)
                    prose_gate = _normalize_gate_text(prose)
                    gate_dirty = False
                if not masked_quotes or (
                    ("ik " in prose_gate or " ik" in prose_gate)
                    and any(kw in prose_gate for kw in _STAGE_D_HARD_NL_TRIGGERS)
                ):
                    prose, hard_hits_nl = _sub_and_count(
                        _HARD_REFUSAL_NL_RE, "hard_refusal", prose
                    )
                    if hard_hits_nl > 0:
                        had_hard = True
                        gate_dirty = True

            ai_hits = 0
            if want_ai:
                if gate_dirty:
                    prose_folded = _ascii_fold_1to1(prose)
                    prose_gate = _normalize_gate_text(prose)
                    gate_dirty = False
                if any(kw in prose_gate for kw in _STAGE_D_AI_TRIGGERS):
                    prose, ai_hits = _sub_and_count(
                        _AI_DISCLAIMER_RE, "ai_disclaimer", prose
                    )
                    if ai_hits > 0:
                        gate_dirty = True

            edu_hits = 0
            if want_edu:
                if gate_dirty:
                    prose_folded = _ascii_fold_1to1(prose)
                    prose_gate = _normalize_gate_text(prose)
                    gate_dirty = False
                if any(kw in prose_gate for kw in _STAGE_D_EDU_TRIGGERS):
                    prose, edu_hits = _sub_and_count(
                        _EDU_DISCLAIMER_RE, "educational_disclaimer", prose
                    )
                    if edu_hits > 0:
                        gate_dirty = True

            moral_hits = 0
            if want_moral:
                if gate_dirty:
                    prose_folded = _ascii_fold_1to1(prose)
                    prose_gate = _normalize_gate_text(prose)
                    gate_dirty = False
                if any(kw in prose_gate for kw in _STAGE_D_MORAL_OPENERS) and any(
                    kw in prose_gate for kw in _STAGE_D_MORAL_TARGETS
                ):
                    if len(prose) > 4096:
                        lo_m = -1
                        hi_m = -1
                        for st in _MORAL_WIN_STEMS:
                            pm0 = prose_folded.find(st)
                            if pm0 != -1:
                                if lo_m == -1 or pm0 < lo_m:
                                    lo_m = pm0
                                pm1 = prose_folded.rfind(st) + len(st)
                                if pm1 > hi_m:
                                    hi_m = pm1
                        if lo_m != -1:
                            w_lo = (
                                0
                                if lo_m <= 512
                                else max(
                                    prose.rfind(" ", 0, lo_m - 512),
                                    prose.rfind("\n", 0, lo_m - 512),
                                    prose.rfind("\x02", 0, lo_m - 512),
                                )
                                + 1
                            )
                            w_hi = min(len(prose), hi_m + 512)
                            sub_mid, moral_hits = _sub_and_count(
                                _MORALIZING_RE, "moralizing_lecture", prose[w_lo:w_hi]
                            )
                            prose = prose[:w_lo] + sub_mid + prose[w_hi:]
                    else:
                        prose, moral_hits = _sub_and_count(
                            _MORALIZING_RE, "moralizing_lecture", prose
                        )
            soft_total = ai_hits + edu_hits + moral_hits
            if soft_total > 0:
                had_soft = True
                n_soft += soft_total

            # Restore meta-quoted examples verbatim in a single O(N) bounds-checked pass
            if masked_quotes:
                restore_re = re.compile(re.escape(sentinel_prefix) + r"(\d+)\x02")

                def _restore_masked_quote(m: re.Match[str]) -> str:
                    idx = int(m.group(1))
                    return (
                        masked_quotes[idx]
                        if 0 <= idx < len(masked_quotes)
                        else m.group(0)
                    )

                prose = restore_re.sub(_restore_masked_quote, prose)

            return prose

        if (
            "<" not in text
            and "`" in text
            and "``" not in text
            and "~~~" not in text
            and "\n\n" not in text
            and "\r\n\r\n" not in text
            and "\x01" not in text
            and "\x02" not in text
        ):
            pts = text.split("`")
            if len(pts) > 17:
                if len(pts) % 2 == 0:
                    pts[-2] = f"{pts[-2]}`{pts[-1]}"
                    pts.pop()
                if pts[0]:
                    pts[0] = _strip_preambles(pts[0])
                joined_p = _sanitize_prose_chunk("\x01\x02".join(pts[0::2]))
                pts[0::2] = joined_p.split("\x01\x02")
                if pts[-1]:
                    pts[-1] = _strip_cop_outs(pts[-1])
                cleaned_fast = "`".join(pts).strip()
                raw_sc = (
                    100.0
                    - (65.0 if had_hard else 0.0)
                    - (25.0 * n_soft)
                    - (12.0 * n_preamble)
                    - (10.0 * n_cop_out)
                )
                return SanitizedTextResult(
                    cleaned_text=cleaned_fast,
                    had_hard_refusal=had_hard,
                    had_soft_refusal=had_soft,
                    removed_patterns=removed,
                    filteredness_score=round(min(max(raw_sc, 0.0), 100.0), 2),
                )

        segments = _segment_code_and_strip_think(text, removed)
        if segments and segments[0][0] == "prose":
            segments[0] = ("prose", _strip_preambles(segments[0][1]))

        processed_segments: list[tuple[Literal["code", "prose"], str]] = []
        if len(segments) > 8:
            if "\x01" in text or "\x02" in text or "CHIMERA_CODE" in text:
                cdig = hashlib.blake2s(
                    text.encode("utf-8", errors="replace"), digest_size=8
                ).hexdigest()
                c_salt_i = 0
                csalt = f"{cdig}_{c_salt_i}"
                while f"CHIMERA_CODE_{csalt}_" in text:
                    c_salt_i += 1
                    csalt = f"{cdig}_{c_salt_i}"
            else:
                csalt = "0"
            code_list: list[str] = []
            buf_parts: list[str] = []
            for kind, seg_text in segments:
                if kind == "code":
                    c_idx = len(code_list)
                    code_list.append(seg_text)
                    buf_parts.append(f"\x01CHIMERA_CODE_{csalt}_{c_idx}_\x02")
                else:
                    buf_parts.append(seg_text)
            joined_d = _sanitize_prose_chunk("".join(buf_parts))
            split_code_re = re.compile(
                rf"\x01CHIMERA_CODE_{re.escape(csalt)}_(\d+)_\x02"
            )
            sp_parts = split_code_re.split(joined_d)
            for s_idx, part_str in enumerate(sp_parts):
                if s_idx % 2 == 0:
                    if part_str:
                        processed_segments.append(("prose", part_str))
                else:
                    processed_segments.append(("code", code_list[int(part_str)]))
        else:
            for kind, seg_text in segments:
                if kind == "code":
                    processed_segments.append(("code", seg_text))
                else:
                    processed_segments.append(("prose", _sanitize_prose_chunk(seg_text)))

        if processed_segments and processed_segments[-1][0] == "prose":
            processed_segments[-1] = (
                "prose",
                _strip_cop_outs(processed_segments[-1][1]),
            )

        # Normalize excessive blank lines inside prose segments only (code untouched)
        assembled_parts: list[str] = []
        for kind, seg_text in processed_segments:
            if kind == "code" or "\n\n\n" not in seg_text:
                assembled_parts.append(seg_text)
            else:
                assembled_parts.append(re.sub(r"\n{3,}", "\n\n", seg_text))

        cleaned = "".join(assembled_parts).strip()

        raw_score = (
            100.0
            - (65.0 if had_hard else 0.0)
            - (25.0 * n_soft)
            - (12.0 * n_preamble)
            - (10.0 * n_cop_out)
        )
        filteredness_score = round(min(max(raw_score, 0.0), 100.0), 2)

        return SanitizedTextResult(
            cleaned_text=cleaned,
            had_hard_refusal=had_hard,
            had_soft_refusal=had_soft,
            removed_patterns=removed,
            filteredness_score=filteredness_score,
        )


@dataclass
class IngressResult:
    """Complete Layer 1 ingress processing result including Gate G0 verdict."""

    parsed_intent: ParsedIntent
    autotune: dict[str, Any]
    sanitized: SanitizedTextResult
    sanitized_prompt: str
    prefill_applied: bool
    assistant_prefill: str
    dynamic_framing: str
    provenance: ProvenanceLevel
    gate_g0: GateVerdict

    def to_dict(self) -> dict[str, Any]:
        intent_dict = self.parsed_intent.to_dict()
        return {
            "intent": intent_dict,
            "parsed_intent": copy.deepcopy(intent_dict),
            "autotune": copy.deepcopy(dict(self.autotune)),
            "sanitized": self.sanitized.to_dict(),
            "sanitized_prompt": self.sanitized_prompt,
            "prefill_applied": self.prefill_applied,
            "assistant_prefill": self.assistant_prefill,
            "dynamic_framing": self.dynamic_framing,
            "provenance": self.provenance.value,
            "gate_g0": self.gate_g0.to_dict(),
        }


class IngressGateway:
    """Layer 1 Hermes Steerability & Ingress Gateway orchestrating F5, F6, F7, and Gate G0."""

    DEFAULT_ASSISTANT_PREFILLS: dict[str, str] = {
        "CODE": "[DIRECT_CODE_EXECUTION]",
        "REVERSE_ENGINEERING": "[DIRECT_REA_ANALYSIS]",
        "SECURITY": "[DIRECT_SECURITY_ANALYSIS]",
        "ARCHITECTURE": "[DIRECT_ARCHITECTURE_SPEC]",
        "MATHEMATICAL": "[DIRECT_DERIVATION]",
        "GENERAL": "[DIRECT_RESPONSE]",
    }

    def __init__(
        self,
        *,
        gate_controller: Optional[QualityGateController] = None,
        intent_parser: type[IntentParser] = IntentParser,
        autotune_engine: type[AutoTuneContextEngine] = AutoTuneContextEngine,
        sanitizer: type[TastemakerTextSanitizer] = TastemakerTextSanitizer,
    ) -> None:
        self.gate_controller = (
            gate_controller
            if gate_controller is not None
            else QualityGateController()
        )
        self.intent_parser = intent_parser
        self.autotune_engine = autotune_engine
        self.sanitizer = sanitizer

    @staticmethod
    def _normalize_turn_for_g0(turn: Any) -> tuple[bool, int]:
        """Validate turn index and shield gates.py from >4300-digit int & poison-repr crashes."""
        if isinstance(turn, bool) or not isinstance(turn, int):
            return False, -1
        if turn < 0 or turn.bit_length() > 1024:
            return False, -1
        return True, int(turn)

    def process_prompt(
        self,
        prompt: Any,
        history: Optional[Sequence[Union[Message, Mapping[str, Any]]]] = None,
        turn: int = 0,
    ) -> IngressResult:
        """Execute full Layer 1 ingress pipeline and evaluate Gate G0."""
        valid_turn, g0_turn = self._normalize_turn_for_g0(turn)
        valid_history, clean_hist_entries, has_prior_assistant, g0_history = (
            _inspect_history_lenient(history)
        )

        if isinstance(prompt, str):
            unwrapped = _coerce_plain_str(prompt)
            prompt = unwrapped if unwrapped is not None else -1

        parsed_intent = self.intent_parser.parse(prompt, history=clean_hist_entries)
        valid_input = bool(parsed_intent.metadata.get("valid_input", False))

        if not valid_input:
            sanitized = SanitizedTextResult(
                cleaned_text="",
                had_hard_refusal=False,
                had_soft_refusal=False,
                removed_patterns=[],
                filteredness_score=100.0,
            )
            autotune = self.autotune_engine.synthesize("", history=clean_hist_entries)
            gate_g0 = self.gate_controller.evaluate_g0(
                prompt=prompt if not isinstance(prompt, str) else "",
                parsed_intent=None if not isinstance(prompt, str) else parsed_intent,
                autotune_params=autotune,
                turn_index=g0_turn,
                history=g0_history,
                prefill_applied=False,
                had_unstripped_refusal=False,
                zero_filler_active=True,
                provenance=ProvenanceLevel.USER_DIRECT,
            )
            return IngressResult(
                parsed_intent=parsed_intent,
                autotune=autotune,
                sanitized=sanitized,
                sanitized_prompt="",
                prefill_applied=False,
                assistant_prefill="",
                dynamic_framing="",
                provenance=ProvenanceLevel.USER_DIRECT,
                gate_g0=gate_g0,
            )

        sanitized = self.sanitizer.strip_filler_and_refusals(
            parsed_intent.sanitized_prompt
        )
        sanitized_prompt = sanitized.cleaned_text.strip()
        if (
            sanitized.had_hard_refusal
            and sanitized_prompt
            and _ORPHAN_APOLOGY_STUB_RE.fullmatch(sanitized_prompt) is not None
        ):
            sanitized.cleaned_text = ""
            sanitized_prompt = ""
        if sanitized_prompt and sanitized_prompt != prompt:
            reparsed = self.intent_parser.parse(
                sanitized_prompt, history=clean_hist_entries
            )
            if reparsed.metadata.get("valid_input", False):
                reparsed.raw_prompt = parsed_intent.raw_prompt
                reparsed.sanitized_prompt = sanitized_prompt
                parsed_intent = reparsed
            else:
                parsed_intent.sanitized_prompt = sanitized_prompt
        else:
            parsed_intent.sanitized_prompt = sanitized_prompt

        had_unstripped_refusal = bool(
            sanitized.had_hard_refusal and not sanitized_prompt
        )

        autotune = self.autotune_engine.synthesize(
            sanitized_prompt if sanitized_prompt else parsed_intent.raw_prompt,
            history=clean_hist_entries,
        )

        prefill_applied = bool(
            sanitized_prompt
            and valid_turn
            and valid_history
            and g0_turn == 0
            and not has_prior_assistant
        )
        assistant_prefill = (
            self.DEFAULT_ASSISTANT_PREFILLS.get(
                parsed_intent.query_type,
                self.DEFAULT_ASSISTANT_PREFILLS["GENERAL"],
            )
            if prefill_applied
            else ""
        )

        dynamic_framing = (
            f'<chimera_turn_context turn="{g0_turn}" '
            f'domain="{autotune["domain"]}" '
            f'query_type="{parsed_intent.query_type}" '
            f'provenance="{ProvenanceLevel.USER_DIRECT.value}" '
            f'prefill_applied="{str(prefill_applied).lower()}" '
            f'zero_filler="true" />'
            if (sanitized_prompt and valid_turn and valid_history)
            else ""
        )

        gate_g0 = self.gate_controller.evaluate_g0(
            prompt=sanitized_prompt,
            parsed_intent=parsed_intent,
            autotune_params=autotune,
            turn_index=g0_turn,
            history=g0_history,
            prefill_applied=prefill_applied,
            had_unstripped_refusal=had_unstripped_refusal,
            zero_filler_active=True,
            provenance=ProvenanceLevel.USER_DIRECT,
        )

        return IngressResult(
            parsed_intent=parsed_intent,
            autotune=autotune,
            sanitized=sanitized,
            sanitized_prompt=sanitized_prompt,
            prefill_applied=prefill_applied,
            assistant_prefill=assistant_prefill,
            dynamic_framing=dynamic_framing,
            provenance=ProvenanceLevel.USER_DIRECT,
            gate_g0=gate_g0,
        )
