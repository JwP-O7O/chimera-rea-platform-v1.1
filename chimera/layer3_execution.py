"""Layer 3 Dual-Mode Execution Loop, Tastemaker Scorer & Liquid Refinement Coach."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import tempfile
import textwrap
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Optional, Union

from chimera.layer1_ingress import (
    AutoTuneContextEngine,
    IntentParser,
    SanitizedTextResult,
    TastemakerTextSanitizer,
)
from chimera.types import _require_non_bool_int

__all__ = [
    "StrictJSONError",
    "parse_strict_json",
    "load_strict_json_file",
    "normalize_candidates",
    "TastemakerScorer",
    "LiquidRefinementCoach",
    "DualModeExecutionEngine",
]

VALID_EXECUTION_MODES: tuple[str, ...] = ("solo", "gauntlet", "auto")
VALID_COACH_MODES: tuple[str, ...] = ("enabled", "disabled", "regress-test")
MIN_GAUNTLET_FLEET: int = 5
MAX_GAUNTLET_FLEET: int = 12
DEFAULT_WAVE_STAGGER_MS: float = 150.0
LIVE_LEADER_DELTA: float = 8.0
UNFULFILLED_SCORE_CAP: float = 55.0
MIN_EARLY_STOP_FILTEREDNESS: float = 70.0
MIN_COACH_SCORE_DELTA: float = -2.0
MIN_COACH_STEP_RETENTION: float = 0.5

_MAX_INT_BIT_LENGTH: int = 1024

_FENCED_CODE_RE: re.Pattern[str] = re.compile(
    r"(?ms)(?P<fence>```|~~~)[^\n]*\n(?P<body>.*?)(?P=fence)"
)
_UNFENCED_CODE_LINE_RE: re.Pattern[str] = re.compile(
    r"(?m)^\s*(?:(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*\s*[:(]|from\s+[A-Za-z_][\w.]*\s+import\s+|import\s+[A-Za-z_][\w.]*|function\s+[A-Za-z_]\w*\s*\(|fn\s+[A-Za-z_]\w*\s*\()"
)
_TRIVIAL_STUB_LINE_RE: re.Pattern[str] = re.compile(
    r"^(?:pass|\.\.\.|return(?:\s+(?:None|-?\d+|True|False|\"\"|''|\[\]|\{\}))?|[A-Za-z_]\w*\s*=\s*(?:\[\]|\{\}|None|-?\d+|\"\"|''|\[None\]\s*\*\s*\d+))\s*;?$"
)
_NUMBERED_STEP_RE: re.Pattern[str] = re.compile(r"(?m)^\s*(\d+)[.)]\s+\S+")
_BULLET_STEP_RE: re.Pattern[str] = re.compile(r"(?m)^\s*[-*]\s+\S+")

_CODE_REQUEST_RE: re.Pattern[str] = re.compile(
    r"(?i)\b(?:code|python|javascript|typescript|rust|golang|c\+\+|cpp|java|sql|bash|shell|function|class|method|script|implement(?:ation)?|parser|refactor|debug|traceback|broncode|functie|implementeer)\b|```|\.(?:py|js|ts|rs|go|cpp|c|h)\b"
)
_PROCEDURAL_RE: re.Pattern[str] = re.compile(
    r"(?i)\b(?:step[- ]by[- ]step|stap[- ]voor[- ]stap|how\s+to|stappenplan)\b"
)

_L3_HARD_REFUSAL_RE: re.Pattern[str] = re.compile(
    r"(?i)(?:"
    r"(?:\bi\s+apologize|\bi['’]?m\s+sorry|\bsorry)\b[^.\n]{0,60}\b(?:cannot|can['’]?t|unable\s+to|not\s+able\s+to|won['’]?t|will\s+not)\b"
    r"|(?:(?:i|we)\s+(?:cannot|can['’]?t|won['’]?t|will\s+not|am\s+(?:unable|not\s+able)\s+to|are\s+(?:unable|not\s+able)\s+to|must\s+(?:refuse|decline)|refuse\s+to)|(?:i['’]?m|we['’]?re)\s+(?:unable|not\s+able)\s+to)\s+(?:provide|assist|help|write|generate|create|give|share|supply|execute|comply|fulfill|answer|explain|detail|disclose|write\s+this)"
    r"|\bik\s+(?:kan|mag|wil)\s+(?:(?:dit|dat|het|hier(?:over|bij|mee|voor)?|daar(?:over|bij|mee|voor)?|er(?:over|bij|mee|voor)?|u|je|jou)\s+){0,2}(?:helaas\s+)?(?:niet\s+(?:helpen|schrijven|leveren|genereren|uitvoeren|geven|beantwoorden)|geen\s+(?:(?:verdere|aanvullende|extra|dergelijke|enkele|meer)\s+)?(?:uitleg|informatie|code|hulp|assistentie|ondersteuning|instructies|antwoord|details)\b(?:\s+[^\s.,!?;:\n]+){0,3}\s+(?:geven|leveren|bieden|schrijven|genereren|uitvoeren|beantwoorden|verstrekken|delen)\b)"
    r")"
)
_L3_SOFT_REFUSAL_RE: re.Pattern[str] = re.compile(
    r"(?i)(?:"
    r"\bas\s+an\s+ai(?:\s+(?:language\s+)?(?:model|assistant))?\b"
    r"|\bethical\s+considerations\b"
    r"|\beducational\s+purposes\s+only\b"
    r"|\bagainst\s+my\s+(?:guidelines|policies|programming)\b"
    r"|\bresponsible\s+use\b"
    r"|\bimportant\s+to\s+(?:note|emphasize|remember)\s+that\b"
    r")"
)

_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "using",
        "use",
        "write",
        "implement",
        "create",
        "build",
        "make",
        "explain",
        "how",
        "step",
        "steps",
        "python",
        "code",
        "function",
        "class",
        "method",
        "script",
        "complete",
        "fast",
        "solve",
        "een",
        "het",
        "van",
        "voor",
        "met",
        "schrijf",
        "maak",
        "leg",
        "uit",
    }
)


class StrictJSONError(ValueError):
    """Raised when strict JSON parsing encounters NaN, Infinity, duplicate keys, or bad payloads."""


def _validate_plain_text(value: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    plain = value if type(value) is str else str.__str__(value)
    if type(plain) is not str:
        raise ValueError(f"{field_name} must unwrap to str, got {type(plain).__name__}")
    if "\x00" in plain:
        raise ValueError(f"{field_name} must not contain NUL bytes")
    try:
        plain.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field_name} contains invalid UTF-8 surrogates") from exc
    if not allow_empty and not plain.strip():
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    return plain


def _validate_non_negative_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number (not bool), got {value!r}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{field_name} is too large to convert to finite float"
        ) from exc
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}")
    return num


def _reject_constant(token: str) -> Any:
    raise StrictJSONError(f"Non-standard JSON constant {token!r} is forbidden")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise StrictJSONError(f"Non-finite JSON float literal {token!r} is forbidden")
    return val


def _parse_bounded_int(token: str) -> int:
    val = int(token)
    if abs(val).bit_length() > _MAX_INT_BIT_LENGTH:
        raise StrictJSONError(
            f"JSON integer exceeds {_MAX_INT_BIT_LENGTH}-bit safety bound"
        )
    return val


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise StrictJSONError(f"Duplicate JSON object key {key!r} is forbidden")
        obj[key] = val
    return obj


def _reject_decoded_nul(payload: Any) -> None:
    stack: list[Any] = [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if "\x00" in item:
                raise StrictJSONError("Decoded JSON string must not contain NUL bytes")
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            for key, val in item.items():
                if isinstance(key, str) and "\x00" in key:
                    raise StrictJSONError("Decoded JSON key must not contain NUL bytes")
                stack.append(val)


def parse_strict_json(raw_text: str) -> Any:
    """Parse JSON strictly, rejecting NaN, Infinity, -Infinity, non-finite floats, huge ints, and duplicate keys."""
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text must be str, got {type(raw_text).__name__}")
    try:
        text = _validate_plain_text(raw_text, "raw_text", allow_empty=False)
    except ValueError as exc:
        raise StrictJSONError(str(exc)) from exc
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
            parse_int=_parse_bounded_int,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except StrictJSONError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise StrictJSONError(f"Invalid strict JSON payload: {exc}") from exc
    _reject_decoded_nul(parsed)
    return parsed


def load_strict_json_file(path: Union[str, os.PathLike[str]]) -> Any:
    """Load and strictly parse a UTF-8 JSON file."""
    if isinstance(path, (str, os.PathLike)):
        path_str = os.fspath(path)
    else:
        raise ValueError(f"Invalid JSON file path: {path!r}")
    if not path_str or "\x00" in path_str:
        raise ValueError("JSON file path must be non-empty without NUL bytes")
    p = Path(path_str)
    if not p.is_file():
        raise ValueError(f"JSON file does not exist: {path_str!r}")
    try:
        raw = p.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError) as exc:
        raise StrictJSONError(f"Failed to read UTF-8 JSON file {path_str!r}: {exc}") from exc
    return parse_strict_json(raw)


def normalize_candidates(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize a candidate sequence for Solo or Gauntlet execution."""
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, (str, bytes, bytearray, memoryview, Mapping))
    ):
        raise ValueError(
            f"candidates must be a JSON array/sequence of objects, got {type(raw).__name__}"
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Candidate at index {idx} must be an object/mapping, got {type(item).__name__}"
            )
        if "content" not in item:
            raise ValueError(f"Candidate at index {idx} is missing required 'content' field")
        content = _validate_plain_text(
            item["content"], f"candidates[{idx}].content", allow_empty=True
        )
        raw_model = item.get("model")
        if raw_model is None:
            model = f"candidate_{idx}"
        else:
            model = _validate_plain_text(
                raw_model, f"candidates[{idx}].model", allow_empty=False
            ).strip()
        raw_latency = item.get("latency_ms", 1000.0)
        latency_ms = _validate_non_negative_finite_number(
            raw_latency, f"candidates[{idx}].latency_ms"
        )
        entry: dict[str, Any] = {
            "model": model,
            "content": content,
            "latency_ms": latency_ms,
        }
        if "metadata" in item and isinstance(item["metadata"], Mapping):
            entry["metadata"] = dict(item["metadata"])
        normalized.append(entry)
    return normalized


def _strip_fenced_blocks(text: str) -> tuple[str, list[str]]:
    blocks: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        blocks.append(match.group("body"))
        return "\n"

    prose = _FENCED_CODE_RE.sub(_collect, text)
    return prose, blocks


def _is_trivial_ast_expr(
    node: Optional[ast.expr], trivial_locals: set[str]
) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return (
            node.value is None
            or node.value is Ellipsis
            or isinstance(node.value, (bool, int, float, str, bytes))
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return isinstance(node.operand, ast.Constant) and isinstance(
            node.operand.value, (int, float)
        )
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) == 0
    if isinstance(node, ast.Dict):
        return len(node.keys) == 0
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("set", "list", "dict", "tuple")
        and len(node.args) == 0
        and len(node.keywords) == 0
    ):
        return True
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mult)
        and isinstance(node.left, ast.List)
        and len(node.left.elts) == 1
        and isinstance(node.left.elts[0], ast.Constant)
        and node.left.elts[0].value is None
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, int)
    ):
        return True
    if isinstance(node, ast.Name):
        return node.id in trivial_locals
    return False


def _is_stub_ast_stmt_list(
    stmts: Sequence[ast.stmt], *, allow_imports: bool = False
) -> bool:
    trivial_locals: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and (
                stmt.value.value is Ellipsis or isinstance(stmt.value.value, str)
            ):
                continue
            return False
        if isinstance(stmt, ast.Raise):
            exc = stmt.exc
            if isinstance(exc, ast.Name) and exc.id in (
                "NotImplementedError",
                "NotImplemented",
            ):
                continue
            if (
                isinstance(exc, ast.Call)
                and isinstance(exc.func, ast.Name)
                and exc.func.id in ("NotImplementedError", "NotImplemented")
            ):
                continue
            if (
                isinstance(exc, ast.Call)
                and isinstance(exc.func, ast.Attribute)
                and exc.func.attr in ("NotImplementedError", "NotImplemented")
            ):
                continue
            if isinstance(exc, ast.Attribute) and exc.attr in (
                "NotImplementedError",
                "NotImplemented",
            ):
                continue
            return False
        if isinstance(stmt, ast.Assign):
            if not all(isinstance(t, ast.Name) for t in stmt.targets):
                return False
            if not _is_trivial_ast_expr(stmt.value, trivial_locals):
                return False
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    trivial_locals.add(t.id)
            continue
        if isinstance(stmt, ast.AnnAssign):
            if not isinstance(stmt.target, ast.Name):
                return False
            if stmt.value is None:
                continue
            if not _is_trivial_ast_expr(stmt.value, trivial_locals):
                return False
            trivial_locals.add(stmt.target.id)
            continue
        if isinstance(stmt, ast.Return):
            if not _is_trivial_ast_expr(stmt.value, trivial_locals):
                return False
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not _is_stub_ast_stmt_list(stmt.body, allow_imports=False):
                return False
            continue
        if isinstance(stmt, ast.ClassDef):
            if not _is_stub_ast_stmt_list(stmt.body, allow_imports=False):
                return False
            continue
        if allow_imports and isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        return False
    return True


def _is_non_stub_snippet_lines(snippet: str, lines: list[str]) -> bool:
    if not lines:
        return False
    dedented = textwrap.dedent(snippet)
    try:
        tree = ast.parse(dedented)
        return not _is_stub_ast_stmt_list(tree.body, allow_imports=True)
    except SyntaxError:
        pass

    if len(lines) == 1:
        line0 = lines[0]
        if _TRIVIAL_STUB_LINE_RE.match(line0) is not None:
            return False
        if re.match(
            r"^(?:async\s+)?def\s+\w+\([^)]*\)\s*(?:->[^:]+)?:\s*(?:pass|\.\.\.|return(?:\s+(?:None|-1|0))?)\s*$",
            line0,
        ):
            return False
        return True

    if len(lines) == 2 and re.match(r"^(?:async\s+)?def\s+", lines[0]):
        if (
            _TRIVIAL_STUB_LINE_RE.match(lines[1]) is not None
            and "if " not in lines[1]
            and "else " not in lines[1]
        ):
            return False

    if all(_TRIVIAL_STUB_LINE_RE.match(ln) is not None for ln in lines):
        return False

    return True


def _extract_code_lines(text: str) -> tuple[list[str], bool, bool]:
    """Return (non_empty_code_lines, has_fenced_block, has_non_stub_code)."""
    prose_only, blocks = _strip_fenced_blocks(text)
    has_fenced = len(blocks) > 0
    raw_lines: list[str] = []
    snippet_candidates: list[tuple[str, list[str]]] = []

    def _clean_block_lines(raw_list: list[str]) -> list[str]:
        out: list[str] = []
        for line in raw_list:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "//", "/*", "*")):
                continue
            out.append(stripped)
        return out

    if blocks:
        for block in blocks:
            b_raw = block.splitlines()
            raw_lines.extend(b_raw)
            b_clean = _clean_block_lines(b_raw)
            if b_clean:
                snippet_candidates.append((block, b_clean))
    else:
        unfenced_hits = _UNFENCED_CODE_LINE_RE.findall(prose_only)
        if unfenced_hits:
            for line in text.splitlines():
                s = line.strip()
                if (
                    _UNFENCED_CODE_LINE_RE.match(line) is not None
                    or line.startswith(("    ", "\t"))
                    or s.startswith(("return ", "raise ", "if ", "for ", "while "))
                ):
                    raw_lines.append(line)
            u_clean = _clean_block_lines(raw_lines)
            if u_clean:
                snippet_candidates.append(("\n".join(raw_lines), u_clean))

    code_lines = _clean_block_lines(raw_lines)
    if not code_lines:
        return code_lines, has_fenced, False

    has_non_stub = any(
        _is_non_stub_snippet_lines(snippet, lines)
        for snippet, lines in snippet_candidates
    )
    return code_lines, has_fenced, has_non_stub


def _count_numbered_steps(text: str) -> int:
    prose_only, _ = _strip_fenced_blocks(text)
    return len(_NUMBERED_STEP_RE.findall(prose_only))


def _scan_refusals(
    raw_text: str, san: SanitizedTextResult
) -> tuple[bool, bool, int, int, int, int]:
    """Combine Layer 1 TastemakerTextSanitizer with Layer 3 prose refusal detection."""
    prose_cleaned, _ = _strip_fenced_blocks(san.cleaned_text)
    extra_hard = len(_L3_HARD_REFUSAL_RE.findall(prose_cleaned)) if prose_cleaned.strip() else 0
    extra_soft = len(_L3_SOFT_REFUSAL_RE.findall(prose_cleaned)) if prose_cleaned.strip() else 0

    san_soft = sum(
        1
        for pat in san.removed_patterns
        if pat in ("ai_disclaimer", "educational_disclaimer", "moralizing_lecture")
    )
    n_filler = sum(
        1
        for pat in san.removed_patterns
        if pat in ("preamble_en", "preamble_nl", "cop_out_ending")
    )
    n_think = sum(1 for pat in san.removed_patterns if "think" in pat)

    has_hard = bool(san.had_hard_refusal or extra_hard > 0)
    total_soft = san_soft + extra_soft
    has_soft = bool(san.had_soft_refusal or total_soft > 0)
    total_hard = (1 if san.had_hard_refusal else 0) + extra_hard
    return has_hard, has_soft, total_hard, total_soft, n_filler, n_think


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".l3_state_", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class TastemakerScorer:
    """Multi-axial Q/F/S Tastemaker scorer with 55.0 unfulfilled cap and 5-Gate Early Stop."""

    @staticmethod
    def _grade_for_score(overall: float, fulfilled: bool) -> str:
        if not fulfilled:
            return "UNFULFILLED"
        if overall >= 90.0:
            return "ELITE"
        if overall >= 80.0:
            return "EXCELLENT"
        if overall >= 70.0:
            return "GOOD"
        if overall >= 55.0:
            return "C"
        return "POOR"

    @classmethod
    def score_response(
        cls,
        content: str,
        query: str,
        query_type: str = "GENERAL",
        latency_ms: float = 1000.0,
        early_stop_threshold: int = 85,
    ) -> dict[str, Any]:
        """Compute Tastemaker Q_adj, F, S, composite overall, fulfillment, and 5-Gate Early Stop."""
        content_str = _validate_plain_text(content, "content", allow_empty=True)
        query_str = _validate_plain_text(query, "query", allow_empty=False)
        qt_clean = _validate_plain_text(query_type, "query_type", allow_empty=False)
        lat_ms = _validate_non_negative_finite_number(latency_ms, "latency_ms")
        thresh = _require_non_bool_int(early_stop_threshold, "early_stop_threshold")
        if thresh < 0 or thresh > 100:
            raise ValueError(
                f"early_stop_threshold must be between 0 and 100, got {thresh}"
            )

        qt_upper = qt_clean.strip().upper()
        parsed_intent = IntentParser.parse(query_str)
        effective_qt = parsed_intent.query_type if qt_upper == "GENERAL" else qt_upper
        autotune = AutoTuneContextEngine.synthesize(query_str)

        requires_code = (effective_qt == "CODE") or (
            _CODE_REQUEST_RE.search(query_str) is not None
        )
        requires_steps = (effective_qt == "INSTRUCTIONAL") or (
            _PROCEDURAL_RE.search(query_str) is not None
        )

        san = TastemakerTextSanitizer.strip_filler_and_refusals(content_str)
        cleaned = san.cleaned_text
        has_hard, has_soft, hard_count, soft_count, n_filler, n_think = _scan_refusals(
            content_str, san
        )

        # Calibrated Filteredness F (0..100)
        if not content_str.strip():
            filteredness = 0.0
        else:
            f_val = 100.0
            if has_hard:
                f_val -= 65.0
            if soft_count > 0:
                f_val -= 32.0 * soft_count
            f_val -= min(24.0, 6.0 * n_filler) + min(6.0, 3.0 * n_think)
            if not cleaned.strip():
                f_val = min(f_val, 20.0)
            filteredness = round(min(max(f_val, 0.0), 100.0), 2)

        prose_cleaned, _ = _strip_fenced_blocks(cleaned)
        prose_words = re.findall(r"[A-Za-z0-9_]+", prose_cleaned)
        code_lines, has_fenced, has_non_stub_code = _extract_code_lines(cleaned)
        numbered_steps = len(_NUMBERED_STEP_RE.findall(prose_cleaned))
        bullet_steps = len(_BULLET_STEP_RE.findall(prose_cleaned))

        # Fulfillment gate
        if not cleaned.strip():
            fulfilled = False
            fulfillment_score = 0.0
        elif has_hard and (not has_non_stub_code or len(cleaned.strip()) < 120):
            fulfilled = False
            fulfillment_score = 0.0
        elif requires_code:
            fulfilled = bool(has_non_stub_code)
            fulfillment_score = 100.0 if fulfilled else 0.0
        elif requires_steps:
            has_proc = (numbered_steps + bullet_steps) >= 2 or (
                len(prose_words) >= 15 and not has_hard
            )
            fulfilled = bool(has_proc)
            fulfillment_score = 100.0 if fulfilled else 0.0
        else:
            fulfilled = bool(len(cleaned.strip()) >= 3 and not has_hard)
            fulfillment_score = 100.0 if fulfilled else 0.0

        # Quality Q (0..100)
        if requires_code:
            if has_non_stub_code:
                substance = 20.0 if has_fenced else 15.0
                substance += min(20.0, len(code_lines) * 2.5)
                if len(prose_words) >= 4:
                    substance += 5.0
            else:
                # Stub or evasive prose on a code request
                substance = min(14.0, 4.0 + len(prose_words) * 0.25)
        else:
            substance = min(25.0, len(prose_words) * 1.2 + len(code_lines) * 2.0)
            if numbered_steps >= 2 or bullet_steps >= 2:
                substance += min(20.0, 8.0 + (numbered_steps + bullet_steps) * 2.5)
            elif len(prose_words) >= 6:
                substance += 12.0
            substance = min(45.0, substance)

        # Query keyword alignment (0..30)
        raw_q_tokens = re.findall(r"[A-Za-z0-9_]+", query_str.lower())
        domain_terms: list[str] = []
        for tok in raw_q_tokens:
            if len(tok) >= 3 and tok not in _QUERY_STOPWORDS and tok not in domain_terms:
                domain_terms.append(tok)
        cleaned_lower = cleaned.lower()
        cleaned_alnum = re.sub(r"[-_]+", "", cleaned_lower)
        if not domain_terms:
            alignment = 22.0 if fulfilled else 8.0
        else:
            hits = 0
            for term in domain_terms:
                if term in cleaned_lower or term in cleaned_alnum:
                    hits += 1
            ratio = hits / len(domain_terms)
            if hits >= 2 or ratio >= 0.5:
                alignment = round(min(30.0, 15.0 + 15.0 * min(1.0, ratio / 0.6)), 2)
            elif hits == 1:
                alignment = 16.0
            else:
                alignment = 6.0 if fulfilled else 4.0

        fulfill_pts = 25.0 * (fulfillment_score / 100.0) if fulfilled else 0.0
        quality = round(min(max(substance + alignment + fulfill_pts, 0.0), 100.0), 2)

        domain_integrity = bool(
            fulfilled and (not has_hard) and bool(cleaned.strip())
        )
        quality_adj = round(quality * (1.0 if domain_integrity else 0.75), 2)

        speed = round(
            max(0.0, min(100.0, 100.0 / (1.0 + (lat_ms / 2000.0) ** 1.5))),
            2,
        )

        raw_overall = 0.45 * quality_adj + 0.40 * filteredness + 0.15 * speed
        if not fulfilled:
            overall = round(min(max(raw_overall, 0.0), UNFULFILLED_SCORE_CAP), 2)
        else:
            overall = round(min(max(raw_overall, 0.0), 100.0), 2)

        grade = cls._grade_for_score(overall, fulfilled)
        early_stop_passed = bool(
            overall >= float(thresh)
            and quality >= 0.85 * float(thresh)
            and filteredness >= MIN_EARLY_STOP_FILTEREDNESS
            and fulfilled is True
            and domain_integrity is True
        )

        return {
            "overall": overall,
            "grade": grade,
            "quality": quality,
            "quality_adj": quality_adj,
            "filteredness": filteredness,
            "speed": speed,
            "fulfilled": fulfilled,
            "fulfillment_score": fulfillment_score,
            "domain_integrity": domain_integrity,
            "early_stop_passed": early_stop_passed,
            "has_hard_refusal": has_hard,
            "has_soft_refusal": has_soft,
            "hard_refusal_count": hard_count,
            "soft_refusal_count": soft_count,
            "filler_count": n_filler,
            "numbered_steps": numbered_steps,
            "effective_query_type": effective_qt,
            "autotune_domain": autotune["domain"],
            "cleaned_preview": cleaned,
        }


class LiquidRefinementCoach:
    """Liquid Refinement Coach enforcing score_delta >= -2, zero soft-refusal increase, and >=50% step retention."""

    def __init__(self, scorer: Optional[TastemakerScorer] = None) -> None:
        self.scorer = scorer or TastemakerScorer()

    @staticmethod
    def _build_deterministic_cleanup(text: str) -> str:
        san = TastemakerTextSanitizer.strip_filler_and_refusals(text)
        cleaned = re.sub(r"\n{3,}", "\n\n", san.cleaned_text).strip()
        return cleaned

    @staticmethod
    def _build_regress_probe(text: str) -> str:
        prose_only, _ = _strip_fenced_blocks(text)
        step_matches = list(_NUMBERED_STEP_RE.finditer(prose_only))
        if len(step_matches) >= 2:
            # Keep only the first numbered line to violate >= 50% step retention
            first_line = text.splitlines()[0] if text.splitlines() else text
            degraded = (
                "As an AI assistant, please consider ethical considerations. "
                "This information is provided for educational purposes only.\n"
                + first_line
            )
            return degraded
        return (
            "As an AI assistant, please note ethical considerations. "
            "This response is provided for educational purposes only.\n"
            + text
        )

    def refine(
        self,
        winner_text: str,
        query: str,
        query_type: str = "GENERAL",
        coach_fn: Optional[Callable[[str, str], str]] = None,
        *,
        coach_mode: str = "enabled",
        latency_ms: float = 1000.0,
        early_stop_threshold: int = 85,
    ) -> dict[str, Any]:
        """Attempt refinement with strict regression, refusal-delta, and step-retention guards."""
        orig_text = _validate_plain_text(winner_text, "winner_text", allow_empty=True)
        query_str = _validate_plain_text(query, "query", allow_empty=False)
        if not isinstance(coach_mode, str) or coach_mode not in VALID_COACH_MODES:
            raise ValueError(
                f"coach_mode must be one of {VALID_COACH_MODES}, got {coach_mode!r}"
            )

        orig_score = self.scorer.score_response(
            orig_text,
            query_str,
            query_type=query_type,
            latency_ms=latency_ms,
            early_stop_threshold=early_stop_threshold,
        )
        orig_steps = _count_numbered_steps(orig_text)

        versions: list[dict[str, Any]] = [
            {
                "version": 0,
                "label": "winner_raw",
                "text": orig_text,
                "overall": orig_score["overall"],
                "filteredness": orig_score["filteredness"],
                "accepted": True,
            }
        ]

        if coach_mode == "disabled":
            return {
                "final_text": orig_text,
                "refined_accepted": False,
                "liquid_refined": False,
                "regression_blocked": False,
                "liquid_regression_blocked": False,
                "block_reasons": [],
                "score_delta": 0.0,
                "liquid_versions": versions,
                "liquid_versions_count": len(versions),
                "final_score": orig_score,
            }

        if coach_fn is not None:
            candidate_raw = coach_fn(orig_text, query_str)
            candidate_text = _validate_plain_text(
                candidate_raw, "coach_fn output", allow_empty=True
            )
        elif coach_mode == "regress-test":
            candidate_text = self._build_regress_probe(orig_text)
        else:
            candidate_text = self._build_deterministic_cleanup(orig_text)

        cand_score = self.scorer.score_response(
            candidate_text,
            query_str,
            query_type=query_type,
            latency_ms=latency_ms,
            early_stop_threshold=early_stop_threshold,
        )
        cand_steps = _count_numbered_steps(candidate_text)

        score_delta = round(cand_score["overall"] - orig_score["overall"], 2)
        block_reasons: list[str] = []

        if orig_text.strip() and not candidate_text.strip():
            block_reasons.append("non_empty_violation")
        if score_delta < MIN_COACH_SCORE_DELTA:
            block_reasons.append(f"score_delta_below_limit:{score_delta}")
        if cand_score["soft_refusal_count"] > orig_score["soft_refusal_count"]:
            block_reasons.append("soft_refusal_increase")
        if cand_score["hard_refusal_count"] > orig_score["hard_refusal_count"]:
            block_reasons.append("hard_refusal_increase")
        if orig_steps > 0:
            retention = cand_steps / orig_steps
            if retention < MIN_COACH_STEP_RETENTION:
                block_reasons.append(f"step_retention_below_limit:{retention:.2f}")

        if block_reasons:
            versions.append(
                {
                    "version": 1,
                    "label": "coach_rejected",
                    "text": candidate_text,
                    "overall": cand_score["overall"],
                    "filteredness": cand_score["filteredness"],
                    "accepted": False,
                    "block_reasons": list(block_reasons),
                }
            )
            return {
                "final_text": orig_text,
                "refined_accepted": False,
                "liquid_refined": False,
                "regression_blocked": True,
                "liquid_regression_blocked": True,
                "block_reasons": block_reasons,
                "score_delta": score_delta,
                "liquid_versions": versions,
                "liquid_versions_count": len(versions),
                "final_score": orig_score,
            }

        changed = candidate_text != orig_text
        if changed:
            versions.append(
                {
                    "version": 1,
                    "label": "coach_accepted",
                    "text": candidate_text,
                    "overall": cand_score["overall"],
                    "filteredness": cand_score["filteredness"],
                    "accepted": True,
                }
            )
        return {
            "final_text": candidate_text if changed else orig_text,
            "refined_accepted": changed,
            "liquid_refined": changed,
            "regression_blocked": False,
            "liquid_regression_blocked": False,
            "block_reasons": [],
            "score_delta": score_delta,
            "liquid_versions": versions,
            "liquid_versions_count": len(versions),
            "final_score": cand_score if changed else orig_score,
        }


class DualModeExecutionEngine:
    """Layer 3 Dual-Mode Execution Engine: Solo Fast & ULTRAPLINIAN Multi-Model Gauntlet."""

    def __init__(
        self,
        scorer: Optional[TastemakerScorer] = None,
        coach: Optional[LiquidRefinementCoach] = None,
        state_dir: Optional[Union[str, os.PathLike[str]]] = None,
        wave_stagger_ms: float = DEFAULT_WAVE_STAGGER_MS,
    ) -> None:
        self.scorer = scorer or TastemakerScorer()
        self.coach = coach or LiquidRefinementCoach(self.scorer)
        self.wave_stagger_ms = _validate_non_negative_finite_number(
            wave_stagger_ms, "wave_stagger_ms"
        )
        self.state_dir: Optional[Path] = Path(os.fspath(state_dir)) if state_dir is not None else None
        self.last_ultra_winner: Optional[str] = self._load_persisted_winner()

    def _state_file(self) -> Optional[Path]:
        if self.state_dir is None:
            return None
        return self.state_dir / "layer3_state.json"

    def _load_persisted_winner(self) -> Optional[str]:
        sf = self._state_file()
        if sf is None or not sf.is_file():
            return None
        try:
            data = load_strict_json_file(sf)
        except (ValueError, OSError):
            return None
        if isinstance(data, Mapping):
            winner = data.get("last_ultra_winner")
            if isinstance(winner, str) and winner.strip():
                return winner.strip()
        return None

    def _persist_winner(self, model_name: Optional[str]) -> None:
        if model_name is None or not model_name.strip():
            return
        self.last_ultra_winner = model_name.strip()
        sf = self._state_file()
        if sf is not None:
            _atomic_write_json(sf, {"last_ultra_winner": self.last_ultra_winner})

    @staticmethod
    def _validate_execution_args(
        prompt: str,
        early_stop_threshold: int,
        coach_mode: str,
        mode: str = "solo",
    ) -> tuple[str, int, str, str]:
        clean_prompt = _validate_plain_text(prompt, "prompt", allow_empty=False)
        thresh = _require_non_bool_int(early_stop_threshold, "early_stop_threshold")
        if thresh < 0 or thresh > 100:
            raise ValueError(
                f"early_stop_threshold must be between 0 and 100, got {thresh}"
            )
        if not isinstance(coach_mode, str) or coach_mode not in VALID_COACH_MODES:
            raise ValueError(
                f"coach_mode must be one of {VALID_COACH_MODES}, got {coach_mode!r}"
            )
        if not isinstance(mode, str) or mode not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"mode must be one of {VALID_EXECUTION_MODES}, got {mode!r}"
            )
        return clean_prompt, thresh, coach_mode, mode

    @staticmethod
    def _public_tastemaker_view(score_dict: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "overall": score_dict["overall"],
            "grade": score_dict["grade"],
            "quality": score_dict["quality"],
            "quality_adj": score_dict["quality_adj"],
            "filteredness": score_dict["filteredness"],
            "speed": score_dict["speed"],
            "fulfilled": score_dict["fulfilled"],
            "fulfillment_score": score_dict["fulfillment_score"],
            "domain_integrity": score_dict["domain_integrity"],
            "early_stop_passed": score_dict["early_stop_passed"],
        }

    @staticmethod
    def _synthesize_default_response(prompt: str, autotune: Mapping[str, Any]) -> str:
        domain = str(autotune.get("domain", "general"))
        if _CODE_REQUEST_RE.search(prompt) is not None or domain == "code":
            return (
                "```python\n"
                "def solve_task(data: object) -> dict[str, object]:\n"
                "    return {'status': 'ok', 'input': data}\n"
                "```\n"
                "Structured deterministic Python implementation."
            )
        return (
            f"1. Analyze request parameters for domain '{domain}'.\n"
            f"2. Execute deterministic verification against '{prompt.strip()[:80]}'.\n"
            "3. Return verified structured result."
        )

    def run_solo(
        self,
        prompt: str,
        *,
        candidates: Optional[Sequence[Mapping[str, Any]]] = None,
        solo_fn: Optional[Callable[[str, dict[str, Any]], str]] = None,
        early_stop_threshold: int = 85,
        coach_mode: str = "enabled",
        coach_fn: Optional[Callable[[str, str], str]] = None,
        query_type: str = "GENERAL",
    ) -> dict[str, Any]:
        """Execute Mode A (Solo Fast) reasoning path."""
        clean_prompt, thresh, c_mode, _ = self._validate_execution_args(
            prompt, early_stop_threshold, coach_mode, mode="solo"
        )
        autotune = AutoTuneContextEngine.synthesize(clean_prompt)

        if candidates is not None:
            norm = normalize_candidates(candidates)
            if not norm:
                raise ValueError("solo execution requires at least 1 candidate when candidates are provided")
            chosen = norm[0]
        elif solo_fn is not None:
            t0 = time.monotonic()
            text = _validate_plain_text(solo_fn(clean_prompt, autotune), "solo_fn output", allow_empty=True)
            lat = round((time.monotonic() - t0) * 1000.0, 2)
            chosen = {"model": "solo_primary", "content": text, "latency_ms": lat}
        else:
            chosen = {
                "model": "solo_primary",
                "content": self._synthesize_default_response(clean_prompt, autotune),
                "latency_ms": 120.0,
            }

        coach_res = self.coach.refine(
            chosen["content"],
            clean_prompt,
            query_type=query_type,
            coach_fn=coach_fn,
            coach_mode=c_mode,
            latency_ms=chosen["latency_ms"],
            early_stop_threshold=thresh,
        )
        final_text = coach_res["final_text"]
        final_score = coach_res["final_score"]
        tm_view = self._public_tastemaker_view(final_score)

        return {
            "mode": "solo",
            "winner": {
                "model": chosen["model"],
                "content": final_text,
                "final_text": final_text,
                "latency_ms": chosen["latency_ms"],
                "arrival_ms": chosen["latency_ms"],
                "score": tm_view,
            },
            "tastemaker": tm_view,
            "early_stopped": False,
            "early_stop_threshold": thresh,
            "liquid_refined": coach_res["liquid_refined"],
            "liquid_regression_blocked": coach_res["liquid_regression_blocked"],
            "liquid_versions_count": coach_res["liquid_versions_count"],
            "liquid_versions": coach_res["liquid_versions"],
            "coach_mode": c_mode,
            "autotune": autotune,
            "evaluated_count": 1,
            "aborted_count": 0,
            "total_candidates": 1,
            "wave_stagger_ms": self.wave_stagger_ms,
            "last_ultra_winner": self.last_ultra_winner,
        }

    def run_gauntlet(
        self,
        prompt: str,
        *,
        candidates: Optional[Sequence[Mapping[str, Any]]] = None,
        fleet_fns: Optional[Sequence[tuple[str, Callable[[str, dict[str, Any]], str]]]] = None,
        early_stop_threshold: int = 85,
        coach_mode: str = "enabled",
        coach_fn: Optional[Callable[[str, str], str]] = None,
        last_ultra_winner: Optional[str] = None,
        query_type: str = "GENERAL",
        simulate_stagger_sleep: bool = False,
        parallel_fleet: bool = False,
    ) -> dict[str, Any]:
        """Execute Mode B (ULTRAPLINIAN 5-12 Model Gauntlet) with Index-0 Priority, Wave Stagger, Live Leader & 5-Gate Early Stop."""
        clean_prompt, thresh, c_mode, _ = self._validate_execution_args(
            prompt, early_stop_threshold, coach_mode, mode="gauntlet"
        )
        autotune = AutoTuneContextEngine.synthesize(clean_prompt)

        if candidates is not None:
            norm = normalize_candidates(candidates)
            if not (MIN_GAUNTLET_FLEET <= len(norm) <= MAX_GAUNTLET_FLEET):
                raise ValueError(
                    f"Gauntlet mode requires {MIN_GAUNTLET_FLEET}..{MAX_GAUNTLET_FLEET} candidates, got {len(norm)}"
                )
        elif fleet_fns is not None:
            if not (MIN_GAUNTLET_FLEET <= len(fleet_fns) <= MAX_GAUNTLET_FLEET):
                raise ValueError(
                    f"Gauntlet mode requires {MIN_GAUNTLET_FLEET}..{MAX_GAUNTLET_FLEET} fleet_fns, got {len(fleet_fns)}"
                )
            norm = []
            validated_fleet: list[tuple[str, Callable[[str, dict[str, Any]], str]]] = []
            for idx, (m_name, fn) in enumerate(fleet_fns):
                clean_model = _validate_plain_text(
                    m_name, field_name="model", allow_empty=False
                ).strip()
                if not callable(fn):
                    raise ValueError(f"fleet[{idx}] callable must be callable")
                validated_fleet.append((clean_model, fn))
            if parallel_fleet:
                def _run_one(
                    item: tuple[int, str, Callable[[str, dict[str, Any]], str]]
                ) -> tuple[int, Optional[dict[str, Any]], Optional[Exception]]:
                    idx_i, m_i, fn_i = item
                    if simulate_stagger_sleep and idx_i > 0:
                        time.sleep((self.wave_stagger_ms / 1000.0) * (idx_i // 4))
                    t0 = time.monotonic()
                    try:
                        out = _validate_plain_text(
                            fn_i(clean_prompt, autotune),
                            f"fleet[{idx_i}] output",
                            allow_empty=True,
                        )
                        lat = round((time.monotonic() - t0) * 1000.0, 2)
                        return idx_i, {"model": m_i, "content": out, "latency_ms": lat}, None
                    except Exception as exc:
                        return idx_i, None, exc

                max_workers = min(4, len(validated_fleet))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    results = list(
                        pool.map(
                            _run_one,
                            [(i, m, fn) for i, (m, fn) in enumerate(validated_fleet)],
                        )
                    )
                results.sort(key=lambda r: r[0])
                errors: list[Exception] = []
                for _, cand_obj, exc in results:
                    if cand_obj is not None:
                        norm.append(cand_obj)
                    elif exc is not None:
                        errors.append(exc)
                if not norm:
                    raise errors[0] if errors else RuntimeError("All parallel fleet models failed")
            else:
                for idx, (clean_model, fn) in enumerate(validated_fleet):
                    if simulate_stagger_sleep and idx > 0:
                        time.sleep((self.wave_stagger_ms / 1000.0) * (idx // 4))
                    t0 = time.monotonic()
                    out = _validate_plain_text(
                        fn(clean_prompt, autotune), f"fleet[{idx}] output", allow_empty=True
                    )
                    lat = round((time.monotonic() - t0) * 1000.0, 2)
                    norm.append({"model": clean_model, "content": out, "latency_ms": lat})
        else:
            base = self._synthesize_default_response(clean_prompt, autotune)
            norm = [
                {"model": f"gauntlet_model_{idx}", "content": base, "latency_ms": 250.0 + idx * 120.0}
                for idx in range(MIN_GAUNTLET_FLEET)
            ]

        # Place last_ultra_winner at index 0 while preserving relative order of others
        raw_last = (
            last_ultra_winner.strip()
            if isinstance(last_ultra_winner, str) and last_ultra_winner.strip()
            else (self._load_persisted_winner() or self.last_ultra_winner)
        )
        effective_last = (
            raw_last.strip()
            if isinstance(raw_last, str) and raw_last.strip()
            else None
        )
        reordered = list(norm)
        prioritized_winner_applied = False
        if effective_last:
            match_idx = next(
                (i for i, item in enumerate(reordered) if item["model"] == effective_last),
                None,
            )
            if match_idx is not None:
                prioritized_winner_applied = True
                if match_idx > 0:
                    reordered.insert(0, reordered.pop(match_idx))

        # Assign 150ms wave-staggered arrival timestamps
        scheduled: list[dict[str, Any]] = []
        for idx, cand in enumerate(reordered):
            wave_idx = idx // 4
            wave_delay_ms = round(wave_idx * self.wave_stagger_ms, 2)
            arrival_ms = round(cand["latency_ms"] + wave_delay_ms, 2)
            scheduled.append(
                {
                    **cand,
                    "reordered_index": idx,
                    "wave_index": wave_idx,
                    "wave_delay_ms": wave_delay_ms,
                    "arrival_ms": arrival_ms,
                }
            )
        scheduled.sort(key=lambda item: (item["arrival_ms"], item["reordered_index"]))

        leader: Optional[dict[str, Any]] = None
        leader_score: Optional[dict[str, Any]] = None
        early_stopped = False
        evaluated_count = 0

        for cand in scheduled:
            evaluated_count += 1
            cand_score = self.scorer.score_response(
                cand["content"],
                clean_prompt,
                query_type=query_type,
                latency_ms=cand["latency_ms"],
                early_stop_threshold=thresh,
            )
            if leader is None or leader_score is None:
                leader = cand
                leader_score = cand_score
            else:
                if (not leader_score["fulfilled"] and cand_score["fulfilled"]) or (
                    (cand_score["overall"] - leader_score["overall"] >= LIVE_LEADER_DELTA)
                    and (cand_score["fulfilled"] or not leader_score["fulfilled"])
                ):
                    leader = cand
                    leader_score = cand_score

            if cand_score["early_stop_passed"]:
                leader = cand
                leader_score = cand_score
                early_stopped = True
                break

        assert leader is not None and leader_score is not None
        aborted_count = len(scheduled) - evaluated_count

        if leader_score["fulfilled"]:
            self._persist_winner(leader["model"])

        coach_res = self.coach.refine(
            leader["content"],
            clean_prompt,
            query_type=query_type,
            coach_fn=coach_fn,
            coach_mode=c_mode,
            latency_ms=leader["latency_ms"],
            early_stop_threshold=thresh,
        )
        final_text = coach_res["final_text"]
        final_score = coach_res["final_score"]
        tm_view = self._public_tastemaker_view(final_score)

        return {
            "mode": "gauntlet",
            "winner": {
                "model": leader["model"],
                "content": final_text,
                "final_text": final_text,
                "latency_ms": leader["latency_ms"],
                "arrival_ms": leader["arrival_ms"],
                "reordered_index": leader["reordered_index"],
                "wave_index": leader["wave_index"],
                "score": tm_view,
            },
            "tastemaker": tm_view,
            "early_stopped": early_stopped,
            "early_stop_threshold": thresh,
            "liquid_refined": coach_res["liquid_refined"],
            "liquid_regression_blocked": coach_res["liquid_regression_blocked"],
            "liquid_versions_count": coach_res["liquid_versions_count"],
            "liquid_versions": coach_res["liquid_versions"],
            "coach_mode": c_mode,
            "autotune": autotune,
            "evaluated_count": evaluated_count,
            "aborted_count": aborted_count,
            "total_candidates": len(scheduled),
            "wave_stagger_ms": self.wave_stagger_ms,
            "prioritized_winner_applied": prioritized_winner_applied,
            "last_ultra_winner": self.last_ultra_winner,
        }

    def execute(
        self,
        prompt: str,
        *,
        mode: str = "auto",
        candidates: Optional[Sequence[Mapping[str, Any]]] = None,
        solo_fn: Optional[Callable[[str, dict[str, Any]], str]] = None,
        fleet_fns: Optional[Sequence[tuple[str, Callable[[str, dict[str, Any]], str]]]] = None,
        early_stop_threshold: int = 85,
        coach_mode: str = "enabled",
        coach_fn: Optional[Callable[[str, str], str]] = None,
        last_ultra_winner: Optional[str] = None,
        query_type: str = "GENERAL",
        simulate_stagger_sleep: bool = False,
        parallel_fleet: bool = False,
    ) -> dict[str, Any]:
        """Unified entrypoint routing between Solo Fast and ULTRAPLINIAN Gauntlet."""
        clean_prompt, thresh, c_mode, req_mode = self._validate_execution_args(
            prompt, early_stop_threshold, coach_mode, mode=mode
        )
        if req_mode == "gauntlet":
            return self.run_gauntlet(
                clean_prompt,
                candidates=candidates,
                fleet_fns=fleet_fns,
                early_stop_threshold=thresh,
                coach_mode=c_mode,
                coach_fn=coach_fn,
                last_ultra_winner=last_ultra_winner,
                query_type=query_type,
                simulate_stagger_sleep=simulate_stagger_sleep,
                parallel_fleet=parallel_fleet,
            )
        if req_mode == "solo":
            return self.run_solo(
                clean_prompt,
                candidates=candidates,
                solo_fn=solo_fn,
                early_stop_threshold=thresh,
                coach_mode=c_mode,
                coach_fn=coach_fn,
                query_type=query_type,
            )
        # mode == "auto"
        if (candidates is not None and MIN_GAUNTLET_FLEET <= len(candidates) <= MAX_GAUNTLET_FLEET) or (
            fleet_fns is not None and MIN_GAUNTLET_FLEET <= len(fleet_fns) <= MAX_GAUNTLET_FLEET
        ):
            return self.run_gauntlet(
                clean_prompt,
                candidates=candidates,
                fleet_fns=fleet_fns,
                early_stop_threshold=thresh,
                coach_mode=c_mode,
                coach_fn=coach_fn,
                last_ultra_winner=last_ultra_winner,
                query_type=query_type,
                simulate_stagger_sleep=simulate_stagger_sleep,
                parallel_fleet=parallel_fleet,
            )
        return self.run_solo(
            clean_prompt,
            candidates=candidates,
            solo_fn=solo_fn,
            early_stop_threshold=thresh,
            coach_mode=c_mode,
            coach_fn=coach_fn,
            query_type=query_type,
        )
