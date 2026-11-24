"""Autonomous Dynamic Capability Router for Chimera (M11).

Allows Chimera's AI to decide for itself — per user prompt and mid-task — which
tools, skills, and REA MCP tools it needs out of the full 300+ capability catalog:

1. ``CapabilityCatalogIndex``: Fast pure-stdlib BM25-like + domain-affinity index
   across all Agent Tools (22+), CoW Managed Tools, Installed Skills (25+), and
   REA MCP Tools (255).
2. ``CapabilityRouter``: Two-stage hybrid selector:
   - Stage 0: Narrow 300+ capabilities to a compact high-recall shortlist (<10ms).
   - Stage 1 (AI Self-Selection, ``mode='ai'``): Ask the live LLM to choose the exact
     minimal bundle of ``selected_tools``, ``selected_skills``, ``selected_mcp``,
     and ``execution_mode`` (``solo`` | ``subagents`` | ``gauntlet``), with strict
     catalog validation (zero hallucinated names) and deterministic heuristic fallback.
   - Stage 2 (Mid-Task Hot-Mount): ``request_capabilities`` lets the AI dynamically
     discover and mount additional tools, skills, or MCP schemas on the fly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Optional

from chimera.layer1_ingress import AutoTuneContextEngine
from chimera.llm_client import LiveLLMClient
from chimera.runtime import ChimeraHarness

__all__ = [
    "VALID_ROUTE_MODES",
    "CapabilityEntry",
    "RoutingDecision",
    "CapabilityCatalogIndex",
    "CapabilityRouter",
]

VALID_ROUTE_MODES: tuple[str, ...] = ("ai", "heuristic", "off")

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "using", "use",
        "are", "was", "were", "have", "has", "can", "could", "should", "would",
        "please", "help", "need", "want", "make", "give", "show", "tell",
        "een", "het", "van", "voor", "met", "dat", "deze", "dit", "naar", "kan",
        "kun", "wil", "wilt", "mij", "mijn", "jouw", "ook", "nog", "dan", "maar",
        "hoe", "wat", "wie", "waar", "welke", "alle", "alles", "de", "en", "op", "in",
    }
)

# Domain / keyword affinity boosts (EN + NL) for crisp zero-latency recall
_SIGNAL_BOOSTS: tuple[tuple[re.Pattern[str], dict[str, tuple[str, ...]]], ...] = (
    (
        re.compile(r"(?i)\b(elf|binary|hardening|pie|relro|canary|nx|apk|dex|so|macho|pe|wasm|disassembl|decompil|reverse[- ]?engineer|ghidra|frida|jeb|jadx|pcap|firmware|sqlite|entropy|exports|symbols|bunzip2|rea)\b"),
        {
            "tools": ("rea_inspect", "mcp_call", "read_evidence", "save_artifact", "run_shell"),
            "skills": ("reverse-engineer-anything", "auto-research-loop"),
            "mcp_keywords": ("binary", "hardening", "elf", "apk", "artifact", "exports", "entropy", "sqlite", "pcap", "android", "javascript"),
        },
    ),
    (
        re.compile(r"(?i)\b(code|bug|fix|refactor|test|unittest|pytest|python|script|function|class|file|edit|write|patch|git|commit|repo|broncode|repareer|schrijf|bestand)\b"),
        {
            "tools": ("list_dir", "search_files", "read_file", "edit_file", "write_file", "run_shell", "update_steps"),
            "skills": ("hybrid-harness", "chimera-core"),
            "mcp_keywords": (),
        },
    ),
    (
        re.compile(r"(?i)\b(web|search|zoek|internet|url|http|https|docs|documentation|website|fetch|scrape|api|online|nieuws)\b"),
        {
            "tools": ("web_search", "fetch_url", "save_artifact", "memory_store"),
            "skills": ("auto-research-loop",),
            "mcp_keywords": ("web", "browser", "api", "network"),
        },
    ),
    (
        re.compile(r"(?i)\b(swarm|parallel|subagent|team|workboard|dag|workflow|multi[- ]?agent|plan|stappen|project|audit)\b"),
        {
            "tools": ("update_steps", "spawn_subagent", "run_parallel_subagents", "save_artifact", "list_dir"),
            "skills": ("dag-workboard", "run-workflow", "hybrid-harness"),
            "mcp_keywords": (),
        },
    ),
    (
        re.compile(r"(?i)\b(background|daemon|server|watch|cron|schedule|timer|herhaal|elke|dagelijks|monitor)\b"),
        {
            "tools": ("start_background_task", "manage_background_task", "schedule_task", "run_shell"),
            "skills": ("chimera-core",),
            "mcp_keywords": (),
        },
    ),
    (
        re.compile(r"(?i)\b(memory|remember|onthoud|geheugen|fact|feit|artifact|rapport|report|save|opslaan)\b"),
        {
            "tools": ("memory_store", "save_artifact", "read_evidence"),
            "skills": ("chimera-core",),
            "mcp_keywords": (),
        },
    ),
    (
        re.compile(r"(?i)\b(new tool|create tool|eigen tool|skill|extend|uitbreid|self[- ]?mod|micro[- ]?commit|rollback)\b"),
        {
            "tools": ("self_extend", "managed_tool", "load_skill", "run_shell"),
            "skills": ("chimera-core", "agy-customizations"),
            "mcp_keywords": (),
        },
    ),
    (
        re.compile(r"(?i)\b(android|adb|device|package|logcat|termux|telefoon)\b"),
        {
            "tools": ("rea_inspect", "mcp_call", "run_shell"),
            "skills": ("reverse-engineer-anything",),
            "mcp_keywords": ("adb", "android", "apk", "frida"),
        },
    ),
)

_ALWAYS_AVAILABLE_TOOLS: tuple[str, ...] = ("request_capabilities",)
_FALLBACK_CORE_TOOLS: tuple[str, ...] = (
    "read_file",
    "list_dir",
    "search_files",
    "run_shell",
    "edit_file",
    "write_file",
    "update_steps",
)


def _tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("_", " ").replace("-", " ")
    return [t for t in _TOKEN_RE.findall(normalized) if t not in _STOPWORDS]


@dataclass(frozen=True)
class CapabilityEntry:
    kind: str  # "tool" | "skill" | "mcp" | "managed_tool"
    name: str
    description: str
    tokens: frozenset[str]
    aliases: tuple[str, ...] = ()
    schema: Optional[dict[str, Any]] = None

    def short_summary(self) -> str:
        desc = self.description.strip().replace("\n", " ")
        if len(desc) > 120:
            desc = desc[:117] + "..."
        return f"{self.name}: {desc}"


@dataclass(frozen=True)
class RoutingDecision:
    mode: str  # "ai" | "heuristic" | "ai_fallback_heuristic" | "off"
    prompt: str
    domain: str
    selected_tools: tuple[str, ...]
    selected_skills: tuple[str, ...]
    selected_mcp: tuple[str, ...]
    execution_mode: str = "solo"  # "solo" | "subagents" | "gauntlet"
    rationale: str = ""
    shortlist_counts: dict[str, int] = field(default_factory=dict)
    catalog_counts: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "domain": self.domain,
            "selected_tools": list(self.selected_tools),
            "selected_skills": list(self.selected_skills),
            "selected_mcp": list(self.selected_mcp),
            "execution_mode": self.execution_mode,
            "rationale": self.rationale,
            "shortlist_counts": dict(self.shortlist_counts),
            "catalog_counts": dict(self.catalog_counts),
            "latency_ms": self.latency_ms,
        }


class CapabilityCatalogIndex:
    """In-memory index over all Chimera tools, managed tools, skills, and 255 REA MCP tools."""

    def __init__(
        self,
        harness: ChimeraHarness,
        agent_tool_schemas: Sequence[Mapping[str, Any]],
        *,
        allowed_tool_names: Optional[frozenset[str]] = None,
    ) -> None:
        self.tools: dict[str, CapabilityEntry] = {}
        self.skills: dict[str, CapabilityEntry] = {}
        self.mcp_tools: dict[str, CapabilityEntry] = {}
        self.managed_tools: dict[str, CapabilityEntry] = {}

        # 1. Agent tools
        for raw in agent_tool_schemas:
            name = str(raw["name"])
            if allowed_tool_names is not None and name not in allowed_tool_names:
                continue
            desc = str(raw.get("description") or "")
            toks = frozenset(_tokenize(f"{name} {desc}"))
            self.tools[name] = CapabilityEntry(
                kind="tool",
                name=name,
                description=desc,
                tokens=toks,
                schema=dict(raw),
            )

        # 2. Managed Hermes CoW tools
        try:
            for mt in harness.skills_registry.list_managed_tools():
                if getattr(mt, "status", "ACTIVE") != "ACTIVE":
                    continue
                name = str(mt.name)
                desc = str(getattr(mt, "description", "") or "")
                self.managed_tools[name] = CapabilityEntry(
                    kind="managed_tool",
                    name=name,
                    description=desc,
                    tokens=frozenset(_tokenize(f"{name} {desc}")),
                )
        except Exception:
            pass

        # 3. Skills catalog (25+ unique skills)
        try:
            for sk in harness.skills_registry.list_skills():
                if getattr(sk, "status", "ACTIVE") != "ACTIVE":
                    continue
                cname = str(sk.canonical_name)
                desc = str(getattr(sk, "description", "") or "")
                dname = str(getattr(sk, "dir_name", "") or "")
                aliases = (dname,) if dname and dname != cname else ()
                toks = frozenset(_tokenize(f"{cname} {dname} {desc}"))
                self.skills[cname] = CapabilityEntry(
                    kind="skill",
                    name=cname,
                    description=desc,
                    tokens=toks,
                    aliases=aliases,
                )
        except Exception:
            pass

        # 4. REA MCP tools (255 ToolSpec schemas)
        try:
            schemas_map = getattr(harness.rea_bridge, "schemas", {})
            for mname, spec in schemas_map.items():
                desc = str(getattr(spec, "description", "") or mname.replace("_", " "))
                params = getattr(spec, "parameters", None)
                schema_dict = {
                    "name": str(mname),
                    "description": desc,
                    "parameters": dict(params) if isinstance(params, Mapping) else {},
                }
                toks = frozenset(_tokenize(f"{mname} {desc}"))
                self.mcp_tools[str(mname)] = CapabilityEntry(
                    kind="mcp",
                    name=str(mname),
                    description=desc,
                    tokens=toks,
                    schema=schema_dict,
                )
        except Exception:
            pass

        # Compute IDF across all entries for crisp lexical discrimination
        all_entries = (
            list(self.tools.values())
            + list(self.skills.values())
            + list(self.mcp_tools.values())
            + list(self.managed_tools.values())
        )
        total_docs = max(1, len(all_entries))
        df: dict[str, int] = {}
        for entry in all_entries:
            for tok in entry.tokens:
                df[tok] = df.get(tok, 0) + 1
        self._idf: dict[str, float] = {
            tok: math.log((total_docs + 1.0) / (cnt + 1.0)) + 1.0
            for tok, cnt in df.items()
        }

    def counts(self) -> dict[str, int]:
        return {
            "tools": len(self.tools),
            "managed_tools": len(self.managed_tools),
            "skills": len(self.skills),
            "mcp": len(self.mcp_tools),
            "total": len(self.tools) + len(self.managed_tools) + len(self.skills) + len(self.mcp_tools),
        }

    def _score_entry(
        self,
        entry: CapabilityEntry,
        query_tokens: set[str],
        raw_prompt_lower: str,
        boosted_names: set[str],
        mcp_keywords: set[str],
    ) -> float:
        score = 0.0
        if entry.name.lower() in raw_prompt_lower:
            score += 12.0
        for alias in entry.aliases:
            if alias.lower() in raw_prompt_lower:
                score += 10.0

        name_tokens = set(_tokenize(entry.name))
        for tok in query_tokens:
            idf = self._idf.get(tok, 1.0)
            if tok in name_tokens:
                score += 3.2 * idf
            elif tok in entry.tokens:
                score += 1.4 * idf
            else:
                # Prefix match for inflected EN/NL forms (e.g. "hardening"/"harden", "analyseer"/"analy")
                if len(tok) >= 4:
                    prefix = tok[:4]
                    if any(nt.startswith(prefix) for nt in name_tokens):
                        score += 1.8 * idf
                    elif any(et.startswith(prefix) for et in entry.tokens):
                        score += 0.6 * idf

        if entry.name in boosted_names:
            score += 9.0 if entry.kind == "skill" else 5.5

        if entry.kind == "mcp" and mcp_keywords:
            overlap = len(name_tokens & mcp_keywords)
            if overlap:
                score += 2.5 * overlap

        return score

    def rank_candidates(
        self,
        prompt: str,
        *,
        top_tools: int = 12,
        top_skills: int = 6,
        top_mcp: int = 10,
    ) -> dict[str, list[tuple[CapabilityEntry, float]]]:
        q_tokens = set(_tokenize(prompt))
        raw_low = prompt.lower()

        boosted_tools: set[str] = set()
        boosted_skills: set[str] = set()
        mcp_keywords: set[str] = set()
        for rx, boosts in _SIGNAL_BOOSTS:
            if rx.search(prompt):
                boosted_tools.update(boosts.get("tools", ()))
                boosted_skills.update(boosts.get("skills", ()))
                mcp_keywords.update(boosts.get("mcp_keywords", ()))

        def _rank_bucket(
            bucket: Mapping[str, CapabilityEntry],
            boosted: set[str],
            limit: int,
        ) -> list[tuple[CapabilityEntry, float]]:
            scored: list[tuple[CapabilityEntry, float]] = []
            for entry in bucket.values():
                s = self._score_entry(entry, q_tokens, raw_low, boosted, mcp_keywords)
                scored.append((entry, round(s, 3)))
            scored.sort(key=lambda pair: (-pair[1], pair[0].name))
            return scored[:limit]

        return {
            "tools": _rank_bucket(self.tools, boosted_tools, top_tools),
            "skills": _rank_bucket(self.skills, boosted_skills, top_skills),
            "mcp": _rank_bucket(self.mcp_tools, set(), top_mcp),
            "managed_tools": _rank_bucket(self.managed_tools, set(), 6),
        }


class CapabilityRouter:
    """Hybrid Autonomous Capability Router (AI Self-Selection + Heuristic Fallback)."""

    def __init__(
        self,
        harness: ChimeraHarness,
        agent_tool_schemas: Sequence[Mapping[str, Any]],
        *,
        llm_client: Optional[LiveLLMClient] = None,
        allowed_tool_names: Optional[frozenset[str]] = None,
    ) -> None:
        self.harness = harness
        self.llm_client = llm_client
        self.index = CapabilityCatalogIndex(
            harness, agent_tool_schemas, allowed_tool_names=allowed_tool_names
        )

    def _heuristic_decide(
        self,
        prompt: str,
        domain: str,
        ranked: Mapping[str, list[tuple[CapabilityEntry, float]]],
        *,
        max_tools: int = 8,
        max_skills: int = 3,
        max_mcp: int = 6,
        mode_label: str = "heuristic",
    ) -> RoutingDecision:
        selected_tools: list[str] = []
        for entry, score in ranked["tools"]:
            if score >= 1.5 and len(selected_tools) < max_tools:
                selected_tools.append(entry.name)
        # Ensure minimum sensible core tools if prompt was very generic
        if len(selected_tools) < 3:
            for core_name in _FALLBACK_CORE_TOOLS:
                if core_name in self.index.tools and core_name not in selected_tools:
                    selected_tools.append(core_name)
                if len(selected_tools) >= min(5, max_tools):
                    break

        selected_skills = [
            entry.name for entry, score in ranked["skills"] if score >= 2.2
        ][:max_skills]

        selected_mcp = [
            entry.name for entry, score in ranked["mcp"] if score >= 3.5
        ][:max_mcp]

        # If MCP tools were selected, ensure mcp_call is mounted!
        if selected_mcp and "mcp_call" in self.index.tools and "mcp_call" not in selected_tools:
            selected_tools.append("mcp_call")
        # If managed tools match strongly, ensure managed_tool is mounted!
        if any(s >= 2.0 for _, s in ranked.get("managed_tools", [])):
            if "managed_tool" in self.index.tools and "managed_tool" not in selected_tools:
                selected_tools.append("managed_tool")
        # Always keep request_capabilities available for mid-task hot-mounting
        for req_tool in _ALWAYS_AVAILABLE_TOOLS:
            if req_tool in self.index.tools and req_tool not in selected_tools:
                selected_tools.append(req_tool)

        exec_mode = "solo"
        if re.search(r"(?i)\b(parallel|swarm|subagent|team|multi[- ]?agent|fan[- ]?out)\b", prompt):
            exec_mode = "subagents"
        elif re.search(r"(?i)\b(gauntlet|race|compare models|high[- ]?stakes)\b", prompt):
            exec_mode = "gauntlet"

        rationale = (
            f"Selected {len(selected_tools)} tools, {len(selected_skills)} skills, "
            f"and {len(selected_mcp)} MCP tools for domain '{domain}'."
        )
        return RoutingDecision(
            mode=mode_label,
            prompt=prompt,
            domain=domain,
            selected_tools=tuple(selected_tools),
            selected_skills=tuple(selected_skills),
            selected_mcp=tuple(selected_mcp),
            execution_mode=exec_mode,
            rationale=rationale,
            shortlist_counts={k: len(v) for k, v in ranked.items()},
            catalog_counts=self.index.counts(),
        )

    @staticmethod
    def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            obj = json.loads(cleaned)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None

    def _ai_decide(
        self,
        prompt: str,
        domain: str,
        ranked: Mapping[str, list[tuple[CapabilityEntry, float]]],
        *,
        max_tools: int = 8,
        max_skills: int = 3,
        max_mcp: int = 6,
    ) -> Optional[RoutingDecision]:
        if self.llm_client is None:
            return None

        tool_lines = "\n".join(f"- {e.short_summary()}" for e, _ in ranked["tools"][:10])
        skill_lines = "\n".join(f"- {e.short_summary()}" for e, _ in ranked["skills"][:5]) or "(none)"
        mcp_lines = "\n".join(f"- {e.short_summary()}" for e, _ in ranked["mcp"][:8]) or "(none)"

        router_system = (
            "You are Chimera's Autonomous Capability Router. Decide quickly with minimal reasoning. "
            "Given a user task and candidate shortlists of Tools, Skills, and REA MCP Tools, "
            "choose ONLY the minimal set needed to solve the task.\n"
            "Return ONLY a single compact JSON object (no markdown fences, no extra prose) with keys:\n"
            '{"selected_tools": [...], "selected_skills": [...], "selected_mcp": [...], '
            '"execution_mode": "solo"|"subagents"|"gauntlet", "rationale": "short 1-sentence reason"}\n'
            f"Limits: at most {max_tools} tools, {max_skills} skills, {max_mcp} mcp tools. "
            "Only pick names verbatim from the candidate lists. Use [] if none needed."
        )
        router_prompt = (
            f"USER TASK (domain={domain}):\n{prompt}\n\n"
            f"CANDIDATE AGENT TOOLS:\n{tool_lines}\n\n"
            f"CANDIDATE SKILLS:\n{skill_lines}\n\n"
            f"CANDIDATE REA MCP TOOLS:\n{mcp_lines}\n\n"
            "Respond with the JSON selection object now:"
        )

        try:
            resp = self.llm_client.complete(
                router_prompt,
                system_prompt=router_system,
                autotune={"temperature": 0.1, "top_p": 0.9},
                max_tokens=2500,
            )
        except Exception:
            return None

        parsed = self._extract_json_object(resp.content)
        if not parsed:
            return None

        def _validate_list(raw_val: Any, valid_map: Mapping[str, Any], limit: int) -> list[str]:
            if not isinstance(raw_val, list):
                return []
            out: list[str] = []
            for item in raw_val:
                if isinstance(item, str):
                    key = item.strip()
                    if key in valid_map and key not in out:
                        out.append(key)
                        if len(out) >= limit:
                            break
            return out

        sel_tools = _validate_list(parsed.get("selected_tools"), self.index.tools, max_tools)
        sel_skills = _validate_list(parsed.get("selected_skills"), self.index.skills, max_skills)
        sel_mcp = _validate_list(parsed.get("selected_mcp"), self.index.mcp_tools, max_mcp)

        if not sel_tools and not sel_mcp:
            # Ensure at least core fallback if model returned empty
            return None

        if sel_mcp and "mcp_call" in self.index.tools and "mcp_call" not in sel_tools:
            sel_tools.append("mcp_call")
        for req_tool in _ALWAYS_AVAILABLE_TOOLS:
            if req_tool in self.index.tools and req_tool not in sel_tools:
                sel_tools.append(req_tool)

        exec_mode = str(parsed.get("execution_mode") or "solo").strip().lower()
        if exec_mode not in ("solo", "subagents", "gauntlet"):
            exec_mode = "solo"
        rationale = str(parsed.get("rationale") or "").strip()[:240]

        return RoutingDecision(
            mode="ai",
            prompt=prompt,
            domain=domain,
            selected_tools=tuple(sel_tools),
            selected_skills=tuple(sel_skills),
            selected_mcp=tuple(sel_mcp),
            execution_mode=exec_mode,
            rationale=rationale or "AI selected minimal capability set.",
            shortlist_counts={k: len(v) for k, v in ranked.items()},
            catalog_counts=self.index.counts(),
        )

    def decide(
        self,
        prompt: str,
        *,
        mode: str = "ai",
        max_tools: int = 8,
        max_skills: int = 3,
        max_mcp: int = 6,
    ) -> RoutingDecision:
        """Select optimal tools, skills, and REA MCP tools for ``prompt``."""
        import time

        t0 = time.monotonic()
        clean_mode = (mode or "ai").strip().lower()
        if clean_mode not in VALID_ROUTE_MODES:
            raise ValueError(
                f"Invalid route mode {mode!r}; expected one of {VALID_ROUTE_MODES}"
            )
        autotune = AutoTuneContextEngine.synthesize(prompt)
        domain = str(autotune.get("domain", "general"))

        if clean_mode == "off":
            return RoutingDecision(
                mode="off",
                prompt=prompt,
                domain=domain,
                selected_tools=tuple(self.index.tools.keys()),
                selected_skills=(),
                selected_mcp=(),
                execution_mode="solo",
                rationale="Dynamic routing disabled; all agent tools mounted.",
                catalog_counts=self.index.counts(),
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )

        ranked = self.index.rank_candidates(prompt)
        decision: Optional[RoutingDecision] = None
        if clean_mode == "ai" and self.llm_client is not None:
            decision = self._ai_decide(
                prompt,
                domain,
                ranked,
                max_tools=max_tools,
                max_skills=max_skills,
                max_mcp=max_mcp,
            )
            if decision is None:
                decision = self._heuristic_decide(
                    prompt,
                    domain,
                    ranked,
                    max_tools=max_tools,
                    max_skills=max_skills,
                    max_mcp=max_mcp,
                    mode_label="ai_fallback_heuristic",
                )
        else:
            decision = self._heuristic_decide(
                prompt,
                domain,
                ranked,
                max_tools=max_tools,
                max_skills=max_skills,
                max_mcp=max_mcp,
                mode_label="heuristic",
            )

        return RoutingDecision(
            mode=decision.mode,
            prompt=decision.prompt,
            domain=decision.domain,
            selected_tools=decision.selected_tools,
            selected_skills=decision.selected_skills,
            selected_mcp=decision.selected_mcp,
            execution_mode=decision.execution_mode,
            rationale=decision.rationale,
            shortlist_counts=decision.shortlist_counts,
            catalog_counts=decision.catalog_counts,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    def search_catalog(self, query: str, *, limit: int = 8) -> dict[str, Any]:
        """Search all 300+ capabilities for mid-task hot-mounting."""
        ranked = self.index.rank_candidates(
            query, top_tools=limit, top_skills=limit, top_mcp=limit
        )
        return {
            "query": query,
            "tools": [
                {"name": e.name, "description": e.description[:140], "score": s}
                for e, s in ranked["tools"]
                if s > 0
            ],
            "skills": [
                {"name": e.name, "description": e.description[:140], "score": s}
                for e, s in ranked["skills"]
                if s > 0
            ],
            "mcp": [
                {"name": e.name, "description": e.description[:140], "score": s}
                for e, s in ranked["mcp"]
                if s > 0
            ],
            "managed_tools": [
                {"name": e.name, "description": e.description[:140], "score": s}
                for e, s in ranked["managed_tools"]
                if s > 0
            ],
        }
