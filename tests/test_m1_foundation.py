"""Comprehensive M1 Foundation test suite: Types, Draft 2020-12 Schemas, YAML, Gates, Git & Workboard."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path
from typing import Any

import chimera
from chimera.gates import (
    QualityGateController,
    get_current_rss_mb,
    get_peak_rss_mb,
    is_termux_environment,
)
from chimera.schemas import (
    ALLOWED_IPC_ACTIONS,
    parse_yaml_frontmatter,
    parse_yaml_mapping,
    validate_ipc_message,
    validate_json_schema,
    validate_obligation_record,
    validate_rea_evidence_envelope,
    validate_residual_unknown,
    validate_retained_evidence_ref,
)
from chimera.types import (
    AUTHORITY_RANK,
    CONFIDENCE_RANK,
    EVIDENCE_ID_RE,
    MAX_TOOL_RESULT_BYTES,
    OBLIGATION_ID_RE,
    SHA256_HEX_RE,
    UNKNOWN_ID_RE,
    EvidenceRecord,
    GateVerdict,
    Message,
    ObligationRecord,
    ParsedIntent,
    ProvenanceLevel,
    ResidualUnknown,
    Role,
    ToolResult,
    ToolSpec,
    mint_evidence_id,
    mint_obligation_id,
    mint_unknown_id,
    utc_now_iso,
)

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
AI_HARNESS_CORE_DIR = Path.home() / "ai_harness_core"
REA_MCP_DIR = Path.home() / ".gemini" / "antigravity-cli" / "mcp" / "rea"
CUSTOM_SKILLS_DIR = Path.home() / ".agents" / "skills"
BUILTIN_SKILLS_DIR = (
    Path.home() / ".gemini" / "antigravity-cli" / "builtin" / "skills"
)

READONLY_BASELINE_SHA256: dict[str, str] = {
    "ARCHITECTURE_DESIGN.md": "b239a612fc04ce9ef18d793dd5a425ba3ebfc611fb74f6a04649c9d39493e34d",
    "RESEARCH_REPORT.md": "54ff47697057939a33482e77c7dee040fe911406c8db3152d67324e30427ac0a",
    "COMPARATIVE_MATRIX.md": "2d6a718b0fb2084cccdb75a4a11da974a9ee0aede3fcfc344a45d3845796f5ad",
    "dag_workboard_engine.py": "098986c4d65a44ee03652b5722d827bf501340b3a7d0f956c37021cf882d6984",
    "sync_harness_drive.sh": "c7f3c4ac177848fcc391641dd7a3c2ee50f2381eb29a238f691bde7f7843f622",
}

M1_OWNED_CODE_AND_BASELINE_FILES: tuple[str, ...] = (
    "ARCHITECTURE_DESIGN.md",
    "RESEARCH_REPORT.md",
    "COMPARATIVE_MATRIX.md",
    "dag_workboard_engine.py",
    "sync_harness_drive.sh",
    ".gitignore",
    "pyproject.toml",
    "chimera/__init__.py",
    "chimera/types.py",
    "chimera/schemas.py",
    "chimera/gates.py",
    "tests/__init__.py",
    "tests/test_m1_foundation.py",
)

M1_ALL_16_COMMITTED_FILES: tuple[str, ...] = M1_OWNED_CODE_AND_BASELINE_FILES + (
    "workboard_state.json",
    "workboard_history.jsonl",
    "AI_HARNESS_WORKBOARD.md",
)


def _synthesize_valid_value_for_schema(schema: Any) -> Any:
    """Deterministically construct a minimal valid instance for any REA Draft 2020-12 subschema."""
    if isinstance(schema, bool):
        return {} if schema else "__impossible__"
    if not isinstance(schema, dict):
        return None

    if "const" in schema:
        return schema["const"]
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    if "oneOf" in schema and schema["oneOf"]:
        return _synthesize_valid_value_for_schema(schema["oneOf"][0])
    if "anyOf" in schema and schema["anyOf"]:
        return _synthesize_valid_value_for_schema(schema["anyOf"][0])

    # Handle allOf by merging constraints or inspecting pattern cues
    if "allOf" in schema and "type" not in schema:
        merged: dict[str, Any] = {}
        for sub in schema["allOf"]:
            if isinstance(sub, dict):
                merged.update(sub)
        if merged:
            return _synthesize_valid_value_for_schema(merged)

    t = schema.get("type")
    if isinstance(t, list):
        t = next((opt for opt in t if opt != "null"), t[0])

    if t == "null":
        return None
    if t == "boolean":
        return True
    if t in ("integer", "number"):
        val = 1
        if "minimum" in schema:
            val = max(val, schema["minimum"])
        if "exclusiveMinimum" in schema:
            val = max(val, schema["exclusiveMinimum"] + 1)
        if "maximum" in schema:
            val = min(val, schema["maximum"])
        return int(val) if t == "integer" else float(val)
    if t == "string" or (t is None and ("pattern" in schema or "format" in schema or "minLength" in schema)):
        fmt = schema.get("format")
        pat = schema.get("pattern", "")
        if fmt == "uuid" or "0-9a-fA-F]{8}-" in pat:
            return "123e4567-e89b-12d3-a456-426614174000"
        if fmt == "uri":
            return "https://example.com/resource"
        if pat.startswith("^ev_"):
            return "ev_" + ("a" * 64)
        if pat.startswith("^unk_"):
            return "unk_" + ("b" * 64)
        if pat.startswith("^obl_"):
            return "obl_" + ("c" * 16)
        if pat == r"^[a-f0-9]{64}$" or pat == "^[0-9a-f]{64}$":
            return "d" * 64
        if r"^\/" in pat or pat.startswith("^/"):
            return "/data/test_target"
        if "0x" in pat or "^0x" in pat:
            return "0x1000"
        all_of_pats = " ".join(
            sub.get("pattern", "")
            for sub in schema.get("allOf", [])
            if isinstance(sub, dict)
        )
        if r"^\/" in all_of_pats:
            return "/data/test_target"
        min_len = int(schema.get("minLength", 1))
        max_len = int(schema.get("maxLength", max(min_len, 8)))
        length = max(min_len, min(4, max_len))
        return "a" * max(1, length) if min_len > 0 else "test"
    if t == "array":
        out_list: list[Any] = []
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, list):
            for p_sub in prefix_items:
                out_list.append(_synthesize_valid_value_for_schema(p_sub))
        min_items = int(schema.get("minItems", 0))
        items_schema = schema.get("items", {"type": "string"})
        idx = 0
        while len(out_list) < min_items:
            candidate = _synthesize_valid_value_for_schema(items_schema)
            if schema.get("uniqueItems") is True and isinstance(candidate, str):
                candidate = f"{candidate}_{idx}"
            elif schema.get("uniqueItems") is True and isinstance(candidate, int):
                candidate = candidate + idx
            out_list.append(candidate)
            idx += 1
        return out_list
    if t == "object" or "properties" in schema or "required" in schema:
        obj: dict[str, Any] = {}
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            prop_schema = props.get(req_key, {"type": "string"})
            obj[req_key] = _synthesize_valid_value_for_schema(prop_schema)
        min_props = int(schema.get("minProperties", 0))
        if len(obj) < min_props:
            for k, p_schema in props.items():
                if k not in obj:
                    obj[k] = _synthesize_valid_value_for_schema(p_schema)
                    if len(obj) >= min_props:
                        break
        if len(obj) < min_props and isinstance(schema.get("additionalProperties"), dict):
            addl_schema = schema["additionalProperties"]
            i = 0
            while len(obj) < min_props:
                obj[f"SAFE_KEY_{i}"] = _synthesize_valid_value_for_schema(addl_schema)
                i += 1
        return obj
    return "sample"


class TestCoreTypesAndDataclasses(unittest.TestCase):
    """Test chimera/types.py enums, Python 3.14 formatting, ID helpers, and all 8 dataclasses."""

    def test_enums_python314_str_and_fstring_formatting(self) -> None:
        self.assertEqual(str(ProvenanceLevel.USER_DIRECT), "user_direct")
        self.assertEqual(str(ProvenanceLevel.REA_VERIFIED), "rea_verified")
        self.assertEqual(str(ProvenanceLevel.UNTRUSTED_TAINTED), "untrusted_tainted")
        self.assertEqual(f"{ProvenanceLevel.USER_DIRECT}", "user_direct")
        self.assertEqual(f"{ProvenanceLevel.REA_VERIFIED:>14}", "  rea_verified")

        self.assertTrue(ProvenanceLevel.USER_DIRECT.is_trusted_for_memory)
        self.assertTrue(ProvenanceLevel.REA_VERIFIED.is_trusted_for_memory)
        self.assertFalse(ProvenanceLevel.UNTRUSTED_TAINTED.is_trusted_for_memory)

        self.assertEqual(ProvenanceLevel.coerce("  REA_VERIFIED "), ProvenanceLevel.REA_VERIFIED)
        self.assertEqual(ProvenanceLevel.coerce(None), ProvenanceLevel.USER_DIRECT)
        with self.assertRaises(ValueError):
            ProvenanceLevel.coerce("bogus_level")

        for role, expected in (
            (Role.SYSTEM, "system"),
            (Role.USER, "user"),
            (Role.ASSISTANT, "assistant"),
            (Role.TOOL, "tool"),
        ):
            self.assertEqual(str(role), expected)
            self.assertEqual(f"{role}", expected)
            self.assertEqual(Role.coerce_str(expected.upper()), expected)
        with self.assertRaises(ValueError):
            Role.coerce_str("moderator")

    def test_authority_and_confidence_ranks_and_id_minters(self) -> None:
        self.assertEqual(
            AUTHORITY_RANK,
            {
                "shipped-artifact": 5,
                "controlled-replay": 4,
                "historical-reference": 3,
                "external-service": 2,
                "analyst-inference": 1,
            },
        )
        self.assertEqual(CONFIDENCE_RANK, {"observed": 3, "derived": 2, "inferred": 1})

        ev_id, digest = mint_evidence_id("hello chimera")
        ev_id_bytes, digest_bytes = mint_evidence_id(b"hello chimera")
        self.assertEqual(ev_id, ev_id_bytes)
        self.assertEqual(digest, digest_bytes)
        self.assertRegex(ev_id, EVIDENCE_ID_RE)

        obl_id = mint_obligation_id("chimera.layer2", "preserves frozen_prefix")
        self.assertRegex(obl_id, OBLIGATION_ID_RE)
        self.assertEqual(
            obl_id, mint_obligation_id("chimera.layer2", "preserves frozen_prefix")
        )

        unk_id = mint_unknown_id(obl_id, "chimera.layer2", "missing_evidence")
        self.assertRegex(unk_id, UNKNOWN_ID_RE)
        self.assertRegex(utc_now_iso(), r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_message_and_parsed_intent_roundtrip(self) -> None:
        msg = Message(
            role=Role.ASSISTANT,
            content="Inspecting binary",
            provenance=ProvenanceLevel.REA_VERIFIED,
            tool_calls=[{"id": "call_1", "name": "inspect_elf_notes"}],
            evidence_id="ev_" + ("1" * 64),
            metadata={"turn": 0},
        )
        d = msg.to_dict()
        self.assertEqual(d["role"], "assistant")
        self.assertEqual(d["provenance"], "rea_verified")
        self.assertEqual(json.loads(json.dumps(d))["provenance"], "rea_verified")
        restored = Message.from_dict(d)
        self.assertEqual(restored, msg)
        openai_d = msg.to_schema_dict()
        self.assertEqual(set(openai_d.keys()), {"role", "content", "tool_calls"})

        intent = ParsedIntent(
            raw_prompt="Reverse engineer /bin/sh",
            sanitized_prompt="Reverse engineer /bin/sh",
            query_type="reverse_engineering",
            goals=["inspect ELF notes"],
            target_paths=["/bin/sh"],
            requires_tool=True,
        )
        self.assertEqual(intent.query_type, "REVERSE_ENGINEERING")
        self.assertEqual(ParsedIntent.from_dict(intent.to_dict()), intent)

    def test_tool_spec_callable_handler_json_safety_and_mcp_inputschema_normalization(self) -> None:
        spec = ToolSpec(
            name="custom_probe",
            description="Dynamic Python probe",
            parameters={"type": "object", "properties": {"x": {"type": "integer"}}},
            is_polling=True,
            handler=lambda x: x + 1,
        )
        self.assertTrue(spec.metadata["polling"])
        serialized = json.dumps(spec.to_dict())
        parsed = json.loads(serialized)
        self.assertTrue(parsed["has_handler"])
        self.assertNotIn("handler", parsed)
        self.assertEqual(
            spec.to_openai_tool_dict()["function"]["name"], "custom_probe"
        )

        # Normalize live MCP tools/list inputSchema + extra keys
        mcp_raw = {
            "name": "inspect_elf_notes",
            "description": "Read ELF notes",
            "inputSchema": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
            "title": "Inspect ELF Notes",
            "annotations": {"readOnlyHint": True},
            "metadata": {"polling": True},
        }
        mcp_spec = ToolSpec.from_dict(mcp_raw)
        self.assertEqual(mcp_spec.parameters["required"], ["path"])
        self.assertTrue(mcp_spec.is_polling)
        self.assertEqual(mcp_spec.metadata["title"], "Inspect ELF Notes")

    def test_tool_result_gate_verdict_evidence_obligation_unknown_roundtrips(self) -> None:
        ev_id, sha = mint_evidence_id(b"elf-payload")
        tr = ToolResult(tool_name="inspect_elf_notes", success=True, stdout="ok-out", evidence_id=ev_id)
        self.assertEqual(tr.provenance, ProvenanceLevel.UNTRUSTED_TAINTED)
        self.assertEqual(tr.byte_length, 6)
        self.assertEqual(tr.content, "ok-out")
        tool_msg = tr.to_message(tool_call_id="tc_9")
        self.assertEqual(tool_msg.role, "tool")
        self.assertEqual(tool_msg.provenance, ProvenanceLevel.UNTRUSTED_TAINTED)
        self.assertEqual(ToolResult.from_dict(tr.to_dict()), tr)

        gv = GateVerdict(gate_id="g2", passed=False, reasons=["blocked"], remediation="retry")
        self.assertEqual(gv.gate_id, "G2")
        self.assertEqual(GateVerdict.from_dict(gv.to_dict()), gv)
        with self.assertRaises(ValueError):
            GateVerdict(gate_id="G9", passed=True)

        ev_rec = EvidenceRecord(
            evidence_id=ev_id,
            sha256=sha,
            authority="shipped-artifact",
            confidence="observed",
            payload_text="line1\nline2",
        )
        self.assertEqual(ev_rec.authority_rank, 5)
        self.assertEqual(ev_rec.confidence_rank, 3)
        ref = ev_rec.to_retained_ref(view_offset=0, view_limit=50)
        ok_ref, ref_errs = validate_retained_evidence_ref(ref)
        self.assertTrue(ok_ref, ref_errs)
        self.assertEqual(EvidenceRecord.from_dict(ev_rec.to_dict()), ev_rec)

        # ObligationRecord 7-key vs 9-key validation compatibility
        obl = ObligationRecord(
            obligation_id="obl_7f9a12c84b",
            boundary="chimera.gates",
            claim="enforces G0-G4",
            required_authority="controlled-replay",
            supporting_evidence=[ev_id],
            residual_unknowns=[],
            status="VERIFIED",
        )
        d7 = obl.to_schema_dict()
        self.assertEqual(len(d7), 7)
        self.assertEqual(len(obl.to_dict()), 7)
        self.assertTrue(validate_obligation_record(d7)[0])
        self.assertTrue(validate_obligation_record(dataclasses.asdict(obl))[0])
        obl_with_art = ObligationRecord(
            obligation_id="obl_7f9a12c84b",
            boundary="chimera.gates",
            claim="enforces G0-G4",
            artifact_path="/data/bin/coreutils",
            artifact_sha256="a" * 64,
        )
        self.assertEqual(len(obl_with_art.to_dict()), 9)
        self.assertTrue(validate_obligation_record(obl_with_art.to_dict())[0])
        self.assertEqual(ObligationRecord.from_dict(obl_with_art.to_dict()), obl_with_art)

        unk = ResidualUnknown(
            unknown_id=mint_unknown_id("obl_7f9a12c84b", "chimera.gates", "missing_evidence"),
            obligation_id="obl_7f9a12c84b",
            boundary="chimera.gates",
            reason="missing_evidence",
        )
        self.assertTrue(validate_residual_unknown(unk.to_dict())[0])
        self.assertEqual(ResidualUnknown.from_dict(unk.to_dict()), unk)

    def test_trailing_newline_rejected_across_all_canonical_ids_and_dataclasses(self) -> None:
        ev_id, sha = mint_evidence_id(b"newline-check")
        obl_id = mint_obligation_id("chimera.types", "strict end anchor")
        unk_id = mint_unknown_id(obl_id, "chimera.types", "missing_evidence")

        self.assertIsNone(EVIDENCE_ID_RE.match(ev_id + "\n"))
        self.assertIsNone(OBLIGATION_ID_RE.match(obl_id + "\n"))
        self.assertIsNone(UNKNOWN_ID_RE.match(unk_id + "\n"))
        self.assertIsNone(SHA256_HEX_RE.match(sha + "\n"))

        with self.assertRaises(ValueError):
            EvidenceRecord(evidence_id=ev_id + "\n", sha256=sha)
        with self.assertRaises(ValueError):
            EvidenceRecord(evidence_id=ev_id, sha256=sha + "\n")
        with self.assertRaises(ValueError):
            ObligationRecord(obligation_id=obl_id + "\n", boundary="b", claim="c")
        with self.assertRaises(ValueError):
            ObligationRecord(
                obligation_id=obl_id,
                boundary="b",
                claim="c",
                supporting_evidence=[ev_id + "\n"],
            )
        with self.assertRaises(ValueError):
            ObligationRecord(
                obligation_id=obl_id,
                boundary="b",
                claim="c",
                residual_unknowns=[unk_id + "\n"],
            )
        with self.assertRaises(ValueError):
            ObligationRecord(
                obligation_id=obl_id,
                boundary="b",
                claim="c",
                artifact_sha256=sha + "\n",
            )
        with self.assertRaises(ValueError):
            ResidualUnknown(
                unknown_id=unk_id + "\n",
                obligation_id=obl_id,
                boundary="b",
                reason="missing_evidence",
            )
        with self.assertRaises(ValueError):
            ResidualUnknown(
                unknown_id=unk_id,
                obligation_id=obl_id + "\n",
                boundary="b",
                reason="missing_evidence",
            )
        with self.assertRaises(ValueError):
            ResidualUnknown(
                unknown_id=unk_id,
                obligation_id=obl_id,
                boundary="b",
                reason="missing_evidence",
                status="RESOLVED",
                resolved_by_evidence=ev_id + "\n",
            )
        with self.assertRaises(ValueError):
            Message(role="tool", content="out", evidence_id=ev_id + "\n")
        with self.assertRaises(ValueError):
            ToolResult(tool_name="probe", success=True, evidence_id=ev_id + "\n")

    def test_tool_spec_timeout_finiteness_bool_from_dict_numeric_bounds_and_minter_collisions(
        self,
    ) -> None:
        for bad_timeout in (
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -5.0,
            True,
            False,
            "60",
        ):
            with self.assertRaises(ValueError, msg=f"timeout={bad_timeout!r}"):
                ToolSpec(name="bad_to", description="d", timeout_sec=bad_timeout)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"from_dict timeout={bad_timeout!r}"):
                ToolSpec.from_dict(
                    {"name": "bad_to", "description": "d", "timeout_sec": bad_timeout}
                )

        # Deep-copy isolation of nested parameters and metadata dicts
        nested_params: dict[str, Any] = {
            "type": "object",
            "properties": {"target": {"type": "string"}},
        }
        nested_meta: dict[str, Any] = {"tags": ["rea"]}
        spec = ToolSpec(
            name="isolated_tool",
            description="d",
            parameters=nested_params,
            metadata=nested_meta,
        )
        nested_params["properties"]["target"]["type"] = "integer"
        nested_meta["tags"].append("mutated")
        self.assertEqual(spec.parameters["properties"]["target"]["type"], "string")
        self.assertEqual(spec.metadata["tags"], ["rea"])

        # Reject bool and negative integers in ToolResult & EvidenceRecord
        ev_id, sha = mint_evidence_id(b"bounds")
        with self.assertRaises(ValueError):
            ToolResult(tool_name="t", success=True, exit_code=True)
        with self.assertRaises(ValueError):
            ToolResult(tool_name="t", success=False, killed_pgid=False)
        with self.assertRaises(ValueError):
            ToolResult(tool_name="t", success=True, byte_length=True)
        with self.assertRaises(ValueError):
            ToolResult(tool_name="t", success=True, byte_length=-99)
        with self.assertRaises(ValueError):
            ToolResult.from_dict({"tool_name": "t", "success": True, "exit_code": True})
        with self.assertRaises(ValueError):
            ToolResult.from_dict({"tool_name": "t", "success": True, "byte_length": -1})

        with self.assertRaises(ValueError):
            EvidenceRecord(evidence_id=ev_id, sha256=sha, byte_length=True)
        with self.assertRaises(ValueError):
            EvidenceRecord(evidence_id=ev_id, sha256=sha, byte_length=-42)
        with self.assertRaises(ValueError):
            EvidenceRecord.from_dict(
                {"evidence_id": ev_id, "sha256": sha, "byte_length": True}
            )

        # Delimiter collision resistance in ID minters
        self.assertNotEqual(
            mint_obligation_id("a:b", "c"),
            mint_obligation_id("a", "b:c"),
        )
        self.assertNotEqual(
            mint_unknown_id("obl_12345678", "a:b", "c"),
            mint_unknown_id("obl_12345678", "a", "b:c"),
        )

    def test_deepcopy_isolation_from_dict_none_coercion_and_tool_spec_schema_guards(
        self,
    ) -> None:
        ev_id, sha = mint_evidence_id(b"iter4-types")
        obl_id = mint_obligation_id("chimera.types", "iter4")
        unk_id = mint_unknown_id(obl_id, "chimera.types", "missing_evidence")

        # 1. Deep-copy isolation on ToolResult, GateVerdict, ParsedIntent, Message, EvidenceRecord
        sd: dict[str, Any] = {"nested": ["a"]}
        tr = ToolResult(tool_name="probe", success=True, structured_data=sd)
        sd["nested"].append("mutated")
        self.assertEqual(tr.structured_data["nested"], ["a"])
        tr_out = tr.to_dict()
        tr_out["structured_data"]["nested"].append("mutated2")
        self.assertEqual(tr.structured_data["nested"], ["a"])

        gv_details: dict[str, Any] = {"items": [1]}
        gv = GateVerdict(gate_id="G0", passed=True, details=gv_details)
        gv_details["items"].append(2)
        self.assertEqual(gv.details["items"], [1])

        pi_meta: dict[str, Any] = {"flags": ["x"]}
        pi = ParsedIntent(raw_prompt="hi", sanitized_prompt="hi", metadata=pi_meta)
        pi_meta["flags"].append("y")
        self.assertEqual(pi.metadata["flags"], ["x"])

        # 2. Consistent None handling across from_dict without "None"/"NONE" stringification
        ev_none = EvidenceRecord.from_dict(
            {
                "evidence_id": ev_id,
                "sha256": sha,
                "authority": None,
                "confidence": None,
                "operation": None,
                "payload_text": None,
                "byte_length": None,
                "created_at": None,
                "metadata": None,
            }
        )
        self.assertEqual(ev_none.payload_text, "")
        self.assertEqual(ev_none.byte_length, 0)
        self.assertEqual(ev_none.operation, "generic")
        self.assertEqual(ev_none.authority, "shipped-artifact")
        self.assertEqual(ev_none.confidence, "observed")
        self.assertNotEqual(ev_none.created_at, "None")
        self.assertRegex(ev_none.created_at, r"^\d{4}-\d{2}-\d{2}T")

        msg_none = Message.from_dict({"role": None, "content": None, "metadata": None})
        self.assertEqual(msg_none.role, "user")
        self.assertEqual(msg_none.content, "")

        pi_none = ParsedIntent.from_dict(
            {"raw_prompt": "analyze", "sanitized_prompt": None, "query_type": None}
        )
        self.assertEqual(pi_none.sanitized_prompt, "analyze")
        self.assertEqual(pi_none.query_type, "GENERAL")

        obl_none = ObligationRecord.from_dict(
            {
                "obligation_id": obl_id,
                "boundary": "elf",
                "claim": "pie",
                "required_authority": None,
                "status": None,
            }
        )
        self.assertEqual(obl_none.required_authority, "shipped-artifact")
        self.assertEqual(obl_none.status, "PENDING")

        unk_none = ResidualUnknown.from_dict(
            {
                "unknown_id": unk_id,
                "obligation_id": obl_id,
                "boundary": "elf",
                "reason": "missing_evidence",
                "recommended_probe": None,
                "status": None,
            }
        )
        self.assertEqual(unk_none.recommended_probe, "ExplorerSubagent")
        self.assertEqual(unk_none.status, "OPEN")

        # 3. ToolSpec.from_dict rejects non-Mapping parameters/inputSchema and None required fields
        for bad_schema in (123, ["list"], "str", True):
            with self.assertRaises(ValueError):
                ToolSpec.from_dict(
                    {"name": "bad_p", "description": "d", "parameters": bad_schema}
                )
            with self.assertRaises(ValueError):
                ToolSpec.from_dict(
                    {"name": "bad_i", "description": "d", "inputSchema": bad_schema}
                )
        with self.assertRaises(ValueError):
            ToolSpec.from_dict({"name": None, "description": "d"})
        with self.assertRaises(ValueError):
            ObligationRecord.from_dict(
                {"obligation_id": obl_id, "boundary": None, "claim": "c"}
            )
        with self.assertRaises(ValueError):
            ResidualUnknown.from_dict(
                {
                    "unknown_id": unk_id,
                    "obligation_id": obl_id,
                    "boundary": "b",
                    "reason": None,
                }
            )

    def test_parsed_intent_and_gate_verdict_reject_str_bytes_and_non_sequences(
        self,
    ) -> None:
        bad_seq_inputs: tuple[Any, ...] = (
            "abc",
            b"abc",
            bytearray(b"abc"),
            memoryview(b"abc"),
            {"k": "v"},
            42,
            True,
        )
        for bad_seq in bad_seq_inputs:
            with self.assertRaises(ValueError, msg=f"goals={bad_seq!r}"):
                ParsedIntent.from_dict({"raw_prompt": "x", "goals": bad_seq})
            with self.assertRaises(ValueError, msg=f"target_paths={bad_seq!r}"):
                ParsedIntent.from_dict({"raw_prompt": "x", "target_paths": bad_seq})
            with self.assertRaises(ValueError, msg=f"ctor goals={bad_seq!r}"):
                ParsedIntent(raw_prompt="x", sanitized_prompt="x", goals=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"ctor target_paths={bad_seq!r}"):
                ParsedIntent(raw_prompt="x", sanitized_prompt="x", target_paths=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"reasons={bad_seq!r}"):
                GateVerdict.from_dict({"gate_id": "G0", "passed": False, "reasons": bad_seq})
            with self.assertRaises(ValueError, msg=f"ctor reasons={bad_seq!r}"):
                GateVerdict(gate_id="G0", passed=False, reasons=bad_seq)  # type: ignore[arg-type]

        for bad_map in ("not-a-dict", [1, 2], 99):
            with self.assertRaises(ValueError):
                ParsedIntent.from_dict({"raw_prompt": "x", "metadata": bad_map})
            with self.assertRaises(ValueError):
                GateVerdict.from_dict({"gate_id": "G1", "passed": True, "details": bad_map})

        # Huge int timeout_sec raises ValueError cleanly (never OverflowError)
        with self.assertRaises(ValueError):
            ToolSpec(name="huge_to", description="d", timeout_sec=1 << 15000)

        # Valid tuple and list sequences coerce cleanly to list[str]
        pi_ok = ParsedIntent.from_dict(
            {
                "raw_prompt": "inspect binary",
                "goals": ("hardening", "exports"),
                "target_paths": ["/data/bin/sh"],
            }
        )
        self.assertEqual(pi_ok.goals, ["hardening", "exports"])
        self.assertEqual(pi_ok.target_paths, ["/data/bin/sh"])
        gv_ok = GateVerdict.from_dict(
            {"gate_id": "g3", "passed": False, "reasons": ("missing_sha", "open_unknown")}
        )
        self.assertEqual(gv_ok.gate_id, "G3")
        self.assertEqual(gv_ok.reasons, ["missing_sha", "open_unknown"])


class TestDraft202012JsonSchemaEngine(unittest.TestCase):
    """Exhaustively test all 25+ JSON Schema Draft 2020-12 keywords and Python type traps."""

    def test_bool_strictly_rejected_for_integer_number_const_and_enum(self) -> None:
        for val in (True, False):
            self.assertFalse(validate_json_schema(val, {"type": "integer"})[0])
            self.assertFalse(validate_json_schema(val, {"type": "number"})[0])
            self.assertFalse(validate_json_schema(val, {"const": 1})[0])
            self.assertFalse(validate_json_schema(val, {"const": 0})[0])
            self.assertFalse(validate_json_schema(val, {"enum": [0, 1, 2]})[0])
            self.assertTrue(validate_json_schema(val, {"type": "boolean"})[0])

        self.assertFalse(validate_json_schema(1, {"const": True})[0])
        self.assertFalse(validate_json_schema(0, {"enum": [False]})[0])
        self.assertTrue(validate_json_schema(True, {"const": True})[0])

    def test_integral_floats_vs_fractional_and_non_finite_floats(self) -> None:
        self.assertTrue(validate_json_schema(1.0, {"type": "integer"})[0])
        self.assertTrue(validate_json_schema(-0.0, {"type": "integer"})[0])
        self.assertTrue(validate_json_schema(1.0, {"const": 1})[0])
        self.assertFalse(validate_json_schema(1.5, {"type": "integer"})[0])
        self.assertTrue(validate_json_schema(1.5, {"type": "number"})[0])

        for bad_float in (float("nan"), float("inf"), float("-inf")):
            self.assertFalse(validate_json_schema(bad_float, {"type": "number"})[0])
            self.assertFalse(validate_json_schema(bad_float, {"type": "integer"})[0])
            self.assertFalse(validate_json_schema(bad_float, {})[0])

    def test_numeric_bounds_and_union_types(self) -> None:
        schema = {
            "type": ["integer", "null"],
            "minimum": 0,
            "maximum": 9007199254740991,
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 100,
            "multipleOf": 5,
        }
        self.assertTrue(validate_json_schema(None, schema)[0])
        self.assertTrue(validate_json_schema(15, schema)[0])
        self.assertFalse(validate_json_schema(0, schema)[0])  # exclusiveMinimum: 0
        self.assertFalse(validate_json_schema(100, schema)[0])  # exclusiveMaximum: 100
        self.assertFalse(validate_json_schema(14, schema)[0])  # multipleOf: 5

    def test_string_bounds_unanchored_pattern_and_formats_uuid_uri(self) -> None:
        # Unanchored pattern "^\/" must match "/data/test" via re.search
        path_schema = {
            "type": "string",
            "minLength": 2,
            "maxLength": 20,
            "pattern": r"^\/",
        }
        self.assertTrue(validate_json_schema("/data/test", path_schema)[0])
        self.assertFalse(validate_json_schema("relative/path", path_schema)[0])
        self.assertFalse(validate_json_schema("/", path_schema)[0])
        self.assertFalse(validate_json_schema("/" + ("x" * 25), path_schema)[0])

        # Untyped subschema inside allOf must not crash on non-string
        untyped_allof = {"allOf": [{"pattern": r"^\/"}], "type": "string"}
        self.assertTrue(validate_json_schema("/usr/bin/rea", untyped_allof)[0])
        self.assertFalse(validate_json_schema(42, untyped_allof)[0])

        uuid_schema = {"type": "string", "format": "uuid"}
        self.assertTrue(
            validate_json_schema("123e4567-e89b-12d3-a456-426614174000", uuid_schema)[0]
        )
        self.assertFalse(validate_json_schema("not-a-uuid", uuid_schema)[0])

        uri_schema = {"type": "string", "format": "uri"}
        for good_uri in (
            "https://example.com/consent?ok=1",
            "file:///data/data/com.termux/files/usr/bin/rea",
            "urn:isbn:0451450523",
        ):
            self.assertTrue(validate_json_schema(good_uri, uri_schema)[0], good_uri)
        for bad_uri in ("", "not-a-uri", "http://", "://missing-scheme", "https://has space.com"):
            self.assertFalse(validate_json_schema(bad_uri, uri_schema)[0], bad_uri)

    def test_array_prefix_items_items_bounds_and_unique_items(self) -> None:
        tuple_and_rest = {
            "type": "array",
            "minItems": 2,
            "maxItems": 4,
            "prefixItems": [{"type": "string"}, {"type": "boolean"}],
            "items": {"type": "integer"},
        }
        self.assertTrue(validate_json_schema(["head", True], tuple_and_rest)[0])
        self.assertTrue(validate_json_schema(["head", False, 10, 20], tuple_and_rest)[0])
        self.assertFalse(validate_json_schema(["head", False, "bad_rest"], tuple_and_rest)[0])
        self.assertFalse(validate_json_schema(["only_one"], tuple_and_rest)[0])
        self.assertFalse(validate_json_schema(["head", True, 1, 2, 3], tuple_and_rest)[0])

        closed_tuple = {
            "type": "array",
            "prefixItems": [{"type": "integer"}],
            "items": False,
        }
        self.assertTrue(validate_json_schema([5], closed_tuple)[0])
        self.assertFalse(validate_json_schema([5, 6], closed_tuple)[0])

        uniq_schema = {"type": "array", "uniqueItems": True}
        self.assertTrue(validate_json_schema([1, True, "1", {"a": 1}, {"a": True}], uniq_schema)[0])
        self.assertFalse(validate_json_schema([1, 1.0], uniq_schema)[0])
        self.assertFalse(
            validate_json_schema([{"a": 1, "b": 2}, {"b": 2.0, "a": 1}], uniq_schema)[0]
        )

    def test_object_properties_property_names_additional_properties_combinators_and_refs(self) -> None:
        env_schema = {
            "type": "object",
            "minProperties": 1,
            "maxProperties": 3,
            "propertyNames": {
                "type": "string",
                "minLength": 1,
                "allOf": [
                    {"not": {"const": "REA_PROCESS_RUN_ID"}},
                    {"not": {"const": "__proto__"}},
                ],
            },
            "additionalProperties": {"type": "string"},
        }
        self.assertTrue(validate_json_schema({"PATH": "/usr/bin"}, env_schema)[0])
        self.assertFalse(validate_json_schema({}, env_schema)[0])
        self.assertFalse(validate_json_schema({"REA_PROCESS_RUN_ID": "x"}, env_schema)[0])
        self.assertFalse(validate_json_schema({"__proto__": "x"}, env_schema)[0])
        self.assertFalse(validate_json_schema({"A": "1", "B": 2}, env_schema)[0])

        # oneOf exact-1 match
        ambiguous_oneof = {
            "oneOf": [
                {"type": "integer", "minimum": 0},
                {"type": "integer", "maximum": 10},
            ]
        }
        self.assertFalse(validate_json_schema(5, ambiguous_oneof)[0])  # matches 2!
        self.assertTrue(validate_json_schema(15, ambiguous_oneof)[0])  # matches 1!
        self.assertFalse(validate_json_schema("str", ambiguous_oneof)[0])  # matches 0!

        # Local $ref + $defs + patternProperties
        ref_schema = {
            "$defs": {"hex4": {"type": "string", "pattern": "^[a-f0-9]{4}$"}},
            "type": "object",
            "properties": {"id": {"$ref": "#/$defs/hex4"}},
            "patternProperties": {"^x_": {"$ref": "#/$defs/hex4"}},
            "additionalProperties": False,
        }
        self.assertTrue(validate_json_schema({"id": "cafe", "x_tag": "beef"}, ref_schema)[0])
        self.assertFalse(validate_json_schema({"id": "ZZZZ"}, ref_schema)[0])
        self.assertFalse(validate_json_schema({"y_tag": "beef"}, ref_schema)[0])

    def test_ecma262_pattern_dollar_anchor_translation_and_malformed_uri_safety(self) -> None:
        self.assertTrue(
            validate_json_schema("cafe", {"type": "string", "pattern": "^[a-f0-9]{4}$"})[0]
        )
        self.assertFalse(
            validate_json_schema("cafe\n", {"type": "string", "pattern": "^[a-f0-9]{4}$"})[0]
        )
        # Escaped \$ and '$' inside character classes (including leading ']') preserved
        self.assertTrue(
            validate_json_schema("$42", {"type": "string", "pattern": r"^\$[0-9]+$"})[0]
        )
        self.assertFalse(
            validate_json_schema("$42\n", {"type": "string", "pattern": r"^\$[0-9]+$"})[0]
        )
        self.assertTrue(
            validate_json_schema("]$a", {"type": "string", "pattern": r"^[]$a]+$"})[0]
        )
        self.assertFalse(
            validate_json_schema("]$a\n", {"type": "string", "pattern": r"^[]$a]+$"})[0]
        )
        self.assertTrue(
            validate_json_schema("abc", {"type": "string", "pattern": r"^[^]$]+$"})[0]
        )
        self.assertFalse(
            validate_json_schema("a$b", {"type": "string", "pattern": r"^[^]$]+$"})[0]
        )

        self.assertFalse(
            validate_json_schema(
                "123e4567-e89b-12d3-a456-426614174000\n",
                {"type": "string", "format": "uuid"},
            )[0]
        )
        for bad_uri in (
            "http://[::1/status",
            "http://bad]/path",
            "http://example.com:99999/status",
            "https://example.com/ok\n",
        ):
            ok_u, errs_u = validate_json_schema(
                bad_uri, {"type": "string", "format": "uri"}
            )
            self.assertFalse(ok_u, f"Expected malformed URI {bad_uri!r} to fail")
            self.assertTrue(errs_u)

    def test_cyclic_ref_deep_nesting_guard_and_valid_recursive_tree_schema(self) -> None:
        # Direct, combinator, and mutual $ref cycles fail cleanly without RecursionError
        for cyc_schema in (
            {"$ref": "#"},
            {"allOf": [{"$ref": "#"}]},
            {
                "$defs": {
                    "A": {"$ref": "#/$defs/B"},
                    "B": {"$ref": "#/$defs/A"},
                },
                "$ref": "#/$defs/A",
            },
        ):
            ok_c, errs_c = validate_json_schema({"a": 1}, cyc_schema)
            self.assertFalse(ok_c)
            self.assertTrue(any("cyclic $ref" in e for e in errs_c), errs_c)

        # Deeply nested array fails cleanly via depth guard without RecursionError
        deep_arr: Any = 1
        for _ in range(350):
            deep_arr = [deep_arr]
        ok_deep, errs_deep = validate_json_schema(deep_arr, {})
        self.assertFalse(ok_deep)
        self.assertTrue(errs_deep)

        # Legitimate recursive linked-list schema (depth 40) passes valid trees & rejects bad leaf
        rec_tree_schema: dict[str, Any] = {
            "$defs": {
                "node": {
                    "type": "object",
                    "required": ["val"],
                    "properties": {
                        "val": {"type": "integer"},
                        "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]},
                    },
                    "additionalProperties": False,
                }
            },
            "$ref": "#/$defs/node",
        }
        valid_tree: dict[str, Any] = {"val": 40, "next": None}
        for idx in range(39, -1, -1):
            valid_tree = {"val": idx, "next": valid_tree}
        ok_tree, errs_tree = validate_json_schema(valid_tree, rec_tree_schema)
        self.assertTrue(ok_tree, errs_tree)

        invalid_tree = {"val": 0, "next": {"val": "not_an_int", "next": None}}
        self.assertFalse(validate_json_schema(invalid_tree, rec_tree_schema)[0])

    def test_arbitrary_precision_multiple_of_and_nested_non_finite_floats(self) -> None:
        self.assertTrue(
            validate_json_schema(10**29, {"type": "integer", "multipleOf": 1})[0]
        )
        self.assertFalse(
            validate_json_schema(10**29 + 1, {"type": "integer", "multipleOf": 2})[0]
        )
        self.assertTrue(
            validate_json_schema(
                (1 << 63) - 1, {"type": "number", "multipleOf": 1e-10}
            )[0]
        )
        self.assertTrue(
            validate_json_schema(0.3, {"type": "number", "multipleOf": 0.1})[0]
        )
        self.assertFalse(
            validate_json_schema(0.35, {"type": "number", "multipleOf": 0.1})[0]
        )

        # Nested NaN/+-Inf inside untyped object/array/{} rejected
        for bad_container, c_schema in (
            ({"x": float("nan")}, {"type": "object"}),
            ({"nested": {"y": float("-inf")}}, {}),
            ([1, float("inf")], {"type": "array"}),
        ):
            ok_nf, errs_nf = validate_json_schema(bad_container, c_schema)
            self.assertFalse(ok_nf)
            self.assertTrue(any("non-finite" in e for e in errs_nf), errs_nf)

    def test_multi_edge_cyclic_containers_and_schemas_fail_fast_while_shared_dags_pass(
        self,
    ) -> None:
        # 1. Multi-edge parent <-> 2 children cycle terminates in < 50 ms
        parent: dict[str, Any] = {"name": "root", "children": []}
        parent["children"] = [{"parent": parent}, {"parent": parent}]
        t0 = time.perf_counter()
        ok_parent, errs_parent = validate_json_schema(parent, {"type": "object"})
        elapsed_parent_ms = (time.perf_counter() - t0) * 1000.0
        self.assertFalse(ok_parent)
        self.assertTrue(
            any("circular reference" in e for e in errs_parent), errs_parent
        )
        self.assertLess(elapsed_parent_ms, 50.0)

        # 2. 2-branch self-referential list a = [a, a] terminates in < 50 ms
        cyc_list: list[Any] = []
        cyc_list.extend([cyc_list, cyc_list])
        t1 = time.perf_counter()
        ok_list, errs_list = validate_json_schema(cyc_list, {"type": "array"})
        elapsed_list_ms = (time.perf_counter() - t1) * 1000.0
        self.assertFalse(ok_list)
        self.assertTrue(any("circular reference" in e for e in errs_list), errs_list)
        self.assertLess(elapsed_list_ms, 50.0)

        # 3. Multi-edge cyclic Python schema dict s = {}; s["allOf"] = [s, s] terminates in < 50 ms
        cyc_schema: dict[str, Any] = {}
        cyc_schema["allOf"] = [cyc_schema, cyc_schema]
        t2 = time.perf_counter()
        ok_s, errs_s = validate_json_schema(1, cyc_schema)
        elapsed_s_ms = (time.perf_counter() - t2) * 1000.0
        self.assertFalse(ok_s)
        self.assertTrue(any("circular reference" in e for e in errs_s), errs_s)
        self.assertLess(elapsed_s_ms, 50.0)

        # 4. Shared non-cyclic DAG references (including 64-level diamond DAGs) pass in < 50 ms
        shared_arr = [1, 2]
        dag_instance = {"a": shared_arr, "b": shared_arr}
        shared_subschema = {"type": "array", "items": {"type": "integer"}}
        dag_schema = {
            "type": "object",
            "required": ["a", "b"],
            "properties": {"a": shared_subschema, "b": shared_subschema},
            "additionalProperties": False,
        }
        ok_dag, errs_dag = validate_json_schema(dag_instance, dag_schema)
        self.assertTrue(ok_dag, errs_dag)
        self.assertEqual(errs_dag, [])

        diamond_inst: Any = [1, 2]
        diamond_schema: dict[str, Any] = {"type": "integer"}
        for _ in range(64):
            diamond_inst = {"l": diamond_inst, "r": diamond_inst}
            diamond_schema = {"allOf": [diamond_schema, diamond_schema]}
        t3 = time.perf_counter()
        ok_di, errs_di = validate_json_schema(diamond_inst, {"type": "object"})
        ok_ds, errs_ds = validate_json_schema(42, diamond_schema)
        ok_ds_bad, errs_ds_bad = validate_json_schema("not_int", diamond_schema)
        elapsed_diam_ms = (time.perf_counter() - t3) * 1000.0
        self.assertTrue(ok_di and ok_ds, (errs_di, errs_ds))
        self.assertFalse(ok_ds_bad)
        self.assertLess(elapsed_diam_ms, 50.0)

    def test_non_string_dict_keys_and_non_json_containers_rejected_without_type_error(
        self,
    ) -> None:
        # Non-string dict keys rejected cleanly in plain object, patternProperties, and propertyNames
        for schema in (
            {"type": "object"},
            {"type": "object", "patternProperties": {"^a": {"type": "string"}}},
            {"type": "object", "propertyNames": {"type": "string", "minLength": 1}},
        ):
            ok_int_k, errs_int_k = validate_json_schema({1: "v"}, schema)
            self.assertFalse(ok_int_k)
            self.assertTrue(
                any("must be a string" in e for e in errs_int_k), errs_int_k
            )

        ok_nested_k, errs_nested_k = validate_json_schema(
            {"outer": {None: "bad"}}, {"type": "object"}
        )
        self.assertFalse(ok_nested_k)
        self.assertTrue(
            any("must be a string" in e for e in errs_nested_k), errs_nested_k
        )

        # Non-JSON Python container types (tuple, set, bytes) rejected cleanly
        for non_json_inst in (
            {"x": (float("nan"),)},
            {"x": (1, 2)},
            {"x": {1, 2}},
            {"x": b"raw"},
            (1, 2, 3),
        ):
            ok_nj, errs_nj = validate_json_schema(non_json_inst, {})
            self.assertFalse(ok_nj, f"Expected {non_json_inst!r} to fail")
            self.assertTrue(
                any("unsupported non-JSON value" in e for e in errs_nj), errs_nj
            )

    def test_combinators_propagate_fatal_schema_definition_errors_fail_closed(
        self,
    ) -> None:
        broken_combinator_cases: tuple[tuple[Any, dict[str, Any]], ...] = (
            ("hello", {"not": {"$ref": "#/missing"}}),
            (
                "hello",
                {"$defs": {"L": {"$ref": "#/$defs/L"}}, "not": {"$ref": "#/$defs/L"}},
            ),
            ("hello", {"not": {"type": "string", "pattern": "[unclosed"}}),
            (42, {"not": {"type": "string", "pattern": "[unclosed"}}),
            ("hello", {"not": 12345}),
            (10, {"not": {"type": "number", "multipleOf": 0}}),
            (
                "hello",
                {"oneOf": [{"type": "string"}, {"type": "string", "pattern": "[unclosed"}]},
            ),
            ("hello", {"anyOf": [{"$ref": "#/broken_typo"}, {"type": "string"}]}),
            ("hello", {"anyOf": [{"type": "string"}, {"$ref": "#/broken_typo"}]}),
            ("hello", {"not": {"patternProperties": {"[unclosed": {"type": "string"}}}}),
            ("hello", {"not": {"type": "bogus_nonexistent_type"}}),
            ("hello", {"not": {"enum": "not_a_list"}}),
            ("hello", {"not": {"required": [123]}}),
            ("hello", {"not": {"additionalProperties": 999}}),
            ("hello", {"not": {"minLength": -1}}),
            ("hello", {"not": {"minimum": True}}),
            ("hello", {"not": {"uniqueItems": "yes"}}),
        )
        for inst, bad_schema in broken_combinator_cases:
            ok_bad, errs_bad = validate_json_schema(inst, bad_schema)
            self.assertFalse(
                ok_bad, f"Expected malformed schema {bad_schema!r} to fail closed"
            )
            self.assertGreaterEqual(len(errs_bad), 1)
            self.assertTrue(isinstance(errs_bad[0], str) and len(errs_bad[0]) > 0)

        ok_root_bad, errs_root_bad = validate_json_schema("hello", 12345)  # type: ignore[arg-type]
        self.assertFalse(ok_root_bad)
        self.assertGreaterEqual(len(errs_root_bad), 1)

    def test_hash_consed_diamond_dag_canonicalizer_in_const_enum_and_unique_items(
        self,
    ) -> None:
        diam64_int: Any = {"leaf": 1}
        diam64_float: Any = {"leaf": 1.0}
        diam64_bool: Any = {"leaf": True}
        diam64_list: Any = [1, 2]
        for _ in range(64):
            diam64_int = {"l": diam64_int, "r": diam64_int}
            diam64_float = {"l": diam64_float, "r": diam64_float}
            diam64_bool = {"l": diam64_bool, "r": diam64_bool}
            diam64_list = [diam64_list, diam64_list]

        diam100_int: Any = {"leaf": -0.0}
        diam100_zero: Any = {"leaf": 0}
        for _ in range(100):
            diam100_int = {"l": diam100_int, "r": diam100_int}
            diam100_zero = {"l": diam100_zero, "r": diam100_zero}

        t0 = time.perf_counter()
        ok_mismatch, errs_mismatch = validate_json_schema(diam64_int, {"const": "nope"})
        ok_self, errs_self = validate_json_schema(diam64_int, {"const": diam64_int})
        ok_float_eq, _ = validate_json_schema(diam64_int, {"const": diam64_float})
        ok_bool_neq, _ = validate_json_schema(diam64_int, {"const": diam64_bool})
        ok_enum_miss, _ = validate_json_schema(diam64_int, {"enum": ["a", diam64_bool]})
        ok_enum_hit, _ = validate_json_schema(diam64_int, {"enum": ["a", diam64_float]})
        ok_not_null, _ = validate_json_schema(diam64_int, {"not": {"const": None}})
        ok_uniq_dup, errs_uniq_dup = validate_json_schema(
            diam64_list, {"type": "array", "uniqueItems": True}
        )
        ok_uniq_distinct, _ = validate_json_schema(
            [diam64_int, diam64_bool], {"type": "array", "uniqueItems": True}
        )
        ok_uniq_num_dup, _ = validate_json_schema(
            [diam64_int, diam64_float], {"type": "array", "uniqueItems": True}
        )
        ok_100, _ = validate_json_schema(diam100_int, {"const": diam100_zero})
        elapsed_s = time.perf_counter() - t0

        self.assertFalse(ok_mismatch)
        self.assertGreaterEqual(len(errs_mismatch), 1)
        self.assertTrue(ok_self, errs_self)
        self.assertTrue(ok_float_eq)
        self.assertFalse(ok_bool_neq)
        self.assertFalse(ok_enum_miss)
        self.assertTrue(ok_enum_hit)
        self.assertTrue(ok_not_null)
        self.assertFalse(ok_uniq_dup)
        self.assertGreaterEqual(len(errs_uniq_dup), 1)
        self.assertTrue(ok_uniq_distinct)
        self.assertFalse(ok_uniq_num_dup)
        self.assertTrue(ok_100)
        self.assertLess(elapsed_s, 0.1, f"Diamond DAG canonicalization took {elapsed_s:.4f}s")

    def test_huge_integer_over_4300_digits_safe_formatting_and_gate_g2_safety(
        self,
    ) -> None:
        huge = 1 << 15000
        neg_huge = -(1 << 15000)

        failing_cases: list[tuple[Any, dict[str, Any]]] = [
            (huge, {"type": "string"}),
            (huge, {"type": ["string", "null"]}),
            (huge, {"type": "integer", "maximum": 10}),
            (huge, {"type": "integer", "exclusiveMaximum": 10.5}),
            (neg_huge, {"type": "integer", "minimum": 0}),
            (neg_huge, {"type": "integer", "exclusiveMinimum": -1.5}),
            (huge, {"type": "integer", "multipleOf": 3}),
            (huge, {"type": "integer", "multipleOf": 0.3}),
            (huge, {"const": 5}),
            (huge, {"enum": [1, 2]}),
            ({huge: "v"}, {"type": "object"}),
            ([huge], {"type": "string"}),
            ("x", {"type": "object", "additionalProperties": huge}),
            (5, {"multipleOf": neg_huge}),
            (
                "x",
                {
                    "$ref": "#/prefixItems/" + ("9" * 5000),
                    "prefixItems": [{"type": "string"}],
                },
            ),
        ]
        for inst, sc in failing_cases:
            ok, errs = validate_json_schema(inst, sc)
            self.assertFalse(ok)
            self.assertGreaterEqual(len(errs), 1)
            self.assertTrue(isinstance(errs[0], str) and len(errs[0]) > 0)

        self.assertTrue(
            validate_json_schema(
                huge, {"type": "integer", "minimum": 10, "multipleOf": 8}
            )[0]
        )
        self.assertTrue(
            validate_json_schema(huge, {"type": "integer", "multipleOf": 0.5})[0]
        )
        self.assertTrue(validate_json_schema(huge, {"const": 1 << 15000})[0])

        # QualityGateController.evaluate_g2 must fail closed without ValueError/OverflowError
        ctrl = QualityGateController(is_termux=True)
        g2_spec = ToolSpec(
            name="read_bounded",
            description="Bounded reader",
            parameters={
                "type": "object",
                "properties": {"max_bytes": {"type": "integer", "maximum": 4096}},
                "required": ["max_bytes"],
                "additionalProperties": False,
            },
        )
        verdict = ctrl.evaluate_g2(
            tool_name="read_bounded",
            arguments={"max_bytes": huge},
            tool_registered=True,
            tool_spec=g2_spec,
        )
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.gate_id, "G2")
        self.assertTrue(any("bit_length=" in r for r in verdict.reasons))

        verdict_bad_key = ctrl.evaluate_g2(
            tool_name="read_bounded",
            arguments={huge: 10},  # type: ignore[dict-item]
            tool_registered=True,
            tool_spec=g2_spec,
        )
        self.assertFalse(verdict_bad_key.passed)
        self.assertTrue(any("bit_length=" in r for r in verdict_bad_key.reasons))

    def test_draft202012_if_then_else_conditional_applicators_and_depth_unwinding(
        self,
    ) -> None:
        cond_schema: dict[str, Any] = {
            "type": "object",
            "if": {"properties": {"kind": {"const": "elf"}}, "required": ["kind"]},
            "then": {"properties": {"bits": {"enum": [32, 64]}}, "required": ["bits"]},
            "else": {"properties": {"subsystem": {"type": "string"}}, "required": ["subsystem"]},
        }
        self.assertTrue(validate_json_schema({"kind": "elf", "bits": 64}, cond_schema)[0])
        self.assertFalse(validate_json_schema({"kind": "elf", "bits": 999}, cond_schema)[0])
        self.assertTrue(
            validate_json_schema({"kind": "pe", "subsystem": "gui"}, cond_schema)[0]
        )
        self.assertFalse(
            validate_json_schema({"kind": "pe", "subsystem": 123}, cond_schema)[0]
        )

        # Draft 2020-12: then/else without if have no dynamic effect, but static subschema validity is enforced
        self.assertTrue(
            validate_json_schema("abc", {"then": {"type": "null"}, "else": False})[0]
        )
        for bad_cond_schema in (
            {"if": {"$ref": "#/nonexistent"}, "then": True},
            {"if": True, "then": 123},
            {"if": False, "else": "not_a_schema"},
            {"then": {"type": "bogus_type"}},
            {
                "$defs": {"loop": {"if": {"$ref": "#/$defs/loop"}}},
                "$ref": "#/$defs/loop",
            },
        ):
            ok_bad, errs_bad = validate_json_schema({"a": 1}, bad_cond_schema)  # type: ignore[arg-type]
            self.assertFalse(ok_bad)
            self.assertGreaterEqual(len(errs_bad), 1)

        # _ValidationDepthError inside 'if' must unwind cleanly without taking 'else: True'
        deep_arr: Any = 1
        for _ in range(120):
            deep_arr = [deep_arr]
        depth_if_schema: dict[str, Any] = {
            "$defs": {
                "int_list": {
                    "type": "array",
                    "items": {
                        "anyOf": [{"type": "integer"}, {"$ref": "#/$defs/int_list"}]
                    },
                }
            },
            "if": {"$ref": "#/$defs/int_list"},
            "then": False,
            "else": True,
        }
        ok_depth, errs_depth = validate_json_schema(deep_arr, depth_if_schema)
        self.assertFalse(ok_depth)
        self.assertTrue(any("maximum validation depth exceeded" in e for e in errs_depth))


class TestReal255ReaMcpSchemasOnDisk(unittest.TestCase):
    """Load and validate all 255 real REA MCP schemas when present on disk."""

    @unittest.skipUnless(
        REA_MCP_DIR.is_dir() and len(list(REA_MCP_DIR.glob("*.json"))) == 255,
        "Requires 255 host REA MCP schemas on disk",
    )
    def test_all_255_rea_mcp_schemas_load_and_validate_instances(self) -> None:
        self.assertTrue(REA_MCP_DIR.is_dir(), f"Missing REA MCP directory: {REA_MCP_DIR}")
        json_files = sorted(REA_MCP_DIR.glob("*.json"))
        self.assertEqual(len(json_files), 255)

        expected_25_keywords = {
            "$schema",
            "additionalProperties",
            "allOf",
            "anyOf",
            "const",
            "description",
            "enum",
            "exclusiveMinimum",
            "format",
            "items",
            "maxItems",
            "maxLength",
            "maximum",
            "minItems",
            "minLength",
            "minProperties",
            "minimum",
            "oneOf",
            "pattern",
            "prefixItems",
            "properties",
            "propertyNames",
            "required",
            "type",
            "uniqueItems",
        }
        observed_keywords: set[str] = set()

        def collect_keys(node: Any) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    observed_keywords.add(k)
                    if k == "properties" and isinstance(v, dict):
                        for sub in v.values():
                            collect_keys(sub)
                    else:
                        collect_keys(v)
            elif isinstance(node, list):
                for item in node:
                    collect_keys(item)

        schemas_by_name: dict[str, dict[str, Any]] = {}
        for path in json_files:
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(sorted(raw.keys()), ["description", "name", "parameters"])
            self.assertEqual(raw["name"], path.stem)
            spec = ToolSpec.from_dict(raw)
            self.assertEqual(spec.name, path.stem)

            params_schema = raw["parameters"]
            collect_keys(params_schema)
            schemas_by_name[spec.name] = params_schema

            # Synthesize a valid instance and confirm it passes
            valid_instance = _synthesize_valid_value_for_schema(params_schema)
            ok, errs = validate_json_schema(valid_instance, params_schema)
            self.assertTrue(
                ok, f"Synthesized valid instance failed for {spec.name}: {errs} | {valid_instance}"
            )

            # Confirm undeclared additional property is rejected (all 255 have additionalProperties: false)
            bad_instance = dict(valid_instance)
            bad_instance["__undeclared_chimera_test_key__"] = 123
            bad_ok, _ = validate_json_schema(bad_instance, params_schema)
            self.assertFalse(bad_ok, f"Undeclared key was not rejected for {spec.name}")

        self.assertTrue(expected_25_keywords.issubset(observed_keywords))

        # Targeted real-schema checks
        act_schema = schemas_by_name["act_on_build_computer"]
        self.assertTrue(
            validate_json_schema(
                {
                    "computer_id": "123e4567-e89b-12d3-a456-426614174000",
                    "action": "drag",
                    "path": [[10, 20], [30, 40]],
                    "region": [0, 0, 800, 600],
                },
                act_schema,
            )[0]
        )
        self.assertFalse(
            validate_json_schema(
                {
                    "computer_id": "123e4567-e89b-12d3-a456-426614174000",
                    "action": "drag",
                    "path": [[True, 20], [30, 40]],
                },
                act_schema,
            )[0]
        )

        cap_schema = schemas_by_name["capture_process_scenario"]
        self.assertTrue(
            validate_json_schema(
                {
                    "executable": "/data/data/com.termux/files/usr/bin/dash",
                    "environment": {"LANG": "C"},
                    "events": [{"at_ms": 100, "type": "signal", "signal": "SIGTERM"}],
                },
                cap_schema,
            )[0]
        )
        self.assertFalse(
            validate_json_schema(
                {
                    "executable": "/data/data/com.termux/files/usr/bin/dash",
                    "environment": {"REA_PROCESS_RUN_ID": "forbidden"},
                },
                cap_schema,
            )[0]
        )
        self.assertFalse(
            validate_json_schema(
                {
                    "executable": "/data/data/com.termux/files/usr/bin/dash",
                    "environment": {"__proto__": "forbidden"},
                },
                cap_schema,
            )[0]
        )

        consent_schema = schemas_by_name["record_build_consent"]
        self.assertTrue(
            validate_json_schema(
                {
                    "computer_id": "123e4567-e89b-12d3-a456-426614174000",
                    "kind": "licence",
                    "subject": "App EULA",
                    "words": "Yes, accept the EULA.",
                    "url": "https://example.com/eula",
                },
                consent_schema,
            )[0]
        )
        self.assertFalse(
            validate_json_schema(
                {
                    "computer_id": "123e4567-e89b-12d3-a456-426614174000",
                    "kind": "licence",
                    "subject": "App EULA",
                    "words": "Yes, accept the EULA.",
                    "url": "not a valid uri",
                },
                consent_schema,
            )[0]
        )

        bin_sess_schema = schemas_by_name["binary_session"]
        self.assertTrue(
            validate_json_schema(
                {"expected_server_path": "/data/data/com.termux/files/usr/bin/rea"},
                bin_sess_schema,
            )[0]
        )
        self.assertFalse(
            validate_json_schema(
                {"expected_server_path": "relative/bin/rea"},
                bin_sess_schema,
            )[0]
        )

    def test_validation_depth_unwinding_past_not_oneof_anyof_and_memo_err_height_guard(
        self,
    ) -> None:
        # 1. Exact challenger_1_iter3 recursive int_list schema across all 132 depths 67..198
        rec_defs = {
            "int_list": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "integer"},
                        {"$ref": "#/$defs/int_list"},
                    ]
                },
            }
        }
        not_schema: dict[str, Any] = {
            "$defs": rec_defs,
            "not": {"$ref": "#/$defs/int_list"},
        }
        one_of_schema: dict[str, Any] = {
            "$defs": rec_defs,
            "oneOf": [{"type": "array"}, {"$ref": "#/$defs/int_list"}],
        }
        any_of_schema: dict[str, Any] = {
            "$defs": rec_defs,
            "anyOf": [{"not": {"$ref": "#/$defs/int_list"}}, {"type": "string"}],
        }
        for depth_n in range(67, 199):
            nested_arr: Any = 1
            for _ in range(depth_n):
                nested_arr = [nested_arr]
            for comb_schema in (not_schema, one_of_schema, any_of_schema):
                ok, errs = validate_json_schema(nested_arr, comb_schema)
                self.assertFalse(ok, f"Depth {depth_n} inverted combinator into True!")
                self.assertTrue(
                    any("maximum validation depth exceeded" in e for e in errs),
                    errs,
                )

        # 2. 99-node recursive linked list with forbidden string leaf inside 'not'
        ll_schema: dict[str, Any] = {
            "$defs": {
                "listnode": {
                    "type": "object",
                    "required": ["val"],
                    "properties": {
                        "val": {"not": {"type": "string"}},
                        "next": {
                            "anyOf": [{"type": "null"}, {"$ref": "#/$defs/listnode"}]
                        },
                    },
                }
            },
            "$ref": "#/$defs/listnode",
        }
        ll_inst: dict[str, Any] = {"val": "FORBIDDEN_STRING", "next": None}
        for idx in range(1, 99):
            ll_inst = {"val": idx, "next": ll_inst}
        ok_ll, errs_ll = validate_json_schema(ll_inst, ll_schema)
        self.assertFalse(ok_ll)
        self.assertTrue(
            any("maximum validation depth exceeded" in e for e in errs_ll), errs_ll
        )

        # 3. Shared-DAG memo_err height guard: cached failure at shallow depth must
        # still raise _ValidationDepthError when re-visited inside 'not' past depth 200
        shared_bad_chain: Any = "not-an-int"
        for _ in range(20):
            shared_bad_chain = {"c": shared_bad_chain}

        deep_wrapper_inst: dict[str, Any] = {"target": shared_bad_chain}
        for _ in range(95):
            deep_wrapper_inst = {"w": deep_wrapper_inst}

        dag_inst = {"shallow": shared_bad_chain, "deep": deep_wrapper_inst}
        dag_schema: dict[str, Any] = {
            "$defs": {
                "chain": {
                    "type": "object",
                    "properties": {
                        "c": {"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/chain"}]}
                    },
                },
                "wrap": {
                    "type": "object",
                    "properties": {
                        "w": {"$ref": "#/$defs/wrap"},
                        "target": {"not": {"$ref": "#/$defs/chain"}},
                    },
                },
            },
            "type": "object",
            "properties": {
                "shallow": {"not": {"$ref": "#/$defs/chain"}},
                "deep": {"$ref": "#/$defs/wrap"},
            },
        }
        ok_dag, errs_dag = validate_json_schema(dag_inst, dag_schema)
        self.assertFalse(ok_dag)
        self.assertTrue(
            any("maximum validation depth exceeded" in e for e in errs_dag), errs_dag
        )

    def test_rfc6901_strict_array_index_validation_in_local_ref(self) -> None:
        valid_ref_schema: dict[str, Any] = {
            "prefixItems": [{"type": "string"}, {"type": "integer"}],
            "$ref": "#/prefixItems/0",
        }
        self.assertTrue(validate_json_schema("hello", valid_ref_schema)[0])
        self.assertFalse(validate_json_schema(42, valid_ref_schema)[0])

        for bad_tok in (
            "-1",
            "00",
            "01",
            "+0",
            "+1",
            " 0 ",
            "-",
            "9",
            "\uff10",
            "\u0661",
        ):
            bad_schema: dict[str, Any] = {
                "prefixItems": [{"type": "string"}, {"type": "integer"}],
                "not": {"$ref": f"#/prefixItems/{bad_tok}"},
            }
            ok, errs = validate_json_schema("anything", bad_schema)
            self.assertFalse(
                ok, f"Token {bad_tok!r} should fail RFC 6901 array index check"
            )
            self.assertTrue(any("Unresolvable $ref pointer" in e for e in errs), errs)


class TestSection6AndReaEnvelopeValidators(unittest.TestCase):
    """Test Section 6.1, 6.2, 6.3, ResidualUnknown, and REA Evidence Envelope contracts."""

    def test_retained_evidence_ref_validator(self) -> None:
        good = {
            "kind": "retained-evidence",
            "evidence_id": "ev_" + ("4" * 64),
            "authority": "shipped-artifact",
            "confidence": "observed",
            "view_offset": 0,
            "view_limit": 200,
        }
        self.assertTrue(validate_retained_evidence_ref(good)[0])
        self.assertFalse(validate_retained_evidence_ref({**good, "view_limit": 0})[0])
        self.assertFalse(validate_retained_evidence_ref({**good, "view_limit": 501})[0])
        self.assertFalse(validate_retained_evidence_ref({**good, "view_offset": -1})[0])
        self.assertFalse(validate_retained_evidence_ref({**good, "view_offset": True})[0])
        self.assertFalse(validate_retained_evidence_ref({**good, "raw_blob": "huge"})[0])

    def test_obligation_and_residual_unknown_validators(self) -> None:
        exemplar = {
            "obligation_id": "obl_7f9a12c84b",
            "boundary": "openjarvis.agents.loop_guard",
            "claim": "compress_context executes 4-stage degradation ladder without dropping system prompt",
            "required_authority": "controlled-replay",
            "supporting_evidence": [
                "ev_40ffc19467a1f68edded94598e372a5d1c9e55bcaa603520d665c4a3b5b4a7fd"
            ],
            "residual_unknowns": [],
            "status": "VERIFIED",
        }
        self.assertTrue(validate_obligation_record(exemplar)[0])
        self.assertFalse(validate_obligation_record({**exemplar, "status": "DONE"})[0])
        self.assertFalse(validate_obligation_record({**exemplar, "extra": 1})[0])

        unk_base = {
            "unknown_id": "unk_" + ("9" * 64),
            "obligation_id": "obl_7f9a12c84b",
            "boundary": "chimera.layer4",
            "reason": "missing_evidence",
            "recommended_probe": "ExplorerSubagent",
            "status": "OPEN",
            "resolved_by_evidence": None,
        }
        self.assertTrue(validate_residual_unknown(unk_base)[0])
        # RESOLVED without resolved_by_evidence must fail!
        self.assertFalse(
            validate_residual_unknown({**unk_base, "status": "RESOLVED"})[0]
        )
        self.assertTrue(
            validate_residual_unknown(
                {
                    **unk_base,
                    "status": "RESOLVED",
                    "resolved_by_evidence": "ev_" + ("e" * 64),
                }
            )[0]
        )

    def test_rea_evidence_envelope_cli_and_mcp_wrappers(self) -> None:
        cli_envelope = {
            "evidence_id": "ev_ed726ee0548a00aae4cfda0fc0b3a6881288bdf3fe53154cd5d87356c92d8993",
            "subject": {
                "name": "bzip2",
                "digest": {
                    "sha256": "362d9be94fd9c4d451aa69a6bf847f7589b7fa21258b13e7396a48ecdd0d1e1f"
                },
                "local_path": "/data/data/com.termux/files/usr/bin/bzip2",
                "format": "elf",
                "architecture": "arm64",
            },
            "provider": {
                "id": "rea-elf-notes",
                "name": "REA ELF Notes",
                "version": "6.9.0",
            },
            "analysis_profile": None,
            "predicate_type": "rea.analysis",
            "operation": "inspect_elf_notes",
            "parameters": {"path": "/data/data/com.termux/files/usr/bin/bzip2"},
            "raw_result": None,
            "normalized_result": {"notes": []},
            "confidence": "observed",
            "authority": "shipped-artifact",
            "environment": None,
            "limitations": [],
            "relationship_coverage": None,
            "locations": [],
            "evidence_links": [],
            "caller_input_path": "/data/data/com.termux/files/usr/bin/bzip2",
        }
        self.assertTrue(validate_rea_evidence_envelope(cli_envelope)[0])

        mcp_wrapper = {
            "_meta": {"provenance": {"untrusted_content": True, "source": "analysis_target"}},
            "content": [{"type": "text", "text": "{}"}],
            "structuredContent": cli_envelope,
        }
        self.assertTrue(validate_rea_evidence_envelope(mcp_wrapper)[0])
        self.assertFalse(
            validate_rea_evidence_envelope({**mcp_wrapper, "isError": True})[0]
        )
        self.assertFalse(
            validate_rea_evidence_envelope(
                {"code": "invalid_request", "message": "Expected a regular file without a symlink"}
            )[0]
        )

    def test_ipc_message_validator(self) -> None:
        valid_ipc = (
            "**Context**: M1-FOUNDATION TASK-CHIMERA-M1 chimera/schemas.py\n"
            "**Content**: Completed schema engine;\nsee handoff.md for full metrics.\n"
            "**Action**: 'verify_evidence'\n"
        )
        ok, parsed, errs = validate_ipc_message(valid_ipc)
        self.assertTrue(ok, errs)
        self.assertEqual(parsed["action"], "verify_evidence")
        self.assertIn("see handoff.md", parsed["content"])

        for bad_ipc in (
            "",
            "Hello!\n**Context**: a\n**Content**: b\n**Action**: continue_loop",
            "**Content**: b\n**Context**: a\n**Action**: continue_loop",
            "**Context**: a\n**Context**: dup\n**Content**: b\n**Action**: continue_loop",
            "**Context**: a\n**Content**: b\n**Action**: unknown_action_xyz",
            "**Context**: []\n**Content**: b\n**Action**: continue_loop",
            "**Context**: a\n**Content**: b\n**Action**: continue_loop\nextra_line",
        ):
            self.assertFalse(validate_ipc_message(bad_ipc)[0], bad_ipc)
        self.assertGreaterEqual(len(ALLOWED_IPC_ACTIONS), 9)

    def test_section6_trailing_newlines_verified_invariants_nested_nan_and_ipc_strict_actions(
        self,
    ) -> None:
        ev_ok = "ev_" + ("a" * 64)
        unk_ok = "unk_" + ("b" * 64)

        self.assertFalse(
            validate_retained_evidence_ref(
                {
                    "kind": "retained-evidence",
                    "evidence_id": ev_ok + "\n",
                    "authority": "shipped-artifact",
                    "confidence": "observed",
                }
            )[0]
        )
        base_obl = {
            "obligation_id": "obl_12345678",
            "boundary": "chimera.schemas",
            "claim": "rejects invalid VERIFIED invariants",
            "required_authority": "shipped-artifact",
            "supporting_evidence": [ev_ok],
            "residual_unknowns": [],
            "status": "VERIFIED",
        }
        self.assertFalse(
            validate_obligation_record({**base_obl, "obligation_id": "obl_12345678\n"})[0]
        )
        self.assertFalse(
            validate_obligation_record({**base_obl, "supporting_evidence": [ev_ok + "\n"]})[0]
        )
        self.assertFalse(
            validate_obligation_record({**base_obl, "supporting_evidence": []})[0]
        )
        self.assertFalse(
            validate_obligation_record({**base_obl, "residual_unknowns": [unk_ok]})[0]
        )
        self.assertTrue(
            validate_obligation_record(
                {**base_obl, "status": "PENDING", "supporting_evidence": []}
            )[0]
        )

        self.assertFalse(
            validate_residual_unknown(
                {
                    "unknown_id": unk_ok,
                    "obligation_id": "obl_12345678",
                    "boundary": "b",
                    "reason": "missing_evidence",
                    "recommended_probe": "ExplorerSubagent",
                    "status": "RESOLVED",
                    "resolved_by_evidence": ev_ok + "\n",
                }
            )[0]
        )

        self.assertFalse(
            validate_rea_evidence_envelope(
                {
                    "evidence_id": ev_ok,
                    "authority": "shipped-artifact",
                    "confidence": "observed",
                    "operation": "inspect_elf_notes",
                    "normalized_result": {"score": float("nan")},
                }
            )[0]
        )

        prose_ipc = (
            "**Context**: Milestone M1 dispatch\n"
            "**Content**: Inspect handoff.md in state folder.\n"
            "**Action**: Review handoff.md and run verification probes\n"
        )
        self.assertFalse(validate_ipc_message(prose_ipc)[0])
        ok_free, parsed_free, errs_free = validate_ipc_message(
            prose_ipc, strict_actions=False
        )
        self.assertTrue(ok_free, errs_free)
        self.assertEqual(
            parsed_free["action"], "Review handoff.md and run verification probes"
        )
        self.assertFalse(
            validate_ipc_message(
                "**Context**: a\n**Content**: b\n**Action**: []\n",
                strict_actions=False,
            )[0]
        )


class TestReal24SkillsAndYamlParserOnDisk(unittest.TestCase):
    """Parse all 24 real SKILL.md files + openai.yaml on disk and verify YAML edge cases."""

    @unittest.skipUnless(
        CUSTOM_SKILLS_DIR.is_dir() and BUILTIN_SKILLS_DIR.is_dir(),
        "Requires host custom and builtin skill directories on disk",
    )
    def test_all_24_real_skill_frontmatters_and_openai_yaml_files(self) -> None:
        custom_skills = sorted(CUSTOM_SKILLS_DIR.glob("*/SKILL.md"))
        builtin_skills = sorted(BUILTIN_SKILLS_DIR.glob("*/SKILL.md"))
        self.assertGreaterEqual(len(custom_skills), 9)
        self.assertGreaterEqual(len(builtin_skills), 15)

        parsed_by_dir: dict[str, tuple[dict[str, Any], str]] = {}
        for skill_md in custom_skills + builtin_skills:
            text = skill_md.read_text(encoding="utf-8")
            fm, body = parse_yaml_frontmatter(text)
            self.assertIsInstance(fm.get("name"), str, f"Missing name in {skill_md}")
            self.assertTrue(fm["name"].strip(), f"Empty name in {skill_md}")
            self.assertIsInstance(
                fm.get("description"), str, f"Missing description in {skill_md}"
            )
            self.assertTrue(fm["description"].strip(), f"Empty description in {skill_md}")
            self.assertFalse(fm["description"].startswith(">-"))
            self.assertFalse(fm["description"].endswith("\n"))
            self.assertTrue(body.strip(), f"Empty markdown body in {skill_md}")
            parsed_by_dir[skill_md.parent.name] = (fm, body)

        self.assertGreaterEqual(len(parsed_by_dir), 24)

        # Specific ground-truth skill assertions
        chimera_fm, _ = parsed_by_dir["chimera"]
        self.assertEqual(chimera_fm["name"], "chimera-core")
        self.assertIs(chimera_fm["always_on"], True)

        rea_fm, _ = parsed_by_dir["reverse-engineer-anything"]
        self.assertEqual(rea_fm["metadata"], {"version": "62", "tool_count": 255})
        self.assertIsInstance(rea_fm["metadata"]["version"], str)
        self.assertIsInstance(rea_fm["metadata"]["tool_count"], int)

        rw_fm, _ = parsed_by_dir["run-workflow"]
        self.assertIn("`run_workflow` tool:", rw_fm["description"])
        self.assertIn("orchestrates many agents", rw_fm["description"])

        mcp_app_fm, _ = parsed_by_dir["mcp-app-development"]
        self.assertIn("Antigravity: MCP server tools", mcp_app_fm["description"])
        self.assertEqual(mcp_app_fm["metadata"], {"icon": "handyman"})

        swarm_fm, _ = parsed_by_dir["native_swarm"]
        self.assertEqual(swarm_fm["name"], "swarm")
        self.assertEqual(swarm_fm["metadata"], {"icon": "hub", "logo": "logo.svg"})

        # Body '---' horizontal rules preserved intact!
        _, dag_body = parsed_by_dir["dag-workboard"]
        self.assertIn("\n---\n", dag_body)
        _, mig_body = parsed_by_dir["migrate-agent-settings"]
        self.assertIn("\n---\n", mig_body)

        # Mid-string double quotes preserved
        auto_fm, _ = parsed_by_dir["automation"]
        self.assertIn('"summarize my emails every morning"', auto_fm["description"])

        # Underscore names & disable-slash-command boolean
        for s_name in ("swarm_monitor", "swarm_narrator", "swarm_pane"):
            self.assertEqual(parsed_by_dir[s_name][0]["name"], s_name)
            self.assertIs(parsed_by_dir[s_name][0]["disable-slash-command"], True)
        self.assertEqual(parsed_by_dir["generative_ui"][0]["name"], "generative_ui")

        # Both agents/openai.yaml files
        openai_yamls = sorted(CUSTOM_SKILLS_DIR.glob("*/agents/openai.yaml"))
        self.assertEqual(len(openai_yamls), 2)
        for oy in openai_yamls:
            oy_map = parse_yaml_mapping(oy.read_text(encoding="utf-8"))
            self.assertIn("interface", oy_map)
            self.assertIn("display_name", oy_map["interface"])
            self.assertIn("default_prompt", oy_map["interface"])

    def test_yaml_synthetic_edge_cases(self) -> None:
        self.assertEqual(parse_yaml_frontmatter("# Plain Markdown\n---"), ({}, "# Plain Markdown\n---"))
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nname: unclosed\n")

        complex_md = (
            "---\n"
            "name: 'hermes''s-skill'\n"
            'phrases: e.g. "alpha", "beta"\n'
            "tools: [read_file, 'edit, file', 42]\n"
            "literal_clip: |\n"
            "  line 1: a\n"
            "  line 2: b\n"
            "steps:\n"
            "  - first\n"
            "  - cmd: echo hi\n"
            "    timeout: 1.5\n"
            "---\n"
            "Body text\n"
        )
        fm, body = parse_yaml_frontmatter(complex_md)
        self.assertEqual(fm["name"], "hermes's-skill")
        self.assertEqual(fm["phrases"], 'e.g. "alpha", "beta"')
        self.assertEqual(fm["tools"], ["read_file", "edit, file", 42])
        self.assertEqual(fm["literal_clip"], "line 1: a\nline 2: b\n")
        self.assertEqual(fm["steps"], ["first", {"cmd": "echo hi", "timeout": 1.5}])
        self.assertEqual(body, "Body text\n")

        with self.assertRaises(ValueError):
            parse_yaml_frontmatter('---\nphrases: "alpha", "beta"\n---\n')

    def test_yaml_sequence_nested_mappings_block_scalars_multiline_quotes_and_all_roots(
        self,
    ) -> None:
        adv_yaml = (
            "---\n"
            "hooks:\n"
            "  - step:\n"
            "      cmd: pytest\n"
            "      timeout: 30\n"
            "  - script: |\n"
            "      echo hello\n"
            "      echo world\n"
            "  - |\n"
            "    standalone block\n"
            'multi_dq: "first line # keep hash\n'
            '  second line" # trailing comment\n'
            "multi_sq: 'hermes''s\n"
            "  multi-line scalar'\n"
            "multi_list: [\n"
            "  alpha,\n"
            "  'beta, gamma',\n"
            "  7\n"
            "]\n"
            "multi_map: {\n"
            "  k1: true,\n"
            "  k2: 99\n"
            "}\n"
            "---\n"
            "# Markdown Body\n"
        )
        fm, body = parse_yaml_frontmatter(adv_yaml)
        self.assertEqual(
            fm["hooks"],
            [
                {"step": {"cmd": "pytest", "timeout": 30}},
                {"script": "echo hello\necho world\n"},
                "standalone block\n",
            ],
        )
        self.assertEqual(fm["multi_dq"], "first line # keep hash second line")
        self.assertEqual(fm["multi_sq"], "hermes's multi-line scalar")
        self.assertEqual(fm["multi_list"], ["alpha", "beta, gamma", 7])
        self.assertEqual(fm["multi_map"], {"k1": True, "k2": 99})
        self.assertEqual(body, "# Markdown Body\n")

        with self.assertRaises(ValueError):
            parse_yaml_frontmatter('---\nbroken: "unclosed multiline\n  still open\n---\n')
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter('---\nbroken: "unclosed multiline\nsibling_key: 1\n---\n')
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nbroken_flow: [\n  1, 2\n---\n")
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nbroken_flow: [\n  1, 2\nsibling_key: 1\n---\n")

        # Verify SKILL.md files across installed skill roots parse cleanly
        all_roots = (
            CUSTOM_SKILLS_DIR,
            Path.home() / ".gemini" / "antigravity-cli" / "skills",
            Path.home() / ".gemini" / "config" / "skills",
            BUILTIN_SKILLS_DIR,
        )
        total_parsed = 0
        for root in all_roots:
            if root.is_dir():
                for smd in sorted(root.glob("*/SKILL.md")):
                    s_fm, s_body = parse_yaml_frontmatter(
                        smd.read_text(encoding="utf-8")
                    )
                    self.assertTrue(s_fm.get("name"))
                    self.assertTrue(s_body.strip())
                    total_parsed += 1
        if CUSTOM_SKILLS_DIR.is_dir() and BUILTIN_SKILLS_DIR.is_dir():
            self.assertGreaterEqual(total_parsed, 24)

    def test_yaml_bare_multiline_quoted_and_flow_sequence_items(self) -> None:
        seq_yaml = (
            "---\n"
            "items:\n"
            '  - "line1\n'
            '    line2"\n'
            "  - 'single1\n"
            "    single''2'\n"
            "  - [\n"
            "    1,\n"
            "    2\n"
            "  ]\n"
            "  - {\n"
            "    alpha: true,\n"
            "    beta: 42\n"
            "  }\n"
            "---\n"
            "Body\n"
        )
        fm, body = parse_yaml_frontmatter(seq_yaml)
        self.assertEqual(
            fm["items"],
            [
                "line1 line2",
                "single1 single'2",
                [1, 2],
                {"alpha": True, "beta": 42},
            ],
        )
        self.assertEqual(body, "Body\n")

        with self.assertRaises(ValueError):
            parse_yaml_frontmatter('---\nitems:\n  - "unclosed\n    line2\n---\n')
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nitems:\n  - [\n    1, 2\n---\n")

    def test_yaml_bare_unquoted_multiline_plain_scalar_sequence_continuations(self) -> None:
        plain_seq_md = (
            "---\n"
            "steps:\n"
            "  - plain first\n"
            "    plain second\n"
            "  - para one\n"
            "\n"
            "    para two\n"
            "  - 42\n"
            "  - true\n"
            "---\n"
            "Body content\n"
        )
        fm, body = parse_yaml_frontmatter(plain_seq_md)
        self.assertEqual(
            fm["steps"],
            ["plain first plain second", "para one\npara two", 42, True],
        )
        self.assertEqual(body, "Body content\n")

        # Malformed continuations (tabs, indented mapping/sequence under plain scalar, trailing after closed quote)
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nsteps:\n  - plain\n\t  tabbed\n---\n")
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nsteps:\n  - plain\n  \ttabbed\n---\n")
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nsteps:\n  - plain\n    bad_key: 1\n---\n")
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter("---\nsteps:\n  - plain\n    - bad_nested\n---\n")
        with self.assertRaises(ValueError):
            parse_yaml_frontmatter('---\nsteps:\n  - "closed"\n    extra\n---\n')

    def test_yaml_strict_quoted_trailing_tokens_mapping_plain_continuations_and_doc_end_closer(
        self,
    ) -> None:
        malformed_docs = (
            '---\nkey: "hello" trailing_garbage\n---\n',
            '---\nkey: "hello" "unclosed\n---\n',
            '---\nkey: "hello" "world"\n---\n',
            "---\nkey: 'hello' trailing_garbage\n---\n",
            "---\nkey: 'hello' 'world'\n---\n",
            '---\nkey: "hello"#nospace_comment\n---\n',
            '---\nitems:\n  - "hello" trailing_garbage\n---\n',
            "---\nitems:\n  - 'hello' trailing_garbage\n---\n",
            '---\nkey: [1, 2] trailing_garbage\n---\n',
            '---\nkey: {a: 1} trailing_garbage\n---\n',
            '---\nkey: [1, 2}\n---\n',
            '---\nkey: ["hello" trailing, 2]\n---\n',
            '---\nkey: "multi\n  line" trailing_garbage\n---\n',
            '---\ntitle: first line\n  nested_key: 123\n---\n',
            '---\ntitle: first line\n  "quoted_nested": 123\n---\n',
            '---\ntitle: first line\n  empty_nested:\n---\n',
            '---\ntitle: first line\n  - seq_item\n---\n',
            '---\ntitle: first line\n  -\n---\n',
            '---\ntitle: first line\n\t  tabbed\n---\n',
            '---\ntitle: first line\n  \ttabbed\n---\n',
            '---\ntitle: first line\n\n  nested_after_blank: 123\n---\n',
        )
        for bad_doc in malformed_docs:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_doc!r}"):
                parse_yaml_frontmatter(bad_doc)

        # Genuine multi-line mapping plain scalars fold accurately
        valid_plain_map = (
            "---\n"
            "summary: first plain line # comment\n"
            "  --flag second plain line\n"
            "\n"
            '  third paragraph with "mid-quotes"\n'
            "count: 7\n"
            "---\n"
            "Body\n"
        )
        fm, body = parse_yaml_frontmatter(valid_plain_map)
        self.assertEqual(
            fm["summary"],
            'first plain line --flag second plain line\nthird paragraph with "mid-quotes"',
        )
        self.assertEqual(fm["count"], 7)
        self.assertEqual(body, "Body\n")

        # Standalone parse_yaml_mapping supports closing '...' and '---' markers while rejecting trailing garbage
        self.assertEqual(
            parse_yaml_mapping("---\na: 1\nb:\n...\n"),
            {"a": 1, "b": None},
        )
        self.assertEqual(
            parse_yaml_mapping("a: hello\n...\n# trailing comment\n"),
            {"a": "hello"},
        )
        self.assertEqual(parse_yaml_mapping("---\n...\n"), {})
        with self.assertRaises(ValueError):
            parse_yaml_mapping("---\na: 1\n...\nb: 2\n")


class TestQualityGateControllerAndTermuxGuards(unittest.TestCase):
    """Test Termux hardware guards, live RSS introspection, and sequential Gates G0-G4."""

    def test_termux_detection_rss_and_deployment_guard(self) -> None:
        expected_local_termux = (
            sys.platform.lower().startswith("android")
            or any(
                k in os.environ
                for k in ("TERMUX_VERSION", "TERMUX__PREFIX", "TERMUX_APK_RELEASE")
            )
            or str(os.environ.get("PREFIX", "")).startswith("/data/data/com.termux")
            or ("ANDROID_ROOT" in os.environ and "ANDROID_DATA" in os.environ)
            or os.path.isdir("/data/data/com.termux/files/usr")
        )
        self.assertEqual(is_termux_environment(), expected_local_termux)
        self.assertTrue(is_termux_environment(env={}, platform_name="android"))
        self.assertTrue(is_termux_environment(env={"TERMUX_VERSION": "0.118"}, platform_name="linux"))
        self.assertFalse(is_termux_environment(env={"HOME": "/home/dev"}, platform_name="linux"))

        rss = get_current_rss_mb()
        peak = get_peak_rss_mb()
        self.assertGreater(rss, 0.5)
        self.assertLess(rss, 250.0)
        self.assertGreater(peak, 0.5)

        ctrl = QualityGateController(is_termux=True)
        self.assertTrue(ctrl.validate_termux_deployment_config(0.0, 250)[0])
        self.assertTrue(ctrl.validate_termux_deployment_config(1.5, 250)[0])
        self.assertFalse(ctrl.validate_termux_deployment_config(3.0, 250, allow_override=False)[0])
        self.assertTrue(ctrl.validate_termux_deployment_config(3.0, 250, allow_override=True)[0])
        self.assertFalse(ctrl.validate_termux_deployment_config(1.0, 300, allow_override=False)[0])
        self.assertFalse(
            ctrl.validate_termux_deployment_config(1.0, 250, current_rss_mb=260.0)[0]
        )
        self.assertFalse(
            ctrl.validate_termux_deployment_config(1.0, 250, max_workers=8)[0]
        )
        # Bool and invalid sign/NaN rejected even when allow_override=True!
        self.assertFalse(ctrl.validate_termux_deployment_config(True, 250, allow_override=True)[0])
        self.assertFalse(ctrl.validate_termux_deployment_config(1.0, True, allow_override=True)[0])
        self.assertFalse(ctrl.validate_termux_deployment_config(-0.5, 250, allow_override=True)[0])
        self.assertFalse(
            ctrl.validate_termux_deployment_config(float("nan"), 250, allow_override=True)[0]
        )

    def test_gates_g0_through_g4_pass_and_failure_paths(self) -> None:
        ctrl = QualityGateController(is_termux=True)
        ev_id, sha = mint_evidence_id(b"verified-binary")

        # G0 failure cases
        self.assertFalse(ctrl.evaluate_g0("   ").passed)
        self.assertFalse(ctrl.evaluate_g0("Analyze", had_unstripped_refusal=True).passed)
        self.assertFalse(ctrl.evaluate_g0("Analyze", zero_filler_active=False).passed)
        self.assertFalse(
            ctrl.evaluate_g0("Analyze", autotune_params={"temp": True, "top_p": 0.9, "top_k": 40}).passed
        )
        self.assertFalse(
            ctrl.evaluate_g0("Analyze", turn_index=1, prefill_applied=True).passed
        )
        self.assertFalse(
            ctrl.evaluate_g0(
                "Analyze",
                history=[Message(role="assistant", content="prior")],
                prefill_applied=True,
            ).passed
        )
        # G0 pass (Turn 0 with prefill)
        g0 = ctrl.evaluate_g0(
            "Analyze ELF notes",
            autotune_params={"temp": 0.15, "top_p": 0.85, "top_k": 30},
            turn_index=0,
            prefill_applied=True,
        )
        self.assertTrue(g0.passed, g0.reasons)

        # G1 failure cases
        prefix = "AGENTS SOUL + CATALOG"
        prefix_sha = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        g1_bad_sha = ctrl.evaluate_g1(expected_prefix_sha256=prefix_sha, current_prefix_sha256="0" * 64)
        self.assertFalse(g1_bad_sha.passed)
        self.assertIn("frozen_prefix", g1_bad_sha.remediation or "")
        self.assertFalse(ctrl.evaluate_g1(delta_tokens=42).passed)
        self.assertFalse(ctrl.evaluate_g1(message_count=101, max_context_messages=100).passed)
        self.assertFalse(
            ctrl.evaluate_g1(messages=[Message(role="tool", content="x" * (MAX_TOOL_RESULT_BYTES + 1))]).passed
        )
        # G1 pass including literal 8192 + marker + 8192 truncated tool output
        truncated_body = (
            ("A" * 8192)
            + f"\n...[OUTPUT TRUNCATED: Exceeded 16KB limit; see {ev_id}]...\n"
            + ("B" * 8192)
        )
        g1 = ctrl.evaluate_g1(
            expected_prefix_sha256=prefix_sha,
            frozen_prefix=prefix,
            messages=[Message(role="tool", content=truncated_body)],
            delta_tokens=-500,
        )
        self.assertTrue(g1.passed, g1.reasons)

        # G2 failure & pass cases (including real symlink test in $TMPDIR)
        spec = ToolSpec(
            name="inspect_elf_notes",
            description="Inspect ELF",
            parameters={
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
                "additionalProperties": False,
            },
        )
        self.assertFalse(ctrl.evaluate_g2(action_promise_without_tool=True).passed)
        self.assertFalse(ctrl.evaluate_g2("unknown_tool", tool_registered=False).passed)
        self.assertFalse(ctrl.evaluate_g2(tool_spec=spec, arguments={"path": 123}).passed)
        self.assertFalse(ctrl.evaluate_g2("inspect_elf_notes", loop_blocked=True).passed)
        g2_bp = ctrl.evaluate_g2("inspect_elf_notes", worker_available=False)
        self.assertFalse(g2_bp.passed)
        self.assertIn("backpressure", g2_bp.remediation or "")

        with tempfile.TemporaryDirectory() as tmp:
            real_file = Path(tmp) / "real.bin"
            real_file.write_bytes(b"\x7fELF")
            sym_file = Path(tmp) / "sym.bin"
            os.symlink(real_file, sym_file)
            self.assertFalse(
                ctrl.evaluate_g2(tool_spec=spec, arguments={"path": str(sym_file)}, rea_target_path=str(sym_file)).passed
            )
            resolved = os.path.realpath(sym_file)
            g2 = ctrl.evaluate_g2(
                tool_spec=spec,
                arguments={"path": resolved},
                rea_target_path=resolved,
            )
            self.assertTrue(g2.passed, g2.reasons)

        # G3 failure & pass cases
        self.assertFalse(ctrl.evaluate_g3().passed)
        self.assertFalse(ctrl.evaluate_g3(evidence_id="ev_bad").passed)
        self.assertFalse(
            ctrl.evaluate_g3(
                evidence_id=ev_id,
                candidate_memory_provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
            ).passed
        )
        self.assertFalse(
            ctrl.evaluate_g3(
                evidence_id=ev_id,
                evidence_authority="analyst-inference",
                required_authority="shipped-artifact",
                empirical_claim=True,
            ).passed
        )
        self.assertFalse(
            ctrl.evaluate_g3(evidence_id=ev_id, stale_artifact_detected=True).passed
        )
        obl_ok = ObligationRecord(
            obligation_id="obl_12345678",
            boundary="elf",
            claim="arm64 binary",
            required_authority="shipped-artifact",
            supporting_evidence=[ev_id],
            status="VERIFIED",
        )
        ev_rec = EvidenceRecord(evidence_id=ev_id, sha256=sha, authority="shipped-artifact", confidence="observed")
        g3 = ctrl.evaluate_g3(
            evidence_records=[ev_rec],
            obligations=[obl_ok],
            candidate_memory_provenance=ProvenanceLevel.UNTRUSTED_TAINTED,
            memory_promoted_by_rea=True,
        )
        self.assertTrue(g3.passed, g3.reasons)

        # G4 failure & pass cases
        self.assertFalse(ctrl.evaluate_g4(tests_passed=False, test_exit_code=1).passed)
        self.assertFalse(ctrl.evaluate_g4(open_unknowns_count=1).passed)
        self.assertFalse(ctrl.evaluate_g4(commit_message="bad commit msg").passed)
        self.assertFalse(ctrl.evaluate_g4(handoff_markdown="## Observation\nonly one").passed)

        valid_handoff = (
            "## 1. Observation\nok\n## 2. Logic Chain\nok\n## 3. Caveats\nNo caveats.\n"
            "## 4. Conclusion\nok\n## 5. Verification Method\nunittest\n"
        )
        g4 = ctrl.evaluate_g4(
            obligations=[obl_ok],
            coverage={"total": 1, "verified": 1, "pending": 0, "unknown": 0, "complete": True},
            tests_passed=True,
            test_exit_code=0,
            git_clean=True,
            commit_message=f"feat(foundation): verify gates [ev:{ev_id}]",
            handoff_markdown=valid_handoff,
            require_prior_gates=True,
        )
        self.assertTrue(g4.passed, g4.reasons)
        self.assertTrue(ctrl.all_passed())
        self.assertEqual(set(ctrl.get_gate_summary().keys()), {"G0", "G1", "G2", "G3", "G4"})

        trail_len = len(ctrl.audit_trail)
        self.assertGreater(trail_len, 15)
        ctrl.reset_turn_verdicts()
        self.assertEqual(ctrl.latest_verdicts, {})
        self.assertEqual(len(ctrl.audit_trail), trail_len)

    def test_g3_fail_closed_mixed_authority_instance_termux_config_and_g4_immutability(
        self,
    ) -> None:
        # 1. Instance-configured Termux ceiling enforcement + call-level override
        ctrl_bad_cfg = QualityGateController(
            local_model_params_billions=7.0,
            max_rss_mb=512,
            allow_override=False,
            is_termux=True,
        )
        ok_cfg, errs_cfg = ctrl_bad_cfg.validate_termux_deployment_config()
        self.assertFalse(ok_cfg)
        self.assertGreaterEqual(len(errs_cfg), 2)
        self.assertTrue(ctrl_bad_cfg.validate_termux_deployment_config(1.0, 250)[0])
        self.assertTrue(
            QualityGateController(is_termux=True).validate_termux_deployment_config()[0]
        )

        # 2. Gate G3 fail-closed bypass prevention & dict-input safety (zero KeyError)
        ctrl = QualityGateController(is_termux=True)
        ev_low, sha_low = mint_evidence_id(b"analyst-note")
        ev_high, sha_high = mint_evidence_id(b"shipped-elf-proof")
        rec_low = EvidenceRecord(
            evidence_id=ev_low,
            sha256=sha_low,
            authority="analyst-inference",
            confidence="inferred",
        )
        rec_high = EvidenceRecord(
            evidence_id=ev_high,
            sha256=sha_high,
            authority="shipped-artifact",
            confidence="observed",
        )
        self.assertFalse(
            ctrl.evaluate_g3(
                evidence_records=[rec_low],
                empirical_claim=True,
                required_authority="shipped-artifact",
            ).passed
        )
        self.assertFalse(
            ctrl.evaluate_g3(
                evidence_id=ev_low,
                empirical_claim=True,
                required_authority="shipped-artifact",
            ).passed
        )
        obl_inf = ObligationRecord(
            obligation_id=mint_obligation_id("bin.elf", "empirical claim"),
            boundary="bin.elf",
            claim="empirical claim",
            required_authority="analyst-inference",
            supporting_evidence=[ev_low],
            status="VERIFIED",
        )
        self.assertFalse(
            ctrl.evaluate_g3(
                evidence_records=[rec_low],
                obligations=[obl_inf],
                empirical_claim=True,
            ).passed
        )

        obl_shipped = ObligationRecord(
            obligation_id=mint_obligation_id("bin.elf", "arm64 hardening"),
            boundary="bin.elf",
            claim="arm64 hardening",
            required_authority="shipped-artifact",
            supporting_evidence=[ev_low],
            status="VERIFIED",
        )
        # Forged dict authority must return passed=False without raising KeyError
        g3_forged = ctrl.evaluate_g3(
            evidence_records=[{"evidence_id": ev_low, "authority": "forged-authority"}],
            obligations=[obl_shipped],
        )
        self.assertFalse(g3_forged.passed)
        # Invalid dict obligation required_authority must fail closed
        g3_bad_req = ctrl.evaluate_g3(
            evidence_records=[rec_low],
            obligations=[
                {
                    "obligation_id": obl_shipped.obligation_id,
                    "boundary": "bin.elf",
                    "claim": "arm64 hardening",
                    "required_authority": "invalid-authority-tier",
                    "supporting_evidence": [ev_low],
                    "status": "VERIFIED",
                }
            ],
        )
        self.assertFalse(g3_bad_req.passed)
        # Trailing newline in evidence_id rejected at Gate G3
        self.assertFalse(ctrl.evaluate_g3(evidence_id=ev_high + "\n").passed)

        # 3. Mixed-authority resolved obligation ([ev_low, ev_high]) PASSES Gate G3
        obl_resolved = ObligationRecord(
            obligation_id=mint_obligation_id("bin.elf", "resolved after probe"),
            boundary="bin.elf",
            claim="resolved after probe",
            required_authority="shipped-artifact",
            supporting_evidence=[ev_low, ev_high],
            status="VERIFIED",
        )
        g3_mixed = ctrl.evaluate_g3(
            evidence_records=[rec_low, rec_high],
            obligations=[obl_resolved],
            empirical_claim=True,
            required_authority="shipped-artifact",
        )
        self.assertTrue(g3_mixed.passed, g3_mixed.reasons)
        # Obligations-only call collects supporting_evidence IDs cleanly
        g3_obl_only = ctrl.evaluate_g3(obligations=[obl_resolved])
        self.assertTrue(g3_obl_only.passed, g3_obl_only.reasons)

        # 4. Gate G1 bogus truncation marker & Gate G2 symlinked parent directory rejection
        bogus_trunc = (
            ("A" * 8192)
            + "\n...[OUTPUT TRUNCATED: Exceeded 16KB limit; see ev_123]...\n"
            + ("B" * 8250)
        )
        self.assertFalse(
            ctrl.evaluate_g1(messages=[Message(role="tool", content=bogus_trunc)]).passed
        )
        with tempfile.TemporaryDirectory() as tmp:
            real_sub = Path(tmp) / "real_dir"
            real_sub.mkdir()
            elf_path = real_sub / "prog.elf"
            elf_path.write_bytes(b"\x7fELF")
            sym_sub = Path(tmp) / "sym_dir"
            os.symlink(real_sub, sym_sub)
            via_parent_sym = str(sym_sub / "prog.elf")
            self.assertFalse(
                ctrl.evaluate_g2("inspect_elf_notes", rea_target_path=via_parent_sym).passed
            )
            self.assertTrue(
                ctrl.evaluate_g2(
                    "inspect_elf_notes",
                    rea_target_path=os.path.realpath(via_parent_sym),
                ).passed
            )
            missing_under_sym = str(sym_sub / "missing.elf")
            self.assertFalse(
                ctrl.evaluate_g2(
                    "inspect_elf_notes", rea_target_path=missing_under_sym
                ).passed
            )
            self.assertTrue(
                ctrl.evaluate_g2(
                    "inspect_elf_notes",
                    rea_target_path=os.path.realpath(missing_under_sym),
                ).passed
            )

        # 5. Verdict immutability & Gate G4 coverage/bool-exit/blank-commit rejections
        ctrl_seq = QualityGateController(is_termux=True)
        ctrl_seq.evaluate_g0("Analyze target")
        ctrl_seq.evaluate_g1(delta_tokens=0)
        g2_failed = ctrl_seq.evaluate_g2("unregistered_x", tool_registered=False)
        self.assertFalse(g2_failed.passed)
        g2_failed.passed = True
        ctrl_seq.latest_verdicts["G2"].passed = True
        ctrl_seq.evaluate_g3(evidence_id=ev_high)
        self.assertFalse(ctrl_seq.evaluate_g4(require_prior_gates=True).passed)

        self.assertFalse(
            ctrl.evaluate_g4(
                coverage={
                    "total": 100,
                    "verified": 99,
                    "pending": 0,
                    "unknown": 0,
                    "coverage_ratio": 0.99,
                    "complete": True,
                }
            ).passed
        )
        self.assertFalse(ctrl.evaluate_g4(test_exit_code=False).passed)  # type: ignore[arg-type]
        self.assertFalse(
            ctrl.evaluate_g4(commit_message=f"feat(   ):    [ev:{ev_high}]").passed
        )
        self.assertFalse(
            ctrl.evaluate_g4(commit_message=f"feat(mod): ok [ev:{ev_high}]\n").passed
        )

    def test_evaluate_g2_path_safety_nul_pathlike_blank_symlink_loops_and_dotdot(
        self,
    ) -> None:
        ctrl = QualityGateController(is_termux=True)

        class _BytesPath:
            def __fspath__(self) -> bytes:
                return b"/usr/bin/dash"

        class _TypeErrPath:
            def __fspath__(self) -> str:
                raise TypeError("broken fspath")

        class _ValErrPath:
            def __fspath__(self) -> str:
                raise ValueError("nul-like fspath error")

        class _IntReturnPath:
            def __fspath__(self) -> Any:
                return 999

        # 1. NUL bytes (str & Path), PathLike edge cases, non-PathLike types, and blank strings
        for bad_target in (
            "/data/bad\x00path",
            Path("/data/bad\x00path"),
            _BytesPath(),
            _TypeErrPath(),
            _ValErrPath(),
            _IntReturnPath(),
            "",
            "   ",
            "\t\n",
            123,
            ["/bin/sh"],
            {"path": "/bin/sh"},
            b"/bin/sh",
        ):
            v_bad = ctrl.evaluate_g2(
                "inspect_elf_notes",
                rea_target_path=bad_target,  # type: ignore[arg-type]
            )
            self.assertFalse(v_bad.passed, f"Expected passed=False for {bad_target!r}")
            self.assertGreaterEqual(len(v_bad.reasons), 1)

        # 2. Symlink self-loop, 2-cycle loop, and sym_dir/../real_dir/real.elf traversal
        with tempfile.TemporaryDirectory() as tmp:
            canon_tmp = Path(os.path.realpath(tmp))
            real_dir = canon_tmp / "real_dir"
            real_dir.mkdir()
            real_elf = real_dir / "real.elf"
            real_elf.write_bytes(b"\x7fELF")

            sym_dir = canon_tmp / "sym_dir"
            os.symlink(real_dir, sym_dir)

            self_loop = canon_tmp / "self_loop"
            os.symlink("self_loop", self_loop)

            loop_a = canon_tmp / "loop_a"
            loop_b = canon_tmp / "loop_b"
            os.symlink("loop_b", loop_a)
            os.symlink("loop_a", loop_b)

            for loop_or_dotdot in (
                str(self_loop / "missing.elf"),
                str(loop_a / "missing.elf"),
                f"{canon_tmp}/sym_dir/../real_dir/real.elf",
                f"{canon_tmp}/real_dir/../sym_dir/real.elf",
            ):
                verdict = ctrl.evaluate_g2(
                    "inspect_elf_notes", rea_target_path=loop_or_dotdot
                )
                self.assertFalse(
                    verdict.passed, f"Expected symlink rejection on {loop_or_dotdot!r}"
                )

            # Canonicalized path in $TMPDIR and canonical system shell pass cleanly
            self.assertTrue(
                ctrl.evaluate_g2(
                    "inspect_elf_notes", rea_target_path=str(real_elf)
                ).passed
            )
            sh_bin = shutil.which("dash") or shutil.which("sh")
            if sh_bin:
                sh_canon = os.path.realpath(sh_bin)
                if os.path.exists(sh_canon):
                    self.assertTrue(
                        ctrl.evaluate_g2(
                            "inspect_elf_notes", rea_target_path=sh_canon
                        ).passed
                    )

        # 3. schema_errors str preservation (no char-splitting) & invalid tool_spec/schema_errors
        v_str_err = ctrl.evaluate_g2(
            "inspect_elf_notes", schema_errors="missing required field 'path'"  # type: ignore[arg-type]
        )
        self.assertFalse(v_str_err.passed)
        self.assertIn("missing required field 'path'", v_str_err.reasons[0])

        self.assertFalse(
            ctrl.evaluate_g2("inspect_elf_notes", schema_errors=123).passed  # type: ignore[arg-type]
        )
        self.assertFalse(
            ctrl.evaluate_g2("inspect_elf_notes", tool_spec=123).passed  # type: ignore[arg-type]
        )
        self.assertTrue(
            ctrl.evaluate_g2(
                arguments={"x": 7},
                tool_spec={
                    "name": "map_spec",
                    "parameters": {
                        "type": "object",
                        "required": ["x"],
                        "properties": {"x": {"type": "integer"}},
                    },
                },
            ).passed
        )

    def test_fail_closed_malformed_inputs_across_evaluate_g0_through_g4(self) -> None:
        ctrl = QualityGateController(is_termux=True)
        ev_id, _ = mint_evidence_id(b"malformed-gate-check")

        # G0: mapping parsed_intent passes; malformed parsed_intent/history/bools/provenance fail closed
        self.assertTrue(
            ctrl.evaluate_g0(
                parsed_intent={"raw_prompt": "Inspect ELF", "sanitized_prompt": "Inspect ELF"}
            ).passed
        )
        for g0_kwargs in (
            {"parsed_intent": 123},
            {"parsed_intent": {"raw_prompt": "   ", "sanitized_prompt": "ok"}},
            {"prompt": 123},
            {"prompt": "ok", "history": "not-a-sequence"},
            {"prompt": "ok", "history": [123]},
            {"prompt": "ok", "history": [{"role": 123}]},
            {"prompt": "ok", "prefill_applied": "false"},
            {"prompt": "ok", "zero_filler_active": 1},
            {"prompt": "ok", "provenance": None},
        ):
            v0 = ctrl.evaluate_g0(**g0_kwargs)  # type: ignore[arg-type]
            self.assertFalse(v0.passed, f"G0 should fail closed on {g0_kwargs!r}")

        # G1: non-str frozen_prefix, NaN/Inf/bool token counts, and message_count=1 masking >100 messages
        over_msgs = [Message(role="user", content="m") for _ in range(105)]
        for g1_kwargs in (
            {"frozen_prefix": b"raw-bytes"},
            {"expected_prefix_sha256": 123},
            {"delta_tokens": float("nan")},
            {"delta_tokens": float("inf")},
            {"delta_tokens": False},
            {"token_count": "100", "budget_tokens": 200},
            {"token_count": 100, "budget_tokens": True},
            {"messages": "not-a-sequence"},
            {"messages": [123]},
            {"messages": over_msgs, "message_count": 1, "max_context_messages": 100},
        ):
            v1 = ctrl.evaluate_g1(**g1_kwargs)  # type: ignore[arg-type]
            self.assertFalse(v1.passed, f"G1 should fail closed on {g1_kwargs!r}")

        # G3: non-sequence supporting_evidence/residual_unknowns/obligations/evidence_records
        for g3_kwargs in (
            {
                "obligations": [
                    {
                        "obligation_id": "obl_12345678",
                        "supporting_evidence": 123,
                        "status": "VERIFIED",
                    }
                ]
            },
            {
                "evidence_id": ev_id,
                "obligations": [
                    {
                        "obligation_id": "obl_12345678",
                        "supporting_evidence": [ev_id],
                        "residual_unknowns": 123,
                        "status": "VERIFIED",
                    }
                ],
            },
            {"evidence_id": ev_id, "obligations": "not-a-seq"},
            {"evidence_id": ev_id, "evidence_records": "not-a-seq"},
            {"evidence_id": ev_id, "residual_unknowns": "not-a-seq"},
            {"evidence_id": ev_id, "residual_unknowns": [123]},
            {"evidence_id": ev_id, "require_evidence": "true"},
        ):
            v3 = ctrl.evaluate_g3(**g3_kwargs)  # type: ignore[arg-type]
            self.assertFalse(v3.passed, f"G3 should fail closed on {g3_kwargs!r}")

        # G4: non-sequence/int obligations, non-str handoff_markdown, string truthiness bool flags
        for g4_kwargs in (
            {"obligations": "not-a-seq"},
            {"obligations": [123]},
            {"obligations": [{"status": "VERIFIED", "residual_unknowns": 123}]},
            {"handoff_markdown": 123},
            {"handoff_markdown": b"## Observation"},
            {"git_clean": "false"},
            {"zero_filler_passed": "no"},
            {"handoff_complete": 1},
        ):
            v4 = ctrl.evaluate_g4(**g4_kwargs)  # type: ignore[arg-type]
            self.assertFalse(v4.passed, f"G4 should fail closed on {g4_kwargs!r}")


class TestWorkspacePackagingBaselineGitAndWorkboard(unittest.TestCase):
    """Verify pyproject.toml, baseline SHA-256 digests, path-scoped Git setup, and DAG Workboard."""

    def test_pyproject_toml_and_package_exports(self) -> None:
        pyproject_path = WORKSPACE_DIR / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file())
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        self.assertEqual(data["build-system"]["requires"], ["setuptools>=61.0"])
        self.assertEqual(data["project"]["dependencies"], [])
        self.assertEqual(data["project"]["version"], "1.0.0")
        self.assertEqual(data["project"]["requires-python"], ">=3.10")
        self.assertEqual(chimera.__version__, "1.0.0")
        for sym in chimera.__all__:
            self.assertTrue(hasattr(chimera, sym), f"Missing export {sym} on chimera")

    def test_readonly_baseline_sha256_and_workspace_isolation(self) -> None:
        for rel_name, expected_sha in READONLY_BASELINE_SHA256.items():
            fpath = WORKSPACE_DIR / rel_name
            self.assertTrue(fpath.is_file(), f"Missing baseline file {fpath}")
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"SHA-256 drift in {rel_name}")

        # .agents/teamwork/ must NEVER exist inside the project workspace
        self.assertFalse((WORKSPACE_DIR / ".agents" / "teamwork").exists())

    def test_git_initialization_gitignore_and_path_scoped_status(self) -> None:
        self.assertTrue((WORKSPACE_DIR / ".git").is_dir())
        name_proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(WORKSPACE_DIR), "config", "--local", "user.name"],
            capture_output=True,
            text=True,
            check=False,
        )
        email_proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(WORKSPACE_DIR), "config", "--local", "user.email"],
            capture_output=True,
            text=True,
            check=False,
        )
        if name_proc.returncode == 0 and email_proc.returncode == 0:
            self.assertTrue(name_proc.stdout.strip())
            self.assertTrue(email_proc.stdout.strip())

        # Verify .gitignore ignores bytecode/runtime dirs
        for ignored_probe in (
            "__pycache__/x.pyc",
            ".chimera_tmp/a",
            ".chimera_runtime/b",
            ".chimera_state/c",
            ".chimera_managed/d",
            ".state_abc.tmp",
        ):
            res = subprocess.run(
                ["git", "--no-optional-locks", "-C", str(WORKSPACE_DIR), "check-ignore", "-q", ignored_probe],
                capture_output=True,
            )
            self.assertEqual(res.returncode, 0, f"Expected {ignored_probe} to be git-ignored")

        # Verify .gitignore NEVER ignores workboard, chimera/, tests/, or tests_e2e/
        for tracked_probe in (
            "workboard_state.json",
            "workboard_history.jsonl",
            "AI_HARNESS_WORKBOARD.md",
            "chimera/schemas.py",
            "tests/test_m1_foundation.py",
            "tests_e2e/run_e2e.py",
        ):
            res = subprocess.run(
                ["git", "--no-optional-locks", "-C", str(WORKSPACE_DIR), "check-ignore", "-q", tracked_probe],
                capture_output=True,
            )
            self.assertNotEqual(res.returncode, 0, f"{tracked_probe} must NOT be git-ignored")

        # Once initial commit exists, verify all 16 M1 files are git-tracked and M1 code/baseline is clean
        head_res = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(WORKSPACE_DIR), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head_res.returncode == 0:
            ls_res = subprocess.run(
                [
                    "git",
                    "--no-optional-locks",
                    "-C",
                    str(WORKSPACE_DIR),
                    "ls-files",
                    "--error-unmatch",
                    "--",
                    *M1_ALL_16_COMMITTED_FILES,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ls_res.returncode, 0, ls_res.stderr)

            status_res = subprocess.run(
                [
                    "git",
                    "--no-optional-locks",
                    "-C",
                    str(WORKSPACE_DIR),
                    "status",
                    "--porcelain",
                    "--",
                    *M1_OWNED_CODE_AND_BASELINE_FILES,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(status_res.stdout.strip(), "")

    def test_dag_workboard_state_history_and_ai_harness_core_sync(self) -> None:
        state_path = WORKSPACE_DIR / "workboard_state.json"
        hist_path = WORKSPACE_DIR / "workboard_history.jsonl"
        md_path = WORKSPACE_DIR / "AI_HARNESS_WORKBOARD.md"

        state = json.loads(state_path.read_text(encoding="utf-8"))
        hist_lines = [
            json.loads(line)
            for line in hist_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # Seed history lines 1-3 strictly preserved (Zero-Deletion Policy)
        self.assertGreaterEqual(len(hist_lines), 13)
        self.assertEqual(hist_lines[0]["event_type"], "SEED_INITIALIZED")
        self.assertEqual(hist_lines[1]["task_id"], "TASK-RESEARCH-001")
        self.assertEqual(hist_lines[2]["task_id"], "TASK-HARDENING-001")

        # Baseline TASK-M1-HARNESS completed against real ARCHITECTURE_DESIGN.md
        tasks = state["tasks"]
        self.assertIn("TASK-M1-HARNESS", tasks)
        m0 = tasks["TASK-M1-HARNESS"]
        self.assertEqual(m0["status"], "DONE")
        self.assertEqual(
            Path(m0["output_artifact"]).name, "ARCHITECTURE_DESIGN.md"
        )
        self.assertTrue((WORKSPACE_DIR / "ARCHITECTURE_DESIGN.md").is_file())
        self.assertEqual(
            Path(state["baseline_milestones"][0]["artifact"]).name,
            "ARCHITECTURE_DESIGN.md",
        )

        # Verify all 8 implementation DAG tasks and exact dependency graph
        expected_deps = {
            "TASK-CHIMERA-M1": ["TASK-M1-HARNESS"],
            "TASK-CHIMERA-M2": ["TASK-CHIMERA-M1"],
            "TASK-CHIMERA-M3": ["TASK-CHIMERA-M1"],
            "TASK-CHIMERA-M4": ["TASK-CHIMERA-M2", "TASK-CHIMERA-M3"],
            "TASK-CHIMERA-M4B": ["TASK-CHIMERA-M4"],
            "TASK-CHIMERA-M5": ["TASK-CHIMERA-M4B"],
            "TASK-CHIMERA-M6": ["TASK-CHIMERA-M5"],
            "TASK-CHIMERA-M7": ["TASK-CHIMERA-M6"],
        }
        for tid, deps in expected_deps.items():
            self.assertIn(tid, tasks)
            self.assertEqual(tasks[tid]["depends_on"], deps)

        m1 = tasks["TASK-CHIMERA-M1"]
        self.assertIn(m1["status"], ("IN_PROGRESS", "DONE"))
        self.assertIsNotNone(m1["started_at"])

        active_in_progress = [
            tid for tid, t in tasks.items() if t.get("status") == "IN_PROGRESS"
        ]
        if not active_in_progress:
            # Quiescent milestone boundary invariants (true after Phase C completion & at M7)
            self.assertEqual(state["concurrency_lease"]["holder_node"], "unlocked")
            self.assertEqual(m1["status"], "DONE")
            self.assertTrue(
                (WORKSPACE_DIR / "chimera" / Path(m1["output_artifact"]).name).is_file()
            )
            self.assertGreaterEqual(len(m1["cumulative_knowledge"]), 1)
            self.assertLessEqual(m1["started_at"], m1["completed_at"])

            for unblocked_id in ("TASK-CHIMERA-M2", "TASK-CHIMERA-M3"):
                self.assertIn(
                    tasks[unblocked_id]["status"],
                    ("READY", "IN_PROGRESS", "REVIEW", "DONE"),
                )
                if tasks[unblocked_id]["started_at"] is None:
                    self.assertEqual(tasks[unblocked_id]["status"], "READY")

            unblocked_events = {
                ev["task_id"]
                for ev in hist_lines
                if ev.get("event_type") == "TASK_UNBLOCKED_READY"
            }
            self.assertIn("TASK-CHIMERA-M2", unblocked_events)
            self.assertIn("TASK-CHIMERA-M3", unblocked_events)

            # Byte-for-byte synchronization with ~/ai_harness_core/ when present
            if AI_HARNESS_CORE_DIR.is_dir():
                for triad_name in (
                    "workboard_state.json",
                    "workboard_history.jsonl",
                    "AI_HARNESS_WORKBOARD.md",
                ):
                    ws_bytes = (WORKSPACE_DIR / triad_name).read_bytes()
                    core_bytes = (AI_HARNESS_CORE_DIR / triad_name).read_bytes()
                    self.assertEqual(
                        ws_bytes,
                        core_bytes,
                        f"{triad_name} out of sync between workspace and ai_harness_core",
                    )
        self.assertTrue(md_path.read_text(encoding="utf-8").startswith("# "))


if __name__ == "__main__":
    unittest.main()
