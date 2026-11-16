"""Comprehensive M1 Foundation test suite: Types, Draft 2020-12 Schemas, YAML, Gates, Git & Workboard."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import tempfile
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

WORKSPACE_DIR = Path(
    "/data/data/com.termux/files/home/teamwork_projects/chimera_harness_design"
)
AI_HARNESS_CORE_DIR = Path("/data/data/com.termux/files/home/ai_harness_core")
REA_MCP_DIR = Path("/data/data/com.termux/files/home/.gemini/antigravity-cli/mcp/rea")
CUSTOM_SKILLS_DIR = Path("/data/data/com.termux/files/home/.agents/skills")
BUILTIN_SKILLS_DIR = Path(
    "/data/data/com.termux/files/home/.gemini/antigravity-cli/builtin/skills"
)

READONLY_BASELINE_SHA256: dict[str, str] = {
    "ARCHITECTURE_DESIGN.md": "b239a612fc04ce9ef18d793dd5a425ba3ebfc611fb74f6a04649c9d39493e34d",
    "RESEARCH_REPORT.md": "54ff47697057939a33482e77c7dee040fe911406c8db3152d67324e30427ac0a",
    "COMPARATIVE_MATRIX.md": "2d6a718b0fb2084cccdb75a4a11da974a9ee0aede3fcfc344a45d3845796f5ad",
    "dag_workboard_engine.py": "098986c4d65a44ee03652b5722d827bf501340b3a7d0f956c37021cf882d6984",
    "sync_harness_drive.sh": "a8e42092729aeea33592a0c470cab06e54b009723d04f49bc01a23a2ae2f9838",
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


class TestReal255ReaMcpSchemasOnDisk(unittest.TestCase):
    """Load and validate all 255 real REA MCP schemas on the Termux filesystem."""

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


class TestReal24SkillsAndYamlParserOnDisk(unittest.TestCase):
    """Parse all 24 real SKILL.md files + openai.yaml on disk and verify YAML edge cases."""

    def test_all_24_real_skill_frontmatters_and_openai_yaml_files(self) -> None:
        custom_skills = sorted(CUSTOM_SKILLS_DIR.glob("*/SKILL.md"))
        builtin_skills = sorted(BUILTIN_SKILLS_DIR.glob("*/SKILL.md"))
        self.assertEqual(len(custom_skills), 9)
        self.assertEqual(len(builtin_skills), 15)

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

        self.assertEqual(len(parsed_by_dir), 24)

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
            'phrases: "alpha", "beta"\n'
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
        self.assertEqual(fm["phrases"], '"alpha", "beta"')
        self.assertEqual(fm["tools"], ["read_file", "edit, file", 42])
        self.assertEqual(fm["literal_clip"], "line 1: a\nline 2: b\n")
        self.assertEqual(fm["steps"], ["first", {"cmd": "echo hi", "timeout": 1.5}])
        self.assertEqual(body, "Body text\n")


class TestQualityGateControllerAndTermuxGuards(unittest.TestCase):
    """Test Termux hardware guards, live RSS introspection, and sequential Gates G0-G4."""

    def test_termux_detection_rss_and_deployment_guard(self) -> None:
        self.assertTrue(is_termux_environment())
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


class TestWorkspacePackagingBaselineGitAndWorkboard(unittest.TestCase):
    """Verify pyproject.toml, baseline SHA-256 digests, path-scoped Git setup, and DAG Workboard."""

    def test_pyproject_toml_and_package_exports(self) -> None:
        pyproject_path = WORKSPACE_DIR / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file())
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        self.assertEqual(data["build-system"]["requires"], [])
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
            check=True,
        )
        email_proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(WORKSPACE_DIR), "config", "--local", "user.email"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(name_proc.stdout.strip(), "Chimera Harness")
        self.assertEqual(email_proc.stdout.strip(), "chimera@local.termux")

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
            m0["output_artifact"], str(WORKSPACE_DIR / "ARCHITECTURE_DESIGN.md")
        )
        self.assertTrue(Path(m0["output_artifact"]).is_file())
        self.assertEqual(
            state["baseline_milestones"][0]["artifact"],
            str(WORKSPACE_DIR / "ARCHITECTURE_DESIGN.md"),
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
            self.assertTrue(Path(m1["output_artifact"]).is_file())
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

            # Byte-for-byte synchronization with /data/data/com.termux/files/home/ai_harness_core/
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
