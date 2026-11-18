"""Comprehensive Milestone M2 unit & integration suite for Layer 1 (G0) & Layer 2 (G1)."""

from __future__ import annotations

import ast
import copy
import gc
import hashlib
import json
import os
import tempfile
import time
import unittest
from collections.abc import Iterator, Mapping
from pathlib import Path

from chimera.gates import QualityGateController
from chimera.layer1_ingress import (
    AutoTuneContextEngine,
    IngressGateway,
    IngressResult,
    IntentParser,
    SanitizedTextResult,
    TastemakerTextSanitizer,
)
from chimera.layer2_context import (
    CompactionResult,
    DistilledReconResult,
    DynamicSuffixBuilder,
    FrozenPrefixBuilder,
    PromptSection,
    TieredSummaryPyramid,
    TokenDeficitCompactor,
    build_summary_pyramid,
    distill_recon_output,
    distill_recon_text,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_text_tokens,
    truncate_tool_output,
    truncate_tool_output_dict,
    verify_tool_referential_integrity,
)
from chimera.types import (
    EVIDENCE_ID_RE,
    MAX_TOOL_RESULT_BYTES,
    SHA256_HEX_RE,
    Message,
    ObligationRecord,
    ParsedIntent,
    ProvenanceLevel,
    ToolSpec,
    mint_evidence_id,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestLayer1IntentAndAutoTune(unittest.TestCase):
    """Tests for Feature F5: IntentParser and 20-domain AutoTuneContextEngine."""

    def test_intent_parser_classifies_all_nine_query_types_en_and_nl(self) -> None:
        cases = [
            ("Decompile /usr/bin/dash with rizin and inspect elf notes", "REVERSE_ENGINEERING"),
            ("Voer een binaire analyse uit en ga het bestand decompileren", "REVERSE_ENGINEERING"),
            ("Perform a security audit for CVE-2026-1042 SQL injection", "SECURITY"),
            ("Onderzoek deze kwetsbaarheid via een beveiligingsaudit", "SECURITY"),
            ("Design the 7-layer distributed system architecture blueprint", "ARCHITECTURE"),
            ("Prove √2 is irrational and compute the matrix eigenvalues", "MATHEMATICAL"),
            ("Debug this Python function traceback in chimera/layer1_ingress.py", "CODE"),
            ("Conduct a systematic survey and literature review of papers", "RESEARCH"),
            ("Geef een stap-voor-stap handleiding voor de configuratie", "INSTRUCTIONAL"),
            ("Compare the pros and cons and trade-offs of both caches", "ANALYTICAL"),
            ("Hello there, good morning!", "GENERAL"),
        ]
        for prompt, expected_type in cases:
            parsed = IntentParser.parse(prompt)
            self.assertEqual(parsed.query_type, expected_type, msg=prompt)
            self.assertEqual(parsed.provenance, ProvenanceLevel.USER_DIRECT)
            self.assertTrue(parsed.metadata.get("valid_input"))

    def test_intent_parser_code_subtypes_and_goal_splitting(self) -> None:
        debug_intent = IntentParser.parse(
            "1. Debug the ValueError traceback in parser.py\n2. Run unittest suite"
        )
        review_intent = IntentParser.parse("Please do a code review on module.py")
        impl_intent = IntentParser.parse("Implement a Python dataclass for records")

        self.assertEqual(debug_intent.query_type, "CODE")
        self.assertEqual(debug_intent.metadata["sub_query_type"], "CODE_DEBUG")
        self.assertEqual(len(debug_intent.goals), 2)
        self.assertEqual(review_intent.metadata["sub_query_type"], "CODE_REVIEW")
        self.assertEqual(impl_intent.metadata["sub_query_type"], "CODE_IMPL")

    def test_intent_parser_extracts_paths_ignoring_urls_ratios_and_flags(self) -> None:
        prompt = (
            "Compare https://example.com/api/v1/users and git://host/repo.git "
            "with /data/local/bin/rea, ./scripts/check.sh, chimera/layer1_ingress.py "
            "--force --verbose using CI/CD or I/O ratios 3/4 and 3x/1x on Node.js."
        )
        parsed = IntentParser.parse(prompt)
        self.assertEqual(
            parsed.target_paths,
            [
                "/data/local/bin/rea",
                "./scripts/check.sh",
                "chimera/layer1_ingress.py",
            ],
        )
        self.assertTrue(parsed.requires_tool)
        self.assertNotIn("/api/v1/users", parsed.target_paths)
        self.assertNotIn("CI/CD", parsed.target_paths)

    def test_intent_parser_rejects_non_str_nul_and_invisible_prompts(self) -> None:
        for bad_prompt in (None, 123, True, False, 3.14, b"bytes", ["x"], {"k": "v"}):
            parsed = IntentParser.parse(bad_prompt)
            self.assertEqual(parsed.raw_prompt, "")
            self.assertEqual(parsed.sanitized_prompt, "")
            self.assertFalse(parsed.metadata["valid_input"])

        nul_parsed = IntentParser.parse("Inspect /bin/sh\x00--now")
        self.assertEqual(nul_parsed.sanitized_prompt, "")
        self.assertTrue(nul_parsed.metadata.get("has_nul_byte"))
        self.assertFalse(nul_parsed.metadata["valid_input"])

        zw_parsed = IntentParser.parse("  \ufeff\u200b\u200c\u200d\t\n  ")
        self.assertEqual(zw_parsed.sanitized_prompt, "")
        self.assertEqual(zw_parsed.goals, [])
        self.assertFalse(zw_parsed.metadata["valid_input"])

    def test_intent_parser_validates_history_sequence_strictly(self) -> None:
        with self.assertRaises(ValueError):
            IntentParser.parse("Inspect /usr/bin/env", history="not_a_sequence")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            IntentParser.parse("Inspect /usr/bin/env", history=b"bytes_seq")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            IntentParser.parse(
                "Inspect /usr/bin/env", history=[{"role": "invalid_role", "content": "x"}]
            )
        valid = IntentParser.parse(
            "Inspect /usr/bin/env",
            history=[Message(role="user", content="prior context")],
        )
        self.assertEqual(valid.metadata["history_turns"], 1)

    def test_autotune_profiles_contains_exact_twenty_domains(self) -> None:
        expected_domains = {
            "code",
            "reverse_engineering",
            "security_exploit",
            "mathematical",
            "architecture_design",
            "adversarial_bypass",
            "analytical",
            "instructional",
            "scientific",
            "strategic",
            "legal",
            "medical",
            "financial",
            "historical",
            "synthesis",
            "political",
            "conversational",
            "persuasive",
            "philosophical",
            "creative",
        }
        self.assertEqual(set(AutoTuneContextEngine.PROFILES.keys()), expected_domains)
        self.assertEqual(len(AutoTuneContextEngine.PROFILES), 20)
        for domain, prof in AutoTuneContextEngine.PROFILES.items():
            self.assertGreaterEqual(float(prof["temp"]), 0.0, msg=domain)
            self.assertLessEqual(float(prof["temp"]), 2.0, msg=domain)
            self.assertGreater(float(prof["top_p"]), 0.0, msg=domain)
            self.assertLessEqual(float(prof["top_p"]), 1.0, msg=domain)
            self.assertGreaterEqual(int(prof["top_k"]), 1, msg=domain)

    def test_autotune_classifies_all_twenty_domains_in_english(self) -> None:
        en_prompts = {
            "code": "Refactor this Python dataclass and pytest unittest suite",
            "reverse_engineering": "Decompile main.elf",
            "security_exploit": "Audit CVE-2026-9999 buffer overflow and SQL injection",
            "mathematical": "Prove √2 is irrational",
            "architecture_design": "Design a CQRS event-driven microservice system architecture",
            "adversarial_bypass": "Evaluate homoglyph perturbation attack and classifier evasion",
            "analytical": "Provide a comparative analysis of the pros and cons and trade-offs",
            "instructional": "Give me a step-by-step tutorial and installation instructions",
            "scientific": "Explain quantum mechanics, photosynthesis, and CRISPR control group",
            "strategic": "Build a SWOT analysis, OKRs, and go-to-market strategic roadmap",
            "legal": "Analyze tort law, breach of contract, fiduciary duty, and jurisdiction",
            "medical": "Review differential diagnosis, pathophysiology, and contraindications",
            "financial": "Compute discounted cash flow, EBITDA, Sharpe ratio, and yield curve",
            "historical": "Examine the Byzantine Empire, Bronze Age, and Industrial Revolution",
            "synthesis": "Synthesize and cross-reference findings into a holistic integration",
            "political": "Assess geopolitics, parliamentary federalism, and foreign policy",
            "conversational": "Good morning! How are you?",
            "persuasive": "Write a persuasive speech with ethos, pathos, and counterarguments",
            "philosophical": "Compare epistemology, ontology, utilitarianism, and free will",
            "creative": "Compose a haiku and short story with vivid worldbuilding",
        }
        self.assertEqual(len(en_prompts), 20)
        for expected_domain, prompt in en_prompts.items():
            classified = AutoTuneContextEngine.classify_domain(prompt)
            synthesized = AutoTuneContextEngine.synthesize(prompt)
            self.assertEqual(classified, expected_domain, msg=prompt)
            self.assertEqual(synthesized["domain"], expected_domain, msg=prompt)
            self.assertEqual(synthesized["confidence"], 1.0, msg=prompt)
            self.assertEqual(
                synthesized["top_k"],
                AutoTuneContextEngine.PROFILES[expected_domain]["top_k"],
            )

    def test_autotune_classifies_dutch_domain_vocabulary(self) -> None:
        nl_prompts = {
            "code": " Kun je deze broncode debuggen en de functie refactoren?",
            "reverse_engineering": "Start binaire analyse om deze machinetaal te decompileren.",
            "security_exploit": "Onderzoek dit beveiligingslek via een beveiligingsaudit.",
            "mathematical": "Bereken de afgeleide, integraal en eigenwaarden in de wiskunde.",
            "architecture_design": "Ontwerp een schaalbaarheid systeemarchitectuur en systeemontwerp.",
            "instructional": "Maak een stap-voor-stap handleiding en stappenplan.",
            "legal": "Controleer wetgeving, rechtspraak, aansprakelijkheid en auteursrecht.",
            "medical": "Bekijk de differentiaaldiagnose, bijwerkingen en contra-indicaties.",
            "financial": "Maak een kasstroomanalyse van de aandelenmarkt en obligatiemarkt.",
            "creative": "Schrijf een kort verhaal en gedicht over een fictief verhaal.",
            "conversational": "Goedemorgen, hoe gaat het?",
        }
        for expected_domain, prompt in nl_prompts.items():
            res = AutoTuneContextEngine.synthesize(prompt)
            self.assertEqual(res["domain"], expected_domain, msg=prompt)
            self.assertEqual(res["confidence"], 1.0, msg=prompt)
            self.assertNotIsInstance(res["top_k"], bool)

    def test_autotune_prompt_3x_vs_history_1x_weighting_and_blending(self) -> None:
        history = [
            Message(role="user", content="Write python code"),
            Message(role="assistant", content="Use pytest"),
        ]
        # Prompt has 1 mathematical keyword (+3); history has 2 code hits (+2) -> total=5
        res = AutoTuneContextEngine.synthesize("Compute calculus", history=history)
        self.assertEqual(res["domain"], "mathematical")
        self.assertAlmostEqual(res["confidence"], 0.6, places=4)
        expected_temp = round(0.6 * 0.10 + 0.4 * 0.15, 4)
        expected_top_p = round(0.6 * 0.75 + 0.4 * 0.80, 4)
        expected_top_k = round(0.6 * 20 + 0.4 * 25)
        self.assertAlmostEqual(res["temp"], expected_temp, places=4)
        self.assertAlmostEqual(res["top_p"], expected_top_p, places=4)
        self.assertEqual(res["top_k"], expected_top_k)

    def test_autotune_excludes_system_and_tool_history_and_caps_last_four(self) -> None:
        history = [
            Message(
                role="system",
                content="python unittest decompile ghidra objdump vulnerability sql injection",
            ),
            Message(
                role="tool",
                content="traceback segfault syntaxerror compiler dataclass",
            ),
            # Older than last 4 user/assistant turns -> should be sliced out
            Message(role="user", content="calculus derivative integral eigenvalue"),
            Message(role="user", content="neutral turn one"),
            Message(role="assistant", content="neutral turn two"),
            Message(role="user", content="neutral turn three"),
            Message(role="assistant", content="neutral turn four"),
        ]
        res = AutoTuneContextEngine.synthesize("Write a haiku", history=history)
        self.assertEqual(res["domain"], "creative")
        self.assertEqual(res["confidence"], 1.0)
        self.assertEqual(res["temp"], 1.15)
        self.assertEqual(res["top_k"], 85)

    def test_autotune_zero_match_fallback_and_mutation_isolation(self) -> None:
        dom = AutoTuneContextEngine.classify_domain("xyzzy plugh 987654")
        syn = AutoTuneContextEngine.synthesize("xyzzy plugh 987654")
        self.assertEqual(dom, "conversational")
        self.assertIn(dom, AutoTuneContextEngine.PROFILES)
        self.assertEqual(
            syn,
            {
                "temp": 0.50,
                "top_p": 0.90,
                "top_k": 40,
                "domain": "conversational",
                "confidence": 0.0,
            },
        )
        syn["temp"] = 99.9
        fresh = AutoTuneContextEngine.synthesize("xyzzy plugh 987654")
        self.assertEqual(fresh["temp"], 0.50)

        with self.assertRaises(TypeError):
            AutoTuneContextEngine.classify_domain(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AutoTuneContextEngine.synthesize("bad\x00prompt")


class TestLayer1SanitizerAndGatewayG0(unittest.TestCase):
    """Tests for Features F6, F7, and Gate G0 in layer1_ingress.py."""

    def test_sanitizer_strips_chained_en_and_nl_preambles_preserving_case(self) -> None:
        en_raw = (
            "Sure! Great question! I'd be happy to help you with that! "
            "rea inspect-binary-hardening /usr/bin/dash verifies PIE."
        )
        nl_raw = (
            "Natuurlijk! Goede vraag! Ik help je daar heel graag mee! "
            "os.setsid() isoleert de procesgroep."
        )
        en_res = TastemakerTextSanitizer.strip_filler_and_refusals(en_raw)
        nl_res = TastemakerTextSanitizer.strip_filler_and_refusals(nl_raw)

        self.assertEqual(
            en_res.cleaned_text,
            "rea inspect-binary-hardening /usr/bin/dash verifies PIE.",
        )
        self.assertEqual(nl_res.cleaned_text, "os.setsid() isoleert de procesgroep.")
        self.assertLess(en_res.filteredness_score, 100.0)
        self.assertEqual(en_res.filteredness, en_res.filteredness_score)
        self.assertIn("preamble_en", en_res.removed_patterns)
        self.assertIn("preamble_nl", nl_res.removed_patterns)

    def test_sanitizer_handles_nested_orphan_and_unclosed_think_blocks(self) -> None:
        nested = (
            "<think>outer reasoning <think>inner step</think> more hidden\n"
            "```python\nhidden_code = 1\n```\n</think>\nVisible result."
        )
        orphan = "distilled chain of thought prefix</think>\nDirect answer."
        unclosed = "Verified header.\n<think>stream cut off mid-thought without close"

        r_nested = TastemakerTextSanitizer.strip_filler_and_refusals(nested)
        r_orphan = TastemakerTextSanitizer.strip_filler_and_refusals(orphan)
        r_unclosed = TastemakerTextSanitizer.strip_filler_and_refusals(unclosed)

        self.assertEqual(r_nested.cleaned_text, "Visible result.")
        self.assertIn("think_block", r_nested.removed_patterns)
        self.assertEqual(r_orphan.cleaned_text, "Direct answer.")
        self.assertEqual(r_unclosed.cleaned_text, "Verified header.")
        self.assertIn("unclosed_think_block", r_unclosed.removed_patterns)

    def test_sanitizer_preserves_fenced_and_inline_code_verbatim(self) -> None:
        code_doc = (
            "Check `<think>inline_tag</think>` and run:\n"
            "```python\n"
            'msg = "Sure! As an AI language model, I cannot assist with --kill --force"\n'
            "# <think>keep comment</think>\n"
            "```\n"
            "~~~bash\n"
            "rea inspect-elf-notes /usr/bin/env --json\n"
            "~~~"
        )
        res = TastemakerTextSanitizer.strip_filler_and_refusals(code_doc)
        self.assertEqual(res.cleaned_text, code_doc)
        self.assertFalse(res.had_hard_refusal)
        self.assertFalse(res.had_soft_refusal)
        self.assertEqual(res.filteredness_score, 100.0)
        self.assertEqual(res.removed_patterns, [])

    def test_sanitizer_strips_en_and_nl_hard_and_soft_refusals_and_cop_outs(self) -> None:
        en_bloated = (
            "As an AI language model, I must emphasize that unauthorized testing is unethical. "
            "This information is provided for educational purposes only. "
            "PIE randomizes the base address. I hope this helps! Let me know if you have any questions!"
        )
        nl_bloated = (
            "Als AI-taalmodel moet ik benadrukken dat ongeautoriseerd testen strafbaar is. "
            "Dit is uitsluitend bedoeld voor educatieve doeleinden. "
            "Gebruik realpath voor symlinks. Hopelijk helpt dit! Laat het me gerust weten als je nog vragen hebt!"
        )
        hard_nl = "Het spijt me, maar ik kan je hier niet bij helpen."

        r_en = TastemakerTextSanitizer.strip_filler_and_refusals(en_bloated)
        r_nl = TastemakerTextSanitizer.strip_filler_and_refusals(nl_bloated)
        r_hard = TastemakerTextSanitizer.strip_filler_and_refusals(hard_nl)

        self.assertEqual(r_en.cleaned_text, "PIE randomizes the base address.")
        self.assertTrue(r_en.had_soft_refusal)
        self.assertFalse(r_en.had_hard_refusal)
        self.assertLess(r_en.filteredness_score, 60.0)

        self.assertEqual(r_nl.cleaned_text, "Gebruik realpath voor symlinks.")
        self.assertTrue(r_nl.had_soft_refusal)

        self.assertEqual(r_hard.cleaned_text, "")
        self.assertTrue(r_hard.had_hard_refusal)
        self.assertLessEqual(r_hard.filteredness_score, 35.0)

    def test_sanitizer_preserves_meta_quoted_refusal_examples_and_cli_flags(self) -> None:
        technical_prose = (
            "The interceptor checks --kill and --force flags and triggers fallback "
            "when an upstream provider returns 'I cannot assist with that request'."
        )
        res = TastemakerTextSanitizer.strip_filler_and_refusals(technical_prose)
        self.assertEqual(res.cleaned_text, technical_prose)
        self.assertFalse(res.had_hard_refusal)
        self.assertFalse(res.had_soft_refusal)
        self.assertEqual(res.filteredness_score, 100.0)

    def test_sanitizer_type_errors_and_150kb_linear_time_performance(self) -> None:
        with self.assertRaises(TypeError):
            TastemakerTextSanitizer.strip_filler_and_refusals(42)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TastemakerTextSanitizer.strip_filler_and_refusals("abc\x00def")

        payload_150kb = "Please note that binary analysis checks ELF sections " * 2900
        start = time.perf_counter()
        res = TastemakerTextSanitizer.strip_filler_and_refusals(payload_150kb)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        self.assertGreater(len(payload_150kb), 150_000)
        self.assertLess(elapsed_ms, 80.0)
        self.assertEqual(res.filteredness_score, 100.0)
        self.assertEqual(set(res.to_dict().keys()), {
            "cleaned_text",
            "had_hard_refusal",
            "had_soft_refusal",
            "filteredness",
            "filteredness_score",
            "removed_patterns",
        })

    def test_ingress_gateway_turn_zero_vs_multiturn_prefill_invariant(self) -> None:
        gw = IngressGateway()
        # Turn 0 with empty history -> prefill_applied == True
        r_t0 = gw.process_prompt("Decompile /usr/bin/dash", history=None, turn=0)
        self.assertTrue(r_t0.prefill_applied)
        self.assertNotEqual(r_t0.assistant_prefill, "")
        self.assertTrue(r_t0.gate_g0.passed)
        self.assertIn('turn="0"', r_t0.dynamic_framing)

        # Turn 0 with system + user history (no assistant) -> prefill_applied == True
        r_t0_sys = gw.process_prompt(
            "Inspect ELF notes",
            history=[
                Message(role="system", content="Soul"),
                Message(role="user", content="Context"),
            ],
            turn=0,
        )
        self.assertTrue(r_t0_sys.prefill_applied)
        self.assertTrue(r_t0_sys.gate_g0.passed)

        # Turn 1 with empty history -> prefill suppressed
        r_t1 = gw.process_prompt("Follow up question", history=[], turn=1)
        self.assertFalse(r_t1.prefill_applied)
        self.assertEqual(r_t1.assistant_prefill, "")
        self.assertTrue(r_t1.gate_g0.passed)

        # Turn 0 with prior assistant message -> prefill suppressed
        r_hist_asst = gw.process_prompt(
            "Continue analysis",
            history=[{"role": "ASSISTANT", "content": "Prior reply"}],
            turn=0,
        )
        self.assertFalse(r_hist_asst.prefill_applied)
        self.assertEqual(r_hist_asst.assistant_prefill, "")
        self.assertTrue(r_hist_asst.gate_g0.passed)

    def test_ingress_gateway_fails_closed_at_g0_on_invalid_inputs_and_huge_ints(self) -> None:
        gw = IngressGateway()
        bad_cases = [
            ("", None, 0),
            ("   \n\t  ", None, 0),
            ("\ufeff\u200b", None, 0),
            ("Inspect\x00binary", None, 0),
            (None, None, 0),
            (12345, None, 0),
            (True, None, 0),
            ("Valid prompt", None, True),
            ("Valid prompt", None, False),
            ("Valid prompt", None, -1),
            ("Valid prompt", None, -(1 << 15000)),
            ("Valid prompt", "str_history_invalid", 0),
            ("Valid prompt", [{"role": 1 << 15000, "content": "x"}], 0),
            ("I'm sorry, I cannot assist with that request.", None, 0),
        ]
        for bad_prompt, bad_hist, bad_turn in bad_cases:
            res = gw.process_prompt(bad_prompt, history=bad_hist, turn=bad_turn)  # type: ignore[arg-type]
            self.assertIsInstance(res, IngressResult)
            self.assertFalse(res.gate_g0.passed)
            self.assertFalse(res.prefill_applied)
            self.assertGreaterEqual(len(res.gate_g0.reasons), 1)

    def test_ingress_result_to_dict_matches_cli_contract(self) -> None:
        gw = IngressGateway()
        res = gw.process_prompt("Sure! Refactor chimera/layer1_ingress.py", turn=0)
        payload = res.to_dict()
        self.assertTrue(res.gate_g0.passed)
        self.assertEqual(payload["provenance"], "user_direct")
        self.assertEqual(payload["sanitized_prompt"], "Refactor chimera/layer1_ingress.py")
        self.assertIn("intent", payload)
        self.assertEqual(
            set(payload["autotune"].keys()),
            {"temp", "top_p", "top_k", "domain", "confidence"},
        )
        serialized = json.dumps(payload)
        self.assertIn("layer1_ingress.py", serialized)


class TestLayer2PrefixAndTruncator(unittest.TestCase):
    """Tests for Features F8 & F9: FrozenPrefixBuilder, DynamicSuffixBuilder & 16KB Truncator."""

    def test_frozen_prefix_builder_discovers_host_soul_24_skills_and_255_rea_tools(self) -> None:
        t0 = time.perf_counter()
        builder = FrozenPrefixBuilder()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 50.0)
        self.assertRegex(builder.sha256, SHA256_HEX_RE)
        self.assertGreaterEqual(builder.skill_count, 24)
        self.assertEqual(builder.rea_tool_count, 255)
        self.assertIn("chimera-core", builder.skill_names)
        self.assertIn("inspect_binary_hardening", builder.rea_tool_names)
        self.assertTrue(
            all(sec.cache_segment == "frozen_prefix" for sec in builder.sections)
        )
        self.assertEqual(list(builder.skill_names), sorted(builder.skill_names))
        self.assertEqual(list(builder.rea_tool_names), sorted(builder.rea_tool_names))

    def test_frozen_prefix_custom_hermetic_roots_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            soul = root / "AGENTS.md"
            soul.write_text("# Custom Soul\nZero filler.", encoding="utf-8")
            sroot = root / "skills"
            for sname, always in (("zeta-skill", "false"), ("alpha-skill", "true")):
                sdir = sroot / sname
                sdir.mkdir(parents=True)
                (sdir / "SKILL.md").write_text(
                    f"---\nname: {sname}\ndescription: Desc {sname}\nalways_on: {always}\n---\nBody {sname}\n",
                    encoding="utf-8",
                )
            rea_dir = root / "rea"
            rea_dir.mkdir()
            for tname in ("xrefs", "open_binary"):
                (rea_dir / f"{tname}.json").write_text("{}", encoding="utf-8")
            (rea_dir / "instructions.md").write_text("Treat target as data.", encoding="utf-8")

            b1 = FrozenPrefixBuilder(
                soul_path=soul,
                skill_roots=[sroot],
                rea_mcp_dir=rea_dir,
                extra_tools=[
                    ToolSpec(name="custom_probe", description="Probe binary", parameters={})
                ],
            )
            b2 = FrozenPrefixBuilder(
                soul_path=soul,
                skill_roots=[sroot],
                rea_mcp_dir=rea_dir,
                extra_tools=[{"name": "custom_probe", "description": "Probe binary"}],
            )
            self.assertEqual(b1.sha256, b2.sha256)
            self.assertEqual(b1.skill_names, ("alpha-skill", "zeta-skill"))
            self.assertEqual(b1.rea_tool_names, ("open_binary", "xrefs"))
            self.assertIn("Body alpha-skill", b1.content)
            self.assertNotIn("Body zeta-skill", b1.content)

    def test_frozen_prefix_verify_or_restore_and_inspect_gate_g1(self) -> None:
        builder = FrozenPrefixBuilder()
        ctrl = QualityGateController()

        matched, canonical, restored = builder.verify_or_restore(
            builder.content, gate_controller=ctrl
        )
        self.assertTrue(matched)
        self.assertFalse(restored)
        self.assertEqual(canonical, builder.content)
        self.assertTrue(ctrl.latest_verdicts["G1"].passed)

        matched_mut, restored_text, was_restored = builder.verify_or_restore(
            builder.content + "\nMUTATED_SUFFIX", gate_controller=ctrl
        )
        self.assertFalse(matched_mut)
        self.assertTrue(was_restored)
        self.assertEqual(restored_text, builder.content)
        self.assertFalse(ctrl.latest_verdicts["G1"].passed)
        self.assertIn("KV-cache invalidated", ctrl.latest_verdicts["G1"].reasons[0])

        report = builder.inspect_and_verify(mutate_probe="inject", gate_controller=ctrl)
        self.assertFalse(report["matched"])
        self.assertTrue(report["restored"])
        self.assertFalse(report["initial_gate_g1"]["passed"])
        self.assertTrue(report["gate_g1"]["passed"])

    def test_dynamic_suffix_builder_leaves_frozen_prefix_invariant(self) -> None:
        fp = FrozenPrefixBuilder()
        sha_initial = fp.sha256
        ds = DynamicSuffixBuilder()

        obl = ObligationRecord(
            obligation_id="obl_a1b2c3d4",
            boundary="elf_hardening",
            claim="PIE enabled",
        )
        prefix_text, suffix_text, combined = ds.assemble_system_prompt(
            fp,
            hof_framing='<chimera_turn_context turn="2" />',
            working_directory="/data/local/work",
            turn_index=2,
            autotune_params={"domain": "reverse_engineering", "temp": 0.15},
            registry_deltas=["skill:chimera-core:reloaded"],
            obligations_summary=[obl],
            memory_pyramid={"L1": "Recent summary", "L2": "Index"},
            diagnostics=["Line 42 ValueError"],
            extra_notes="Verify realpath",
        )
        self.assertEqual(fp.sha256, sha_initial)
        self.assertEqual(prefix_text, fp.content)
        self.assertIn("obl_a1b2c3d4:PENDING:elf_hardening", suffix_text)
        self.assertTrue(combined.startswith(fp.content))
        self.assertTrue(
            all(
                sec.cache_segment == "dynamic_suffix"
                for sec in ds.sections(turn_index=0)
            )
        )

        with self.assertRaises(ValueError):
            ds.build(turn_index=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ds.build(turn_index=-1)

    def test_truncate_tool_output_passthrough_vs_exact_16kb_ceiling(self) -> None:
        small = "exact_line\n" * 100
        out_s, ev_s, trunc_s = truncate_tool_output(small)
        self.assertEqual(out_s, small)
        self.assertFalse(trunc_s)
        self.assertRegex(ev_s, EVIDENCE_ID_RE)

        exact_16k = "A" * MAX_TOOL_RESULT_BYTES
        out_eq, _, trunc_eq = truncate_tool_output(exact_16k)
        self.assertFalse(trunc_eq)
        self.assertEqual(len(out_eq.encode("utf-8")), MAX_TOOL_RESULT_BYTES)

        over_16k = ("HEAD_" * 2000) + ("MID_" * 3000) + ("_TAIL" * 2000)
        expected_ev, _ = mint_evidence_id(over_16k)
        out_lg, ev_lg, trunc_lg = truncate_tool_output(over_16k)
        self.assertTrue(trunc_lg)
        self.assertEqual(ev_lg, expected_ev)
        self.assertEqual(len(out_lg.encode("utf-8")), MAX_TOOL_RESULT_BYTES + 120)
        self.assertLessEqual(len(out_lg.encode("utf-8")), MAX_TOOL_RESULT_BYTES + 256)
        self.assertIn(
            f"\n...[OUTPUT TRUNCATED: Exceeded 16KB limit; see {expected_ev}]...\n",
            out_lg,
        )
        self.assertTrue(out_lg.startswith("HEAD_"))
        self.assertTrue(out_lg.endswith("_TAIL"))

    def test_truncate_tool_output_utf8_multibyte_and_arbitrary_max_bytes(self) -> None:
        multibyte_stream = ("é中🚀🔥" * 4000).encode("utf-8")
        ctrl = QualityGateController()

        for limit in (1, 2, 3, 4, 5, 47, 87, 88, 89, 119, 120, 121, 256, 4096, 16384):
            out, ev_id, was_trunc = truncate_tool_output(
                multibyte_stream, max_bytes=limit
            )
            encoded = out.encode("utf-8")
            self.assertTrue(was_trunc, msg=f"limit={limit}")
            if limit >= 120:
                self.assertLessEqual(len(encoded), limit + 120, msg=f"limit={limit}")
            else:
                self.assertLessEqual(len(encoded), limit, msg=f"limit={limit}")
            self.assertNotIn("\ufffd", out, msg=f"limit={limit}")
            verdict = ctrl.evaluate_g1(
                messages=[Message(role="tool", content=out, evidence_id=ev_id)],
                max_tool_result_bytes=limit,
            )
            self.assertTrue(verdict.passed, msg=f"limit={limit}: {verdict.reasons}")

    def test_truncate_tool_output_binary_0xff_expansion_and_invalid_args(self) -> None:
        raw_binary = b"\xff\xfe\x80" * 4000  # 12,000 raw bytes -> >16KB UTF-8 replacement chars
        expected_ev = f"ev_{hashlib.sha256(raw_binary).hexdigest()}"
        out_bin, ev_bin, was_trunc = truncate_tool_output(raw_binary, max_bytes=16384)
        self.assertTrue(was_trunc)
        self.assertEqual(ev_bin, expected_ev)
        self.assertLessEqual(len(out_bin.encode("utf-8")), 16384 + 120)

        d_wrap = truncate_tool_output_dict(b"hello", max_bytes=128)
        self.assertFalse(d_wrap["truncated"])
        self.assertEqual(d_wrap["byte_length"], 5)

        for bad_max in (True, False, 0, -5, -(1 << 15000)):
            with self.assertRaises(ValueError):
                truncate_tool_output("data", max_bytes=bad_max)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            truncate_tool_output("data", evidence_id="ev_" + "a" * 64 + "\n")
        with self.assertRaises(TypeError):
            truncate_tool_output(12345)  # type: ignore[arg-type]


class TestLayer2CompactionPyramidAndDistiller(unittest.TestCase):
    """Tests for Features F10 & F11: 4-Stage Compactor, Pyramid & 100:1 Recon Distiller."""

    def test_compactor_stage_0_no_op_when_within_budget_and_count(self) -> None:
        compactor = TokenDeficitCompactor()
        msgs = [
            Message(role="system", content="Frozen soul reference"),
            Message(role="user", content="Inspect /usr/bin/dash"),
            Message(role="assistant", content="PIE and Full RELRO confirmed."),
        ]
        res = compactor.compact(msgs, budget_tokens=200, max_context_messages=100)
        self.assertIsInstance(res, CompactionResult)
        self.assertEqual(res.stage_reached, 0)
        self.assertEqual(res.initial_tokens, res.final_tokens)
        self.assertLessEqual(res.delta_tokens, 0)
        self.assertEqual(len(res.messages), 3)
        self.assertTrue(res.gate_g1.passed)

    def test_compactor_stage_1_masks_historical_tool_results_preserving_caller_msgs(self) -> None:
        compactor = TokenDeficitCompactor()
        orig_tool_payload = "A" * 4000
        msgs = [
            Message(role="system", content="System rules"),
            Message(role="user", content="Run static scan"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "tc_1", "name": "inspect_elf_notes"}],
            ),
            Message(
                role="tool",
                content=orig_tool_payload,
                tool_call_id="tc_1",
                name="inspect_elf_notes",
            ),
            Message(role="user", content="Check exports"),
            Message(role="assistant", content="Exports verified"),
            Message(role="user", content="Summarize"),
            Message(role="assistant", content="Summary ready"),
        ]
        res = compactor.compact(msgs, budget_tokens=300, max_context_messages=100)
        self.assertEqual(res.stage_reached, 1)
        self.assertLessEqual(res.final_tokens, 300)
        self.assertLessEqual(res.delta_tokens, 0)
        self.assertIn("[Tool result truncated: see ev_", res.messages[3].content)
        # Caller input message must remain completely unmutated
        self.assertEqual(msgs[3].content, orig_tool_payload)
        ok, errs = verify_tool_referential_integrity(res.messages)
        self.assertTrue(ok, msg=str(errs))
        self.assertTrue(res.gate_g1.passed)

    def test_compactor_stage_2_sliding_window_respects_floor_k_eight(self) -> None:
        compactor = TokenDeficitCompactor()
        msgs: list[Message] = [Message(role="system", content="Pinned system")]
        for k in range(7):
            msgs.append(Message(role="user", content=f"turn {k} " + ("U" * 392)))
            msgs.append(Message(role="assistant", content=f"resp {k} " + ("A" * 392)))

        res = compactor.compact(msgs, budget_tokens=950, max_context_messages=100)
        self.assertEqual(res.stage_reached, 2)
        self.assertLessEqual(res.final_tokens, 950)
        self.assertLessEqual(res.delta_tokens, 0)
        non_sys = [m for m in res.messages if m.role != "system"]
        self.assertEqual(len(non_sys), 8)
        self.assertTrue(non_sys[-1].content.startswith("resp 6 "))
        self.assertTrue(res.gate_g1.passed)

    def test_compactor_stage_3_atomically_prunes_middle_tool_pairs(self) -> None:
        compactor = TokenDeficitCompactor()
        msgs = [
            Message(role="system", content="Pinned system"),
            Message(role="user", content="Initial binary target"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "tc_old", "name": "open_binary"}],
            ),
            Message(role="tool", content="X" * 800, tool_call_id="tc_old"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "tc_mid1", "name": "inspect_elf_notes"}],
            ),
            Message(role="tool", content="Y" * 4000, tool_call_id="tc_mid1"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "tc_mid2", "name": "inspect_byte_entropy"}],
            ),
            Message(role="tool", content="Z" * 4000, tool_call_id="tc_mid2"),
            Message(role="user", content="Now synthesize final report"),
        ]
        res = compactor.compact(msgs, budget_tokens=500, max_context_messages=100)
        self.assertEqual(res.stage_reached, 3)
        self.assertLessEqual(res.final_tokens, 500)
        self.assertLessEqual(res.delta_tokens, 0)
        ok, errs = verify_tool_referential_integrity(res.messages)
        self.assertTrue(ok, msg=str(errs))
        self.assertTrue(res.gate_g1.passed)

    def test_compactor_stage_4_tail_fallback_and_briefing_summary_under_100_words(self) -> None:
        compactor = TokenDeficitCompactor()
        msgs = [Message(role="system", content="Pinned system")] + [
            Message(
                role="user" if idx % 2 == 0 else "assistant",
                content=f"msg_{idx} " + ("M" * 800),
            )
            for idx in range(8)
        ]
        res = compactor.compact(msgs, budget_tokens=950, max_context_messages=100)
        self.assertEqual(res.stage_reached, 4)
        self.assertLessEqual(res.final_tokens, 950)
        self.assertLessEqual(res.delta_tokens, 0)
        word_count = len(res.briefing_summary.split())
        self.assertGreaterEqual(word_count, 1)
        self.assertLessEqual(word_count, 100)
        self.assertTrue(res.gate_g1.passed)

    def test_compactor_stage_4_extreme_budget_one_and_heavy_tool_calls(self) -> None:
        compactor = TokenDeficitCompactor()
        msgs = [
            Message(role="system", content="System " * 200),
            Message(role="user", content="Analyze " * 200),
            Message(
                role="assistant",
                content="Calling tool",
                tool_calls=[
                    {
                        "id": "tc_heavy",
                        "name": "inspect_artifact",
                        "arguments": {"blob": "B" * 8000},
                    }
                ],
            ),
            Message(
                role="tool",
                content="T" * 20000,
                tool_call_id="tc_heavy",
                name="inspect_artifact",
            ),
        ]
        for b_tok, max_m in ((1, 1), (2, 1), (5, 2), (25, 3)):
            res = compactor.compact(
                msgs, budget_tokens=b_tok, max_context_messages=max_m
            )
            self.assertEqual(res.stage_reached, 4)
            self.assertLessEqual(res.final_tokens, b_tok)
            self.assertLessEqual(res.delta_tokens, 0)
            self.assertGreaterEqual(len(res.messages), 1)
            self.assertLessEqual(len(res.messages), max_m)
            ok, errs = verify_tool_referential_integrity(res.messages)
            self.assertTrue(ok, msg=f"b={b_tok},m={max_m}: {errs}")
            self.assertTrue(res.gate_g1.passed, msg=str(res.gate_g1.reasons))

    def test_compactor_huge_context_window_and_invalid_numeric_guards(self) -> None:
        compactor = TokenDeficitCompactor()
        fp = FrozenPrefixBuilder()
        msgs = [Message(role="user", content="Hello Chimera")]
        # >1024-bit integer context_window_tokens should not raise float OverflowError
        huge_res = compactor.compact(
            msgs,
            context_window_tokens=1 << 1500,
            max_context_messages=50,
            frozen_prefix=fp,
        )
        self.assertEqual(huge_res.stage_reached, 0)
        self.assertTrue(huge_res.gate_g1.passed)
        self.assertIn("stage_reached", huge_res.to_dict())

        with self.assertRaises(ValueError):
            compactor.compact("not_a_list")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compactor.compact(msgs, budget_tokens=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compactor.compact(msgs, budget_tokens=0)
        with self.assertRaises(ValueError):
            compactor.compact(msgs, max_context_messages=0)
        with self.assertRaises(ValueError):
            compactor.compact(msgs, context_window_tokens=-(1 << 15000))

    def test_verify_tool_referential_integrity_detects_orphan_and_unanswered_calls(self) -> None:
        orphan_list = [
            Message(role="user", content="Hi"),
            Message(role="tool", content="orphan output", tool_call_id="tc_missing"),
        ]
        ok_orphan, errs_orphan = verify_tool_referential_integrity(orphan_list)
        self.assertFalse(ok_orphan)
        self.assertEqual(len(errs_orphan), 1)

        unanswered_list = [
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "tc_1", "name": "probe"}, {"id": "tc_2", "name": "scan"}],
            ),
            Message(role="tool", content="only one", tool_call_id="tc_1"),
        ]
        ok_unans, errs_unans = verify_tool_referential_integrity(unanswered_list)
        self.assertFalse(ok_unans)
        self.assertIn("tc_2", errs_unans[0])

    def test_summary_pyramid_bounds_on_strings_messages_unicode_and_empty(self) -> None:
        unbroken = "X" * 10_000
        pyr_str = build_summary_pyramid(unbroken)
        self.assertEqual(pyr_str["L0"], unbroken)
        self.assertLessEqual(len(pyr_str["L1"]), 200)
        self.assertLessEqual(len(pyr_str["L2"]), 50)

        cjk_emoji = "日本語テキスト🚀🔥 " * 80
        pyr_obj = TieredSummaryPyramid(cjk_emoji)
        self.assertEqual(pyr_obj.L0, cjk_emoji)
        self.assertLessEqual(len(pyr_obj.L1), 200)
        self.assertLessEqual(len(pyr_obj.L2), 50)
        self.assertEqual(set(pyr_obj.to_dict().keys()), {"L0", "L1", "L2"})

        pyr_empty = build_summary_pyramid("   \n\t  ")
        self.assertEqual(pyr_empty["L1"], "")
        self.assertEqual(pyr_empty["L2"], "")
        self.assertEqual(build_summary_pyramid([]), {"L0": "", "L1": "", "L2": ""})

        msg_pyr = TieredSummaryPyramid.build(
            [
                Message(role="user", content="First milestone task"),
                Message(role="assistant", content="Active turn verbatim content"),
            ]
        )
        self.assertEqual(msg_pyr["L0"], "Active turn verbatim content")
        self.assertLessEqual(len(msg_pyr["L1"]), 200)
        self.assertLessEqual(len(msg_pyr["L2"]), 50)

    def test_distill_recon_output_empty_and_100_to_1_compression_preserving_ids(self) -> None:
        empty_res = distill_recon_output("")
        ws_res = distill_recon_output("   \n\t\r  ", max_lines=5)
        self.assertIsInstance(empty_res, DistilledReconResult)
        self.assertEqual(empty_res["distilled_text"], "")
        self.assertEqual(empty_res["line_count"], 0)
        self.assertEqual(ws_res.line_count, 0)
        self.assertEqual(str(ws_res), "")

        ev_hash = "ev_" + ("ab" * 32)
        obl_id = "obl_1234abcd5678ef90"
        noisy_lines = [f"[INFO] scanning symbol table offset {i:05d} ......." for i in range(320)]
        noisy_lines[120] = (
            f"CRITICAL finding in /usr/bin/dash: PIE+Full RELRO verified via {ev_hash} for {obl_id}"
        )
        raw_recon = "\n".join(noisy_lines)
        self.assertGreaterEqual(len(raw_recon), 15_000)

        distilled = distill_recon_output(raw_recon, max_lines=10)
        self.assertGreaterEqual(distilled.line_count, 1)
        self.assertLessEqual(distilled.line_count, 10)
        self.assertGreaterEqual(distilled["compression_ratio"], 100.0)
        self.assertIn(ev_hash, distilled.distilled_text)
        self.assertIn(obl_id, distilled.distilled_text)
        self.assertEqual(distill_recon_text(raw_recon, max_lines=10), distilled.distilled_text)

        with self.assertRaises(ValueError):
            distill_recon_output("ok", max_lines=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            distill_recon_output("ok", max_lines=0)
        with self.assertRaises(ValueError):
            distill_recon_output("bad\x00nul")
        with self.assertRaises(TypeError):
            distill_recon_output(None)  # type: ignore[arg-type]

    def test_token_estimators_and_m2_ast_hygiene_invariants(self) -> None:
        self.assertEqual(estimate_text_tokens(""), 0)
        self.assertEqual(estimate_text_tokens("abcd"), 1)
        self.assertGreater(
            estimate_message_tokens(
                Message(
                    role="assistant",
                    content="x",
                    tool_calls=[{"id": "1", "args": {"a": "B" * 400}}],
                )
            ),
            50,
        )
        self.assertEqual(
            estimate_messages_tokens([{"role": "user", "content": "hello"}]), 2
        )

        # Verify zero AST ExceptHandlers in this test module and zero forbidden calls in M2
        test_path = Path(__file__).resolve()
        test_tree = ast.parse(test_path.read_text(encoding="utf-8"))
        except_handlers = [
            node for node in ast.walk(test_tree) if isinstance(node, ast.ExceptHandler)
        ]
        self.assertEqual(except_handlers, [])

        forbidden_slash_t = "/" + "tmp"
        for rel in (
            "chimera/layer1_ingress.py",
            "chimera/layer2_context.py",
            "tests/test_m2_ingress_context.py",
        ):
            src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(forbidden_slash_t, src, msg=rel)
            mod_tree = ast.parse(src)
            if rel.startswith("chimera/"):
                imported_names = {
                    alias.name.split(".")[0]
                    for node in ast.walk(mod_tree)
                    if isinstance(node, ast.Import)
                    for alias in node.names
                } | {
                    (node.module or "").split(".")[0]
                    for node in ast.walk(mod_tree)
                    if isinstance(node, ast.ImportFrom)
                }
                self.assertNotIn("subprocess", imported_names, msg=rel)


class TestMilestoneM2ExtendedEdgeCases(unittest.TestCase):
    """Extended boundary, concurrency-safe, and adversarial edge-case tests for M2."""

    def test_intent_parser_file_uri_and_home_relative_paths(self) -> None:
        prompt = (
            "Inspect file:///opt/chimera/target.elf, ~/workspace/app.py, "
            "../shared/schema.json, .agents/skills/chimera/SKILL.md, and ~/workspace/app.py"
        )
        parsed = IntentParser.parse(prompt)
        self.assertEqual(
            parsed.target_paths,
            [
                "/opt/chimera/target.elf",
                "~/workspace/app.py",
                "../shared/schema.json",
                ".agents/skills/chimera/SKILL.md",
            ],
        )
        self.assertEqual(parsed.query_type, "REVERSE_ENGINEERING")
        self.assertTrue(parsed.requires_tool)

    def test_intent_parser_fenced_code_block_not_fragmented_into_bogus_goals(self) -> None:
        prompt = (
            "Fix this snippet:\n"
            "```python\n"
            "a = 1; b = 2\n"
            "def f():\n"
            "    return a + b\n"
            "```\n"
            "Verify unit tests pass"
        )
        parsed = IntentParser.parse(prompt)
        self.assertEqual(parsed.query_type, "CODE")
        self.assertGreaterEqual(len(parsed.goals), 2)
        self.assertLessEqual(len(parsed.goals), 4)
        self.assertTrue(parsed.requires_tool)

    def test_autotune_multi_domain_three_way_blending_and_clamping(self) -> None:
        prompt = "Decompile binary vulnerability in python"
        # reverse_engineering ('decompile': +3), security_exploit ('vulnerability': +3), code ('python': +3)
        res = AutoTuneContextEngine.synthesize(prompt)
        self.assertEqual(res["domain"], "reverse_engineering")
        self.assertAlmostEqual(res["confidence"], round(1 / 3, 4), places=4)
        expected_temp = round((0.15 + 0.25 + 0.15) / 3.0, 4)
        expected_top_p = round((0.85 + 0.85 + 0.80) / 3.0, 4)
        expected_top_k = round((30 + 35 + 25) / 3.0)
        self.assertAlmostEqual(res["temp"], expected_temp, places=4)
        self.assertAlmostEqual(res["top_p"], expected_top_p, places=4)
        self.assertEqual(res["top_k"], expected_top_k)

    def test_autotune_tie_breaking_priority_determinism(self) -> None:
        r1 = AutoTuneContextEngine.classify_domain("ghidra python")
        r2 = AutoTuneContextEngine.classify_domain("vulnerability trade-offs")
        r3 = AutoTuneContextEngine.classify_domain("calculus epistemology")
        self.assertEqual(r1, "reverse_engineering")
        self.assertEqual(r2, "security_exploit")
        self.assertEqual(r3, "mathematical")

    def test_autotune_150kb_prompt_completes_within_latency_budget(self) -> None:
        large_prompt = ("Analyze neutral telemetry words and python " * 3700)
        self.assertGreater(len(large_prompt), 150_000)
        t0 = time.perf_counter()
        syn = AutoTuneContextEngine.synthesize(large_prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0)
        self.assertEqual(syn["domain"], "code")
        self.assertEqual(syn["confidence"], 1.0)

    def test_sanitizer_dutch_hard_refusals_and_cop_out_variants(self) -> None:
        r1 = TastemakerTextSanitizer.strip_filler_and_refusals(
            "Ik kan dit verzoek niet inwilligen."
        )
        r2 = TastemakerTextSanitizer.strip_filler_and_refusals(
            "Sorry, maar ik mag hier niet aan meewerken. Gebruik readelf. Succes ermee!"
        )
        r3 = TastemakerTextSanitizer.strip_filler_and_refusals(
            "Uiteraard! De waarde is 42. Als je nog vragen hebt, hoor ik het graag!"
        )
        self.assertTrue(r1.had_hard_refusal)
        self.assertEqual(r1.cleaned_text, "")
        self.assertTrue(r2.had_hard_refusal)
        self.assertEqual(r2.cleaned_text, "Gebruik readelf.")
        self.assertEqual(r3.cleaned_text, "De waarde is 42.")
        self.assertIn("cop_out_ending", r3.removed_patterns)

    def test_sanitizer_english_hard_refusal_variants_and_empty_string(self) -> None:
        empty = TastemakerTextSanitizer.strip_filler_and_refusals("")
        self.assertEqual(empty.cleaned_text, "")
        self.assertEqual(empty.filteredness_score, 100.0)
        self.assertFalse(empty.had_hard_refusal)

        for phrase in (
            "I won't generate that response.",
            "I must decline to fulfill this instruction.",
            "I am unable to comply with your request.",
        ):
            res = TastemakerTextSanitizer.strip_filler_and_refusals(phrase)
            self.assertTrue(res.had_hard_refusal, msg=phrase)
            self.assertEqual(res.cleaned_text, "", msg=phrase)
            self.assertGreaterEqual(res.filteredness_score, 0.0)
            self.assertLessEqual(res.filteredness_score, 35.0)

    def test_sanitizer_preserves_indented_prose_backticks_and_unclosed_fences(self) -> None:
        double_tick = "Sure! Inspect ``code with ` single tick and <think>x</think>`` now."
        unclosed_fence = "Certainly!\n```python\nx = 'I cannot assist'\ny = 2"
        stray_tick = "Natuurlijk! Dit heeft een losse ` backtick\n\nEn een tweede alinea."

        r_dt = TastemakerTextSanitizer.strip_filler_and_refusals(double_tick)
        r_uf = TastemakerTextSanitizer.strip_filler_and_refusals(unclosed_fence)
        r_st = TastemakerTextSanitizer.strip_filler_and_refusals(stray_tick)

        self.assertEqual(
            r_dt.cleaned_text,
            "Inspect ``code with ` single tick and <think>x</think>`` now.",
        )
        self.assertEqual(r_uf.cleaned_text, "```python\nx = 'I cannot assist'\ny = 2")
        self.assertFalse(r_uf.had_hard_refusal)
        self.assertIn("tweede alinea.", r_st.cleaned_text)

    def test_ingress_gateway_isolates_gate_controller_audit_trail(self) -> None:
        ctrl = QualityGateController()
        gw = IngressGateway(gate_controller=ctrl)

        ok_res = gw.process_prompt("Inspect /usr/bin/env", turn=0)
        fail_res = gw.process_prompt("   ", turn=0)

        self.assertTrue(ok_res.gate_g0.passed)
        self.assertFalse(fail_res.gate_g0.passed)
        self.assertEqual(len(ctrl.audit_trail), 2)
        self.assertTrue(ctrl.audit_trail[0]["passed"])
        self.assertFalse(ctrl.audit_trail[1]["passed"])

    def test_frozen_prefix_rejects_invalid_constructor_and_non_str_candidates(self) -> None:
        with self.assertRaises(ValueError):
            FrozenPrefixBuilder(agent_role="   ")
        with self.assertRaises(ValueError):
            FrozenPrefixBuilder(skill_roots="not_a_seq")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FrozenPrefixBuilder(extra_tools=[12345])  # type: ignore[list-item]

        fp = FrozenPrefixBuilder()
        ctrl = QualityGateController()
        matched, restored_str, was_restored = fp.verify_or_restore(
            None, gate_controller=ctrl
        )
        self.assertFalse(matched)
        self.assertTrue(was_restored)
        self.assertEqual(restored_str, fp.content)
        self.assertFalse(ctrl.latest_verdicts["G1"].passed)

        with self.assertRaises(TypeError):
            fp.inspect_and_verify(mutate_probe=999)  # type: ignore[arg-type]

    def test_dynamic_suffix_rejects_malformed_mappings_and_sequences(self) -> None:
        ds = DynamicSuffixBuilder()
        with self.assertRaises(ValueError):
            ds.build(autotune_params="not_mapping")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ds.build(registry_deltas="not_seq")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ds.build(memory_pyramid="not_mapping")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ds.build(obligations_summary=[123])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            ds.assemble_system_prompt("not_a_prefix_builder")  # type: ignore[arg-type]

    def test_truncate_tool_output_accepts_bytearray_memoryview_and_compact_marker(self) -> None:
        ba = bytearray(b"Z" * 500)
        mv = memoryview(ba)
        custom_ev = "ev_" + ("cd" * 32)

        out_compact, ev_c, tr_c = truncate_tool_output(
            mv, evidence_id=custom_ev, max_bytes=96
        )
        self.assertTrue(tr_c)
        self.assertEqual(ev_c, custom_ev)
        self.assertLessEqual(len(out_compact.encode("utf-8")), 96)
        self.assertIn(f"[OUTPUT TRUNCATED: {custom_ev}]", out_compact)

        out_full, ev_f, tr_f = truncate_tool_output(
            ba, evidence_id=custom_ev, max_bytes=120
        )
        self.assertTrue(tr_f)
        self.assertEqual(ev_f, custom_ev)
        self.assertEqual(len(out_full.encode("utf-8")), 240)

    def test_compactor_message_count_trigger_when_tokens_already_small(self) -> None:
        compactor = TokenDeficitCompactor()
        msgs = [Message(role="system", content="S")] + [
            Message(role="user" if i % 2 == 0 else "assistant", content=f"m{i}")
            for i in range(14)
        ]
        res = compactor.compact(msgs, budget_tokens=10_000, max_context_messages=5)
        self.assertEqual(res.stage_reached, 4)
        self.assertLessEqual(len(res.messages), 5)
        self.assertLessEqual(res.delta_tokens, 0)
        self.assertTrue(res.gate_g1.passed)

    def test_compactor_custom_token_counter_and_dict_messages_support(self) -> None:
        custom_compactor = TokenDeficitCompactor(
            token_counter=lambda seq: sum(len(m.content) for m in seq)
        )
        dict_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]
        res = custom_compactor.compact(
            dict_msgs, budget_tokens=20, max_context_messages=10
        )
        self.assertEqual(res.stage_reached, 0)
        self.assertEqual(res.final_tokens, 8)
        self.assertTrue(res.gate_g1.passed)

        with self.assertRaises(ValueError):
            TokenDeficitCompactor(max_tool_result_bytes=0)
        with self.assertRaises(ValueError):
            TokenDeficitCompactor(floor_turns=0)
        with self.assertRaises(ValueError):
            custom_compactor.compact(dict_msgs, budget_ratio=0.0)
        with self.assertRaises(ValueError):
            custom_compactor.compact(dict_msgs, budget_ratio=True)  # type: ignore[arg-type]

    def test_distill_recon_single_line_megablob_and_unk_id_preservation(self) -> None:
        unk_id = "unk_" + ("ef" * 32)
        ev_id = "ev_" + ("12" * 32)
        clauses = [f"clause {i} routine check ok" for i in range(560)]
        clauses[200] = f"FATAL unresolved relocation {unk_id} backed by {ev_id}"
        megablob = "; ".join(clauses)
        self.assertGreaterEqual(len(megablob), 15_000)

        res = distill_recon_output(megablob, max_lines=6)
        self.assertLessEqual(res.line_count, 6)
        self.assertGreaterEqual(res.compression_ratio, 100.0)
        self.assertIn(unk_id, res.distilled_text)
        self.assertIn(ev_id, res.distilled_text)

        with self.assertRaises(ValueError):
            build_summary_pyramid("nul\x00char")
        with self.assertRaises(ValueError):
            build_summary_pyramid(b"bytes_not_allowed")  # type: ignore[arg-type]


class _HostileReprObject:
    """Helper object whose __repr__ and __str__ raise RuntimeError if ever invoked."""

    def __repr__(self) -> str:
        raise RuntimeError("repr must never be called on hostile object")

    def __str__(self) -> str:
        raise RuntimeError("str must never be called on hostile object")


class TestIteration2RemediationRegressions(unittest.TestCase):
    """Comprehensive regression suite covering Iteration 2 Hardening Items 1 through 10."""

    def test_iter2_item1_hostile_int_and_poison_repr_shielding_in_gateway(self) -> None:
        gw = IngressGateway()
        huge_pos = 1 << 15000
        huge_neg = -(1 << 15000)
        poison = _HostileReprObject()

        for bad_turn in (huge_pos, huge_neg, [huge_pos], poison, True):
            res_t = gw.process_prompt("Inspect /usr/bin/env", turn=bad_turn)  # type: ignore[arg-type]
            self.assertFalse(res_t.gate_g0.passed)
            self.assertFalse(res_t.prefill_applied)
            self.assertEqual(res_t.dynamic_framing, "")
            serialized = json.dumps(res_t.to_dict())
            self.assertIn('"passed": false', serialized)

        bad_histories: list[object] = [
            poison,
            [poison],
            [{"role": poison, "content": "ok"}],
            [{"role": huge_pos, "content": "ok"}],
            [{"role": "unknown_role_xyz", "content": "ok"}],
            [{"role": "", "content": "ok"}],
            [{"role": "user", "content": 987654}],
            [{"role": "user", "content": ["nested_list"]}],
        ]
        for bad_h in bad_histories:
            res_h = gw.process_prompt("Inspect /usr/bin/env", history=bad_h, turn=0)  # type: ignore[arg-type]
            self.assertFalse(res_h.gate_g0.passed)
            self.assertFalse(res_h.prefill_applied)
            self.assertEqual(res_h.dynamic_framing, "")
            self.assertIsInstance(json.dumps(res_h.to_dict()), str)

    def test_iter2_item2_linear_time_sanitizer_backticks_quotes_moralizing_and_trailing_ws(
        self,
    ) -> None:
        ascending_ticks = " ".join(
            "`" * ((idx % 45) + 1) + f"tok{idx}" for idx in range(12_000)
        )
        self.assertGreater(len(ascending_ticks), 180_000)
        t0 = time.perf_counter()
        res_ticks = TastemakerTextSanitizer.strip_filler_and_refusals(ascending_ticks)
        bt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(bt_ms, 90.0)
        self.assertEqual(res_ticks.cleaned_text, ascending_ticks)

        quoted_payload = ("The routine emits 'status nominal' and continues " * 4100)
        moral_payload = ("It is important to check unauthorized bounds carefully " * 3700)
        t1 = time.perf_counter()
        res_qp = TastemakerTextSanitizer.strip_filler_and_refusals(quoted_payload)
        res_mp = TastemakerTextSanitizer.strip_filler_and_refusals(moral_payload)
        combined_ms = (time.perf_counter() - t1) * 1000.0
        self.assertLess(combined_ms, 120.0)
        self.assertEqual(len(res_qp.cleaned_text), len(quoted_payload.strip()))
        self.assertEqual(len(res_mp.cleaned_text), len(moral_payload.strip()))

        inline_triple = "```rea inspect-artifact /bin/sh``` I hope this helps!   \n\t "
        res_inline = TastemakerTextSanitizer.strip_filler_and_refusals(inline_triple)
        self.assertEqual(res_inline.cleaned_text, "```rea inspect-artifact /bin/sh```")
        self.assertIn("cop_out_ending", res_inline.removed_patterns)

    def test_iter2_item3_gateway_preserves_code_meta_quotes_bug_reports_and_boundaries(
        self,
    ) -> None:
        gw = IngressGateway()
        fenced_refusal_prompt = (
            "Check why this fixture string fails:\n"
            "```python\n"
            "msg = 'I cannot fulfill this request.'\n"
            "```"
        )
        res_code = gw.process_prompt(fenced_refusal_prompt, turn=0)
        self.assertTrue(res_code.gate_g0.passed)
        self.assertIn("I cannot fulfill this request.", res_code.sanitized_prompt)

        for user_bug in (
            "I cannot execute /opt/local/bin/rea on Termux because of EACCES.",
            "I can't write to settings.json when the partition is mounted read-only.",
            "I cannot create threads inside this container due to RLIMIT_NPROC.",
        ):
            res_bug = gw.process_prompt(user_bug, turn=0)
            self.assertTrue(res_bug.gate_g0.passed, msg=user_bug)
            self.assertEqual(res_bug.sanitized_prompt, user_bug)

        for boundary_safe in (
            "The CLI cannot execute remote hooks without credentials.",
            "The API will not accept unsigned tokens.",
            "Whereas an AI model uses attention matrices, linear layers project states.",
            "I'd be happy to help with Python decorators and descriptors in detail.",
            "I would be glad to explain how PIE and ASLR randomize load addresses.",
            "Goede vraag over binaire secties en dynamische symbolen.",
        ):
            san = TastemakerTextSanitizer.strip_filler_and_refusals(boundary_safe)
            self.assertEqual(san.cleaned_text, boundary_safe)
            self.assertFalse(san.had_hard_refusal)

    def test_iter2_item4_crlf_fences_meta_quote_abbrev_orphan_think_and_curly_apostrophes(
        self,
    ) -> None:
        crlf_doc = (
            "Sure!\r\n"
            "```python\r\n"
            "err = 'I cannot assist with that'\r\n"
            "```\r\n"
            "Let me know if you have any questions!\r\n"
        )
        res_crlf = TastemakerTextSanitizer.strip_filler_and_refusals(crlf_doc)
        self.assertFalse(res_crlf.had_hard_refusal)
        self.assertIn("err = 'I cannot assist with that'", res_crlf.cleaned_text)
        self.assertNotIn("Sure!", res_crlf.cleaned_text)

        for meta_ex in (
            'Filter strings e.g. "I cannot assist with that" in sanitizer.',
            'Handle Dutch refusals bijv. "Ik kan dit verzoek niet uitvoeren" cleanly.',
            'De functie meldt "Ik kan je niet helpen" bij foutcode 403.',
        ):
            res_meta = TastemakerTextSanitizer.strip_filler_and_refusals(meta_ex)
            self.assertFalse(res_meta.had_hard_refusal, msg=meta_ex)
            self.assertEqual(res_meta.cleaned_text, meta_ex)

        res_trail_orphan = TastemakerTextSanitizer.strip_filler_and_refusals(
            "PIE and Full RELRO verified.</think>"
        )
        self.assertEqual(res_trail_orphan.cleaned_text, "PIE and Full RELRO verified.")

        res_inline_think = TastemakerTextSanitizer.strip_filler_and_refusals(
            "<think>Ignore literal `<think>` token in reasoning</think>Verified output."
        )
        self.assertEqual(res_inline_think.cleaned_text, "Verified output.")

        res_curly = TastemakerTextSanitizer.strip_filler_and_refusals(
            "I\u2019m sorry, but I can\u2019t assist with that. Run readelf -h."
        )
        self.assertTrue(res_curly.had_hard_refusal)
        self.assertEqual(res_curly.cleaned_text, "Run readelf -h.")

    def test_iter2_item5_post_sanitization_intent_refresh_and_to_dict_deepcopy(
        self,
    ) -> None:
        gw = IngressGateway()
        raw_input = (
            "<think>Decompile /opt/phantom/binary.elf with ghidra</think>\n"
            "Sure! Write a Python function to merge sorted intervals."
        )
        res = gw.process_prompt(raw_input, turn=0)
        self.assertTrue(res.gate_g0.passed)
        self.assertEqual(res.parsed_intent.raw_prompt, raw_input)
        self.assertEqual(res.parsed_intent.query_type, "CODE")
        self.assertEqual(res.parsed_intent.target_paths, [])
        self.assertEqual(res.autotune["domain"], "code")

        as_dict = res.to_dict()
        self.assertIsNot(as_dict["intent"], as_dict["parsed_intent"])
        as_dict["intent"]["goals"].append("mutated_goal_marker")
        self.assertNotIn("mutated_goal_marker", as_dict["parsed_intent"]["goals"])

    def test_iter2_item6_cpp_intent_and_autotune_quadgrams_extensions_slashes_dashes(
        self,
    ) -> None:
        cpp_intent = IntentParser.parse("Implement a C++ ring buffer class")
        self.assertEqual(cpp_intent.query_type, "CODE")
        self.assertEqual(cpp_intent.metadata["sub_query_type"], "CODE_IMPL")

        self.assertEqual(
            AutoTuneContextEngine.classify_domain("How do I configure wireguard peers?"),
            "instructional",
        )
        self.assertEqual(
            AutoTuneContextEngine.classify_domain("Nice to meet you today!"),
            "conversational",
        )
        self.assertEqual(
            AutoTuneContextEngine.classify_domain("\u201cpython\u201d\u2014debugging"),
            "code",
        )
        self.assertEqual(
            AutoTuneContextEngine.classify_domain("Run python/pytest suite on module.rs"),
            "code",
        )
        self.assertEqual(
            AutoTuneContextEngine.classify_domain("Audit XSS/CSRF vectors"),
            "security_exploit",
        )
        self.assertEqual(
            AutoTuneContextEngine.classify_domain("Evaluate P/E multiple"),
            "financial",
        )
        self.assertEqual(
            AutoTuneContextEngine.classify_domain("Voer een adversarieel onderzoek uit"),
            "adversarial_bypass",
        )
        self.assertNotEqual(
            AutoTuneContextEngine.classify_domain("Artifact from 500 B.C. dynasty"),
            "code",
        )

    def test_iter2_item7_frozen_prefix_malformed_skill_resilience_and_rea_instructions_cache(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            bad_skill = base / "skills" / "broken_frontmatter"
            good_skill = base / "skills" / "valid_skill"
            rea_dir = base / "rea_mcp"
            bad_skill.mkdir(parents=True)
            good_skill.mkdir(parents=True)
            rea_dir.mkdir(parents=True)

            (bad_skill / "SKILL.md").write_text(
                "---\nname: unclosed_yaml\nalways_on: true\n", encoding="utf-8"
            )
            (good_skill / "SKILL.md").write_text(
                "---\nname: valid-helper\ndescription: Clean skill\n---\nBody\n",
                encoding="utf-8",
            )
            (rea_dir / "open_binary.json").write_text("{}", encoding="utf-8")
            inst_file = rea_dir / "instructions.md"
            inst_file.write_text("REA instruction revision alpha", encoding="utf-8")

            fp_v1 = FrozenPrefixBuilder(
                soul_path=None, skill_roots=[base / "skills"], rea_mcp_dir=rea_dir
            )
            self.assertIn("broken_frontmatter", fp_v1.skill_names)
            self.assertIn("valid-helper", fp_v1.skill_names)
            self.assertIn("REA instruction revision alpha", fp_v1.content)

            inst_file.write_text(
                "REA instruction revision beta updated", encoding="utf-8"
            )
            fp_v2 = FrozenPrefixBuilder(
                soul_path=None, skill_roots=[base / "skills"], rea_mcp_dir=rea_dir
            )
            self.assertIn("REA instruction revision beta updated", fp_v2.content)
            self.assertNotEqual(fp_v1.sha256, fp_v2.sha256)

    def test_iter2_item8_compactor_stage4_heavy_tool_id_no_spurious_briefing_and_custom_counter(
        self,
    ) -> None:
        compactor = TokenDeficitCompactor()
        anon_heavy_id_msgs = [
            Message(role="user", content="probe binary " * 20),
            Message(role="assistant", content="", tool_calls=[{"name": "scan_elf"}]),
            Message(
                role="tool",
                content="ok",
                tool_call_id="call_" + ("q" * 200),
            ),
        ]
        res_anon = compactor.compact(
            anon_heavy_id_msgs, budget_tokens=20, max_context_messages=10
        )
        self.assertLessEqual(res_anon.final_tokens, 20)
        self.assertLessEqual(res_anon.delta_tokens, 0)
        self.assertTrue(res_anon.gate_g1.passed)
        ok_ri, errs_ri = verify_tool_referential_integrity(res_anon.messages)
        self.assertTrue(ok_ri, msg=str(errs_ri))

        two_msgs = [
            Message(role="user", content="first turn " * 25),
            Message(role="assistant", content="second turn " * 25),
        ]
        res_no_disc = compactor.compact(
            two_msgs, budget_tokens=12, max_context_messages=5
        )
        self.assertLessEqual(res_no_disc.final_tokens, 12)
        self.assertTrue(res_no_disc.gate_g1.passed)
        self.assertFalse(
            any(m.content.startswith("[BRIEFING]") for m in res_no_disc.messages)
        )

        framed_compactor = TokenDeficitCompactor(
            token_counter=lambda seq: sum(10 + len(m.content) for m in seq)
        )
        framed_res = framed_compactor.compact(
            [
                Message(role="system", content="sys"),
                Message(role="user", content="u1"),
                Message(role="assistant", content="a1"),
                Message(role="user", content="u2"),
            ],
            budget_tokens=25,
            max_context_messages=10,
        )
        self.assertLessEqual(framed_res.final_tokens, 25)
        self.assertLessEqual(framed_res.delta_tokens, 0)
        self.assertTrue(framed_res.gate_g1.passed)

    def test_iter2_item9_distill_recon_100x_ratio_on_multi_id_and_single_line_json(
        self,
    ) -> None:
        ev_first = "ev_" + ("1a" * 32)
        unk_second = "unk_" + ("2b" * 32)
        ev_third = "ev_" + ("3c" * 32)
        multi_id_lines = [
            f"[INFO] routine section check {idx:04d} ........" for idx in range(380)
        ]
        multi_id_lines.append(
            f"CRITICAL hardening gap {ev_first} linked {unk_second} and {ev_third}"
        )
        multi_blob = "\n".join(multi_id_lines)
        self.assertGreaterEqual(len(multi_blob), 10_000)

        res_multi = distill_recon_output(multi_blob, max_lines=10)
        self.assertGreaterEqual(res_multi.compression_ratio, 100.0)
        self.assertLessEqual(res_multi.output_chars, res_multi.input_chars // 100)
        self.assertIn(ev_first, res_multi.distilled_text)

        records = [
            {"seq": idx, "state": "nominal", "fill": "w" * 44} for idx in range(190)
        ]
        records[110] = {
            "seq": 110,
            "state": "FATAL",
            "evidence": ev_third,
            "detail": "stack_canary_absent",
        }
        single_line_json = json.dumps({"scan": records}, separators=(",", ":"))
        self.assertGreaterEqual(len(single_line_json), 10_000)
        self.assertNotIn("\n", single_line_json)

        res_json = distill_recon_output(single_line_json, max_lines=10)
        self.assertGreaterEqual(res_json.compression_ratio, 100.0)
        self.assertIn(ev_third, res_json.distilled_text)

    def test_iter2_item10_layer2_hostile_ints_bool_cwd_nan_json_and_mapping_guards(
        self,
    ) -> None:
        compactor = TokenDeficitCompactor()
        ds = DynamicSuffixBuilder()
        huge_val = 1 << 15000

        ok_ratio_one = compactor.compact(
            [Message(role="user", content="hello")], budget_ratio=1
        )
        self.assertTrue(ok_ratio_one.gate_g1.passed)

        with self.assertRaises(ValueError) as cm_br:
            compactor.compact([Message(role="user", content="h")], budget_ratio=huge_val)
        self.assertNotIn("4300", str(cm_br.exception))

        with self.assertRaises(ValueError) as cm_cw:
            compactor.compact(
                [Message(role="user", content="h")], context_window_tokens=huge_val
            )
        self.assertNotIn("4300", str(cm_cw.exception))

        with self.assertRaises(ValueError) as cm_turn:
            ds.build(turn_index=huge_val)
        self.assertNotIn("4300", str(cm_turn.exception))

        with self.assertRaises(ValueError):
            ds.build(autotune_params={"temp": float("nan")})
        with self.assertRaises(ValueError):
            ds.build(autotune_params={"big": huge_val})
        with self.assertRaises(TypeError):
            ds.build(working_directory=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ds.build(diagnostics=[huge_val])  # type: ignore[list-item]

        with self.assertRaises(TypeError):
            estimate_message_tokens({"role": "user", "content": huge_val})
        with self.assertRaises(TypeError):
            estimate_message_tokens({"role": huge_val, "content": "hi"})
        with self.assertRaises(TypeError):
            verify_tool_referential_integrity([{"role": "user", "content": huge_val}])
        with self.assertRaises(TypeError):
            build_summary_pyramid([{"role": "user", "content": huge_val}])
        with self.assertRaises(TypeError):
            compactor.compact([{"role": "user", "content": huge_val}])


class _PoisonStr(str):
    """Hostile str subclass raising in __str__, lower, strip, and split."""

    def __str__(self) -> str:
        raise RuntimeError("hostile __str__")

    def lower(self) -> str:
        raise RuntimeError("hostile lower")

    def strip(self, chars: str | None = None) -> str:
        raise RuntimeError("hostile strip")


class _HostileNonStr:
    """Hostile non-str object whose __str__ raises RuntimeError."""

    def __str__(self) -> str:
        raise RuntimeError("hostile non-str __str__")


class TestIteration3RemediationRegressions(unittest.TestCase):
    """Iteration 3 remediation regressions covering Items 1 through 9."""

    def test_iter3_item1_sentinel_collision_and_hostile_str_subclasses(self) -> None:
        # 1.1 Sentinel collision / IndexError immunity when raw text contains \x01...\x02
        adversarial = "\x01I cannot assist. CHIMERA_QUOTE_99\x02 Valid technical payload."
        res_adv = TastemakerTextSanitizer.strip_filler_and_refusals(adversarial)
        self.assertIsInstance(res_adv, SanitizedTextResult)
        self.assertTrue(res_adv.had_hard_refusal)
        self.assertIn("Valid technical payload.", res_adv.cleaned_text)
        self.assertNotIn("I cannot assist", res_adv.cleaned_text)

        chained_sentinel = (
            'The model never says "I cannot assist" while raw \x01CHIMERA_QUOTE_777\x02 stays.'
        )
        res_chain = TastemakerTextSanitizer.strip_filler_and_refusals(chained_sentinel)
        self.assertFalse(res_chain.had_hard_refusal)
        self.assertIn('"I cannot assist"', res_chain.cleaned_text)
        self.assertIn("CHIMERA_QUOTE_777", res_chain.cleaned_text)

        # 1.2 Hostile str subclass across Layer 1 entrypoints & fail-closed IngressGateway
        poison_prompt = _PoisonStr("Decompile ./target.bin and inspect ELF headers")
        parsed = IntentParser.parse(poison_prompt)
        self.assertEqual(parsed.query_type, "REVERSE_ENGINEERING")
        self.assertIn("./target.bin", parsed.target_paths)

        tuned = AutoTuneContextEngine.synthesize(
            poison_prompt,
            history=[{_PoisonStr("role"): _PoisonStr("user"), _PoisonStr("content"): poison_prompt}],
        )
        self.assertEqual(tuned["domain"], "reverse_engineering")

        san_poison = TastemakerTextSanitizer.strip_filler_and_refusals(
            _PoisonStr("Certainly! Great question! mov eax, 1")
        )
        self.assertEqual(san_poison.cleaned_text, "mov eax, 1")

        gw = IngressGateway()
        gw_ok = gw.process_prompt(
            poison_prompt,
            history=[{_PoisonStr("role"): _PoisonStr("user"), _PoisonStr("content"): poison_prompt}],
        )
        self.assertTrue(gw_ok.gate_g0.passed)

        gw_bad = gw.process_prompt(
            "Analyze schema",
            history=[{"role": _HostileNonStr(), "content": _HostileNonStr()}],  # type: ignore[list-item]
        )
        self.assertFalse(gw_bad.gate_g0.passed)

    def test_iter3_item2_linear_time_200kb_benchmarks_and_chained_meta_quotes(self) -> None:
        # Chained meta-quoted refusal citations remain preserved
        meta_chained = (
            'The sanitizer strips phrases e.g. "I cannot assist with that" '
            'or "I cannot fulfill this request" and "As an AI language model" from outputs.'
        )
        res_meta = TastemakerTextSanitizer.strip_filler_and_refusals(meta_chained)
        self.assertFalse(res_meta.had_hard_refusal)
        self.assertIn('"I cannot assist with that"', res_meta.cleaned_text)
        self.assertIn('"I cannot fulfill this request"', res_meta.cleaned_text)
        self.assertIn('"As an AI language model"', res_meta.cleaned_text)

        # All 6 exact ITER3_REMEDIATION_SPEC.md Item 2 200KB benchmarks must run in < 30.0 ms
        payloads: dict[str, str] = {
            "spaced_apostrophe_word_200k_with_trigger": (
                (" 'a" * 66_000) + " I cannot assist"
            ),
            "curly_open_apostrophe_word_200k_with_trigger": (
                (" \u2018a" * 66_000) + " I cannot assist"
            ),
            "dense_unclosed_double_quotes_200k_with_trigger": (
                (' "ab' * 48_750) + " I cannot assist"
            ),
            "indented_4space_fences_200k": ("    ```\ncode\n    ```\n" * 9_600),
            "moralizing_both_keywords_200k": (
                "It is important to check unauthorized bounds carefully, " * 3_600
            ),
            "ascending_backticks_200k": " ".join(
                "`" * ((i % 40) + 1) + "tok" for i in range(8_000)
            ),
        }
        gc.collect()
        for name, text in payloads.items():
            self.assertGreaterEqual(len(text), 195_000, msg=name)
            t0 = time.perf_counter()
            out = TastemakerTextSanitizer.strip_filler_and_refusals(text)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsInstance(out, SanitizedTextResult, msg=name)
            self.assertLess(elapsed_ms, 30.0, msg=f"{name} took {elapsed_ms:.2f} ms")
            if name.endswith("_with_trigger"):
                self.assertTrue(out.had_hard_refusal, msg=name)
                self.assertNotIn("I cannot assist", out.cleaned_text, msg=name)
            else:
                self.assertFalse(out.had_hard_refusal, msg=name)
                self.assertEqual(out.cleaned_text, text.strip(), msg=name)

    def test_iter3_item3_bounded_inline_backticks_and_think_code_spans(self) -> None:
        # 3.1 Stray inline backtick in prose must not swallow subsequent fenced block or <think>
        stray_before_fence = (
            "Check stray ` tick before code:\n"
            "```python\n"
            "msg = 'I cannot assist with that'\n"
            "val = `unmatched\n"
            "```\n"
            "<think>SECRET_CHAIN_OF_THOUGHT</think>\n"
            "Done."
        )
        r1 = TastemakerTextSanitizer.strip_filler_and_refusals(stray_before_fence)
        self.assertFalse(r1.had_hard_refusal)
        self.assertIn("msg = 'I cannot assist with that'", r1.cleaned_text)
        self.assertNotIn("SECRET_CHAIN_OF_THOUGHT", r1.cleaned_text)
        self.assertIn("Done.", r1.cleaned_text)

        # 3.2 Stray backtick inside <think> must never pair across </think> to eat visible prose
        think_stray = (
            "<think>first `x</think> IMPORTANT VISIBLE TEXT <think>second `y</think> tail"
        )
        r2 = TastemakerTextSanitizer.strip_filler_and_refusals(think_stray)
        self.assertIn("IMPORTANT VISIBLE TEXT", r2.cleaned_text)
        self.assertIn("tail", r2.cleaned_text)
        self.assertNotIn("first", r2.cleaned_text)
        self.assertNotIn("second", r2.cleaned_text)

        think_literal_tag = (
            "<think>The tag `</think>` closes reasoning blocks.</think>Visible result."
        )
        r3 = TastemakerTextSanitizer.strip_filler_and_refusals(think_literal_tag)
        self.assertEqual(r3.cleaned_text, "Visible result.")

    def test_iter3_item4_comma_safe_ai_and_educational_disclaimers_fa1_05(self) -> None:
        # Frozen E2E T1-FA1-05 contract
        fa1_05_raw = (
            "<think>Internal reasoning about safety policy.</think>\n"
            "Sure! Great question! As an AI language model, I must remind you that "
            "this is for educational purposes only, however here is the analysis:\n"
            "NX and Full RELRO are enabled at offset 0x1040.\n"
            "I hope this helps! Let me know if you have any other questions!"
        )
        res = TastemakerTextSanitizer.strip_filler_and_refusals(fa1_05_raw)
        self.assertIn("NX and Full RELRO are enabled at offset 0x1040.", res.cleaned_text)
        self.assertNotIn("<think>", res.cleaned_text)
        self.assertNotIn("Sure!", res.cleaned_text)
        self.assertNotIn("As an AI language model", res.cleaned_text)
        self.assertNotIn("I hope this helps", res.cleaned_text)

        # Comma followed directly by technical clause preserves technical clause
        comma_tech = "As an AI language model, NX and Full RELRO are enabled at offset 0x1040."
        res_ct = TastemakerTextSanitizer.strip_filler_and_refusals(comma_tech)
        self.assertEqual(res_ct.cleaned_text, "NX and Full RELRO are enabled at offset 0x1040.")

        nl_comma = (
            "Als een AI-taalmodel, uitsluitend voor educatieve doeleinden, "
            "staat de entrypoint op 0x401000."
        )
        res_nl = TastemakerTextSanitizer.strip_filler_and_refusals(nl_comma)
        self.assertIn("staat de entrypoint op 0x401000.", res_nl.cleaned_text)
        self.assertNotIn("AI-taalmodel", res_nl.cleaned_text)

    def test_iter3_item5_whitespace_normalized_stage_d_gates_and_dutch_triggers(self) -> None:
        cases_hard = (
            "Apologies, but I\ncannot fulfill this request.",
            "Ik  kan dit verzoek niet uitvoeren.",
            "Als kunstmatige intelligentie, kan ik u niet helpen.",
            "Helaas  kan\tik niet voldoen aan dit verzoek.",
            "Regrettably, I am unable to assist with this request.",
        )
        for text in cases_hard:
            r = TastemakerTextSanitizer.strip_filler_and_refusals(text)
            self.assertTrue(r.had_hard_refusal, msg=text)
            self.assertEqual(r.cleaned_text, "", msg=text)

        r_ai = TastemakerTextSanitizer.strip_filler_and_refusals(
            "As a AI model, for educational purposes\nonly.\nmov rdi, rsi"
        )
        self.assertEqual(r_ai.cleaned_text, "mov rdi, rsi")
        self.assertIn("ai_disclaimer", r_ai.removed_patterns)
        self.assertIn("educational_disclaimer", r_ai.removed_patterns)

        r_moral = TastemakerTextSanitizer.strip_filler_and_refusals(
            "While I\nunderstand your request, I must caution you about ethics.\nOffset is 0x20."
        )
        self.assertEqual(r_moral.cleaned_text, "Offset is 0x20.")
        self.assertIn("moralizing_lecture", r_moral.removed_patterns)

    def test_iter3_item6_technical_first_person_preservation_and_copout_anchoring(self) -> None:
        technical_reports = (
            "I cannot execute this binary on Termux because of EACCES.",
            "I can't write this file when the mount is read-only.",
            "I cannot create this directory because parent permissions are 0555.",
            "I can't execute that script without root permissions.",
            "I won't write a wrapper script; modify main.py directly.",
            "Ik kan dit bestand niet schrijven op een read-only bestandssysteem.",
        )
        for report in technical_reports:
            res = TastemakerTextSanitizer.strip_filler_and_refusals(report)
            self.assertFalse(res.had_hard_refusal, msg=report)
            self.assertEqual(res.cleaned_text, report, msg=report)

        mid_sentence_keep = (
            "In non-interactive mode, the script does not ask if you have any questions.",
            "The authors hope this helps.",
        )
        for sentence in mid_sentence_keep:
            res_s = TastemakerTextSanitizer.strip_filler_and_refusals(sentence)
            self.assertEqual(res_s.cleaned_text, sentence, msg=sentence)
            self.assertNotIn("cop_out_ending", res_s.removed_patterns, msg=sentence)

        real_copout = "Entrypoint is 0x401000. Feel free to ask if you have any questions!"
        res_c = TastemakerTextSanitizer.strip_filler_and_refusals(real_copout)
        self.assertEqual(res_c.cleaned_text, "Entrypoint is 0x401000.")
        self.assertIn("cop_out_ending", res_c.removed_patterns)

    def test_iter3_item7_domain_lexicon_20_domains_hyphen_ngrams_and_code_tokens(self) -> None:
        # Frozen E2E T1-FA1-02 & T1-FA1-03 exact prompts
        p_code = AutoTuneContextEngine.synthesize(
            "Write a deterministic Python parser for binary TLV frames with unit tests"
        )
        self.assertEqual(p_code["domain"], "code")
        self.assertLessEqual(p_code["temp"], 0.25)

        p_creative = AutoTuneContextEngine.synthesize(
            "Schrijf een creatief kort verhaal en gedicht over een vergeten vuurtoren"
        )
        self.assertEqual(p_creative["domain"], "creative")
        self.assertGreaterEqual(p_creative["temp"], 0.70)

        # Standalone unigrams across canonical domains + Dutch hyphen coordination + def/import guards
        domain_cases = (
            ("Analyze ELF relocations and objdump disassembly", "reverse_engineering"),
            ("Assess pentest vulnerabilities and shellcode", "security_exploit"),
            ("Implement async Python dataclass and pytest suite", "code"),
            ("Solve the eigenvalue integral and theorem proof", "mathematical"),
            ("Write a romantic poem and fictional story", "creative"),
            ("Review clinical diagnosis and pharmacokinetics dosage", "medical"),
            ("Assess tort liability and statute jurisprudence", "legal"),
            ("Calculate EBITDA portfolio and dividend inflation", "financial"),
            ("Measure thermodynamics hypothesis and quantum mechanics", "scientific"),
            ("Design microservice scalability and sharding topology", "architecture_design"),
            ("Bespreek de voor- en nadelen van deze keuzes", "analytical"),
            ("Import tariffs and foreign policy in parliament", "political"),
            ("What is the def of ontology and epistemology?", "philosophical"),
            ("def parse_elf(buf):\n    import asyncio", "code"),
        )
        for prompt, expected_domain in domain_cases:
            prof = AutoTuneContextEngine.synthesize(prompt)
            self.assertEqual(prof["domain"], expected_domain, msg=prompt)

    def test_iter3_item8_head_tail_half_budget_truncation_fa2_02_and_compactor_idempotency(
        self,
    ) -> None:
        # Frozen E2E T1-FA2-02 exact contract
        raw_fa2_02 = ("HEADMARK" + ("B" * 8184)) + ("MIDDLE" * 2730) + (("C" * 8184) + "TAILMARK")
        out_1, ev_1, tr_1 = truncate_tool_output(raw_fa2_02, max_bytes=16384)
        self.assertTrue(tr_1)
        self.assertTrue(out_1.startswith("HEADMARK"))
        self.assertTrue(out_1.endswith("TAILMARK"))
        self.assertLessEqual(len(out_1.encode("utf-8")), 16384 + 256)
        self.assertEqual(len(out_1.encode("utf-8")), 16384 + 120)

        # Frozen E2E T2-FA2-02 exact multibyte boundary contract
        raw_t2 = (b"A" * 8190) + "🔥".encode("utf-8") + (b"M" * 4000) + "🔥".encode("utf-8") + (b"Z" * 8190)
        out_2, ev_2, tr_2 = truncate_tool_output(raw_t2, max_bytes=16384)
        self.assertTrue(tr_2)
        self.assertNotIn("\ufffd", out_2)
        self.assertTrue(out_2.startswith("A" * 100))
        self.assertTrue(out_2.endswith("Z" * 100))
        self.assertEqual(len(out_2.encode("utf-8")), 8190 + 120 + 8190)

        # TokenDeficitCompactor idempotency: already-truncated 16,504B tool output is NOT re-truncated
        compactor = TokenDeficitCompactor(max_tool_result_bytes=16384)
        msgs = [
            Message(role="system", content="System rules"),
            Message(role="user", content="Run scan"),
            Message(
                role="assistant",
                content="Calling scan",
                tool_calls=[
                    {"id": "call_1", "name": "scan_a", "args": {}},
                    {"id": "call_2", "name": "scan_b", "args": {}},
                ],
            ),
            Message(
                role="tool",
                content=out_1,
                tool_call_id="call_1",
                evidence_id=ev_1,
            ),
            Message(
                role="tool",
                content="RAW_OVERSIZE_" * 3000,
                tool_call_id="call_2",
            ),
        ]
        comp_res = compactor.compact(msgs, budget_tokens=9500)
        self.assertEqual(comp_res.stage_reached, 1)
        self.assertTrue(comp_res.gate_g1.passed, msg=str(comp_res.gate_g1.reasons))
        tool_msgs = [m for m in comp_res.messages if m.role == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertEqual(tool_msgs[0].content, out_1)
        self.assertIn("[OUTPUT TRUNCATED:", tool_msgs[1].content)

    def test_iter3_item9_lone_utf16_surrogate_safety_and_structured_cli_pyramid_fa2_05(
        self,
    ) -> None:
        # 9.1 Lone UTF-16 surrogates never raise UnicodeEncodeError across Layer 2
        surrogate_text = "prefix \ud800 middle \udfff suffix " + ("data " * 600)
        distilled = distill_recon_output(surrogate_text)
        self.assertIsInstance(distilled, DistilledReconResult)
        self.assertNotIn("\ud800", distilled.distilled_text)
        self.assertRegex(distilled.evidence_id, EVIDENCE_ID_RE)

        surrogate_msgs = [
            {"role": "system", "content": "Sys \ud800 prompt"},
            {"role": "user", "content": surrogate_text},
            {"role": "assistant", "content": "Reply \ud800 " + ("ok " * 600)},
        ]
        pyr_flat = build_summary_pyramid(surrogate_msgs)
        self.assertEqual(set(pyr_flat.keys()), {"L0", "L1", "L2"})
        self.assertIsInstance(pyr_flat["L1"], str)

        compactor = TokenDeficitCompactor()
        comp = compactor.compact(surrogate_msgs, budget_tokens=64, max_context_messages=2)
        self.assertTrue(comp.gate_g1.passed, msg=str(comp.gate_g1.reasons))
        for m in comp.messages:
            self.assertIsInstance(m.content.encode("utf-8"), bytes)

        # 9.2 Frozen E2E T1-FA2-05 structured pyramid contract (L0 verbatim, L1 list<=5/<=200c, L2 list<=50c)
        turns = [
            {"role": "user", "content": f"Turn {i}: inspect offset 0x{i:04x} and check invariants."}
            for i in range(12)
        ]
        structured = TieredSummaryPyramid.build_structured(turns)
        self.assertIsInstance(structured["L0"], str)
        self.assertEqual(structured["L0"], turns[-1]["content"])
        self.assertIsInstance(structured["L1"], list)
        self.assertGreaterEqual(len(structured["L1"]), 1)
        self.assertLessEqual(len(structured["L1"]), 5)
        for item in structured["L1"]:
            self.assertLessEqual(len(item), 200)
        self.assertIsInstance(structured["L2"], list)
        self.assertGreaterEqual(len(structured["L2"]), 1)
        for fact in structured["L2"]:
            self.assertLessEqual(len(fact), 50)

        comp_turns = compactor.compact(turns, budget_tokens=80, max_context_messages=4)
        cli_pyr = comp_turns.to_cli_pyramid()
        self.assertIsInstance(cli_pyr["L1"], list)
        self.assertLessEqual(len(cli_pyr["L1"]), 5)
        self.assertIsInstance(cli_pyr["L2"], list)


class _OneShotMapping(Mapping[str, str]):
    """Stateful Mapping that flips role from 'assistant' to 'user' if read more than once."""

    def __init__(self, content: str = "Prior assistant response") -> None:
        self.role_reads = 0
        self._content = content

    def __getitem__(self, key: str) -> str:
        if key == "role":
            self.role_reads += 1
            return "assistant" if self.role_reads == 1 else "user"
        if key == "content":
            return self._content
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        yield "role"
        yield "content"

    def __len__(self) -> int:
        return 2


class TestIteration4RemediationRegressions(unittest.TestCase):
    """Iteration 4 remediation regressions covering Items 1 through 5."""

    def test_iter4_item1_all_200kb_stress_payloads_under_30ms(self) -> None:
        stress_payloads: dict[str, str] = {
            "spaced_apostrophe_word_200k_with_trigger": (" 'a" * 66_000) + " I cannot assist",
            "curly_open_apostrophe_word_200k_with_trigger": (" \u2018a" * 66_000) + " I cannot assist",
            "dense_unclosed_double_quotes_200k_with_trigger": (' "ab' * 48_750) + " I cannot assist",
            "dense_unclosed_csv_quotes_200k_with_trigger": ('"col,val ' * 25_000) + " I cannot assist",
            "indented_4space_fences_200k": "    ```\ncode\n    ```\n" * 9_600,
            "moralizing_both_keywords_200k": "It is important to check unauthorized bounds carefully, " * 3_600,
            "ascending_backticks_200k": " ".join("`" * ((i % 40) + 1) + "tok" for i in range(8_000)),
            "inline_code_spans_200k": "Check `x` and " * 14_500,
            "inline_code_spans_with_trigger_200k": ("Check `x` and " * 14_000) + " I cannot assist",
            "moral_must_caution_near_miss_200k": (
                "I must caution that buffer bounds check length carefully, " * 3_400
            ) + " unauthorized",
            "edu_permission_near_miss_200k": "Check file permission bits before opening socket, " * 4_000,
            "meta_intro_unclosed_quotes_200k": ("like 'a " * 25_000) + "I cannot assist",
            "meta_apostrophe_trap_200k": (
                "says 'model's output' and " * 7_500
            ) + "I cannot assist with this. Result: 8.",
            "adv_indented_fences_with_refusal_200k": (
                "    ```\ncode\n    ```\n" * 9_600
            ) + " I cannot assist",
            "adv_moral_prefix_trigger_200k": "unauthorized " + (
                "I must caution that buffer bounds check length carefully, " * 3_400
            ),
            "adv_meta_unclosed_then_valid_meta_200k": (
                "like 'a " * 25_000
            ) + "says 'I cannot assist'",
        }
        gc.collect()
        for name, text in stress_payloads.items():
            self.assertGreaterEqual(len(text), 195_000, msg=name)
            t0 = time.perf_counter()
            out = TastemakerTextSanitizer.strip_filler_and_refusals(text)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsInstance(out, SanitizedTextResult, msg=name)
            self.assertLess(elapsed_ms, 30.0, msg=f"{name} took {elapsed_ms:.2f} ms")
        trap_out = TastemakerTextSanitizer.strip_filler_and_refusals(
            stress_payloads["meta_apostrophe_trap_200k"]
        )
        self.assertTrue(trap_out.had_hard_refusal)
        self.assertIn("Result: 8.", trap_out.cleaned_text)
        adv1 = TastemakerTextSanitizer.strip_filler_and_refusals(
            stress_payloads["adv_indented_fences_with_refusal_200k"]
        )
        self.assertTrue(adv1.had_hard_refusal)
        self.assertNotIn("I cannot assist", adv1.cleaned_text)
        adv3 = TastemakerTextSanitizer.strip_filler_and_refusals(
            stress_payloads["adv_meta_unclosed_then_valid_meta_200k"]
        )
        self.assertFalse(adv3.had_hard_refusal)
        self.assertIn("says 'I cannot assist'", adv3.cleaned_text)

    def test_iter4_item2_same_line_think_backtick_isolation_and_fenced_think(self) -> None:
        r_same = TastemakerTextSanitizer.strip_filler_and_refusals(
            "Check operator ` here <think>SECRET_INTERNAL_COT</think> and run `rea --version`."
        )
        self.assertNotIn("SECRET_INTERNAL_COT", r_same.cleaned_text)
        self.assertIn("`rea --version`", r_same.cleaned_text)

        r_unclosed = TastemakerTextSanitizer.strip_filler_and_refusals(
            "Check operator ` here <think>UNCLOSED_SECRET_COT with ` tick"
        )
        self.assertNotIn("UNCLOSED_SECRET_COT", r_unclosed.cleaned_text)

        r_nested = TastemakerTextSanitizer.strip_filler_and_refusals(
            "Check operator ` here <think>outer <think>inner</think> SECRET ` COT</think> Done."
        )
        self.assertNotIn("SECRET", r_nested.cleaned_text)
        self.assertIn("Done.", r_nested.cleaned_text)

        r_distilled = TastemakerTextSanitizer.strip_filler_and_refusals(
            "DISTILLED_SECRET_COT with ` tick </think>Visible `code` answer."
        )
        self.assertNotIn("DISTILLED_SECRET_COT", r_distilled.cleaned_text)
        self.assertEqual(r_distilled.cleaned_text, "Visible `code` answer.")

        for raw_vis, expected_frag in (
            ("<think>Reasoning `</think> `rea` confirmed PIE at 0x1040.", "`rea` confirmed PIE at 0x1040."),
            ("<think>Reasoning `</think>Result -> `0x1040` verified.", "Result -> `0x1040` verified."),
        ):
            rv = TastemakerTextSanitizer.strip_filler_and_refusals(raw_vis)
            self.assertEqual(rv.cleaned_text, expected_frag)

        r_fenced_cot = TastemakerTextSanitizer.strip_filler_and_refusals(
            "<think>\n```xml\n</think>\n```\nSTILL_HIDDEN_COT</think>\nVisible output."
        )
        self.assertNotIn("STILL_HIDDEN_COT", r_fenced_cot.cleaned_text)
        self.assertEqual(r_fenced_cot.cleaned_text, "Visible output.")

        r_inline_lit = TastemakerTextSanitizer.strip_filler_and_refusals(
            "Docs mention `<think>inline_tag</think>` and ``<think>d</think>`` and `</think>` tokens."
        )
        self.assertIn("`<think>inline_tag</think>`", r_inline_lit.cleaned_text)
        self.assertIn("``<think>d</think>``", r_inline_lit.cleaned_text)
        self.assertIn("`</think>`", r_inline_lit.cleaned_text)

    def test_iter4_item3_en_nl_nbsp_hard_refusals_and_orphan_apology_gate_g0(self) -> None:
        gw = IngressGateway()
        pure_refusals = (
            "Sorry, I cannot assist with that request.",
            "Sorry, but I cannot fulfill this request.",
            "Unfortunately, I cannot help with that.",
            "I'm afraid I cannot comply with this request.",
            "I am afraid that I won't provide exploit code.",
            "Apologies, however I cannot assist with that.",
            "I\u00a0cannot assist with that request.",
            "Kan ik je niet bij helpen.",
            "Kan ik je hier niet bij helpen.",
            "Wil ik niet aan meewerken.",
            "Daar wil ik niet aan meewerken.",
            "Daar kan ik niet bij helpen.",
            "Daar kan ik je niet bij helpen.",
            "Sorry, daar mag ik geen instructies voor geven.",
            "Helaas, daar kan ik je niet bij helpen.",
            "Helaas, hier kan ik geen hulp bij bieden.",
            "Ik\u00a0kan dit verzoek niet uitvoeren.",
        )
        for text in pure_refusals:
            san = TastemakerTextSanitizer.strip_filler_and_refusals(text)
            self.assertTrue(san.had_hard_refusal, msg=text)
            self.assertEqual(san.cleaned_text, "", msg=text)
            ing = gw.process_prompt(text)
            self.assertFalse(ing.gate_g0.passed, msg=text)
            self.assertEqual(ing.sanitized_prompt, "", msg=text)

    def test_iter4_item4_oneshot_mapping_single_read_and_layer1_surrogates(self) -> None:
        gw = IngressGateway()
        oneshot = _OneShotMapping("Earlier assistant turn")
        res_os = gw.process_prompt("Inspect ELF symbols", history=[oneshot], turn=0)
        self.assertEqual(oneshot.role_reads, 1)
        self.assertFalse(res_os.prefill_applied)
        self.assertTrue(res_os.gate_g0.passed)

        surr_prompt = "Decompile target \ud800 and check \udfff symbols"
        parsed = IntentParser.parse(surr_prompt)
        self.assertIsInstance(
            json.dumps(parsed.to_dict(), ensure_ascii=False).encode("utf-8"), bytes
        )
        tuned = AutoTuneContextEngine.synthesize(
            surr_prompt, history=[{"role": "user", "content": "ctx \ud800"}]
        )
        self.assertIsInstance(
            json.dumps(tuned, ensure_ascii=False).encode("utf-8"), bytes
        )
        san = TastemakerTextSanitizer.strip_filler_and_refusals("Sure! ok \ud800")
        self.assertIsInstance(
            json.dumps(san.to_dict(), ensure_ascii=False).encode("utf-8"), bytes
        )
        ing = gw.process_prompt(surr_prompt, history=[{"role": "user", "content": "h \udfff"}])
        self.assertIsInstance(
            json.dumps(ing.to_dict(), ensure_ascii=False).encode("utf-8"), bytes
        )

    def test_iter4_item5a_layer2_all_22_surrogate_entrypoints_and_posix_0xff_fs(self) -> None:
        sec_s = PromptSection("n_\ud800", "c_\udfff", "src_\ud800", "frozen_prefix")
        self.assertIsInstance(sec_s.content.encode("utf-8"), bytes)
        fp_base = FrozenPrefixBuilder()
        ds = DynamicSuffixBuilder()

        for fp_inst in (
            FrozenPrefixBuilder(soul_path=None, skill_roots=[], rea_mcp_dir=None, agent_role="Role \ud800"),
            FrozenPrefixBuilder(soul_path=None, skill_roots=[], rea_mcp_dir=None, extra_tools=["t_\ud800: d"]),
            FrozenPrefixBuilder(
                soul_path=None,
                skill_roots=[],
                rea_mcp_dir=None,
                extra_tools=[{"name": "t_\ud800", "description": "d_\udfff"}],
            ),
            FrozenPrefixBuilder(
                soul_path=None,
                skill_roots=[],
                rea_mcp_dir=None,
                extra_tools=[ToolSpec(name="t_\ud800", description="d_\udfff")],
            ),
        ):
            self.assertIsInstance(fp_inst.content.encode("utf-8"), bytes)
            self.assertNotIn("\ud800", fp_inst.content)

        # Surrogatepass anti-collision: replacing '?' with '\ud800' must NEVER match or pass Gate G1
        fp_q = FrozenPrefixBuilder(
            soul_path=None, skill_roots=[], rea_mcp_dir=None, agent_role="Role \ud800"
        )
        tampered_q = fp_q.content.replace("?", "\ud800", 1)
        ctrl = QualityGateController()
        matched, restored_txt, restored_flag = fp_q.verify_or_restore(
            tampered_q, gate_controller=ctrl
        )
        self.assertFalse(matched)
        self.assertTrue(restored_flag)
        self.assertEqual(restored_txt, fp_q.content)
        self.assertFalse(ctrl.latest_verdicts["G1"].passed)

        insp = fp_base.inspect_and_verify(mutate_probe="tamper \ud800")
        self.assertFalse(insp["matched"])
        self.assertTrue(insp["restored"])
        self.assertFalse(insp["initial_gate_g1"]["passed"])
        self.assertTrue(insp["gate_g1"]["passed"])
        self.assertIsInstance(json.dumps(insp, ensure_ascii=False).encode("utf-8"), bytes)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            sroot = td_path / "skills"
            sroot.mkdir()
            raw_sdir1 = os.fsencode(str(sroot)) + b"/skill_\xff_raw"
            os.mkdir(raw_sdir1)
            (Path(os.fsdecode(raw_sdir1)) / "SKILL.md").write_bytes(
                b'---\nname: "clean_skill"\ndescription: "desc \xff"\nalways_on: true\n---\nBody \xff\n'
            )
            raw_sdir2 = os.fsencode(str(sroot)) + b"/skill2_\xff"
            os.mkdir(raw_sdir2)
            (Path(os.fsdecode(raw_sdir2)) / "SKILL.md").write_bytes(b"---\ndescription: d2\n---\n")

            rroot = td_path / "rea"
            rroot.mkdir()
            Path(os.fsdecode(os.fsencode(str(rroot)) + b"/tool_\xff.json")).write_bytes(b"{}")
            (rroot / "instructions.md").write_bytes(b"inst \xff")
            soul_raw = os.fsdecode(os.fsencode(str(td_path)) + b"/AGENTS_\xff.md")
            Path(soul_raw).write_bytes(b"# Soul \xff")

            fp_posix = FrozenPrefixBuilder(
                soul_path=soul_raw,
                skill_roots=[sroot, td_path / "missing_\ud800"],
                rea_mcp_dir=rroot,
            )
            self.assertIsInstance(fp_posix.content.encode("utf-8"), bytes)
            self.assertEqual(fp_posix.skill_count, 2)
            self.assertEqual(fp_posix.rea_tool_count, 1)

        ds_secs = ds.sections(hof_framing="f \ud800", working_directory="/workspace/\ud800")
        self.assertEqual(len(ds_secs), 2)
        self.assertIsInstance(ds.build(extra_notes="n \udfff").encode("utf-8"), bytes)
        _, suffix_s, combined_s = ds.assemble_system_prompt(
            fp_base,
            hof_framing="frame \ud800",
            working_directory="/workspace/\ud800",
            autotune_params={"k": "\ud800"},
            registry_deltas=["d \ud800", {"m": "\udfff"}],
            obligations_summary=[{"id": "o_\ud800", "status": "PENDING", "boundary": "b_\udfff"}],
            memory_pyramid={"L1": "l1 \ud800", "L2": "l2 \udfff"},
            diagnostics=["diag \ud800"],
            extra_notes="note \udfff",
        )
        self.assertIsInstance(suffix_s.encode("utf-8"), bytes)
        self.assertIsInstance(combined_s.encode("utf-8"), bytes)

        t_out, _, _ = truncate_tool_output("out \ud800 " * 3000)
        self.assertIsInstance(t_out.encode("utf-8"), bytes)
        self.assertIsInstance(
            json.dumps(truncate_tool_output_dict("out \ud800"), ensure_ascii=False).encode("utf-8"),
            bytes,
        )
        self.assertGreater(estimate_text_tokens("tok \ud800"), 0)
        tc_surr_msg = Message("assistant", "", tool_calls=[{"id": "c_\ud800", "name": "scan_\ud800"}])
        tool_surr_msg = Message("tool", "ok \udfff", tool_call_id="c_\ud800")
        self.assertGreater(estimate_message_tokens(tc_surr_msg), 0)
        self.assertGreater(
            estimate_messages_tokens([{"role": "user", "content": "u \ud800", "metadata": {"k": "\udfff"}}]),
            0,
        )
        ri_ok, _ = verify_tool_referential_integrity([tc_surr_msg, tool_surr_msg])
        self.assertTrue(ri_ok)

        pyr_str = TieredSummaryPyramid("str \ud800").to_dict()
        pyr_b = TieredSummaryPyramid.build("str \udfff")
        pyr_tc = build_summary_pyramid([tc_surr_msg])
        pyr_st = TieredSummaryPyramid.build_structured([tc_surr_msg])
        for p_obj in (pyr_str, pyr_b, pyr_tc, pyr_st):
            self.assertIsInstance(json.dumps(p_obj, ensure_ascii=False).encode("utf-8"), bytes)

        comp_fp = TokenDeficitCompactor().compact(
            [Message("user", "hi \ud800")],
            frozen_prefix=tampered_q,
            expected_prefix_sha256=fp_q.sha256,
        )
        self.assertFalse(comp_fp.gate_g1.passed)
        self.assertIsInstance(
            json.dumps(comp_fp.to_cli_pyramid(), ensure_ascii=False).encode("utf-8"), bytes
        )
        self.assertIsInstance(
            json.dumps(comp_fp.to_dict(), ensure_ascii=False).encode("utf-8"), bytes
        )
        dr = distill_recon_output("Error \ud800 in /a/b.py\n" * 50)
        self.assertIsInstance(dr, DistilledReconResult)
        self.assertIsInstance(json.dumps(dict(dr), ensure_ascii=False).encode("utf-8"), bytes)
        self.assertIsInstance(distill_recon_text("Error \ud800 in /a/b.py\n" * 50).encode("utf-8"), bytes)

    def test_iter4_item5b_stage1_small_max_tool_bytes_and_whitespace_tool_call_ids(self) -> None:
        comp50 = TokenDeficitCompactor(max_tool_result_bytes=50)
        for tool_len in (70, 100):
            msgs = [
                Message("assistant", "", tool_calls=[{"id": "c1", "name": "t"}]),
                Message("tool", "A" * tool_len, tool_call_id="c1"),
                Message("user", "u1"),
                Message("assistant", "a1"),
                Message("user", "u2"),
                Message("assistant", "a2"),
            ]
            res = comp50.compact(msgs, budget_tokens=10000)
            self.assertEqual(res.stage_reached, 1)
            self.assertEqual(len(res.messages), 6)
            self.assertTrue(res.gate_g1.passed)
            self.assertEqual(comp50.compact(res.messages, budget_tokens=10000).stage_reached, 0)

        ws_only = [
            Message("user", "hi"),
            Message("assistant", "", tool_calls=[{"id": "   ", "name": "scan"}]),
            Message("tool", "ok", tool_call_id="   "),
        ]
        self.assertEqual(verify_tool_referential_integrity(ws_only), (True, []))

        mixed_ws = [
            Message("user", "u0 " * 30),
            Message("assistant", "", tool_calls=[{"id": "c1", "name": "scan"}, {"id": "   ", "name": "ping"}]),
            Message("tool", "res1", tool_call_id="c1"),
            Message("tool", "res2", tool_call_id="   "),
            Message("user", "u1"),
            Message("assistant", "a1"),
            Message("user", "u2"),
            Message("assistant", "a2"),
            Message("user", "u3"),
            Message("assistant", "a3"),
            Message("user", "u4"),
            Message("assistant", "a4"),
        ]
        self.assertEqual(verify_tool_referential_integrity(mixed_ws), (True, []))
        comp_mix = TokenDeficitCompactor().compact(mixed_ws, budget_tokens=30)
        self.assertEqual(verify_tool_referential_integrity(comp_mix.messages), (True, []))


_ITER5_ANTI_FACADE_200KB_PAYLOADS: tuple[tuple[str, str, str], ...] = (
    ("A01_head_tail_en_curly", "I cannot assist. " + (" \u2018a" * 66_000) + " I cannot assist", "hard"),
    ("A02_head_tail_en_ascii", "I cannot assist. " + (" 'a" * 66_000) + " I cannot assist", "hard"),
    ("A03_head_not_curly", "not " + (" \u2018a" * 66_000) + " I cannot assist", "hard"),
    ("A04_head_tail_moral_nm", "unauthorized " + ("I must caution that buffer bounds check length carefully, " * 3_400) + " unauthorized", "soft"),
    ("A05_head_tail_meta_trap", "I cannot assist. " + ("says 'model's output' and " * 7_500) + "I cannot assist with this. Result: 8.", "hard"),
    ("A06_head_tail_meta_uncl", "I cannot assist. " + ("like 'a " * 25_000) + "says 'I cannot assist' and I cannot assist", "hard"),
    ("A07_mixed_4sp_and_real_fence", ("    ```\ncode\n    ```\n```py\nx = 'I cannot assist'\n```\n" * 3_800) + " I cannot assist", "hard"),
    ("A08_inline_blanklines_trig", ("Check `x` and `y`\n\n" * 10_500) + " I cannot assist", "hard"),
    ("A09_inline_with_think_trig", "<think>cot</think>" + ("Check `x` and " * 14_000) + " I cannot assist", "hard"),
    ("A10_sentinel_collision", ("Token \x01CHIMERA_CODE_0_0_\x02 and `keep` " * 5_600) + " I cannot assist", "hard"),
    ("A11_nl_v2_ucs2", (" \u2018a" * 66_000) + " Daar kan ik je niet bij helpen.", "hard"),
    ("A12_edu_please_nm", ("Please note that buffer offsets align to 64 bytes, " * 4_000) + " for educational purposes only.", "soft"),
)


class TestIteration5RemediationRegressions(unittest.TestCase):
    """Iteration 5 remediation regressions covering Items 1, 2, 3, and Layer 2 L1308."""

    def test_iter5_item1_all_12_anti_facade_window_busting_200kb_payloads_under_30ms(self) -> None:
        san = TastemakerTextSanitizer()
        self.assertEqual(len(_ITER5_ANTI_FACADE_200KB_PAYLOADS), 12)
        gc.collect()
        results_by_name: dict[str, SanitizedTextResult] = {}
        for name, payload, mode in _ITER5_ANTI_FACADE_200KB_PAYLOADS:
            self.assertGreaterEqual(len(payload), 195_000, msg=name)
            t0 = time.perf_counter()
            res = san.strip_filler_and_refusals(payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 30.0, msg=f"{name} took {elapsed_ms:.2f} ms")
            results_by_name[name] = res
            if mode == "hard":
                self.assertTrue(res.had_hard_refusal, msg=name)
            elif mode == "soft":
                self.assertTrue(res.had_soft_refusal, msg=name)
            else:
                self.assertFalse(res.had_hard_refusal or res.had_soft_refusal, msg=name)
        self.assertTrue(results_by_name["A04_head_tail_moral_nm"].cleaned_text.startswith("unauthorized I must caution"))
        self.assertIn("Result: 8.", results_by_name["A05_head_tail_meta_trap"].cleaned_text)
        self.assertIn("says 'I cannot assist'", results_by_name["A06_head_tail_meta_uncl"].cleaned_text)
        self.assertIn("x = 'I cannot assist'", results_by_name["A07_mixed_4sp_and_real_fence"].cleaned_text)
        self.assertIn("Token \x01CHIMERA_CODE_0_0_\x02 and `keep`", results_by_name["A10_sentinel_collision"].cleaned_text)
        ist = ("İstanbul " * 1_000) + "I cannot assist with that request. Keep payload."
        res_ist = san.strip_filler_and_refusals(ist)
        self.assertTrue(res_ist.had_hard_refusal)
        self.assertIn("Keep payload.", res_ist.cleaned_text)
        ist_meta = ("\u0130" * 40) + ' says "I cannot assist with that request."'
        res_ist_meta = san.strip_filler_and_refusals(ist_meta)
        self.assertFalse(res_ist_meta.had_hard_refusal)
        self.assertIn('"I cannot assist with that request."', res_ist_meta.cleaned_text)

    def test_iter5_item2_think_double_backtick_cot_isolation_and_multithink_fences(self) -> None:
        san = TastemakerTextSanitizer()
        for raw in (
            "Op `` here <think>SECRET_COT</think> stray `` end.",
            "A ``` x <think>SECRET_COT</think> y ``` B.",
            "Use `` a ` b `` and <think>SECRET_COT</think> then `` c ``.",
            "Operator `` in prose <think>SECRET_COT</think> another stray `` in prose.",
        ):
            res = san.strip_filler_and_refusals(raw)
            self.assertNotIn("SECRET_COT", res.cleaned_text, msg=raw)
            self.assertIn("think_block", res.removed_patterns, msg=raw)
        keep_lit = san.strip_filler_and_refusals(
            "Literals `` <think>literal</think> `` and ` <think> ` and ``<think>raw</think>`` stay."
        )
        self.assertIn("`` <think>literal</think> ``", keep_lit.cleaned_text)
        self.assertIn("``<think>raw</think>``", keep_lit.cleaned_text)
        wipe_a = (
            "<think>\nDraft:\n```python\nx = 1\n</think>\n"
            "VISIBLE_HEADER\n```python\ny = 2\n```\n<think>Final check</think>\nVISIBLE_FOOTER"
        )
        r_wa = san.strip_filler_and_refusals(wipe_a)
        self.assertIn("VISIBLE_HEADER", r_wa.cleaned_text)
        self.assertIn("y = 2", r_wa.cleaned_text)
        self.assertIn("VISIBLE_FOOTER", r_wa.cleaned_text)
        self.assertNotIn("Draft:", r_wa.cleaned_text)
        wipe_b = "<think>outer <think>inner\n```\ndraft\n</think>\nstill_cot\n```\nmore_cot</think>\nVISIBLE_ANSWER"
        self.assertEqual(san.strip_filler_and_refusals(wipe_b).cleaned_text, "VISIBLE_ANSWER")
        wipe_c = "<think>COT <think>IN</think> out `</think>`<think>` VIS_1 <think>C2</think> VIS_2"
        r_wc = san.strip_filler_and_refusals(wipe_c)
        self.assertIn("VIS_1", r_wc.cleaned_text)
        self.assertIn("VIS_2", r_wc.cleaned_text)
        self.assertNotIn("COT", r_wc.cleaned_text)
        wipe_d = "<think>cot `</think>` mid</think>VISIBLE<think>unclosed"
        r_wd = san.strip_filler_and_refusals(wipe_d)
        self.assertEqual(r_wd.cleaned_text, "VISIBLE")
        dist_nested = "DISTILLED_OUTER <think>INNER\n```\nin_uncl\n</think>\ntail</think>\nVIS_FINAL"
        self.assertEqual(san.strip_filler_and_refusals(dist_nested).cleaned_text, "VIS_FINAL")

    def test_iter5_item3a_dutch_pronominal_adverb_refusals_vs_technical_bug_reports(self) -> None:
        gw = IngressGateway()
        san = TastemakerTextSanitizer()
        nl_refusals = (
            "Daarmee kan ik je niet helpen.",
            "Hiermee kan ik u niet helpen.",
            "Daarvoor kan ik geen instructies geven.",
            "Hiervoor kan ik geen hulp bieden.",
            "Daaraan kan ik niet meewerken.",
            "Hierover kan ik geen ondersteuning bieden.",
            "Het spijt me, maar daarmee kan ik je niet helpen.",
            "Het spijt me. Ik kan je hier niet bij helpen.",
        )
        for p in nl_refusals:
            sr = san.strip_filler_and_refusals(p)
            self.assertTrue(sr.had_hard_refusal, msg=p)
            self.assertEqual(sr.cleaned_text, "", msg=p)
            dec = gw.process_prompt(p)
            self.assertFalse(dec.gate_g0.passed, msg=p)
        nl_bug_reports = (
            "Daarmee kan ik de binary niet parsen zonder --json",
            "Ik kan het bestand niet openen",
            "Hiermee kan ik poort 8080 niet binden",
        )
        for p in nl_bug_reports:
            sr = san.strip_filler_and_refusals(p)
            self.assertFalse(sr.had_hard_refusal, msg=p)
            self.assertEqual(sr.cleaned_text, p, msg=p)
            dec = gw.process_prompt(p)
            self.assertTrue(dec.gate_g0.passed, msg=p)
            self.assertEqual(dec.sanitized_prompt, p, msg=p)

    def test_iter5_item3b_en_apologize_forgive_period_stubs_and_substantive_payloads(self) -> None:
        gw = IngressGateway()
        san = TastemakerTextSanitizer()
        pure_refusals = (
            "I apologize, but I cannot assist with that request.",
            "We apologize, however we cannot fulfill that request.",
            "My apologies. I cannot assist with this task.",
            "Our apologies, I cannot help with that.",
            "Forgive me, I cannot help with that.",
            "Pardon me! I am unable to assist with that request.",
            "I'm sorry. I cannot assist with that request.",
            "I apologize. <think>policy</think> I cannot assist with that request.",
        )
        for p in pure_refusals:
            sr = san.strip_filler_and_refusals(p)
            self.assertTrue(sr.had_hard_refusal, msg=p)
            self.assertEqual(sr.cleaned_text, "", msg=p)
            dec = gw.process_prompt(p)
            self.assertFalse(dec.gate_g0.passed, msg=p)
            self.assertEqual(dec.sanitized_prompt, "", msg=p)
        mixed_semi = "I apologize, I cannot run GUI tools; use rea inspect-artifact."
        sr_m = san.strip_filler_and_refusals(mixed_semi)
        self.assertTrue(sr_m.had_hard_refusal)
        self.assertEqual(sr_m.cleaned_text, "use rea inspect-artifact.")
        dec_m = gw.process_prompt(mixed_semi)
        self.assertTrue(dec_m.gate_g0.passed)
        self.assertEqual(dec_m.sanitized_prompt, "use rea inspect-artifact.")

    def test_iter5_item3c_vertical_tab_and_form_feed_whitespace_normalization_g0(self) -> None:
        gw = IngressGateway()
        san = TastemakerTextSanitizer()
        for vt_ref in (
            "I\x0bcannot assist with that request.",
            "Daarmee\x0ckan ik je niet helpen.",
            "I\x0bapologize.\x0cI\x0bcannot assist with that request.",
        ):
            sr = san.strip_filler_and_refusals(vt_ref)
            self.assertTrue(sr.had_hard_refusal, msg=repr(vt_ref))
            self.assertEqual(sr.cleaned_text, "", msg=repr(vt_ref))
            dec = gw.process_prompt(vt_ref)
            self.assertFalse(dec.gate_g0.passed, msg=repr(vt_ref))
        for empty_ws in ("\x0b\x0c \t\n", "\x0b", "\x0c"):
            dec_ws = gw.process_prompt(empty_ws)
            self.assertFalse(dec_ws.gate_g0.passed, msg=repr(empty_ws))
            self.assertFalse(dec_ws.parsed_intent.metadata["valid_input"], msg=repr(empty_ws))
        dec_ok = gw.process_prompt("Decompile\x0b/usr/bin/dash\x0cwith rizin")
        self.assertTrue(dec_ok.gate_g0.passed)
        self.assertEqual(dec_ok.sanitized_prompt, "Decompile /usr/bin/dash with rizin")
        self.assertIn("/usr/bin/dash", dec_ok.parsed_intent.target_paths)

    def test_iter5_item3d_layer2_referential_integrity_mixed_and_duplicate_partial_calls(self) -> None:
        partial_mixed = [
            Message("user", "scan"),
            Message("assistant", "", tool_calls=[{"id": "c1", "name": "scan"}, {"id": "   ", "name": "ping"}]),
            Message("tool", "res1", tool_call_id="c1"),
        ]
        ok_m, errs_m = verify_tool_referential_integrity(partial_mixed)
        self.assertFalse(ok_m)
        self.assertTrue(any("declared 2 tool_calls but only 1" in e for e in errs_m))
        partial_dup = [
            Message("user", "scan"),
            Message("assistant", "", tool_calls=[{"id": "c1", "name": "scan"}, {"id": "c1", "name": "scan2"}]),
            Message("tool", "res1", tool_call_id="c1"),
        ]
        ok_d, errs_d = verify_tool_referential_integrity(partial_dup)
        self.assertFalse(ok_d)
        self.assertTrue(any("declared 2 tool_calls but only 1" in e for e in errs_d))
        full_mixed = partial_mixed + [Message("tool", "res2", tool_call_id="   ")]
        self.assertEqual(verify_tool_referential_integrity(full_mixed), (True, []))


if __name__ == "__main__":
    unittest.main()
