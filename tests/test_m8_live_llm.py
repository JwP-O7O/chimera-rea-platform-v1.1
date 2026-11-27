"""Unit and integration tests for M8: Live LLM Client, Parallel Gauntlet & CLI Integration."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chimera.cli import main as cli_main
from chimera.layer3_execution import DualModeExecutionEngine
from chimera.llm_client import (
    LLMProviderConfig,
    LLMProviderError,
    LiveLLMClient,
    detect_available_providers,
)
from chimera.runtime import ChimeraHarness


class _MockLLMServer:
    """Local loopback HTTP mock supporting Gemini Interactions v1beta, OpenAI/NIM & Anthropic."""

    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.fail_first_n: int = 0
        self.fail_status: int = 429
        self.echo_secret_in_error: bool = False
        self._lock = threading.Lock()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw)
                with parent._lock:
                    req_idx = len(parent.requests)
                    parent.requests.append(
                        {
                            "path": self.path,
                            "headers": dict(self.headers.items()),
                            "body": body,
                        }
                    )
                    should_fail = req_idx < parent.fail_first_n

                if should_fail:
                    err_msg = "Rate limited temporarily"
                    if parent.echo_secret_in_error:
                        auth = self.headers.get("Authorization") or self.headers.get("x-goog-api-key") or ""
                        err_msg = f"Invalid credential {auth}"
                    payload = json.dumps({"error": {"message": err_msg}}).encode("utf-8")
                    self.send_response(parent.fail_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                model = str(body.get("model", "mock-model"))
                answer = (
                    f"1. Inspect artifact using {model}.\n"
                    f"2. Verified structured analysis for request.\n"
                    f"3. Return deterministic conclusion."
                )

                if self.path == "/v1beta/interactions":
                    resp = {
                        "id": "int_mock_001",
                        "model": model,
                        "outputs": [{"type": "text", "text": answer}],
                        "usage_metadata": {"total_token_count": 42},
                    }
                elif self.path == "/v1/messages":
                    resp = {
                        "id": "msg_mock_001",
                        "model": model,
                        "content": [{"type": "text", "text": answer}],
                        "usage": {"input_tokens": 12, "output_tokens": 30},
                    }
                elif self.path in ("/v1/chat/completions", "/api/v1/chat/completions"):
                    resp = {
                        "id": "chatcmpl_mock_001",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": answer},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 25},
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                payload = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestM8LiveLLMClient(unittest.TestCase):
    def setUp(self) -> None:
        self.mock = _MockLLMServer()
        self.addCleanup(self.mock.close)
        self._tmp = tempfile.TemporaryDirectory(prefix="chimera_m8_test_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name).resolve()

    def test_gemini_interactions_v1beta_protocol_and_headers(self) -> None:
        secret = "gm-secret-test-key-999"
        client = LiveLLMClient(
            LLMProviderConfig(
                provider="gemini",
                model="gemini-2.5-flash",
                base_url=self.mock.base_url,
            ),
            api_key=secret,
        )
        self.assertNotIn(secret, repr(client))
        resp = client.complete(
            "Analyze binary hardening flags",
            autotune={"temperature": 0.2, "top_p": 0.9},
        )
        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.model, "gemini-2.5-flash")
        self.assertIn("Inspect artifact", resp.content)
        self.assertEqual(len(self.mock.requests), 1)
        req = self.mock.requests[0]
        self.assertEqual(req["path"], "/v1beta/interactions")
        headers = {k.lower(): v for k, v in req["headers"].items()}  # type: ignore[union-attr]
        self.assertEqual(headers["x-goog-api-key"], secret)
        body = req["body"]
        self.assertEqual(body["generation_config"]["temperature"], 0.2)  # type: ignore[index]

    def test_nim_openjarvis_env_file_discovery_and_anthropic_protocol(self) -> None:
        oj_dir = self.tmp_dir / ".openjarvis"
        oj_dir.mkdir()
        (oj_dir / "cloud-keys.env").write_text(
            "NIM_API_KEY=nvapi-test-token-12345\n", encoding="utf-8"
        )
        det = detect_available_providers(env={}, openjarvis_dir=oj_dir)
        self.assertEqual(det["selected_provider"], "nim")
        self.assertTrue(det["providers"]["nim"]["ready"])
        self.assertNotIn("nvapi-test-token-12345", json.dumps(det))

        nim_client = LiveLLMClient(
            LLMProviderConfig(provider="auto", base_url=self.mock.base_url),
            env={},
            openjarvis_dir=oj_dir,
        )
        resp_nim = nim_client.complete("Verify ELF symbols")
        self.assertEqual(resp_nim.provider, "nim")
        self.assertEqual(self.mock.requests[-1]["path"], "/v1/chat/completions")

        anth_client = LiveLLMClient(
            LLMProviderConfig(provider="anthropic", base_url=self.mock.base_url),
            api_key="sk-ant-test-key",
        )
        resp_anth = anth_client.complete("Verify ELF symbols")
        self.assertEqual(resp_anth.provider, "anthropic")
        self.assertEqual(self.mock.requests[-1]["path"], "/v1/messages")

    def test_error_redaction_and_retryable_429_recovery(self) -> None:
        secret = "sk-super-secret-value-xyz"
        self.mock.fail_first_n = 1
        self.mock.fail_status = 429
        client = LiveLLMClient(
            LLMProviderConfig(
                provider="openai",
                model="gpt-4.1-mini",
                base_url=self.mock.base_url,
                max_retries=1,
            ),
            api_key=secret,
        )
        resp = client.complete("Retry test")
        self.assertIn("Inspect artifact", resp.content)
        self.assertEqual(len(self.mock.requests), 2)

        # Fatal 401 must redact secret even if server echoes it
        self.mock.requests.clear()
        self.mock.fail_first_n = 5
        self.mock.fail_status = 401
        self.mock.echo_secret_in_error = True
        with self.assertRaises(LLMProviderError) as ctx:
            client.complete("Auth failure test")
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("<REDACTED>", str(ctx.exception))

    def test_parallel_gauntlet_and_cli_live_integration(self) -> None:
        client = LiveLLMClient(
            LLMProviderConfig(
                provider="openai",
                model="local-a",
                base_url=self.mock.base_url,
            ),
        )
        fleet = client.as_fleet_fns(["m1", "m2", "m3", "m4", "m5"])
        engine = DualModeExecutionEngine(state_dir=self.tmp_dir / "state")
        g_res = engine.execute(
            "Provide a step-by-step plan to verify binary hardening",
            mode="gauntlet",
            fleet_fns=fleet,
            parallel_fleet=True,
        )
        self.assertEqual(g_res["mode"], "gauntlet")
        self.assertEqual(g_res["total_candidates"], 5)
        self.assertEqual(len(self.mock.requests), 5)

        # CLI llm status & complete + execute --live
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--json",
                    "llm",
                    "--action",
                    "complete",
                    "--provider",
                    "openai",
                    "--model",
                    "local-cli",
                    "--base-url",
                    self.mock.base_url,
                    "--prompt",
                    "Explain PIE binary hardening",
                ]
            )
        self.assertEqual(rc, 0)
        cli_out = json.loads(buf.getvalue())
        self.assertEqual(cli_out["provider"], "openai")
        self.assertIn("Inspect artifact", cli_out["sanitized_content"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(
                [
                    "--json",
                    "--state-dir",
                    str(self.tmp_dir / "cli_state"),
                    "execute",
                    "--live",
                    "--provider",
                    "openai",
                    "--model",
                    "local-cli",
                    "--base-url",
                    self.mock.base_url,
                    "--mode",
                    "solo",
                    "--prompt",
                    "Explain PIE binary hardening",
                ]
            )
        self.assertEqual(rc2, 0)
        exe_out = json.loads(buf2.getvalue())
        self.assertTrue(exe_out["llm"]["enabled"])
        self.assertEqual(exe_out["mode"], "solo")

    def test_runtime_run_with_live_llm_and_real_rea_evidence(self) -> None:
        client = LiveLLMClient(
            LLMProviderConfig(
                provider="openai",
                model="local-runtime",
                base_url=self.mock.base_url,
            )
        )
        with ChimeraHarness(
            self.tmp_dir / "rt_state",
            self.tmp_dir / "rt_managed",
            llm_client=client,
        ) as harness:
            res = harness.run(
                "Verify ELF hardening for bunzip2",
                use_live_llm=True,
                mode="solo",
            )
        self.assertEqual(res["status"], "verified")
        self.assertTrue(res["llm"]["enabled"])
        self.assertEqual(res["llm"]["provider"], "openai")
        self.assertTrue(res["audit_chain_valid"])
        self.assertEqual(len(res["evidence_ids"]), 1)

    def test_venice_and_hermes_provider_protocols_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            hh = tdp / "hermes_home"
            hh.mkdir(parents=True)
            (hh / ".env").write_text(
                "VENICE_API_KEY='venice-secret-xyz'\nAPI_SERVER_KEY=\"hermes-secret-abc\"\n",
                encoding="utf-8",
            )

            det = detect_available_providers(env={}, hermes_home=hh)
            self.assertIn("venice", det["ready_providers"])
            self.assertIn("hermes", det["ready_providers"])
            self.assertEqual(det["providers"]["venice"]["default_model"], "glm-5-3-flash-uncensored")
            self.assertEqual(det["providers"]["venice"]["base_url"], "https://api.venice.ai/api/v1")
            self.assertEqual(det["providers"]["hermes"]["default_model"], "hermes-agent")
            self.assertEqual(det["providers"]["hermes"]["base_url"], "http://127.0.0.1:8642/v1")

            # Verify mock requests & secret redaction for venice and hermes
            v_client = LiveLLMClient(
                LLMProviderConfig(
                    provider="venice",
                    base_url=f"{self.mock.base_url}/api/v1",
                ),
                env={},
                hermes_home=hh,
            )
            v_resp = v_client.complete("Venice check")
            self.assertEqual(v_resp.provider, "venice")
            self.assertEqual(v_resp.model, "glm-5-3-flash-uncensored")
            last_req = self.mock.requests[-1]
            self.assertEqual(last_req["path"], "/api/v1/chat/completions")
            headers = {k.lower(): v for k, v in last_req["headers"].items()}  # type: ignore[union-attr]
            self.assertEqual(headers.get("authorization"), "Bearer venice-secret-xyz")

            # Redact secret on HTTP 401
            self.mock.fail_first_n = len(self.mock.requests) + 1
            self.mock.fail_status = 401
            self.mock.echo_secret_in_error = True
            with self.assertRaises(LLMProviderError) as ctx:
                v_client.complete("Should fail")
            self.assertNotIn("venice-secret-xyz", str(ctx.exception))

            # Hermes with HERMES_API_BASE_URL without /v1 and with /v1
            self.mock.fail_first_n = 0
            self.mock.echo_secret_in_error = False
            h_client = LiveLLMClient(
                LLMProviderConfig(provider="hermes"),
                env={
                    "HERMES_HOME": str(hh),
                    "HERMES_API_BASE_URL": self.mock.base_url,
                },
            )
            h_resp = h_client.complete("Hermes check")
            self.assertEqual(h_resp.provider, "hermes")
            last_req_h = self.mock.requests[-1]
            self.assertEqual(last_req_h["path"], "/v1/chat/completions")
            headers_h = {k.lower(): v for k, v in last_req_h["headers"].items()}  # type: ignore[union-attr]
            self.assertEqual(headers_h.get("authorization"), "Bearer hermes-secret-abc")

    def test_hermes_loopback_unauthenticated_explicit_vs_auto_detection(self) -> None:
        # Empty env{} must NEVER mark hermes ready or leak host ~/.hermes/.env
        det = detect_available_providers(env={})
        self.assertFalse(det["providers"]["hermes"]["ready"])
        self.assertFalse(det["providers"]["venice"]["ready"])

        # Explicit provider="hermes" against loopback mock succeeds without key
        client = LiveLLMClient(
            LLMProviderConfig(provider="hermes", base_url=f"{self.mock.base_url}/v1"),
            env={},
        )
        resp = client.complete("Loopback hermes")
        self.assertEqual(resp.provider, "hermes")
        self.assertEqual(self.mock.requests[-1]["path"], "/v1/chat/completions")


if __name__ == "__main__":
    unittest.main()
