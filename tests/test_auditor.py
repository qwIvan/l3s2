"""Offline unit & integration tests for 「三长两短」 using a local mock HTTP server."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from l3s2 import AuditConfig, AuditEngine, AuditEvent
from l3s2.probes.common import build_calibration_probe
from l3s2.reporter import render_vendor_safe_markdown, save_json_report, save_vendor_markdown


class MockChannelState:
    def __init__(self, mode: str = "healthy_claude"):
        self.mode = mode
        self.requests: list[tuple[str, dict]] = []
        self.headers: list[dict[str, str]] = []
        self.discovery_headers: list[dict[str, str]] = []
        self.long_call_count = 0


def make_handler(state: MockChannelState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                state.discovery_headers.append({k.lower(): v for k, v in self.headers.items()})
                if state.mode == "mixed_channel":
                    models = [
                        {"id": "claude-opus-5-5"},
                        {"id": "claude-opus-4-6-20260206"},
                        {"id": "gpt-6.2-sol"},
                        {"id": "gpt-6.1-sol"},
                        {"id": "gpt-custom-unbanked"},
                        {"id": "gemini-3.5-flash"},
                        {"id": "gpt-image-2.5"},
                    ]
                elif state.mode == "image_only":
                    models = [{"id": "gpt-image-1"}, {"id": "gpt-image-2.5"}]
                elif "claude" in state.mode or state.mode in ("cc_restricted", "zero_cache_claude"):
                    models = [
                        {"id": "claude-opus-5-5"},
                        {"id": "claude-sonnet-5-5"},
                        {"id": "claude-fable-5-2"},
                    ]
                else:
                    models = [
                        {"id": "gpt-6.2-sol"},
                        {"id": "gpt-6.1-sol"},
                        {"id": "gpt-image-2.5"},
                    ]
                self._send_json(200, {"data": models, "object": "list"})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.requests.append((self.path, body))
            state.headers.append({k.lower(): v for k, v in self.headers.items()})

            if state.mode == "cc_restricted":
                self._send_json(400, {"error": {"message": "我们检测到您的客户端存在异常，请使用标准 Claude Code 客户端请求。"}})
                return

            if state.mode == "insufficient_balance":
                self._send_json(403, {"error": {"message": "Insufficient account balance"}})
                return

            if self.path == "/v1/messages":
                self._handle_anthropic(body)
            elif self.path == "/v1/responses":
                self._handle_openai(body)
            else:
                self._send_json(404, {"error": "unknown endpoint"})

        def _handle_anthropic(self, body: dict):
            model = body["model"]
            resp_model = "claude-opus-5" if state.mode == "mapped_claude" else model
            if not body.get("stream"):
                msg_content = body["messages"][0]["content"]
                base = 250 if state.mode == "prompt_injection_claude" else 9
                if msg_content in ("", "."):
                    in_tok = base
                else:
                    lines = msg_content.splitlines()
                    per_line = 9 if ("4-6" in model or "4.6" in model) else 10.4
                    delta = (len(lines) * 9 - 2) if per_line == 9 else round(len(lines) * 10.4)
                    in_tok = base + delta
                self._send_json(
                    200,
                    {
                        "id": "msg_test",
                        "model": resp_model,
                        "content": [{"type": "text", "text": "ok"}],
                        "usage": {"input_tokens": in_tok, "output_tokens": 2},
                    },
                )
                return

            state.long_call_count += 1
            is_first = (state.long_call_count % 3) == 1
            if state.mode == "zero_cache_claude":
                cc, cr = 34500, 0
            else:
                cc, cr = (34500, 0) if is_first else (0, 34500)

            events = [
                {
                    "type": "message_start",
                    "message": {
                        "model": resp_model,
                        "usage": {
                            "input_tokens": 420,
                            "cache_creation_input_tokens": cc,
                            "cache_read_input_tokens": cr,
                        },
                    },
                },
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "12 45 99 201 310"}},
                {"type": "message_delta", "usage": {"output_tokens": 920}},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in events:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))

        def _handle_openai(self, body: dict):
            model = body["model"]
            if len(body["input"]) == 1:
                if state.mode in ("openai_sse_error", "openai_incomplete_stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    if state.mode == "openai_sse_error":
                        ev = {"type": "response.failed", "response": {"error": {"message": "Codex quota exhausted"}}}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    return
                inp = body["input"][0]["content"][0]["text"]
                lines = inp.splitlines() if inp not in ("", ".") else []
                native_delta = (len(lines) * 8 - 1) if lines else 0
                if state.mode == "inflated_4x_openai":
                    in_tok = 11052 + native_delta * 4
                else:
                    in_tok = 7 + native_delta
                response = {
                    "id": "resp_test",
                    "model": model,
                    "output": [{"content": [{"text": "ok"}]}],
                    "usage": {"input_tokens": in_tok, "output_tokens": 2},
                }
                if state.mode == "openai_json_response":
                    self._send_json(200, response)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    ev = {"type": "response.completed", "response": response}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                return

            state.long_call_count += 1
            is_first = (state.long_call_count % 3) == 1
            cached = 0 if is_first else 22000
            events = [
                {"type": "response.output_text.delta", "delta": "18 77 142 299 351"},
                {
                    "type": "response.completed",
                    "response": {
                        "model": model,
                        "usage": {
                            "input_tokens": 25000,
                            "input_tokens_details": {"cached_tokens": cached},
                            "output_tokens": 950,
                            "output_tokens_details": {"reasoning_tokens": 420},
                        },
                    },
                },
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in events:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))

    return Handler


class AuditorTests(unittest.TestCase):
    def _start_server(self, mode: str) -> tuple[ThreadingHTTPServer, str, MockChannelState]:
        state = MockChannelState(mode)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        return srv, url, state

    def test_healthy_claude_5_requests_per_model(self):
        srv, url, state = self._start_server("healthy_claude")
        try:
            events: list[AuditEvent] = []
            scorer = lambda samples: {
                "analysis": {
                    "prediction": "claude-opus-5.5",
                    "probability": 0.999,
                    "results": [{"display_name": "claude-opus-5.5", "score": 3.6, "probability": 0.999}],
                }
            }
            engine = AuditEngine(scorer=scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-secret-test-key-123456", models=["claude-opus-5-5"], history_pairs=1)
            report = engine.run(cfg, on_event=events.append)

            self.assertEqual(report.protocol, "anthropic")
            self.assertEqual(report.verdict, "PASS")
            self.assertEqual(len(state.requests), 5)  # Exactly 2 short + 3 long
            mr = report.models[0]
            self.assertEqual(mr.calibration.overhead_tokens, 9)
            self.assertEqual(mr.calibration.multiplier, 1.0)
            self.assertGreater(mr.longctx_rounds[0].cache_hit_pct_avg, 98.0)
            self.assertTrue(any(e.stage == "done" for e in events))

            # Verify sticky session metadata.user_id is shared across all 3 long Anthropic requests
            long_user_ids = [
                (body.get("metadata") or {}).get("user_id")
                for path, body in state.requests
                if path == "/v1/messages" and body.get("stream")
            ]
            self.assertEqual(len(long_user_ids), 3)
            self.assertEqual(len(set(long_user_ids)), 1)
            long_identity = json.loads(long_user_ids[0])
            self.assertEqual(long_identity["account_uuid"], "")
            self.assertEqual(long_identity["session_id"], report.models[0].longctx_rounds[0].session_id)
            self.assertEqual(len(long_identity["device_id"]), 64)

            # Every inference request, including both calibration probes, has a Claude Code identity.
            request_ids = set()
            device_ids = set()
            for (_, body), headers in zip(state.requests, state.headers):
                self.assertRegex(headers["user-agent"], r"^claude-cli/\d+\.\d+\.\d+ \(external, cli\)$")
                self.assertEqual(headers["x-app"], "cli")
                self.assertIn("claude-code-20250219", headers["anthropic-beta"].split(","))
                self.assertEqual(headers["anthropic-version"], "2023-06-01")
                self.assertEqual(headers["x-stainless-lang"], "js")
                self.assertEqual(headers["x-stainless-runtime"], "node")
                self.assertEqual(headers["accept"], "application/json")
                request_ids.add(str(uuid.UUID(headers["x-client-request-id"])))
                self.assertEqual(body["system"], [{"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."}])
                identity = json.loads(body["metadata"]["user_id"])
                uuid.UUID(identity["session_id"])
                device_ids.add(identity["device_id"])
                if body["stream"]:
                    self.assertEqual(headers["x-stainless-helper-method"], "stream")
                else:
                    self.assertNotIn("x-stainless-helper-method", headers)
            self.assertEqual(len(request_ids), 5)
            self.assertEqual(len(device_ids), 1)
            self.assertEqual(state.requests[0][1]["metadata"], state.requests[1][1]["metadata"])
            self.assertEqual(state.discovery_headers[0]["user-agent"], state.headers[0]["user-agent"])

            # Verify no l3s2/1.0 User-Agent and no fixed Chinese template leaked into history
            for hdrs in state.headers:
                self.assertNotIn("l3s2", (hdrs.get("user-agent") or "").lower())
            long_payload_str = json.dumps([b for p, b in state.requests if b.get("stream")], ensure_ascii=False)
            self.assertNotIn("核心排查结论", long_payload_str)
            self.assertNotIn("第 1 轮排查", long_payload_str)

            # Verify dynamic calibration probe varies across calls
            p1, _ = build_calibration_probe("anthropic", "claude-opus-5-5")
            p2, _ = build_calibration_probe("anthropic", "claude-opus-5-5")
            self.assertNotEqual(p1, p2)

            # Verify 0600 file permissions, secret redaction, and vendor confidentiality
            with tempfile.TemporaryDirectory() as td:
                jp = Path(td) / "report.json"
                mp = Path(td) / "vendor.md"
                save_json_report(report, jp, cfg.api_key)
                save_vendor_markdown(report, mp, cfg.api_key)

                self.assertEqual(stat.S_IMODE(os.stat(jp).st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(os.stat(mp).st_mode), 0o600)
                self.assertNotIn("sk-secret-test-key-123456", jp.read_text(encoding="utf-8"))
                md = mp.read_text(encoding="utf-8")
                for forbidden in ("Dubias", "lmfpd", "fpd", "Treffen Sie", "မြန်မာ"):
                    self.assertNotIn(forbidden, md)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_healthy_openai_codex(self):
        srv, url, state = self._start_server("healthy_openai")
        try:
            scorer = lambda samples: {
                "analysis": {
                    "prediction": "gpt-6.2-sol",
                    "probability": 0.995,
                    "results": [{"display_name": "gpt-6.2-sol", "score": 3.4, "probability": 0.995}],
                }
            }
            engine = AuditEngine(scorer=scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-test-oai", models=["gpt-6.2-sol"], history_pairs=1)
            report = engine.run(cfg)
            self.assertEqual(report.protocol, "openai")
            self.assertEqual(report.verdict, "PASS")
            self.assertEqual(len(state.requests), 5)
            self.assertEqual(report.models[0].calibration.overhead_tokens, 7)
            self.assertEqual(report.models[0].calibration.multiplier, 1.0)
            self.assertEqual(report.models[0].longctx_rounds[0].cache_hit_pct_avg, 88.0)

            for (_, body), headers in zip(state.requests, state.headers):
                self.assertTrue(headers["user-agent"].startswith("codex_cli_rs/" + headers["version"] + " "))
                self.assertEqual(headers["originator"], "codex_cli_rs")
                self.assertEqual(headers["openai-beta"], "responses=experimental")
                self.assertEqual(headers["accept"], "text/event-stream")
                self.assertEqual(headers["x-codex-window-id"], headers["session_id"])
                uuid.UUID(headers["session_id"])
                self.assertEqual(body["prompt_cache_key"], headers["session_id"])
                self.assertTrue(body["stream"])
                self.assertFalse(body["store"])
                self.assertIn("Codex", body["instructions"])
                self.assertIsInstance(body["input"], list)
                self.assertIn("reasoning.encrypted_content", body["include"])
                self.assertEqual(body["reasoning"], {"effort": "low"})
            self.assertEqual(state.headers[0]["session_id"], state.headers[1]["session_id"])
            self.assertEqual(state.requests[0][1]["instructions"], state.requests[1][1]["instructions"])
            self.assertEqual(state.discovery_headers[0]["originator"], "codex_cli_rs")

            # Verify sticky session prompt_cache_key + session_id/conversation_id headers across all 3 long OpenAI requests
            long_oai = [
                (body, hdrs)
                for (path, body), hdrs in zip(state.requests, state.headers)
                if path == "/v1/responses" and len(body["input"]) > 1
            ]
            self.assertEqual(len(long_oai), 3)
            keys = {body.get("prompt_cache_key") for body, _ in long_oai}
            sids = {hdrs.get("session_id") for _, hdrs in long_oai}
            cids = {hdrs.get("conversation_id") for _, hdrs in long_oai}
            self.assertEqual(len(keys), 1)
            self.assertIsNotNone(next(iter(keys)))
            self.assertEqual(keys, sids)
            self.assertEqual(keys, cids)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_codex_calibration_stream_failures_stop_before_long_probes(self):
        for mode, detail in (("openai_sse_error", "Codex quota exhausted"), ("openai_incomplete_stream", "SSE ended")):
            with self.subTest(mode=mode):
                srv, url, state = self._start_server(mode)
                try:
                    report = AuditEngine(scorer=lambda s: {}).run(AuditConfig(
                        base_url=url, api_key="sk-test", models=["gpt-6.2-sol"], history_pairs=1,
                    ))
                    self.assertEqual(report.verdict, "WARN")
                    self.assertEqual(len(state.requests), 1)
                    self.assertIn(detail, report.models[0].calibration.upstream_error)
                    self.assertEqual(report.models[0].flags, ["UPSTREAM_ERROR"])
                finally:
                    srv.shutdown()
                    srv.server_close()

    def test_codex_calibration_accepts_gateway_json_response(self):
        srv, url, state = self._start_server("openai_json_response")
        try:
            from l3s2.probes.calibration import run_calibration

            result = run_calibration(url + "/v1", "sk-test", "openai", "gpt-6.2-sol")
            self.assertTrue(result.ok)
            self.assertEqual(result.multiplier, 1.0)
            self.assertEqual(len(state.requests), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_4x_inflation_circuit_breaker(self):
        srv, url, state = self._start_server("inflated_4x_openai")
        try:
            engine = AuditEngine(scorer=lambda s: {})
            cfg = AuditConfig(base_url=url, api_key="sk-test-4x", models=["gpt-6.2-sol"], history_pairs=1)
            report = engine.run(cfg)
            self.assertEqual(report.verdict, "FAIL")
            self.assertEqual(len(state.requests), 2)  # Short-circuited after 2-short!
            mr = report.models[0]
            self.assertEqual(mr.calibration.multiplier, 4.0)
            self.assertIn("TOKEN_INFLATION", mr.flags)
            self.assertIn("PROMPT_INJECTION", mr.flags)
            self.assertIsNotNone(mr.skipped_longctx_reason)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_upstream_errors_return_warn_and_preserve_raw_detail(self):
        for mode, expected_code in (("cc_restricted", "HTTP 400:"), ("insufficient_balance", "HTTP 403:")):
            srv, url, state = self._start_server(mode)
            try:
                engine = AuditEngine(scorer=lambda s: {})
                cfg = AuditConfig(base_url=url, api_key="sk-test", models=["claude-opus-5-5"], history_pairs=1)
                report = engine.run(cfg)
                self.assertEqual(report.verdict, "WARN")
                mr = report.models[0]
                self.assertEqual(mr.flags, ["UPSTREAM_ERROR"])
                self.assertIn(expected_code, mr.calibration.upstream_error)
                self.assertIsNotNone(mr.skipped_longctx_reason)
                # 400 retries once with "." before short-circuiting; 403 short-circuits immediately
                self.assertLessEqual(len(state.requests), 2)
                if mode == "cc_restricted":
                    self.assertEqual(len(state.requests), 2)
                    self.assertEqual(state.requests[0][1]["metadata"], state.requests[1][1]["metadata"])
                    self.assertNotEqual(state.headers[0]["x-client-request-id"], state.headers[1]["x-client-request-id"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_transparent_model_mapped_is_warn_not_substitution(self):
        srv, url, _ = self._start_server("mapped_claude")
        try:
            scorer = lambda s: {
                "analysis": {
                    "prediction": "claude-opus-5",
                    "probability": 0.998,
                    "results": [{"display_name": "claude-opus-5", "score": 3.5, "probability": 0.998}],
                }
            }
            engine = AuditEngine(scorer=scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-test", models=["claude-opus-4-7"], history_pairs=1)
            report = engine.run(cfg)
            self.assertEqual(report.verdict, "WARN")
            self.assertEqual(report.models[0].flags, ["MODEL_MAPPED"])
            self.assertNotIn("MODEL_SUBSTITUTION", report.models[0].flags)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_prompt_injection_alone_triggers_fail(self):
        srv, url, _ = self._start_server("prompt_injection_claude")
        try:
            scorer = lambda s: {
                "analysis": {
                    "prediction": "claude-opus-5.5",
                    "probability": 0.999,
                    "results": [{"display_name": "claude-opus-5.5", "score": 3.6, "probability": 0.999}],
                }
            }
            engine = AuditEngine(scorer=scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-test", models=["claude-opus-5-5"], history_pairs=1)
            report = engine.run(cfg)
            self.assertEqual(report.verdict, "FAIL")
            self.assertEqual(report.models[0].flags, ["PROMPT_INJECTION"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_multi_round_mixed_pool_detection(self):
        srv, url, _ = self._start_server("healthy_openai")
        try:
            calls = {"n": 0}

            def mixed_scorer(samples):
                calls["n"] += 1
                pred = "gpt-6.2-sol" if calls["n"] == 1 else "gpt-6-luna"
                return {"analysis": {"prediction": pred, "probability": 0.99, "results": [{"display_name": pred, "score": 3.1, "probability": 0.99}]}}

            engine = AuditEngine(scorer=mixed_scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-test", models=["gpt-6.2-sol"], rounds=2, history_pairs=1)
            report = engine.run(cfg)
            self.assertEqual(report.verdict, "FAIL")
            self.assertIn("MODEL_SUBSTITUTION", report.models[0].flags)
            self.assertIn("MIXED_POOL", report.models[0].flags)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_zero_cache_warn(self):
        srv, url, _ = self._start_server("zero_cache_claude")
        try:
            scorer = lambda s: {"analysis": {"prediction": "claude-opus-5.5", "probability": 0.99, "results": [{"display_name": "claude-opus-5.5", "score": 3.5, "probability": 0.99}]}}
            engine = AuditEngine(scorer=scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-test", models=["claude-opus-5-5"], history_pairs=1)
            report = engine.run(cfg)
            self.assertEqual(report.verdict, "WARN")
            self.assertIn("CACHE_MISS", report.models[0].flags)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_mixed_channel_auto_discovery_and_per_model_routing(self):
        srv, url, state = self._start_server("mixed_channel")
        try:
            def smart_scorer(samples):
                return {
                    "analysis": {
                        "prediction": "claude-opus-5.5",
                        "probability": 0.99,
                        "results": [{"display_name": "claude-opus-5.5", "score": 3.5, "probability": 0.99}],
                    }
                }

            engine = AuditEngine(scorer=smart_scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-mixed", history_pairs=1, max_workers=2)
            report = engine.run(cfg)

            self.assertEqual(report.protocol, "mixed")
            self.assertEqual(
                report.tested_models,
                ["claude-opus-5-5", "claude-opus-4-6-20260206", "gpt-6.2-sol", "gpt-6.1-sol"],
            )
            skipped_map = {x["model"]: x["reason"] for x in report.skipped_models}
            self.assertEqual(skipped_map["gpt-custom-unbanked"], "not_in_fpd_bank")
            self.assertEqual(skipped_map["gemini-3.5-flash"], "unsupported_protocol")
            self.assertEqual(skipped_map["gpt-image-2.5"], "non_chat")

            # Verify per-model wire protocol routing
            by_model_path = {(body["model"], path) for path, body in state.requests}
            self.assertIn(("claude-opus-5-5", "/v1/messages"), by_model_path)
            self.assertIn(("claude-opus-4-6-20260206", "/v1/messages"), by_model_path)
            self.assertIn(("gpt-6.2-sol", "/v1/responses"), by_model_path)
            self.assertIn(("gpt-6.1-sol", "/v1/responses"), by_model_path)
            self.assertEqual(len(state.requests), 20)  # 4 models * 5 requests

            md = render_vendor_safe_markdown(report)
            self.assertIn("/v1/messages (SSE) + /v1/responses (SSE)", md)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_image_only_channel_returns_warn_no_supported_models(self):
        srv, url, state = self._start_server("image_only")
        try:
            engine = AuditEngine(scorer=lambda s: {})
            cfg = AuditConfig(base_url=url, api_key="sk-img", history_pairs=1)
            report = engine.run(cfg)
            self.assertEqual(report.verdict, "WARN")
            self.assertIn("NO_SUPPORTED_MODELS", report.flags)
            self.assertEqual(report.tested_models, [])
            self.assertEqual(len(state.requests), 0)
            self.assertEqual(len(report.skipped_models), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cli_dry_run_standalone(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bin" / "l3s2"), "https://api.example.com", "-k", "sk-cli-flag-test", "--protocol", "openai", "--lang", "zh", "--dry-run"],
            cwd="/tmp",
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("验货报告", proc.stdout)
        for m in ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra"):
            self.assertIn(m, proc.stdout)
        self.assertNotIn("sk-cli-flag-test", proc.stdout)

        proc_en = subprocess.run(
            [sys.executable, str(ROOT / "bin" / "l3s2"), "https://api.example.com", "-k", "sk-cli-flag-test", "--protocol", "openai", "--lang", "en", "--dry-run"],
            cwd="/tmp",
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_en.returncode, 0, proc_en.stderr)
        self.assertIn("Audit Report", proc_en.stdout)
        self.assertIn("2-Short Calib", proc_en.stdout)
        self.assertNotIn("sk-cli-flag-test", proc_en.stdout)

    def test_vendor_markdown_english(self):
        srv, url, _ = self._start_server("healthy_claude")
        try:
            scorer = lambda s: {"analysis": {"prediction": "claude-opus-5.5", "probability": 0.99, "results": [{"display_name": "claude-opus-5.5", "score": 3.5, "probability": 0.99}]}}
            engine = AuditEngine(scorer=scorer)
            cfg = AuditConfig(base_url=url, api_key="sk-en-test", models=["claude-opus-5-5"], history_pairs=1, lang="en")
            report = engine.run(cfg)
            md = render_vendor_safe_markdown(report, lang="en")
            self.assertIn("# API Channel Audit Summary", md)
            self.assertIn("Requested Model", md)
            for forbidden in ("Dubias", "lmfpd", "fpd", "sk-en-test"):
                self.assertNotIn(forbidden, md)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
