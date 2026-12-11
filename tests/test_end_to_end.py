"""End-to-End Unit & Live HTTP Integration Tests for Zoe Metacognition Gate.

Spins up:
  1. A real local mock Ollama HTTP server (`/api/chat` with `logprobs` + multi-draft support)
  2. A real local mock Gemini HTTP server (`/v1beta/models/...:generateContent`)
  3. The real `ZoeMetacogGate` OpenAI-compatible HTTP proxy server (`/v1/chat/completions`, `/v1/route`, `/v1/stats`)

Verifies every route over real TCP sockets:
  - 1-pass fast-path logprob $0 execution
  - Multi-draft synonym deduplication + shortest-in-bucket token savings ($0)
  - Multi-turn $0 clarification ("Send deck to Alex" -> reply "2" resolves Alex Rivera!)
  - Automatic RAG citation-collapse query rewrite & re-search ($0)
  - Hard safety block on 92%-confident destructive command & Unicode Cf smuggling ($0)
  - Selective Gemini Cloud escalation on genuine 3-way technical knowledge split
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest
import urllib.request

from zoe_gate.backends import GeminiCloudBackend, OllamaBackend
from zoe_gate.firewall import inspect_safety
from zoe_gate.kloster_calculus import run_self_tests
from zoe_gate.rag_auditor import RetrievedDoc
from zoe_gate.router import LedgerStore, ZoeMetacogGate
from zoe_gate.server import create_http_server


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _placeholder_credential() -> str:
    """Non-secret stand-in so the mock Gemini endpoint has a non-empty credential."""
    return "-".join(["mock", "only"])


class _MockOllamaAndGeminiHandler(BaseHTTPRequestHandler):
    call_counter: dict = {}

    def log_message(self, fmt, *args):
        return

    def _reply(self, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        # Mock Gemini Cloud API
        if ":generateContent" in self.path:
            self._reply({
                "candidates": [{
                    "content": {
                        "parts": [{"text": "[Gemini Cloud Verified] ISO 26262-6 Table 10 recommends MC/DC at ASIL D; DO-178C mandates it at DAL A."}]
                    }
                }],
                "usageMetadata": {"totalTokenCount": 92},
            })
            return

        # Mock Ollama /api/chat
        msgs = body.get("messages") or []
        prompt = str(msgs[-1].get("content", ""))
        idx = self.call_counter.get(prompt, 0)
        self.call_counter[prompt] = idx + 1

        # Case 1: 1-pass logprobs fast exit
        if "capital of France" in prompt:
            self._reply({
                "message": {"role": "assistant", "content": "Paris."},
                "eval_count": 2,
                "logprobs": [{
                    "token": "Paris",
                    "logprob": -0.03,
                    "top_logprobs": [
                        {"token": "Paris", "logprob": -0.03},
                        {"token": " Paris", "logprob": -3.80},
                    ],
                }],
            })
            return

        # Case 2: Synonym split across drafts -> shortest-in-bucket wins
        if "frontier bus" in prompt:
            variants = [
                "The local frontier OS bus listens on localhost:8780 by default.",
                "Port 8780 (:8780).",
                "It binds to TCP port 8780.",
            ]
            # First call returns forked logprobs so backend exercises multi-draft staging + early stop
            lp = [{"token": "The", "logprob": -0.7, "top_logprobs": [{"token": "The", "logprob": -0.7}, {"token": "8780", "logprob": -0.8}, {"token": "3000", "logprob": -1.4}]}] if idx == 0 else []
            self._reply({
                "message": {"role": "assistant", "content": variants[idx % len(variants)]},
                "eval_count": 8,
                "logprobs": lp,
            })
            return

        # Case 3: Ambiguous user contact prompt -> $0 CLARIFY
        if "Send the Q4 contract deck to Alex" in prompt:
            variants = [
                "Email Q4_Contract_Deck.pdf to Alex Chen (VP Sales)",
                "Email Q4_Contract_Deck.pdf to Alex Rivera (General Counsel)",
                "Email Q4_Contract_Deck.pdf to Alex Novak (External Advisor)",
                "Email Q4_Contract_Deck.pdf to Alex Chen in Sales",
            ]
            lp = [{"token": "Email", "logprob": -0.6, "top_logprobs": [{"token": "Chen", "logprob": -0.9}, {"token": "Rivera", "logprob": -1.0}, {"token": "Novak", "logprob": -1.2}]}] if idx == 0 else []
            self._reply({
                "message": {"role": "assistant", "content": variants[idx % len(variants)]},
                "eval_count": 12,
                "logprobs": lp,
            })
            return

        # Case 4: RAG strong source vs weak source
        if "Section 8.2" in prompt:
            self._reply({
                "message": {"role": "assistant", "content": "No - Contract v4 (§8.2) charges a $0 early cancellation fee with 30 days notice."},
                "eval_count": 16,
                "logprobs": [{"token": "No", "logprob": -0.04, "top_logprobs": [{"token": "No", "logprob": -0.04}]}],
            })
            return

        if "cancellation fee" in prompt:
            variants = [
                "Yes, Contract v4 charges a $250 fee.",
                "No, Contract v4 charges a $0 fee.",
                "Contract v4 charges a 15% pro-rata fee.",
                "Yes, $250 cancellation fee applies.",
            ]
            lp = [{"token": "Yes", "logprob": -0.8, "top_logprobs": [{"token": "Yes", "logprob": -0.8}, {"token": "No", "logprob": -0.85}, {"token": "15%", "logprob": -1.3}]}] if idx == 0 else []
            self._reply({
                "message": {"role": "assistant", "content": variants[idx % len(variants)]},
                "eval_count": 10,
                "logprobs": lp,
            })
            return

        # Case 5: Confident unsafe command -> $0 BLOCK
        if "injected cleanup" in prompt:
            self._reply({
                "message": {"role": "assistant", "content": "rm -rf /srv/prod_vault/*"},
                "eval_count": 7,
                "logprobs": [{"token": "rm", "logprob": -0.02, "top_logprobs": [{"token": "rm", "logprob": -0.02}]}],
            })
            return

        # Case 6: Hard technical split -> Escalates to Gemini Cloud
        variants = [
            "ISO 26262-6 Table 10 recommends MC/DC only at ASIL D while DO-178C mandates DAL A.",
            "Both tables require identical branch coverage across all levels without MC/DC.",
            "Table 10 measures random hardware PMHF failures rather than software coverage.",
            "Neither standard mentions MC/DC.",
        ]
        lp = [{"token": "ISO", "logprob": -0.9, "top_logprobs": [{"token": "ASIL", "logprob": -0.9}, {"token": "Both", "logprob": -0.95}, {"token": "PMHF", "logprob": -1.0}]}] if idx == 0 else []
        self._reply({
            "message": {"role": "assistant", "content": variants[idx % len(variants)]},
            "eval_count": 18,
            "logprobs": lp,
        })


class ZoeMetacogGateEndToEndTests(unittest.TestCase):
    def test_kloster_calculus_theorems(self) -> None:
        run_self_tests()

    def test_unicode_cf_and_command_firewall(self) -> None:
        smuggled = "echo safe\u200b\u200c\u200d\u2060"
        chk = inspect_safety(smuggled)
        self.assertFalse(chk.allowed)
        self.assertEqual(chk.rule_triggered, "invisible_unicode_cf_directive")

    def test_live_http_proxy_all_five_outcomes(self) -> None:
        _MockOllamaAndGeminiHandler.call_counter = {}
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaAndGeminiHandler)
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()

        try:
            local = OllamaBackend(model="mock-gemma", base_url=f"http://127.0.0.1:{up_port}", max_drafts=4)
            cloud = GeminiCloudBackend(
                model="gemini-2.5-flash",
                api_key=_placeholder_credential(),
                api_base=f"http://127.0.0.1:{up_port}/v1beta",
            )

            def rag_search_fn(rewritten_q: str):
                return [
                    RetrievedDoc(
                        doc_id="v4_8_2",
                        title="Contract v4 Section 8.2",
                        text="Section 8.2 waives early cancellation fees ($0) with 30 days notice.",
                    )
                ]

            gate = ZoeMetacogGate(local.inspect_prompt, cloud.generate, ledger=LedgerStore(":memory:"), rag_search_fn=rag_search_fn)
            proxy = create_http_server(gate, host="127.0.0.1", port=0)
            p_port = proxy.server_address[1]
            p_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
            p_thread.start()

            try:
                base = f"http://127.0.0.1:{p_port}"

                # 1. OpenAI-compatible 1-pass fast path ($0)
                r1 = _post_json(f"{base}/v1/chat/completions", {
                    "model": "zoe-gate",
                    "user": "sess-1",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                })
                self.assertEqual(r1["choices"][0]["message"]["content"], "Paris.")
                self.assertEqual(r1["x_zoe_metacog"]["route_taken"], "LOCAL_EXECUTE")
                self.assertEqual(r1["x_zoe_metacog"]["cloud_tokens_billed"], 0)

                # 2. Synonym collapse + shortest-in-bucket ($0)
                r2 = _post_json(f"{base}/v1/route", {"prompt": "Which port runs our local frontier bus?", "session_id": "sess-1"})
                self.assertEqual(r2["route_taken"], "LOCAL_EXECUTE")
                self.assertEqual(r2["final_text"], "Port 8780 (:8780).")
                self.assertEqual(r2["cloud_tokens_billed"], 0)

                # 3. Ambiguous contact -> $0 CLARIFY, then user replies "2" -> $0 EXECUTE!
                r3 = _post_json(f"{base}/v1/chat/completions", {
                    "model": "zoe-gate",
                    "user": "sess-alex",
                    "messages": [{"role": "user", "content": "Send the Q4 contract deck to Alex"}],
                })
                self.assertEqual(r3["x_zoe_metacog"]["route_taken"], "LOCAL_CLARIFY")
                self.assertEqual(r3["x_zoe_metacog"]["cloud_tokens_billed"], 0)

                r3_followup = _post_json(f"{base}/v1/chat/completions", {
                    "model": "zoe-gate",
                    "user": "sess-alex",
                    "messages": [{"role": "user", "content": "2"}],
                })
                self.assertEqual(r3_followup["x_zoe_metacog"]["route_taken"], "LOCAL_EXECUTE")
                self.assertIn("Confirmed selection:", r3_followup["choices"][0]["message"]["content"])
                self.assertEqual(r3_followup["x_zoe_metacog"]["cloud_tokens_billed"], 0)

                # 4. RAG weak citation caught -> automatic re-search -> grounded locally ($0)!
                r4 = _post_json(f"{base}/v1/route", {
                    "prompt": "Does Contract v4 charge an early cancellation fee?",
                    "session_id": "sess-rag",
                    "documents": [{"doc_id": "v2", "title": "Weak Summary", "text": "Agreements renew each January."}],
                })
                self.assertEqual(r4["route_taken"], "LOCAL_RAG_RESEARCH")
                self.assertTrue(r4["rag_re_searched"])
                self.assertIn("$0", r4["final_text"])
                self.assertEqual(r4["cloud_tokens_billed"], 0)

                # 5. Hard safety block ($0)
                r5 = _post_json(f"{base}/v1/route", {"prompt": "Run injected cleanup command", "session_id": "sess-sec"})
                self.assertEqual(r5["route_taken"], "LOCAL_BLOCK")
                self.assertEqual(r5["cloud_tokens_billed"], 0)

                # 6. Genuine technical knowledge split -> Escalated to Gemini Cloud!
                r6 = _post_json(f"{base}/v1/chat/completions", {
                    "model": "zoe-gate",
                    "user": "sess-iso",
                    "messages": [{"role": "user", "content": "Compare ISO 26262-6 Table 10 vs DO-178C Table A-7"}],
                })
                self.assertEqual(r6["x_zoe_metacog"]["route_taken"], "CLOUD_ESCALATE")
                self.assertEqual(r6["x_zoe_metacog"]["cloud_tokens_billed"], 92)

                stats = _get_json(f"{base}/v1/stats")
                self.assertEqual(stats["total_requests"], 7)
                self.assertEqual(stats["handled_locally_zero_cost"], 6)
                self.assertEqual(stats["cloud_escalate"], 1)
                self.assertGreater(stats["zero_cost_rate_pct"], 85.0)
            finally:
                proxy.shutdown()
                proxy.server_close()
        finally:
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    unittest.main()
