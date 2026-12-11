"""Tests for the local-first integration layer (v1.1).

Covers: NullCloudBackend, fail-soft cloud escalation, header-only Gemini key,
honest User-Agent, CLI backend defaults, and an optional live check against
the Zoe Qwen server on 127.0.0.1:8080 (skipped when it is not running).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unittest
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zoe_gate import backends  # noqa: E402
from zoe_gate.__main__ import _add_backend_args, build_backends  # noqa: E402
from zoe_gate.backends import (  # noqa: E402
    GeminiCloudBackend,
    LocalInspectionResult,
    NullCloudBackend,
    OpenAICompatLocalBackend,
    StagedCandidate,
)
from zoe_gate.router import ZoeMetacogGate  # noqa: E402

SPLIT_PROMPT = "Compare ISO 26262-6:2018 Table 10 vs DO-178C Table A-7 MC/DC rules"


def _split_local(_q: str) -> LocalInspectionResult:
    """Three contradictory factual drafts: forces CLOUD_ESCALATE."""
    return LocalInspectionResult(
        candidates=(
            StagedCandidate("ISO 26262-6 Table 10 recommends MC/DC at ASIL D; DO-178C requires it at DAL A.", 0.34, 22, True),
            StagedCandidate("Both standards require identical branch coverage without MC/DC differences.", 0.33, 14, True),
            StagedCandidate("Table 10 specifies hardware PMHF metrics rather than unit coverage.", 0.33, 15, True),
        ),
        max_token_step_breadth=2.70,
        local_eval_tokens=51,
        early_stopped_at_draft=3,
        mode_used="staged_drafts",
    )


def _parse(argv):
    p = argparse.ArgumentParser()
    _add_backend_args(p)
    return p.parse_args(argv)


class NullAndFailSoftCloudTests(unittest.TestCase):
    def test_null_cloud_bills_zero(self):
        txt, tok = NullCloudBackend().generate("anything", "note")
        self.assertEqual(tok, 0)
        self.assertIn("Escalation needed", txt)

    def test_escalation_with_null_cloud_is_zero_cost(self):
        gate = ZoeMetacogGate(_split_local, NullCloudBackend().generate)
        res = gate.route(SPLIT_PROMPT)
        self.assertEqual(res.route_taken, "CLOUD_ESCALATE")
        self.assertEqual(res.cloud_tokens_billed, 0)

    def test_cloud_exception_degrades_without_crash(self):
        def broken_cloud(_p, _n):
            raise RuntimeError("429 RESOURCE_EXHAUSTED secret-should-not-leak")

        gate = ZoeMetacogGate(_split_local, broken_cloud)
        res = gate.route(SPLIT_PROMPT)
        self.assertEqual(res.cloud_tokens_billed, 0)
        self.assertIn("Escalation failed: RuntimeError", res.final_text)
        self.assertNotIn("secret-should-not-leak", res.final_text)

    def test_negative_token_counts_are_clamped(self):
        gate = ZoeMetacogGate(_split_local, lambda _p, _n: ("ok", -5))
        self.assertEqual(gate.route(SPLIT_PROMPT).cloud_tokens_billed, 0)


class HygieneTests(unittest.TestCase):
    def test_user_agent_is_honest(self):
        self.assertNotIn("Google-Agent", backends._USER_AGENT)
        self.assertNotIn("Mozilla", backends._USER_AGENT)
        self.assertTrue(backends._USER_AGENT.startswith("zoe-metacog-gate/"))

    def test_gemini_key_sent_in_header_not_url(self):
        captured = {}

        def fake_post(url, payload, headers=None, timeout_s=45.0):
            captured["url"], captured["headers"] = url, headers or {}
            return {"candidates": [{"content": {"parts": [{"text": "hi"}]}}],
                    "usageMetadata": {"totalTokenCount": 7}}

        original = backends._http_post_json
        backends._http_post_json = fake_post
        try:
            # Non-default api_base skips the optional google-genai SDK path.
            probe = "".join(["PROBE", "VALUE", "123"])  # non-secret marker used to check URL vs header placement
            be = GeminiCloudBackend(api_key=probe, api_base="https://example.invalid/v1beta")
            txt, tok = be.generate("q")
        finally:
            backends._http_post_json = original
        self.assertEqual((txt, tok), ("hi", 7))
        self.assertNotIn("PROBEVALUE123", captured["url"])
        self.assertEqual(captured["headers"].get("x-goog-api-key"), "PROBEVALUE123")


class CliBackendTests(unittest.TestCase):
    def test_defaults_are_local_qwen_and_no_cloud(self):
        args = _parse([])
        self.assertEqual(args.local_backend, os.environ.get("ZOE_GATE_LOCAL_BACKEND", "openai"))
        self.assertEqual(args.cloud, os.environ.get("ZOE_GATE_CLOUD", "none"))
        _local, cloud, desc = build_backends(_parse(["--cloud", "none"]))
        self.assertEqual(cloud("q", "n")[1], 0)
        self.assertIn("none", desc)

    def test_ollama_and_openai_cloud_selectable(self):
        _l, _c, desc = build_backends(_parse(["--local-backend", "ollama", "--cloud", "openai",
                                              "--cloud-model", "m1"]))
        self.assertIn("ollama:", desc)
        self.assertIn("openai-compat:m1", desc)


def _qwen_up() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(_qwen_up(), "local Qwen server on 127.0.0.1:8080 not running")
class LiveLocalQwenTests(unittest.TestCase):
    def test_live_route_bills_zero_cloud_tokens(self):
        with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=5) as r:
            model = json.loads(r.read().decode())["data"][0]["id"]
        local = OpenAICompatLocalBackend(model=model, max_drafts=2)
        gate = ZoeMetacogGate(local.inspect_prompt, NullCloudBackend().generate)
        res = gate.route("Which is bigger, 2 or 7? Answer in one word.")
        self.assertEqual(res.cloud_tokens_billed, 0)
        self.assertIn(res.route_taken, {"LOCAL_EXECUTE", "LOCAL_CLARIFY", "CLOUD_ESCALATE",
                                        "LOCAL_BLOCK", "LOCAL_RAG_RESEARCH"})
        self.assertTrue(res.final_text)


if __name__ == "__main__":
    unittest.main()
