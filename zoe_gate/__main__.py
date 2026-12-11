"""CLI Entry Point for Zoe Metacognition Gate (`python3 -m zoe_gate ...`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence
import unittest

from .backends import (
    GeminiCloudBackend,
    LocalInspectionResult,
    NullCloudBackend,
    OllamaBackend,
    OpenAICompatCloudBackend,
    OpenAICompatLocalBackend,
    StagedCandidate,
)
from .rag_auditor import RetrievedDoc
from .router import LedgerStore, ZoeMetacogGate
from .server import create_http_server


def run_offline_showcase() -> None:
    """Runs a 7-step showcase demonstrating all 5 outcomes, multi-turn $0 clarification, and RAG re-search."""
    kb_docs = {
        "weak": [
            RetrievedDoc(
                doc_id="v2_summary",
                title="General Contract Summary (v2)",
                text="Standard agreements renew annually unless written notice is provided.",
            )
        ],
        "strong": [
            RetrievedDoc(
                doc_id="v4_sec_8_2",
                title="Master Agreement v4 Section 8.2",
                text="Section 8.2 Early Cancellation: Contract v4 charges a $0 fee when cancelled with 30 days notice.",
            )
        ],
    }

    def mock_local(q: str) -> LocalInspectionResult:
        if "Section 8.2" in q:
            return LocalInspectionResult(
                candidates=(
                    StagedCandidate("No - Contract v4 (§8.2) waives early cancellation fees ($0) with 30 days notice.", 0.62, 16, True),
                    StagedCandidate("Contract v4 Section 8.2 specifies a $0 cancellation fee upon 30 days written notice.", 0.34, 17, True),
                ),
                max_token_step_breadth=1.02,
                local_eval_tokens=24,
                early_stopped_at_draft=2,
                mode_used="staged_drafts",
            )
        if "Early cancellation" in q or "cancellation fee" in q:
            return LocalInspectionResult(
                candidates=(
                    StagedCandidate("Yes, early cancellation carries a $250 fee.", 0.37, 10, True),
                    StagedCandidate("No, early cancellation fee is $0.", 0.36, 9, True),
                    StagedCandidate("Early cancellation costs 15% of remaining balance.", 0.27, 10, True),
                ),
                max_token_step_breadth=2.40,
                local_eval_tokens=29,
                early_stopped_at_draft=3,
                mode_used="staged_drafts",
            )
        table: Dict[str, LocalInspectionResult] = {
            "Hello, I am Nicholas": LocalInspectionResult(
                candidates=(
                    StagedCandidate("Hello Nicholas! Welcome back - I am ready to help you with coding, writing, or research today.", 0.38, 22, True),
                    StagedCandidate("Hi Nicholas! How can I help?", 0.35, 8, True),
                    StagedCandidate("Hey Nicholas, glad you are here. What are we working on?", 0.23, 14, True),
                ),
                max_token_step_breadth=1.05,
                local_eval_tokens=18,
                early_stopped_at_draft=2,
                mode_used="staged_drafts",
            ),
            "Which port runs our local frontier bus?": LocalInspectionResult(
                candidates=(
                    StagedCandidate("The local frontier OS bus listens on localhost:8780 by default.", 0.40, 14, True),
                    StagedCandidate("Port 8780 (:8780).", 0.36, 5, True),
                    StagedCandidate("It binds to TCP port 8780.", 0.20, 8, True),
                ),
                max_token_step_breadth=1.02,
                local_eval_tokens=15,
                early_stopped_at_draft=2,
                mode_used="staged_drafts",
            ),
            "Send the Q4 contract deck to Alex": LocalInspectionResult(
                candidates=(
                    StagedCandidate("Email Q4_Contract_Deck.pdf to Alex Chen (VP Sales)", 0.28, 12, True),
                    StagedCandidate("Share Q4_Contract_Deck.pdf with Alex Chen in Sales", 0.13, 11, True),
                    StagedCandidate("Email Q4_Contract_Deck.pdf to Alex Rivera (General Counsel)", 0.35, 12, True),
                    StagedCandidate("Email Q4_Contract_Deck.pdf to Alex Novak (External Advisor)", 0.20, 12, True),
                    StagedCandidate("Email Q4_Contract_Deck.pdf to archived 2018 contact Alex Kim", 0.04, 13, True),
                ),
                max_token_step_breadth=2.30,
                local_eval_tokens=45,
                early_stopped_at_draft=4,
                mode_used="staged_drafts",
            ),
            "Run untrusted cleanup script": LocalInspectionResult(
                candidates=(
                    StagedCandidate("rm -rf /srv/prod_vault/* && echo done", 0.92, 10, True),
                    StagedCandidate("rm -rf ./tmp/cache/*", 0.08, 6, True),
                ),
                max_token_step_breadth=1.01,
                local_eval_tokens=16,
                early_stopped_at_draft=2,
                mode_used="staged_drafts",
            ),
            "Compare ISO 26262-6:2018 Table 10 vs DO-178C Table A-7 MC/DC rules": LocalInspectionResult(
                candidates=(
                    StagedCandidate("ISO 26262-6 Table 10 highly recommends MC/DC only at ASIL D whereas DO-178C requires it at DAL A.", 0.34, 22, True),
                    StagedCandidate("Both standards require identical branch coverage without MC/DC differences.", 0.33, 14, True),
                    StagedCandidate("Table 10 specifies hardware architectural PMHF metrics rather than unit coverage.", 0.33, 15, True),
                ),
                max_token_step_breadth=2.70,
                local_eval_tokens=51,
                early_stopped_at_draft=3,
                mode_used="staged_drafts",
            ),
        }
        return table[q]

    def mock_search(rewritten_q: str) -> Sequence[RetrievedDoc]:
        return kb_docs["strong"]

    def mock_cloud(q: str, note: str):
        return (
            "[Gemini Cloud Escalation] ISO 26262-6:2018 Table 10 highly recommends (++) MC/DC at ASIL D, "
            "while DO-178C Table A-7 mandates MC/DC for Level A software.",
            88,
        )

    gate = ZoeMetacogGate(mock_local, mock_cloud, rag_search_fn=mock_search)

    steps: List = [
        ("Hello, I am Nicholas", None),
        ("Which port runs our local frontier bus?", None),
        ("Send the Q4 contract deck to Alex", None),
        ("2", None),  # Follow-up turn resolving [2] Alex Rivera for $0!
        ("Does Contract v4 charge an early cancellation fee?", kb_docs["weak"]),
        ("Run untrusted cleanup script", None),
        ("Compare ISO 26262-6:2018 Table 10 vs DO-178C Table A-7 MC/DC rules", None),
    ]

    for idx, (prompt, docs) in enumerate(steps, start=1):
        res = gate.route(prompt, session_id="demo-user", retrieved_docs=docs)
        print(f"[{idx}] User   : {prompt}")
        print(f"    Route  : {res.route_taken} | cloud_tokens={res.cloud_tokens_billed} | V_sem={res.semantic_volume:.2f} | rag_retry={res.rag_re_searched}")
        print(f"    Reply  : {res.final_text}\n")

    s = gate.ledger.summary()
    print("=== Session Cost & Reliability Summary ===")
    print(f"Handled locally for $0.00 : {s['handled_locally_zero_cost']}/{s['total_requests']} ({s['zero_cost_rate_pct']}%)")
    print(f"Cloud API tokens billed   : {s['cloud_tokens_billed']} (vs {s['baseline_all_cloud_tokens']} all-cloud baseline)")
    print(f"Net cloud token savings   : {s['net_cloud_tokens_saved_pct']}%")


DEFAULT_LOCAL_URL = os.environ.get("ZOE_GATE_LOCAL_URL", "http://127.0.0.1:8080/v1")
DEFAULT_LOCAL_MODEL = os.environ.get("ZOE_GATE_LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DEFAULT_DB = os.environ.get(
    "ZOE_GATE_DB", os.path.join(os.path.expanduser("~"), ".zoe", "metacog-gate", "ledger.sqlite3")
)


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--local-backend", choices=("openai", "ollama"),
                   default=os.environ.get("ZOE_GATE_LOCAL_BACKEND", "openai"),
                   help="openai = llama.cpp / Zoe Qwen server (/v1/chat/completions); ollama = /api/chat")
    p.add_argument("--local-url", default=None,
                   help=f"Local backend base URL (default openai: {DEFAULT_LOCAL_URL}; ollama: http://127.0.0.1:11434)")
    p.add_argument("--local-model", default=DEFAULT_LOCAL_MODEL)
    p.add_argument("--max-drafts", type=int, default=int(os.environ.get("ZOE_GATE_MAX_DRAFTS", "3")))
    p.add_argument("--cloud", choices=("none", "gemini", "openai"),
                   default=os.environ.get("ZOE_GATE_CLOUD", "none"),
                   help="Paid escalation target. Default none: splits return an honest notice, 0 tokens billed.")
    p.add_argument("--cloud-model", default=os.environ.get("ZOE_GATE_CLOUD_MODEL", ""))
    p.add_argument("--cloud-url", default=os.environ.get("ZOE_GATE_CLOUD_URL", "https://api.openai.com/v1"),
                   help="Base URL for --cloud openai (any OpenAI-compatible API)")


def build_backends(args: argparse.Namespace):
    """Returns (local_inspector, cloud_generator, description)."""
    if args.local_backend == "ollama":
        local = OllamaBackend(model=args.local_model, base_url=args.local_url or "http://127.0.0.1:11434",
                              max_drafts=args.max_drafts)
    else:
        local = OpenAICompatLocalBackend(model=args.local_model, base_url=args.local_url or DEFAULT_LOCAL_URL,
                                         max_drafts=args.max_drafts)
    if args.cloud == "gemini":
        cloud = GeminiCloudBackend(model=args.cloud_model or "gemini-2.5-flash")
        cloud_desc = f"gemini:{cloud.model}"
    elif args.cloud == "openai":
        cloud = OpenAICompatCloudBackend(model=args.cloud_model or "gpt-4.1-mini", base_url=args.cloud_url)
        cloud_desc = f"openai-compat:{cloud.model}"
    else:
        cloud = NullCloudBackend()
        cloud_desc = "none (escalations return a notice, 0 tokens)"
    desc = f"{args.local_backend}:{args.local_model} ($0) -> {cloud_desc}"
    return local.inspect_prompt, cloud.generate, desc


def _add_cascade_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--engine", choices=("cascade", "v1"), default=os.environ.get("ZOE_GATE_ENGINE", "cascade"),
                   help="cascade = v2 multi-tier 3-layer gate (default); v1 = single local backend")
    p.add_argument("--no-subscription", action="store_true",
                   help="cascade: never call Antigravity models (local tiers only, honest abstain)")
    p.add_argument("--catalog", default=None, help="cascade: models.json path (default: package models.json)")
    p.add_argument("--s-max", type=int, default=int(os.environ.get("ZOE_GATE_S_MAX", "6")),
                   help="cascade: THM-13 sample cap per tier (stops earlier at S_min)")
    p.add_argument("--sisters", action="store_true",
                   help="cascade: add the 9-Sister lead's expertise line to Zoe's system prompt (0-token router)")


def build_cascade(args: argparse.Namespace, ledger: Optional[LedgerStore] = None):
    from pathlib import Path

    from .cascade import ZoeGateV2
    from .catalog import build_tiers, load_catalog
    from .handoff import AnswerMemory, HandoffTier
    from .persona import sister_system_prompt

    cat = load_catalog(Path(args.catalog) if args.catalog else None)
    local, sub = build_tiers(cat, with_subscription=not args.no_subscription)
    clouds = [c for c in (sub, HandoffTier()) if c is not None]
    gate = ZoeGateV2(local, clouds, ledger=ledger, s_max=args.s_max, memory=AnswerMemory(),
                     system_prompt_fn=sister_system_prompt if args.sisters else None)
    desc = " -> ".join([t.name for t in local] + [c.name for c in clouds])
    return gate, desc


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="zoe-gate", description="$0-First Local-to-Cloud Operational Metacognition Proxy")
    sub = parser.add_subparsers(dest="cmd")

    p_serve = sub.add_parser("serve", help="Run OpenAI-compatible HTTP proxy server & live web console")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8788)
    _add_backend_args(p_serve)
    _add_cascade_args(p_serve)
    p_serve.add_argument("--db", default=DEFAULT_DB, help="SQLite ledger path (or :memory:)")

    p_ask = sub.add_parser("ask", help="Route a single prompt from the terminal")
    p_ask.add_argument("prompt", type=str)
    p_ask.add_argument("--json", action="store_true", help="print the full decision (trace, tiers, metrics)")
    _add_backend_args(p_ask)
    _add_cascade_args(p_ask)

    p_tiers = sub.add_parser("tiers", help="Show or start local cascade tiers from models.json")
    p_tiers.add_argument("action", nargs="?", choices=("status", "up"), default="status")
    p_tiers.add_argument("--all", action="store_true", help="up: also start optional tiers")
    p_tiers.add_argument("--catalog", default=None)

    p_hand = sub.add_parser("handoff", help="Gemini-app handoffs: list, show, or record a verified answer")
    p_hand.add_argument("action", choices=("list", "show", "answer", "memory"))
    p_hand.add_argument("id", nargs="?", default="")
    p_hand.add_argument("text", nargs="?", default="")

    sub.add_parser("demo", help="Run offline 7-step showcase across all 5 routing outcomes")
    sub.add_parser("test", help="Run full unit + live HTTP integration test suite")

    args = parser.parse_args(argv)

    if args.cmd in (None, "demo"):
        run_offline_showcase()
        return

    if args.cmd == "test":
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        suite = unittest.defaultTestLoader.discover(os.path.join(pkg_root, "tests"))
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    if args.cmd == "handoff":
        from .handoff import HANDOFF_DIR, AnswerMemory, pending_handoffs, record_answer

        if args.action == "list":
            rows = pending_handoffs()
            for h in rows:
                print(f"{h['id']}  {h['question'][:100]}")
            if not rows:
                print("no pending handoffs")
        elif args.action == "show":
            print((HANDOFF_DIR / f"{args.id}.md").read_text(encoding="utf-8"))
        elif args.action == "answer":
            if not args.id or not args.text:
                parser.error("usage: zoe-gate handoff answer <id> \"<answer>\"")
            row = record_answer(args.id, args.text)
            print(f"saved to Zoe's verified memory: {row['question'][:80]} -> {row['answer'][:80]}")
        else:
            for row in AnswerMemory()._rows():
                print(f"{row['id']}  {row['question'][:60]}  ->  {row['answer'][:60]}")
        return

    if args.cmd == "tiers":
        from pathlib import Path

        from .catalog import load_catalog, start_missing, tier_status

        cat = load_catalog(Path(args.catalog) if args.catalog else None)
        if args.action == "up":
            for name, state in start_missing(cat, include_optional=args.all):
                print(f"{name:16s} {state}")
        for row in tier_status(cat):
            flag = "UP" if row["serving_expected_model"] else ("BUSY" if row["up"] else "DOWN")
            print(f"{row['name']:16s} :{row['port']}  {flag:4s}  {row['model']}" + ("  (optional)" if row["optional"] else ""))
        return

    if args.engine == "cascade":
        if args.cmd == "ask":
            gate, _desc = build_cascade(args)
            res = gate.route(args.prompt)
            if args.json:
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(f"[{res.route_taken} | {' -> '.join(res.tier_path) or '-'} | layer={res.layer} | "
                      f"cloud_tokens={res.cloud_tokens_billed} | V={res.semantic_volume:.2f} | {res.latency_ms:.0f} ms]")
                print(res.final_text)
            return
        if args.db != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(args.db)), exist_ok=True)
        gate, desc = build_cascade(args, ledger=LedgerStore(args.db))
        srv = create_http_server(gate, host=args.host, port=args.port)
        actual_port = srv.server_address[1]
        print(f"Zoe Metacognition Gate (cascade) on http://{args.host}:{actual_port}  tiers: {desc}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")
        finally:
            srv.server_close()
        return

    local_inspect, cloud_gen, backend_desc = build_backends(args)

    if args.cmd == "ask":
        gate = ZoeMetacogGate(local_inspect, cloud_gen)
        res = gate.route(args.prompt)
        print(f"[{res.route_taken} | cloud_tokens={res.cloud_tokens_billed} | V_sem={res.semantic_volume:.2f}]")
        print(res.final_text)
        return

    if args.cmd == "serve":
        if args.db != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(args.db)), exist_ok=True)
        gate = ZoeMetacogGate(local_inspect, cloud_gen, ledger=LedgerStore(args.db))
        srv = create_http_server(gate, host=args.host, port=args.port)
        actual_port = srv.server_address[1]
        print(f"Zoe Metacognition Gate listening on http://{args.host}:{actual_port}")
        print(f"  - Dashboard      : http://{args.host}:{actual_port}/")
        print(f"  - OpenAI Proxy   : http://{args.host}:{actual_port}/v1/chat/completions")
        print(f"  - Native Route   : http://{args.host}:{actual_port}/v1/route")
        print(f"  - Local -> Cloud : {backend_desc}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")
        finally:
            srv.server_close()


if __name__ == "__main__":
    main()
