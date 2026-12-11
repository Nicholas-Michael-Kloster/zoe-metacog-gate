#!/usr/bin/env python3
"""Fixed benchmark for the Zoe cascade: latency, local tokens, and routes per question.

Usage: python3 scripts/bench_cascade.py [--pkg DIR] [--out FILE.json]
Runs local tiers only (no subscription), same questions every time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

QUESTIONS = [
    ("What is the capital of France?", "Paris"),
    ("What is 17 times 23?", "391"),
    ("In Python, what does len([1, 2, 3]) return?", "3"),
    ("What gas do plants absorb from the air for photosynthesis?", "carbon dioxide"),
    ("How many sides does a hexagon have?", ("6", "six")),
    ("Who won the 1987 Tour de France?", "Roche"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Explain in one sentence what a hash function does.", None),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=None, help="directory containing zoe_gate (for A/B snapshots)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.pkg:
        sys.path.insert(0, args.pkg)
    from zoe_gate.cascade import ZoeGateV2
    from zoe_gate.catalog import build_tiers, load_catalog

    local, _ = build_tiers(load_catalog(), with_subscription=False)
    gate = ZoeGateV2(local, None)
    rows = []
    t_all = time.perf_counter()
    for q, expect in QUESTIONS:
        r = gate.route(q)
        ok = None if expect is None else (any(e.lower() in r.final_text.lower() for e in expect) if isinstance(expect, tuple) else (expect.lower() in r.final_text.lower()))
        if r.route_taken == "LOCAL_ABSTAIN":
            ok = "abstain"
        rows.append({"q": q, "route": r.route_taken, "layer": r.layer, "tiers": list(r.tier_path),
                     "ms": round(r.latency_ms), "local_tokens": r.local_tokens_generated,
                     "delivered_tokens": r.delivered_tokens, "correct": ok, "answer": r.final_text[:160]})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    summary = {"total_s": round(time.perf_counter() - t_all, 1),
               "local_tokens": sum(r["local_tokens"] for r in rows),
               "delivered_tokens": sum(r["delivered_tokens"] for r in rows),
               "correct": sum(1 for r in rows if r["correct"] is True),
               "wrong": sum(1 for r in rows if r["correct"] is False),
               "abstain": sum(1 for r in rows if r["correct"] == "abstain")}
    print(json.dumps(summary), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "summary": summary}, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
