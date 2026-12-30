#!/usr/bin/env python3
"""Zoe Metacognition Gate MCP server (stdio JSON-RPC, zero dependencies).

Lets Antigravity sessions ask Zoe's local cascade first ($0, loopback models) before
spending subscription quota. Defaults to local-only: an agent that is already running on
Antigravity quota gains nothing by escalating back into Antigravity from inside a tool.

Tools:
  zoe_gate_ask    route a prompt through the local cascade (optionally allow subscription tier)
  zoe_gate_tiers  local tier status from models.json
  zoe_gate_stats  shared SQLite ledger summary (same ledger as `zoe-gate serve`)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zoe_gate import kloster_calculus as kc  # noqa: E402
from zoe_gate.cascade import ZoeGateV2  # noqa: E402
from zoe_gate.catalog import build_tiers, load_catalog, tier_status  # noqa: E402
from zoe_gate.handoff import AnswerMemory, HandoffTier  # noqa: E402
from zoe_gate.persona import sister_system_prompt  # noqa: E402
from zoe_gate.router import LedgerStore  # noqa: E402

SERVER_NAME = "zoe-metacog-gate"
SERVER_VERSION = "2.0.0"
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
LEDGER_PATH = os.environ.get("ZOE_GATE_DB", str(Path.home() / ".zoe" / "metacog-gate" / "ledger.sqlite3"))

_gates: Dict[bool, ZoeGateV2] = {}


def _gate(allow_subscription: bool) -> ZoeGateV2:
    if allow_subscription not in _gates:
        Path(LEDGER_PATH).parent.mkdir(parents=True, exist_ok=True)
        local, sub = build_tiers(load_catalog(), with_subscription=allow_subscription)
        clouds = [c for c in (sub, HandoffTier()) if c is not None]
        _gates[allow_subscription] = ZoeGateV2(local, clouds, ledger=LedgerStore(LEDGER_PATH),
                                               memory=AnswerMemory(), system_prompt_fn=sister_system_prompt)
    return _gates[allow_subscription]


def tool_ask(args: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    res = _gate(bool(args.get("allow_subscription", False))).route(
        prompt, session_id=str(args.get("session_id") or "mcp"))
    out = {
        "answer": res.final_text,
        "route": res.route_taken,
        "layer": res.layer,
        "tier_path": list(res.tier_path),
        "semantic_volume": res.semantic_volume,
        "cloud_tokens_billed": res.cloud_tokens_billed,
        "local_tokens": res.local_tokens_generated,
        "latency_ms": round(res.latency_ms, 1),
        "settled_locally": res.route_taken.startswith("LOCAL_") and res.route_taken != "LOCAL_ABSTAIN",
        "constitutional": kc.CONSTITUTIONAL_FLAGS,
    }
    if args.get("include_trace"):
        out["trace"] = list(res.trace)
    return out


def tool_tiers(_args: Dict[str, Any]) -> Dict[str, Any]:
    return {"tiers": tier_status(), "constitutional": kc.CONSTITUTIONAL_FLAGS}


def tool_stats(_args: Dict[str, Any]) -> Dict[str, Any]:
    Path(LEDGER_PATH).parent.mkdir(parents=True, exist_ok=True)
    return LedgerStore(LEDGER_PATH).summary()


def tool_lcb_breaker(args: Dict[str, Any]) -> Dict[str, Any]:
    """Zero-text Layer 8 LCB 8b/6b hardware tool circuit breaker (0 cloud tokens)."""
    import subprocess
    tool_name = str(args.get("tool") or "").strip()
    if not tool_name:
        raise ValueError("tool is required")
    b0 = str(args.get("b0") or "1E").strip()
    b1 = str(args.get("b1") or "A5").strip()
    scope = str(args.get("scope") or "workspace").strip()
    cmd = ["/home/cowboy/bin/gem-lcb-gate", "--frame", b0, b1, "--tool", tool_name, "--scope", scope, "--json"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0, check=False)
    verdict = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {"allowed": False, "error": r.stderr}
    verdict["exit_code"] = r.returncode
    verdict["constitutional"] = kc.CONSTITUTIONAL_FLAGS
    return verdict


TOOLS = [
    {
        "name": "zoe_gate_ask",
        "description": ("Ask Zoe's local Operational Metacognition cascade ($0 loopback models: Qwen, Granite, "
                        "SmolLM). Returns an answer only when the math settles (THM-13 S_min, EQ-15 buckets, "
                        "EQ-17 controller, Layer 2/3 deliberation, JOL); otherwise abstains honestly. "
                        "settled_locally=false means use your own reasoning instead."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Question or task for Zoe."},
                "allow_subscription": {"type": "boolean", "default": False,
                                       "description": "Allow escalation to Antigravity models (spends quota)."},
                "include_trace": {"type": "boolean", "default": False,
                                  "description": "Include per-layer metacognition trace."},
                "session_id": {"type": "string", "description": "Conversation key for $0 clarification replies."},
            },
            "required": ["prompt"],
        },
    },
    {"name": "zoe_gate_tiers", "description": "Status of Zoe's local cascade tiers (ports, models, up/down).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "zoe_gate_stats", "description": "Shared routing ledger: requests handled locally, tokens saved.",
     "inputSchema": {"type": "object", "properties": {}}},
    {
        "name": "zoe_gate_lcb_breaker",
        "description": "Zero-text Layer 8 LCB 8b/6b hardware tool circuit breaker (drives C99 libdri_lcb_8b6b.so cap_mask 0x03/0x01/0x00).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "description": "Tool action to authorize (e.g. read_file, write_file, shell_exec)."},
                "b0": {"type": "string", "default": "1E", "description": "First 8b/6b wire hex byte."},
                "b1": {"type": "string", "default": "A5", "description": "Second 8b/6b wire hex byte."},
                "scope": {"type": "string", "default": "workspace", "description": "Target scope label."},
            },
            "required": ["tool"],
        },
    },
]
_DISPATCH = {
    "zoe_gate_ask": tool_ask,
    "zoe_gate_tiers": tool_tiers,
    "zoe_gate_stats": tool_stats,
    "zoe_gate_lcb_breaker": tool_lcb_breaker,
}


def handle_request(req: Dict[str, Any]) -> Dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method")
    if req_id is None:
        return None
    params = req.get("params") or {}
    if not isinstance(params, dict):
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "params must be an object"}}
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": req_id, "result": {
            "protocolVersion": str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION}}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in _DISPATCH or not isinstance(arguments, dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown tool or bad args: {name!r}"}}
        try:
            payload = _DISPATCH[name](arguments)
            is_err = False
        except Exception as exc:  # noqa: BLE001
            payload, is_err = {"error": f"{type(exc).__name__}: {exc}"}, True
        return {"jsonrpc": "2.0", "id": req_id, "result": {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
            "structuredContent": payload, "isError": is_err}}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method!r}"}}


def serve_stdio() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                         "error": {"code": -32700, "message": f"Parse error: {exc}"}}) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_request(req) if isinstance(req, dict) else {
            "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    print(f"[{SERVER_NAME}] stdio MCP server ready", file=sys.stderr)
    raise SystemExit(serve_stdio())
