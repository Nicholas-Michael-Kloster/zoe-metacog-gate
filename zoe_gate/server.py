"""Drop-In OpenAI-Compatible HTTP Proxy Server & Built-In Live Web Console.

Endpoints:
  - POST /v1/chat/completions : Drop-in OpenAI SDK / Cursor / Continue / LangChain endpoint
  - POST /v1/route            : Native endpoint (supports RAG `documents` + `session_id`)
  - GET  /v1/stats            : Live JSON cost & $0 routing ledger
  - GET  /healthz             : Health check
  - GET  /                    : Built-in browser dashboard & live test console
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any, Dict, List
import uuid

from .rag_auditor import RetrievedDoc
from .router import ZoeMetacogGate


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Zoe Metacognition Gate  -  Live $0-First Router Console</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0b0f19; color: #e2e8f0; padding: 24px; }
    .wrap { max-width: 980px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
    .card { background: #111827; border: 1px solid #1f2937; border-radius: 14px; padding: 18px; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
    .kpi-val { font-size: 24px; font-weight: 700; color: #2dd4bf; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .row { display: flex; gap: 10px; }
    input { flex: 1; background: #030712; border: 1px solid #374151; color: #f8fafc; padding: 10px 14px; border-radius: 10px; font-size: 14px; }
    button { background: #14b8a6; color: #042f2e; font-weight: 700; border: none; padding: 10px 18px; border-radius: 10px; cursor: pointer; }
    button:hover { background: #2dd4bf; }
    pre { background: #030712; border: 1px solid #1f2937; padding: 12px; border-radius: 10px; white-space: pre-wrap; font-size: 13px; margin: 10px 0 0; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #1f2937; }
    .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #1e293b; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1 style="margin:0;font-size:20px;">Zoe Metacognition Gate  -  Live Local-to-Cloud Proxy</h1>
      <p style="margin:6px 0 0;color:#94a3b8;font-size:13px;">OpenAI-compatible endpoint ready at <code>POST /v1/chat/completions</code></p>
    </div>

    <div class="kpis">
      <div class="card"><div style="font-size:12px;color:#94a3b8;">Handled Locally ($0)</div><div id="k-local" class="kpi-val">0%</div></div>
      <div class="card"><div style="font-size:12px;color:#94a3b8;">Cloud Tokens Saved</div><div id="k-saved" class="kpi-val">0%</div></div>
      <div class="card"><div style="font-size:12px;color:#94a3b8;">Cloud Tokens Billed</div><div id="k-billed" class="kpi-val">0</div></div>
      <div class="card"><div style="font-size:12px;color:#94a3b8;">Total Requests</div><div id="k-total" class="kpi-val">0</div></div>
    </div>

    <div class="card">
      <div style="font-size:13px;font-weight:600;margin-bottom:8px;">Send Live Test Prompt</div>
      <div class="row">
        <input id="p-in" placeholder="Ask anything (or reply '1' / '2' to answer a clarification)..." />
        <button id="send-btn" type="button">Route</button>
      </div>
      <pre id="out-box">Waiting for prompt...</pre>
    </div>

    <div class="card">
      <div style="font-size:13px;font-weight:600;">Recent Routing Ledger</div>
      <table>
        <thead><tr><th>Prompt</th><th>Route</th><th>V_sem</th><th>Cloud Tok</th><th>Latency</th></tr></thead>
        <tbody id="ev-body"></tbody>
      </table>
    </div>
  </div>
  <script>
    async function refreshStats() {
      const r = await fetch('/v1/stats');
      const s = await r.json();
      document.getElementById('k-local').textContent = s.zero_cost_rate_pct + '% (' + s.handled_locally_zero_cost + '/' + s.total_requests + ')';
      document.getElementById('k-saved').textContent = s.net_cloud_tokens_saved_pct + '%';
      document.getElementById('k-billed').textContent = s.cloud_tokens_billed;
      document.getElementById('k-total').textContent = s.total_requests;
      const tb = document.getElementById('ev-body');
      tb.innerHTML = '';
      (s.recent_events || []).forEach(e => {
        const tr = document.createElement('tr');
        tr.innerHTML = '<td>' + e.prompt.slice(0, 56) + '</td><td><span class="pill">' + e.route_taken + '</span></td><td>' + e.semantic_volume + '</td><td>' + e.cloud_tokens + '</td><td>' + e.latency_ms + ' ms</td>';
        tb.appendChild(tr);
      });
    }
    document.getElementById('send-btn').addEventListener('click', async () => {
      const prompt = document.getElementById('p-in').value.trim();
      if (!prompt) return;
      document.getElementById('out-box').textContent = 'Routing...';
      const r = await fetch('/v1/route', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({prompt, session_id: 'web-console'})
      });
      const d = await r.json();
      document.getElementById('out-box').textContent = '[' + d.route_taken + ' | cloud_tokens=' + d.cloud_tokens_billed + ' | V_sem=' + d.semantic_volume.toFixed(2) + ']\\n\\n' + d.final_text;
      refreshStats();
    });
    refreshStats();
  </script>
</body>
</html>
"""


def create_http_server(gate: ZoeMetacogGate, host: str = "127.0.0.1", port: int = 8788) -> ThreadingHTTPServer:
    """Creates a ThreadingHTTPServer bound to (host, port). Pass port=0 for ephemeral test port."""

    class GateRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep server stdout quiet during automated benchmarks/tests
            return

        def _send_json(self, status: int, payload: Dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            return json.loads(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                self._send_json(200, {"status": "ok", "service": "zoe-metacog-gate"})
                return
            if self.path == "/v1/stats":
                self._send_json(200, gate.ledger.summary())
                return
            if self.path in ("/", "/index.html"):
                raw = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                data = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if self.path == "/v1/route":
                prompt = str(data.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Field 'prompt' is required."})
                    return
                session_id = str(data.get("session_id") or "default")
                raw_docs = data.get("documents") or []
                docs: List[RetrievedDoc] = [
                    RetrievedDoc(
                        doc_id=str(d.get("doc_id") or f"doc_{idx}"),
                        title=str(d.get("title") or f"Document {idx + 1}"),
                        text=str(d.get("text") or ""),
                        trust=float(d.get("trust", 0.85)),
                        strength=float(d.get("strength", 0.85)),
                    )
                    for idx, d in enumerate(raw_docs)
                ]
                res = gate.route(
                    prompt,
                    session_id=session_id,
                    retrieved_docs=docs or None,
                    shortest_in_bucket=data.get("shortest_in_bucket"),
                )
                self._send_json(200, res.to_dict())
                return

            if self.path == "/v1/chat/completions":
                messages = data.get("messages") or []
                user_msgs = [m for m in messages if m.get("role") == "user"]
                if not user_msgs:
                    self._send_json(400, {"error": {"message": "No user message found in messages."}})
                    return
                prompt = str(user_msgs[-1].get("content", "")).strip()
                session_id = str(data.get("user") or "openai-compat-session")
                res = gate.route(prompt, session_id=session_id)

                completion = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": f"zoe-gate/{res.route_taken.lower()}",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": res.final_text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": res.delivered_tokens,
                        "total_tokens": res.cloud_tokens_billed,
                    },
                    "x_zoe_metacog": res.to_dict(),
                }
                self._send_json(200, completion)
                return

            self._send_json(404, {"error": f"Unknown POST endpoint {self.path}"})

    return ThreadingHTTPServer((host, port), GateRequestHandler)
