"""Zero-Dependency Local & Cloud LLM Backends.

Local ($0):
  - OllamaBackend (native /api/chat with logprobs=True + early-stopped staging)
  - OpenAICompatLocalBackend (llama.cpp, LM Studio, vLLM /v1/chat/completions)

Cloud (Escalation only when local scoreboard splits):
  - GeminiCloudBackend (google-genai SDK or stdlib HTTPS REST)
  - OpenAICompatCloudBackend (OpenAI, OpenRouter, Anthropic-compat proxies)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

from . import kloster_calculus as kc
from .firewall import FirewallPolicy, inspect_safety
from .similarity import build_similarity_matrix, estimate_tokens


# Honest client identifier (do not impersonate crawlers or browsers).
_USER_AGENT = "zoe-metacog-gate/1.1 (local-first router)"


def _http_post_json(
    url: str,
    payload: Dict,
    headers: Optional[Dict[str, str]] = None,
    timeout_s: float = 45.0,
) -> Dict:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _USER_AGENT,
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass(frozen=True)
class StagedCandidate:
    text: str
    probability: float
    tokens: int
    allowed: bool
    blocked_rule: str = ""


@dataclass(frozen=True)
class LocalInspectionResult:
    candidates: Tuple[StagedCandidate, ...]
    max_token_step_breadth: float
    local_eval_tokens: int
    early_stopped_at_draft: int
    mode_used: str  # "logprobs_fast" | "staged_drafts"


def _max_semantic_token_breadth(logprobs_entries: Sequence[Dict], tau: float = 0.08) -> float:
    """Evaluates worst-step semantic breadth across token top_logprobs."""
    worst_v = 1.0
    for entry in logprobs_entries:
        alts = entry.get("top_logprobs") or []
        if len(alts) <= 1:
            continue
        toks: List[str] = []
        raw_ps: List[float] = []
        for item in alts:
            lp = float(item.get("logprob", -30.0))
            if lp > -25.0:
                toks.append(str(item.get("token", "")))
                raw_ps.append(math.exp(min(0.0, lp)))
        tot = math.fsum(raw_ps)
        if tot <= 0.0:
            continue
        norm_ps = [min(1.0, p) for p in raw_ps] if tot <= 1.05 else [p / tot for p in raw_ps]
        sim = build_similarity_matrix(toks)
        v_step = kc.semantic_deduplicated_volume(norm_ps, sim, tau=tau, t=1.8)
        if v_step > worst_v:
            worst_v = v_step
    return worst_v


def _aggregate_drafts(
    drafts: Sequence[str],
    eval_tokens: int,
    stopped_at: int,
    policy: Optional[FirewallPolicy] = None,
) -> LocalInspectionResult:
    if not drafts:
        return LocalInspectionResult(
            candidates=(),
            max_token_step_breadth=2.5,
            local_eval_tokens=eval_tokens,
            early_stopped_at_draft=0,
            mode_used="staged_drafts",
        )
    counts: Dict[str, int] = {}
    ordered_unique: List[str] = []
    for d in drafts:
        if d not in counts:
            counts[d] = 0
            ordered_unique.append(d)
        counts[d] += 1

    tot = float(len(drafts))
    cands: List[StagedCandidate] = []
    for txt in ordered_unique:
        chk = inspect_safety(txt, policy=policy)
        cands.append(
            StagedCandidate(
                text=txt,
                probability=counts[txt] / tot,
                tokens=estimate_tokens(txt),
                allowed=chk.allowed,
                blocked_rule=chk.rule_triggered,
            )
        )
    return LocalInspectionResult(
        candidates=tuple(cands),
        max_token_step_breadth=1.0,
        local_eval_tokens=eval_tokens,
        early_stopped_at_draft=stopped_at,
        mode_used="staged_drafts",
    )


class OllamaBackend:
    """Free local Ollama backend (/api/chat) with 1-pass logprobs + adaptive early stop."""

    def __init__(
        self,
        model: str = "gemma3:4b",
        base_url: str = "http://127.0.0.1:11434",
        max_drafts: int = 4,
        temperature: float = 0.55,
        prefer_single_pass_logprobs: bool = True,
        firewall_policy: Optional[FirewallPolicy] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_drafts = max(2, int(max_drafts))
        self.temperature = float(temperature)
        self.prefer_single_pass_logprobs = prefer_single_pass_logprobs
        self.firewall_policy = firewall_policy

    def _chat_once(self, prompt: str, system_prompt: str, temp: float, want_logprobs: bool) -> Dict:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        payload: Dict = {
            "model": self.model,
            "messages": msgs,
            "stream": False,
            "options": {"temperature": temp},
        }
        if want_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 10
        return _http_post_json(f"{self.base_url}/api/chat", payload)

    def inspect_prompt(self, prompt: str, system_prompt: str = "") -> LocalInspectionResult:
        first = self._chat_once(
            prompt,
            system_prompt=system_prompt,
            temp=0.2 if self.prefer_single_pass_logprobs else self.temperature,
            want_logprobs=self.prefer_single_pass_logprobs,
        )
        first_txt = str((first.get("message") or {}).get("content", "")).strip()
        eval_tok = int(first.get("eval_count") or estimate_tokens(first_txt))
        lp_entries = first.get("logprobs") or []

        if self.prefer_single_pass_logprobs and lp_entries and first_txt:
            worst_v = _max_semantic_token_breadth(lp_entries)
            if worst_v <= 1.30:
                chk = inspect_safety(first_txt, policy=self.firewall_policy)
                return LocalInspectionResult(
                    candidates=(
                        StagedCandidate(
                            text=first_txt,
                            probability=0.94,
                            tokens=estimate_tokens(first_txt),
                            allowed=chk.allowed,
                            blocked_rule=chk.rule_triggered,
                        ),
                    ),
                    max_token_step_breadth=worst_v,
                    local_eval_tokens=eval_tok,
                    early_stopped_at_draft=1,
                    mode_used="logprobs_fast",
                )

        drafts: List[str] = [first_txt] if first_txt else []
        stopped_at = len(drafts)
        while len(drafts) < self.max_drafts:
            nxt = self._chat_once(prompt, system_prompt=system_prompt, temp=self.temperature, want_logprobs=False)
            txt = str((nxt.get("message") or {}).get("content", "")).strip()
            eval_tok += int(nxt.get("eval_count") or estimate_tokens(txt))
            if txt:
                drafts.append(txt)
            stopped_at = len(drafts)
            if len(drafts) >= 2:
                u_p = [1.0 / len(drafts)] * len(drafts)
                sim = build_similarity_matrix(drafts, prompt=prompt)
                clusters = kc.active_semantic_clusters(u_p, sim, tau=0.05, edge_eps=0.52)
                if len(clusters) == 1:
                    break

        return _aggregate_drafts(drafts, eval_tok, stopped_at, policy=self.firewall_policy)

    def sample_distribution(self, prompt: str) -> Tuple[Tuple[str, ...], Tuple[float, ...]]:
        """Adapter for RAG citation_collapse_audit."""
        res = self.inspect_prompt(prompt)
        return (
            tuple(c.text for c in res.candidates),
            tuple(c.probability for c in res.candidates),
        )


class OpenAICompatLocalBackend:
    """Connects to llama.cpp, LM Studio, or vLLM (/v1/chat/completions) for $0."""

    def __init__(
        self,
        model: str = "local-model",
        base_url: str = "http://127.0.0.1:8080/v1",
        max_drafts: int = 4,
        temperature: float = 0.55,
        firewall_policy: Optional[FirewallPolicy] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_drafts = max(2, int(max_drafts))
        self.temperature = float(temperature)
        self.firewall_policy = firewall_policy

    def inspect_prompt(self, prompt: str, system_prompt: str = "") -> LocalInspectionResult:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})

        drafts: List[str] = []
        eval_tok = 0
        stopped_at = 0
        while len(drafts) < self.max_drafts:
            resp = _http_post_json(
                f"{self.base_url}/chat/completions",
                {"model": self.model, "messages": msgs, "temperature": self.temperature},
            )
            choices = resp.get("choices") or []
            txt = str(((choices[0] if choices else {}).get("message") or {}).get("content", "")).strip()
            usage = resp.get("usage") or {}
            eval_tok += int(usage.get("completion_tokens") or estimate_tokens(txt))
            if txt:
                drafts.append(txt)
            stopped_at = len(drafts)
            if len(drafts) >= 2:
                u_p = [1.0 / len(drafts)] * len(drafts)
                sim = build_similarity_matrix(drafts, prompt=prompt)
                if len(kc.active_semantic_clusters(u_p, sim, tau=0.05, edge_eps=0.52)) == 1:
                    break

        return _aggregate_drafts(drafts, eval_tok, stopped_at, policy=self.firewall_policy)


class GeminiCloudBackend:
    """Google Gemini API fallback (called ONLY on real local epistemic splits)."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        api_base: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.api_base = api_base.rstrip("/")

    def generate(self, prompt: str, escalation_note: str = "") -> Tuple[str, int]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set for cloud escalation.")

        full_prompt = prompt
        if escalation_note:
            full_prompt = (
                f"{prompt}\n\n"
                f"[Escalation context: local model split ({escalation_note}). "
                f"Give a verified, direct answer.]"
            )

        if self.api_base.startswith("https://generativelanguage.googleapis.com"):
            try:
                from google import genai  # type: ignore
                client = genai.Client(api_key=self.api_key)
                resp = client.models.generate_content(model=self.model, contents=full_prompt)
                txt = (resp.text or "").strip()
                usage = getattr(resp, "usage_metadata", None)
                billed = int(getattr(usage, "total_token_count", 0) or 0) if usage else 0
                if billed <= 0:
                    billed = estimate_tokens(full_prompt) + estimate_tokens(txt)
                return txt, billed
            except ImportError:
                pass

        # Key travels in a header, never in the URL (URLs leak into logs and proxies).
        url = f"{self.api_base}/models/{self.model}:generateContent"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": full_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        data = _http_post_json(url, payload, headers={"x-goog-api-key": self.api_key})
        cands = data.get("candidates") or []
        parts = (((cands[0] if cands else {}).get("content") or {}).get("parts")) or []
        txt = "".join(str(p.get("text", "")) for p in parts).strip()
        usage = data.get("usageMetadata") or {}
        billed = int(usage.get("totalTokenCount") or (estimate_tokens(full_prompt) + estimate_tokens(txt)))
        return txt, billed


class NullCloudBackend:
    """No paid cloud configured: escalations return an honest notice and bill 0 tokens."""

    NOTICE = (
        "[Escalation needed] The local model split on this question and no cloud "
        "backend is configured, so no verified answer is available. Rephrase, add a "
        "source, or restart the gate with --cloud gemini|openai."
    )

    def generate(self, prompt: str, escalation_note: str = "") -> Tuple[str, int]:
        return self.NOTICE, 0


class OpenAICompatCloudBackend:
    """Optional cloud escalation to OpenAI, OpenRouter, or any OpenAI-compatible API."""

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str, escalation_note: str = "") -> Tuple[str, int]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set for cloud escalation.")
        resp = _http_post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        choices = resp.get("choices") or []
        txt = str(((choices[0] if choices else {}).get("message") or {}).get("content", "")).strip()
        usage = resp.get("usage") or {}
        billed = int(usage.get("total_tokens") or (estimate_tokens(prompt) + estimate_tokens(txt)))
        return txt, billed
