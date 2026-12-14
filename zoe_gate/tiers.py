"""Model tiers for the Zoe cascade: local $0 servers and Antigravity subscription models.

LocalTier  : Zoe Qwen server(s) speaking OpenAI-compatible /v1/chat/completions with
             logprobs and /v1/next_token_dist (white-box) or plain sampling (black-box).
AgyTier    : Antigravity models through `agy --print` (the sanctioned path for the user's
             subscription quota). Quota-aware: reads `agy usage --json`, skips any model
             family at 0%, fails over on 429 / RESOURCE_EXHAUSTED, never uses Hydrogen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

from .similarity import estimate_tokens

_UA = "zoe-metacog-gate/2.0 (local-first router)"

ZOE_SYSTEM_PROMPT = (
    "You are Zoe, a collaborative research partner at Nuclide Research. Answer the user's "
    "question directly, accurately, and concisely. If you are not sure, say so plainly "
    "instead of guessing. Do not claim sentience. Non-clinical, advisory framing only."
)


def _post(url: str, payload: Dict, timeout: float) -> Dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": _UA},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(url: str, timeout: float) -> Dict:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class LocalTier:
    """One local model behind a Zoe Qwen server (loopback only, $0)."""

    name: str
    base_url: str  # e.g. http://127.0.0.1:8080/v1
    model: str
    system_prompt: str = ZOE_SYSTEM_PROMPT
    temperature: float = 0.7
    max_tokens: int = 160
    timeout_s: float = 90.0
    cost_class: str = "local"
    supports_next_dist: bool = True

    def _messages(self, prompt: str, system_prompt: Optional[str] = None) -> List[Dict[str, str]]:
        sp = self.system_prompt if system_prompt is None else system_prompt
        msgs = [{"role": "system", "content": sp}] if sp else []
        msgs.append({"role": "user", "content": prompt})
        return msgs

    def available(self) -> bool:
        """True only if the server is up AND currently serving this tier's model.

        The shared :8080 server can be switched by other Zoe apps; the gate never switches
        someone else's model, it just skips the tier.
        """
        try:
            data = _get(self.base_url.rstrip("/") + "/models", timeout=3.0)
        except Exception:  # noqa: BLE001
            return False
        active = data.get("active_model")
        return active is None or active == self.model

    def generate(self, prompt: str, *, temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None, system_prompt: Optional[str] = None) -> Tuple[str, int]:
        resp = _post(
            self.base_url.rstrip("/") + "/chat/completions",
            {
                "model": self.model,
                "messages": self._messages(prompt, system_prompt),
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": max_tokens or self.max_tokens,
            },
            timeout=self.timeout_s,
        )
        choices = resp.get("choices") or [{}]
        txt = str((choices[0].get("message") or {}).get("content", "")).strip()
        usage = resp.get("usage") or {}
        return txt, int(usage.get("completion_tokens") or estimate_tokens(txt))

    def generate_logprobs(self, prompt: str, *, top_k: int = 16,
                          system_prompt: Optional[str] = None,
                          max_tokens: Optional[int] = None) -> Tuple[str, List[Dict], int]:
        resp = _post(
            self.base_url.rstrip("/") + "/chat/completions",
            {
                "model": self.model,
                "messages": self._messages(prompt, system_prompt),
                "temperature": 0.0,
                "max_tokens": max_tokens or self.max_tokens,
                "logprobs": True,
                "top_logprobs": int(top_k),
            },
            timeout=self.timeout_s,
        )
        choice = (resp.get("choices") or [{}])[0]
        txt = str((choice.get("message") or {}).get("content", "")).strip()
        content = list(((choice.get("logprobs") or {}).get("content")) or [])
        usage = resp.get("usage") or {}
        return txt, content, int(usage.get("completion_tokens") or estimate_tokens(txt))

    def generate_many(self, prompt: str, n: int, *, temperature: Optional[float] = None,
                      max_tokens: Optional[int] = None,
                      system_prompt: Optional[str] = None) -> List[Tuple[str, int]]:
        """n i.i.d. drafts in ONE batched request (server `n` = num_return_sequences)."""
        resp = _post(
            self.base_url.rstrip("/") + "/chat/completions",
            {
                "model": self.model,
                "messages": self._messages(prompt, system_prompt),
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": max_tokens or self.max_tokens,
                "n": int(n),
            },
            timeout=self.timeout_s * 2,
        )
        choices = resp.get("choices") or []
        texts = [str((c.get("message") or {}).get("content", "")).strip() for c in choices]
        total = int((resp.get("usage") or {}).get("completion_tokens") or sum(estimate_tokens(t) for t in texts))
        per = max(1, total // max(1, len(texts)))
        out = [(t, per) for t in texts]
        while len(out) < n:  # server without batching support: top up sequentially
            out.append(self.generate(prompt, temperature=temperature, max_tokens=max_tokens,
                                     system_prompt=system_prompt))
        return out[:n]

    def next_dist(self, prompt: str, prefix_ids: Sequence[int], top_k: int = 8,
                  system_prompt: Optional[str] = None) -> Tuple[List[int], List[float]]:
        ids, probs, _toks = self.next_dist_tokens(prompt, prefix_ids, top_k=top_k, system_prompt=system_prompt)
        return ids, probs

    def next_dist_tokens(self, prompt: str, prefix_ids: Sequence[int], top_k: int = 8,
                         system_prompt: Optional[str] = None) -> Tuple[List[int], List[float], List[str]]:
        root = self.base_url.rstrip("/")
        resp = _post(
            root + "/next_token_dist",
            {"messages": self._messages(prompt, system_prompt), "prefix_token_ids": list(prefix_ids), "top_k": top_k},
            timeout=self.timeout_s,
        )
        return ([int(t) for t in resp.get("token_ids", [])], [float(p) for p in resp.get("probs", [])],
                [str(t) for t in resp.get("tokens", [])])


@dataclass
class LlamaCppTier(LocalTier):
    """llama.cpp `llama-server` tier (GGUF, CPU or Vulkan GPU).

    Chat and logprobs use the OpenAI-compatible route. Next-token distributions (THM-02 forks,
    white-box JOL) use /apply-template plus /completion with a mixed string+token-id prompt.
    """

    supports_next_dist: bool = True

    def generate_many(self, prompt: str, n: int, *, temperature: Optional[float] = None,
                      max_tokens: Optional[int] = None,
                      system_prompt: Optional[str] = None) -> List[Tuple[str, int]]:
        """n concurrent requests; llama-server parallel slots (-np) batch them on the GPU."""
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, int(n))) as ex:
            futs = [ex.submit(self.generate, prompt, temperature=temperature, max_tokens=max_tokens,
                              system_prompt=system_prompt) for _ in range(int(n))]
            return [f.result() for f in futs]

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url.rstrip("/").rsplit("/v1", 1)[0] + "/health", timeout=3) as r:
                return json.loads(r.read().decode("utf-8")).get("status") == "ok"
        except Exception:  # noqa: BLE001
            return False

    def next_dist_tokens(self, prompt: str, prefix_ids: Sequence[int], top_k: int = 8,
                         system_prompt: Optional[str] = None) -> Tuple[List[int], List[float], List[str]]:
        root = self.base_url.rstrip("/").rsplit("/v1", 1)[0]
        templ = _post(root + "/apply-template", {"messages": self._messages(prompt, system_prompt)}, self.timeout_s)
        mixed: List = [str(templ.get("prompt", ""))] + [int(t) for t in prefix_ids]
        resp = _post(root + "/completion", {"prompt": mixed, "n_predict": 1, "n_probs": int(top_k),
                                            "temperature": 0.0, "cache_prompt": True}, self.timeout_s)
        probs_list = resp.get("completion_probabilities") or [{}]
        tops = probs_list[0].get("top_logprobs") or probs_list[0].get("probs") or []
        ids, ps, toks = [], [], []
        for item in tops:
            ids.append(int(item.get("id", -1)))
            lp = item.get("logprob")
            ps.append(math.exp(float(lp)) if lp is not None else float(item.get("prob", 0.0)))
            toks.append(str(item.get("token", "")))
        return ids, ps, toks


# ---------------------------------------------------------------------------
# Antigravity subscription tier
# ---------------------------------------------------------------------------

DEFAULT_AGY_ORDER: Tuple[str, ...] = (
    "gemini-4-neon-low",
    "gemini-4-carbon-low",
    "claude-sonnet-5-5-low",
    "claude-opus-5-5-low",
)
_FORBIDDEN_MODEL_SUBSTRINGS = ("hydrogen",)  # Carbon & Neon First rule: never route down to Hydrogen
_EXHAUSTED_RE = re.compile(r"RESOURCE_EXHAUSTED|\b429\b|quota reached", re.I)


def model_family(model_id: str) -> str:
    low = model_id.lower()
    if low.startswith("gemini") or "orchestrator" in low:
        return "Gemini Models"
    return "Claude and GPT models"


def parse_usage_json(raw: str) -> Dict[str, float]:
    """Maps family -> min remaining percent across limit windows. Unknown formats -> {}."""
    out: Dict[str, float] = {}
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        data = None
    rows: List[Tuple[str, str]] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                fam = str(item.get("family") or item.get("group") or item.get("name") or "")
                rem = str(item.get("remaining") or item.get("remaining_percent") or item.get("value") or "")
                rows.append((fam, rem))
    elif isinstance(data, dict):
        for fam, val in data.items():
            rows.append((str(fam), str(val)))
    else:
        for line in str(raw).splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                rows.append((parts[0], parts[2]))
    for fam, rem in rows:
        m = re.search(r"(\d+(?:\.\d+)?)\s*%", rem)
        if not m:
            continue  # "disabled" windows do not constrain
        pct = float(m.group(1))
        out[fam] = min(out.get(fam, 100.0), pct)
    return out


@dataclass
class AgyTier:
    """Antigravity models via `agy --print` (read-only plan mode, low effort, sandboxed)."""

    name: str = "antigravity"
    models: Tuple[str, ...] = DEFAULT_AGY_ORDER
    agy_binary: str = field(default_factory=lambda: shutil.which("agy.real") or os.path.expanduser("~/.local/bin/agy.real"))
    timeout_s: float = 240.0
    min_remaining_pct: float = 1.0
    cost_class: str = "subscription"
    _quota_cache: Tuple[float, Dict[str, float]] = field(default=(0.0, {}), repr=False)
    _exhausted_until: Dict[str, float] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.models = tuple(m for m in self.models if not any(s in m.lower() for s in _FORBIDDEN_MODEL_SUBSTRINGS))

    def quota(self, max_age_s: float = 60.0) -> Dict[str, float]:
        ts, cached = self._quota_cache
        if time.time() - ts < max_age_s:
            return cached
        try:
            proc = subprocess.run([self.agy_binary, "usage", "--json"], capture_output=True, text=True,
                                  timeout=30, shell=False)
            quota = parse_usage_json(proc.stdout) if proc.returncode == 0 else {}
            if not quota:
                proc2 = subprocess.run([self.agy_binary, "usage"], capture_output=True, text=True,
                                       timeout=30, shell=False)
                quota = parse_usage_json(proc2.stdout)
        except (OSError, subprocess.SubprocessError):
            quota = {}
        self._quota_cache = (time.time(), quota)
        return quota

    def usable_models(self) -> List[str]:
        quota = self.quota()
        now = time.time()
        out = []
        for m in self.models:
            if self._exhausted_until.get(m, 0.0) > now:
                continue
            fam = model_family(m)
            if fam in quota and quota[fam] < self.min_remaining_pct:
                continue
            out.append(m)
        return out

    def available(self) -> bool:
        return os.path.exists(self.agy_binary) and bool(self.usable_models())

    def generate(self, prompt: str, escalation_note: str = "") -> Tuple[str, int]:
        """Returns (text, estimated_tokens). Raises RuntimeError if every model is unavailable."""
        full = prompt if not escalation_note else (
            f"{prompt}\n\n[Routing note from Zoe's local gate: {escalation_note}. "
            f"Answer directly and concisely; say so if unknown. Do not use tools.]"
        )
        errors: List[str] = []
        for model in self.usable_models():
            with tempfile.TemporaryDirectory(prefix="zoe-gate-agy-") as cwd:
                cmd = [self.agy_binary, "--print", full, "--model", model, "--mode", "plan",
                       "--effort", "low", "--disable-slash-commands", "--sandbox",
                       "--print-timeout", f"{int(self.timeout_s)}s"]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd,
                                          timeout=self.timeout_s + 30, shell=False)
                except (OSError, subprocess.SubprocessError) as exc:
                    errors.append(f"{model}:{type(exc).__name__}")
                    continue
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "")
            if proc.returncode != 0 or not out:
                if _EXHAUSTED_RE.search(err + out):
                    with self._lock:
                        self._exhausted_until[model] = time.time() + 3600.0
                    self._quota_cache = (0.0, {})
                errors.append(f"{model}:rc={proc.returncode}")
                continue
            return out, estimate_tokens(full) + estimate_tokens(out)
        raise RuntimeError("no Antigravity model available (" + ", ".join(errors or ["all at 0% quota"]) + ")")
