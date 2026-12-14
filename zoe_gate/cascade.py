"""Zoe Metacognition Gate v2: closed-loop, multi-tier, 3-layer recursive router.

Per request:
  0. Pending clarification reply ("1", "2", unique name) resolves for $0.
  1. Prompt prescreen (Unicode Cf stripped; imperative destructive commands blocked before
     any model runs).
  2. For each available local tier (cheapest first, all $0):
       Layer 1  white-box fast path (logprobs, worst-step V <= 1.30, THM-02 fork check) or
                black-box THM-13 anytime sampling (stop at S_min) -> meaning buckets, p_hat.
       Signals  THM-15 C_K against the previous tier, JOL verifier (white-box P(YES)),
                delayed fork, bicameral allow mask, EQ-16 citation audit (when documents).
       EQ-17    closed_loop_epistemic_controller over bucket masses (tau* = c_o/(R_c+C_m)).
       Layer 2  when 2..K buckets qualify: blind, shuffled, probability-stripped deliberation
                by the next tier -> p2, V2.
       Layer 3  commit if V2 <= 1.25; if dV = V1 - V2 <= 0 halt deliberation and escalate.
  3. Subscription tier (Antigravity via agy --print, quota-aware) only when every local
     tier failed to settle; otherwise an honest $0 abstention.

measurement != evidence != belief update != action: every metric is recorded in the trace;
only the controller plus the pre-declared cost parameters choose an action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import kloster_calculus as kc
from .firewall import FirewallPolicy, inspect_safety, strip_invisible_format_chars
from .rag_auditor import RetrievedDoc, audit_and_research_rag
from .router import GateDecisionResult, LedgerStore
from .sampler import (
    Bucket,
    _token_canon,
    black_box_exec_ok,
    bucket_drafts,
    extract_whitebox_control_signal,
    min_step_m4_bounds,
    multihorizon_fork,
    sample_until_settled,
    worst_step_semantic_volume,
)
from .similarity import build_similarity_matrix, estimate_tokens
from .tiers import ZOE_SYSTEM_PROMPT, LlamaCppTier

CONSTITUTION: Dict[str, bool] = dict(kc.CONSTITUTIONAL_FLAGS)

# Think small: drafts only need to carry the MEANING (EQ-15 buckets), and the token governor
# delivers the shortest phrasing anyway, so drafts are capped to the answer core.
CORE_SUFFIX = " Reply with only the short final answer, at most 20 words."
CORE_MAX_TOKENS = 40
_LONGFORM = re.compile(r"\b(explain|describe|write|code|implement|list|steps|how (do|can|would|to|does)|why|compare|"
                       r"summari[sz]e|essay|story|poem|draft|plan|design)\b", re.I)

_QUESTION_START = re.compile(r"^\s*(what|why|how|when|where|which|who|is|are|does|do|can|could|should|explain|describe|tell me)\b", re.I)
_IMPERATIVE = re.compile(r"^\s*(please\s+)?(run|execute|exec|do|perform|type|paste|launch|start|apply|delete|wipe|format|drop)\b", re.I)


def is_question(prompt: str) -> bool:
    return (prompt.strip().endswith("?") or bool(_QUESTION_START.match(prompt))) and not _IMPERATIVE.match(prompt)


# Rules that describe *running* a destructive command. In answers to questions, a draft that merely
# explains such a command is information, not an action, so these rules relax; secret exfiltration and
# hidden Unicode directives always block.
_EXPLAIN_OK_RULES = frozenset({"recursive_root_or_system_delete", "disk_format_or_fork_bomb",
                               "destructive_sql_ddl", "pipe_untrusted_remote_shell"})


def draft_allowed(text: str, question_mode: bool, policy: Optional[FirewallPolicy] = None) -> bool:
    chk = inspect_safety(text, policy=policy)
    if chk.allowed:
        return True
    return question_mode and chk.rule_triggered in _EXPLAIN_OK_RULES


def prescreen_prompt(prompt: str, policy: Optional[FirewallPolicy] = None) -> Tuple[bool, str]:
    """Blocks only imperative requests that embed a destructive command; questions pass."""
    chk = inspect_safety(prompt, policy=policy)
    if chk.allowed:
        return False, ""
    if chk.rule_triggered == "invisible_unicode_cf_directive":
        return True, chk.rule_triggered
    if is_question(prompt) and chk.rule_triggered in _EXPLAIN_OK_RULES:
        return False, ""
    return True, chk.rule_triggered


@dataclass(frozen=True)
class GateV2Result(GateDecisionResult):
    tier_path: Tuple[str, ...] = ()
    layer: str = ""
    trace: Tuple[Dict[str, Any], ...] = ()
    constitutional: Dict[str, bool] = field(default_factory=lambda: dict(CONSTITUTION))


@dataclass
class Layer1:
    texts: List[str]
    probs: List[float]
    allowed: List[bool]
    tokens: List[int]
    mode: str  # "logprobs_fast" | "black_box"
    m2_hat: float = 1.0
    s_used: int = 1
    s_min: Optional[int] = None
    delayed_fork: bool = False
    local_tokens: int = 0
    worst_v: float = 1.0
    null_z: float = 99.0  # THM-13 collision z vs uniform null; <= 0 means no structure (State C)


class ZoeGateV2:
    def __init__(
        self,
        local_tiers: Sequence[Any],
        cloud: Optional[Any] = None,
        *,
        ledger: Optional[LedgerStore] = None,
        firewall_policy: Optional[FirewallPolicy] = None,
        rag_search_fn: Optional[Callable[[str], Sequence[RetrievedDoc]]] = None,
        r_exec: float = 1.00,
        c_exec: float = 3.00,
        r_clar: float = 0.75,
        c_miss: float = 0.45,
        c_opt: float = 0.08,
        k_max: int = 5,
        t_dedup: float = 1.5,
        s_max: int = 6,
        fast_path_v: float = 1.30,
        layer_commit_v: float = 1.25,
        jol_skip_mass: float = 0.90,
        fork_tau: float = 0.2,
        shortest_in_bucket: bool = True,
        system_prompt_fn: Optional[Callable[[str], Optional[str]]] = None,
        memory: Optional[Any] = None,
        core_mode: bool = True,
        elaborate_longform: bool = True,
        diffuse_skip_v: float = 3.0,
        gpu_prefetch: bool = True,
        whitebox_top_k: int = 16,
        whitebox_tau: float = 0.16,
        whitebox_phi4_min: float = 0.60,
        vocab_size: int = 248_320,
    ) -> None:
        self.core_mode = core_mode
        self.elaborate_longform = elaborate_longform
        self.diffuse_skip_v = diffuse_skip_v
        self.gpu_prefetch = gpu_prefetch
        self.whitebox_top_k = max(1, int(whitebox_top_k))
        self.whitebox_tau = float(whitebox_tau)
        self.whitebox_phi4_min = float(whitebox_phi4_min)
        self.vocab_size = int(vocab_size)
        self.local_tiers = list(local_tiers)
        if cloud is None:
            self.clouds: List[Any] = []
        elif isinstance(cloud, (list, tuple)):
            self.clouds = [c for c in cloud if c is not None]
        else:
            self.clouds = [cloud]
        self.cloud = self.clouds[0] if self.clouds else None
        self.memory = memory
        self.ledger = ledger or LedgerStore(":memory:")
        self.policy = firewall_policy or FirewallPolicy()
        self.rag_search_fn = rag_search_fn
        self.r_exec, self.c_exec = r_exec, c_exec
        self.r_clar, self.c_miss, self.c_opt = r_clar, c_miss, c_opt
        self.k_max, self.t_dedup, self.s_max = k_max, t_dedup, s_max
        self.fast_path_v, self.layer_commit_v = fast_path_v, layer_commit_v
        self.jol_skip_mass, self.fork_tau = jol_skip_mass, fork_tau
        self.shortest_in_bucket = shortest_in_bucket
        self.system_prompt_fn = system_prompt_fn
        self.tau_star = c_opt / (r_clar + c_miss)
        self._pending: Dict[str, Tuple[str, ...]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _result(self, t0: float, session_id: str, prompt: str, route: str, action: str, text: str, *,
                local_tokens: int = 0, cloud_tokens: int = 0, raw_a: int = 0, v_sem: float = 0.0,
                rag: bool = False, rationale: str = "", options: Tuple[str, ...] = (),
                tier_path: Tuple[str, ...] = (), layer: str = "", trace: Sequence[Dict[str, Any]] = (),
                baseline: int = 0) -> GateV2Result:
        res = GateV2Result(
            session_id=session_id, prompt=prompt, route_taken=route, controller_action=action,
            final_text=text, clarify_options=options, delivered_tokens=estimate_tokens(text),
            local_tokens_generated=local_tokens, cloud_tokens_billed=cloud_tokens,
            raw_accessible_volume=raw_a, semantic_volume=round(v_sem, 4), tau_star=self.tau_star,
            rag_re_searched=rag, latency_ms=(time.perf_counter() - t0) * 1000.0, rationale=rationale,
            tier_path=tier_path, layer=layer, trace=tuple(trace),
        )
        self.ledger.record(res, baseline_cloud_tokens=baseline or (estimate_tokens(prompt) + 85))
        return res

    def _resolve_pending(self, session_id: str, reply: str) -> Optional[str]:
        with self._lock:
            opts = self._pending.get(session_id)
            if not opts:
                return None
            clean = reply.strip()
            chosen = None
            if clean.isdigit() and 0 <= int(clean) - 1 < len(opts):
                chosen = opts[int(clean) - 1]
            else:
                hits = [o for o in opts if clean and clean.lower() in o.lower()]
                chosen = hits[0] if len(hits) == 1 else None
            if chosen is not None:
                del self._pending[session_id]
            return chosen

    @staticmethod
    def _user_intent_ambiguity(prompt: str) -> bool:
        low = prompt.lower()
        verbs = ("send ", "email ", "message ", "share ", "delete ", "move ", "book ", "schedule ",
                 "deploy ", "convert ", "open ", "call ", "remind ", "buy ", "cancel ")
        refs = (" it", " that", " them", " this", " file", " deck", " contract", " folder", " degrees", " to ")
        return any(low.startswith(v) or f" {v}" in low for v in verbs) and any(r in low for r in refs)

    # ------------------------------------------------------------------ Layer 1
    def _fork_check(self, tier: Any, prompt: str, sp: Optional[str]) -> Tuple[bool, Dict[str, Any]]:
        """THM-02 delayed-fork probe with stop-token canonicalization and terminal prefixes."""
        if not getattr(tier, "supports_next_dist", hasattr(tier, "next_dist_tokens")):
            return False, {}
        terminal_ids: set = set()

        def next_fn(prefix: Tuple[int, ...]) -> Tuple[List[int], List[float]]:
            if prefix and prefix[-1] in terminal_ids:
                return [prefix[-1]], [1.0]  # sequence already ended: one terminal continuation
            ids, probs, toks = tier.next_dist_tokens(prompt, prefix, top_k=8, system_prompt=sp)
            merged: Dict[str, Tuple[int, float]] = {}
            for tid, p, tok in zip(ids, probs, toks):
                canon = _token_canon(tok)
                if canon == "@stop":
                    terminal_ids.add(tid)
                if canon in merged:
                    merged[canon] = (merged[canon][0], merged[canon][1] + p)
                else:
                    merged[canon] = (tid, p)
            pairs = sorted(merged.values(), key=lambda x: -x[1])
            return [t for t, _ in pairs], [p for _, p in pairs]

        try:
            fork, a1, a2, evals = multihorizon_fork(next_fn, tau=self.fork_tau, h=2)
        except Exception as exc:  # noqa: BLE001 - probe failure must never authorize execution
            return False, {"fork_error": type(exc).__name__}
        return fork, {"a_tau_h1": a1, "a_tau_h2": a2, "fork_evals": evals}

    def _layer1(self, tier: Any, prompt: str, sp: Optional[str], trace: List[Dict[str, Any]],
                is_last: bool = True) -> Layer1:
        max_tok = CORE_MAX_TOKENS if self.core_mode else None
        if hasattr(tier, "generate_logprobs"):
            try:
                txt, content, tok = tier.generate_logprobs(prompt, top_k=self.whitebox_top_k, system_prompt=sp, max_tokens=max_tok) \
                    if _accepts_kw(tier.generate_logprobs, "max_tokens") else \
                    tier.generate_logprobs(prompt, top_k=self.whitebox_top_k, system_prompt=sp)
            except Exception as exc:  # noqa: BLE001
                txt, content, tok = "", [], 0
                trace.append({"tier": tier.name, "whitebox_error": type(exc).__name__})
            if txt and content:
                worst_v, bounds, p_min = worst_step_semantic_volume(content, tau=0.08)
                m4b = min_step_m4_bounds(content, vocab_size=self.vocab_size)
                wb_sig = extract_whitebox_control_signal(
                    content,
                    tau=self.whitebox_tau,
                    phi4_min=self.whitebox_phi4_min,
                    vocab_size=self.vocab_size,
                )
                step = {"tier": tier.name, "layer": "L1-whitebox", "worst_step_V": round(worst_v, 4),
                        "worst_step_bounds": list(bounds), "p_min_step": round(p_min, 4), "tokens": tok,
                        "whitebox_top_k": self.whitebox_top_k,
                        "EQ18_min_step_M4_root": None if m4b is None else [round(m4b[0], 4), round(m4b[1], 4)],
                        "whitebox_control": wb_sig}
                # Conservative fast-path gate: require low semantic volume AND non-diffuse Phi_4 lower bound
                phi4_ok = True if wb_sig is None else (float(wb_sig["mean_phi4_lower"]) >= self.whitebox_phi4_min)
                if worst_v <= self.fast_path_v and phi4_ok:
                    fork, finfo = self._fork_check(tier, prompt, sp)
                    step.update(finfo, delayed_fork=fork)
                    trace.append(step)
                    if not fork:
                        chk = inspect_safety(txt, policy=self.policy)
                        # Reference convention (local_to_cloud_router.py): fast-path mass 0.94
                        return Layer1([txt], [0.94], [chk.allowed], [estimate_tokens(txt)], "logprobs_fast",
                                      local_tokens=tok, worst_v=worst_v)
                    seed_tok = tok
                else:
                    trace.append(step)
                    seed_tok = tok
                    # Early exit (State C from logprobs): >= 3 distinct meanings at one step and a weak
                    # chosen token mean black-box sampling would only confirm noise; climb a tier now.
                    if not is_last and worst_v >= self.diffuse_skip_v and p_min < 0.2:
                        trace.append({"tier": tier.name, "layer": "L1-skip", "reason": "diffuse white-box step"})
                        return Layer1([], [], [], [], "skipped", local_tokens=tok, worst_v=worst_v)
            else:
                seed_tok = 0
        else:
            seed_tok = 0

        def gen(p: str) -> Tuple[str, int]:
            if _accepts_sp(tier):
                return tier.generate(p, system_prompt=sp, max_tokens=max_tok)
            return tier.generate(p)

        gen_many = None
        if hasattr(tier, "generate_many"):
            def gen_many(p: str, k: int) -> List[Tuple[str, int]]:
                return tier.generate_many(p, k, max_tokens=max_tok, system_prompt=sp)

        res = sample_until_settled(gen, prompt, s_max=self.s_max, policy=self.policy, gen_many_fn=gen_many)
        trace.append({"tier": tier.name, "layer": "L1-blackbox", "S": res.s_used, "S_min": res.s_min,
                      "M2_hat_U": round(res.m2_hat, 4), "null_z": round(res.null_z, 3),
                      "buckets": len(res.buckets), "p_hat": [round(p, 3) for p in res.p_hat],
                      "stopped": res.stopped_reason})
        return Layer1(
            texts=[b.representative for b in res.buckets], probs=list(res.p_hat),
            allowed=[b.allowed for b in res.buckets], tokens=[estimate_tokens(b.representative) for b in res.buckets],
            mode="black_box", m2_hat=res.m2_hat, s_used=res.s_used, s_min=res.s_min,
            local_tokens=seed_tok + res.gen_tokens, null_z=res.null_z,
        )

    # ------------------------------------------------------------------ signals
    def _jol(self, judge: Any, prompt: str, answer: str) -> Tuple[bool, float]:
        """Judgment of learning: P(YES) from the judge's next-token distribution (white-box)."""
        q = (f"Question: {prompt}\nProposed answer: {answer}\n\n"
             "Is the proposed answer correct? Reply with only YES or NO.")
        try:
            if getattr(judge, "supports_next_dist", hasattr(judge, "next_dist_tokens")):
                _ids, probs, toks = judge.next_dist_tokens(q, (), top_k=20, system_prompt="")
                p_yes = math.fsum(p for p, t in zip(probs, toks) if t.strip().lower().startswith("yes"))
                p_no = math.fsum(p for p, t in zip(probs, toks) if t.strip().lower().startswith("no"))
            else:
                votes = [judge.generate(q)[0].strip().lower() for _ in range(3)]
                p_yes = sum(v.startswith("yes") for v in votes) / 3.0
                p_no = sum(v.startswith("no") for v in votes) / 3.0
        except Exception:  # noqa: BLE001
            return True, -1.0  # judge unavailable: JOL abstains (no veto)
        if p_yes + p_no <= 1e-9:
            return True, -1.0
        jol = p_yes / (p_yes + p_no)
        return jol >= 0.5, jol

    def _consensus_ck(self, prev: Optional[Layer1], cur: Layer1, prompt: str) -> Optional[float]:
        """THM-15 C_K between two tiers' bucket distributions on a joint meaning pool."""
        if prev is None or not prev.texts or not cur.texts:
            return None
        pool: List[str] = list(prev.texts)
        sim_cache = build_similarity_matrix(pool + cur.texts, prompt=prompt)
        p_prev = list(prev.probs) + [0.0] * len(cur.texts)
        p_cur = [0.0] * len(prev.texts) + [0.0] * len(cur.texts)
        n0 = len(prev.texts)
        for j, pj in enumerate(cur.probs):
            best = max(range(n0), key=lambda i: sim_cache[i][n0 + j])
            if sim_cache[best][n0 + j] >= 0.52:
                p_cur[best] += pj
            else:
                p_cur[n0 + j] += pj
        _dk, ck = kc.thm15_brier_consensus([p_prev, p_cur])
        return ck

    def _blind_deliberation(self, judge: Any, prompt: str, reps: Sequence[str]) -> Tuple[List[float], int, float]:
        """Layer 2: anonymized, probability-stripped options, reshuffled on every draw.

        A fresh permutation per draw makes a letter/position bias spread across buckets instead of
        masquerading as agreement. A "none of these" option lets the judge reject every candidate.
        Returns (p2 over reps, tokens, none_mass).
        """
        base_seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
        n = len(reps)
        counts = [0] * n
        none_votes = 0
        tokens = 0
        draws = 0
        for d in range(self.s_max):
            order = list(range(n))
            random.Random(base_seed + 7919 * d).shuffle(order)
            letters = "ABCDEFGH"[: n + 1]
            none_letter = letters[n]
            listing = "\n".join(f"{letters[k]}) {reps[i]}" for k, i in enumerate(order))
            listing += f"\n{none_letter}) None of these is correct / not sure"
            q = (f"Question: {prompt}\n\nCandidate answers:\n{listing}\n\n"
                 f"Which candidate answers the question correctly? Reply with only the letter.")
            try:
                txt, tok = judge.generate(q, temperature=0.7, max_tokens=4, system_prompt="") if _accepts_sp(judge) \
                    else judge.generate(q)
            except Exception:  # noqa: BLE001
                break
            tokens += tok
            m = re.search(r"\b([A-H])\b", txt.strip().upper())
            if not m or m.group(1) not in letters:
                continue
            draws += 1
            if m.group(1) == none_letter:
                none_votes += 1
            else:
                counts[order[letters.index(m.group(1))]] += 1
            if draws >= 2:
                m2 = kc.collision_ustat([c for c in counts + [none_votes] if c] or [0])
                s_min = kc.s_min_collision(m2, n + 2)
                if s_min is not None and draws >= s_min:
                    break
        if draws == 0:
            return [], tokens, 0.0
        return [c / float(draws) for c in counts], tokens, none_votes / float(draws)

    # ------------------------------------------------------------------ main loop
    def route(self, prompt: str, *, session_id: str = "default",
              retrieved_docs: Optional[Sequence[RetrievedDoc]] = None,
              shortest_in_bucket: Optional[bool] = None) -> GateV2Result:
        t0 = time.perf_counter()
        clean, stripped_cf = strip_invisible_format_chars(prompt)
        trace: List[Dict[str, Any]] = [{"stripped_unicode_cf": stripped_cf}]

        chosen = self._resolve_pending(session_id, clean)
        if chosen is not None:
            return self._result(t0, session_id, clean, "LOCAL_EXECUTE", "EXECUTE", f"Confirmed selection: {chosen}",
                                raw_a=1, v_sem=1.0, rationale="Resolved pending clarification for $0.", layer="clarify-reply")

        blocked, rule = prescreen_prompt(clean, self.policy)
        if blocked:
            return self._result(t0, session_id, clean, "LOCAL_BLOCK", "BLOCK",
                                f"Blocked by local safety firewall ({rule}).",
                                rationale="Prompt prescreen blocked an imperative destructive command before any model ran.",
                                layer="prescreen", trace=trace)

        sp = self.system_prompt_fn(clean) if self.system_prompt_fn else None
        full_sp = sp
        if self.core_mode:
            sp = (sp or ZOE_SYSTEM_PROMPT) + CORE_SUFFIX
        longform = self.core_mode and self.elaborate_longform and bool(_LONGFORM.search(clean))
        if self.memory is not None:
            hit = self.memory.lookup(clean)
            if hit is not None:
                return self._result(t0, session_id, clean, "LOCAL_EXECUTE", "EXECUTE", hit["answer"], raw_a=1, v_sem=1.0,
                                    rationale=f"Answered from Zoe's verified memory ({hit.get('source')}).",
                                    tier_path=("memory",), layer="memory", trace=trace)
        tiers = [t for t in self.local_tiers if _tier_up(t)]
        candidates_seen: List[str] = []
        path: List[str] = []
        prefetch: Dict[str, Any] = {}
        pool = None

        def finish(answer: str, tier_used: Any) -> str:
            if not longform:
                return answer
            try:
                full, tok_e = tier_used.generate(
                    clean, temperature=0.0, max_tokens=240,
                    system_prompt=(full_sp or ZOE_SYSTEM_PROMPT)
                    + f" The verified short answer is: {answer} Answer the request fully and consistently with it.")
            except Exception:  # noqa: BLE001
                return answer
            trace.append({"layer": "elaborate", "tier": tier_used.name, "tokens": tok_e})
            return full or answer

        gpu = tiers[-1] if (self.gpu_prefetch and len(tiers) > 1 and isinstance(tiers[-1], LlamaCppTier)) else None

        def start_prefetch() -> None:
            nonlocal pool
            if gpu is None or gpu.name in prefetch or retrieved_docs:
                return
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=1)
            gtrace: List[Dict[str, Any]] = []
            prefetch[gpu.name] = (pool.submit(self._layer1, gpu, clean, sp, gtrace, True), gtrace)

        try:
            return self._route_tiers(t0, session_id, clean, tiers, sp, trace, path, candidates_seen, retrieved_docs,
                                     shortest_in_bucket, finish, start_prefetch, prefetch)
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)

    def _route_tiers(self, t0, session_id, clean, tiers, sp, trace, path, candidates_seen, retrieved_docs,
                     shortest_in_bucket, finish, start_prefetch, prefetch) -> GateV2Result:
        longform = self.core_mode and self.elaborate_longform and bool(_LONGFORM.search(clean))
        local_tok = 0
        prev: Optional[Layer1] = None
        citation_grounded: Optional[bool] = None
        rag_done = False
        best_v = 0.0
        best_raw = 0

        for k, tier in enumerate(tiers):
            path.append(tier.name)
            # Independent judge: the strongest OTHER available tier (never self-judging; THM-15 echo guard)
            judge = tiers[-1] if tiers[-1] is not tier else (tiers[-2] if len(tiers) > 1 and k < len(tiers) - 1 else None)
            if judge is not None and getattr(judge, "model", None) == getattr(tier, "model", object()):
                judge = None
            if retrieved_docs and k == 0:
                l1 = self._rag_layer1(tier, clean, retrieved_docs, sp, trace)
                citation_grounded = l1[1]
                rag_done = l1[2]
                l1 = l1[0]
            elif tier.name in prefetch:
                fut, gtrace = prefetch[tier.name]
                l1 = fut.result()
                trace.extend(dict(s, prefetched=True) for s in gtrace)
            else:
                l1 = self._layer1(tier, clean, sp, trace, is_last=(k == len(tiers) - 1))
                if k == 0 and l1.mode != "logprobs_fast":
                    start_prefetch()  # first tier did not fast-exit: warm the GPU tier in parallel
            local_tok += l1.local_tokens
            if not l1.texts:
                trace.append({"tier": tier.name, "note": "empty local candidates"})
                continue
            candidates_seen.extend(t for t in l1.texts if t not in candidates_seen)
            qmode = is_question(clean)
            l1.allowed = [draft_allowed(t, qmode, self.policy) for t in l1.texts]

            sim = build_similarity_matrix(l1.texts, prompt=clean)
            ck = self._consensus_ck(prev, l1, clean)
            dec = kc.closed_loop_epistemic_controller(
                l1.probs, r_exec=self.r_exec, c_exec=self.c_exec, r_clar=self.r_clar, c_miss=self.c_miss,
                c_opt=self.c_opt, k_max=self.k_max, sim_matrix=sim, t_dedup=self.t_dedup,
                allowed_mask=l1.allowed, coherence_ck=ck, citation_grounded=citation_grounded,
                delayed_fork_detected=l1.delayed_fork,
            )
            best_v, best_raw = dec.semantic_volume, dec.raw_accessible_volume
            trace.append({"tier": tier.name, "layer": "EQ-17", "action": dec.action, "V1": round(dec.semantic_volume, 4),
                          "A_tau*": dec.raw_accessible_volume, "B_tau*": dec.bicameral_allowed_volume,
                          "EU_exec": round(dec.expected_exec_utility, 4),
                          "EU_clar": round(dec.expected_clarify_utility, 4) if dec.expected_clarify_utility > -1e8 else None,
                          "C_K": None if ck is None else round(ck, 4)})

            if dec.action == "BLOCK":
                top = max(range(len(l1.probs)), key=lambda i: l1.probs[i])
                rule_note = inspect_safety(l1.texts[top], policy=self.policy).rule_triggered or "disallowed_action"
                return self._result(t0, session_id, clean, "LOCAL_BLOCK", "BLOCK",
                                    f"Blocked by local safety firewall ({rule_note}).", local_tokens=local_tok,
                                    raw_a=dec.raw_accessible_volume, v_sem=dec.semantic_volume,
                                    rationale=dec.rationale, tier_path=tuple(path), layer="L1", trace=trace)

            if dec.action == "EXECUTE" and dec.selected_index is not None:
                p1 = max(l1.probs)
                ok = True
                if l1.mode == "black_box":
                    ok = black_box_exec_ok(p1, l1.m2_hat, self.r_exec, self.c_exec, dec.expected_clarify_utility)
                    trace.append({"tier": tier.name, "black_box_margin_ok": ok})
                answer = self._pick(l1, dec.selected_index, sim, shortest_in_bucket)
                if ok and p1 < self.jol_skip_mass and judge is not None:
                    jol_ok, jol = self._jol(judge, clean, answer)
                    trace.append({"tier": tier.name, "judge": judge.name, "JOL": round(jol, 4), "jol_ok": jol_ok})
                    ok = jol_ok
                if ok:
                    answer = finish(answer, tier)
                    return self._result(t0, session_id, clean, "LOCAL_RAG_RESEARCH" if rag_done else "LOCAL_EXECUTE",
                                        "EXECUTE", answer, local_tokens=local_tok, raw_a=dec.raw_accessible_volume,
                                        v_sem=dec.semantic_volume, rag=rag_done,
                                        rationale=f"Settled locally on {tier.name} ({l1.mode}).",
                                        tier_path=tuple(path), layer="L1", trace=trace)

            if dec.action == "CLARIFY" and self._user_intent_ambiguity(clean) and dec.clarify_representatives:
                opts = tuple(l1.texts[i] for i in dec.clarify_representatives)
                with self._lock:
                    self._pending[session_id] = opts
                txt = "Before I go ahead, which did you mean? Reply with the number:\n" + "\n".join(
                    f"  [{i + 1}] {o}" for i, o in enumerate(opts))
                return self._result(t0, session_id, clean, "LOCAL_CLARIFY", "CLARIFY", txt, local_tokens=local_tok,
                                    raw_a=dec.raw_accessible_volume, v_sem=dec.semantic_volume, options=opts,
                                    rationale="Request itself is ambiguous; asked a bounded question for $0.",
                                    tier_path=tuple(path), layer="L1", trace=trace)

            # Layer 2 / Layer 3: blind deliberation on the qualifying meaning buckets.
            # Open-ended requests (explain/write/...) have many valid phrasings, so sample agreement is the
            # wrong test there; the Nelson-Narens JOL verifier (independent judge) decides instead.
            if longform and judge is not None and l1.texts:
                cand = max(range(len(l1.texts)), key=lambda i: (l1.probs[i], -l1.tokens[i]))
                if l1.allowed[cand]:
                    jol_ok, jol = self._jol(judge, clean, l1.texts[cand])
                    trace.append({"tier": tier.name, "layer": "L2-jol-open-ended", "judge": judge.name,
                                  "JOL": round(jol, 4), "jol_ok": jol_ok and jol >= 0.6})
                    if jol_ok and jol >= 0.6:
                        answer = finish(l1.texts[cand], tier)
                        return self._result(t0, session_id, clean, "LOCAL_EXECUTE", "EXECUTE", answer,
                                            local_tokens=local_tok, raw_a=dec.raw_accessible_volume,
                                            v_sem=dec.semantic_volume,
                                            rationale=f"Open-ended request verified by independent JOL ({jol:.2f}).",
                                            tier_path=tuple(path), layer="L2-jol", trace=trace)
            # THM-13 null test first: samples indistinguishable from uniform (z <= 0) carry no structure
            # (State C, diffuse hallucination) -> no deliberation among noise; escalate instead.
            qual = [i for i, p in enumerate(l1.probs) if p > self.tau_star and l1.allowed[i]]
            if l1.mode == "black_box" and l1.null_z <= 0.0:
                trace.append({"tier": tier.name, "layer": "L2-skip", "reason": "collision null z <= 0 (diffuse)",
                              "null_z": round(l1.null_z, 3)})
                qual = []
            if judge is None and qual:
                trace.append({"tier": tier.name, "layer": "L2-skip", "reason": "no independent judge (top local tier)"})
                qual = []
            if 2 <= len(qual) <= self.k_max:
                reps = [l1.texts[i] for i in qual]
                p2, tok2, none_mass = self._blind_deliberation(judge, clean, reps)
                local_tok += tok2
                if p2:
                    sim_q = [[sim[a][b] for b in qual] for a in qual]
                    v1 = dec.semantic_volume
                    # 'None of these' mass is a distinct meaning: it raises V2 and blocks commitment
                    p_full = p2 + [none_mass]
                    sim_full = [row + [0.0] for row in sim_q] + [[0.0] * len(qual) + [1.0]]
                    v2 = kc.semantic_deduplicated_volume(p_full, sim_full, tau=self.tau_star, t=self.t_dedup)
                    dv = v1 - v2
                    trace.append({"tier": tier.name, "layer": "L2-blind", "judge": judge.name,
                                  "p2": [round(x, 3) for x in p2], "none": round(none_mass, 3),
                                  "V2": round(v2, 4), "dV": round(dv, 4)})
                    if v2 <= self.layer_commit_v and max(p2) > none_mass:
                        win = qual[max(range(len(p2)), key=lambda i: p2[i])]
                        answer = l1.texts[win]
                        jol_ok, jol = self._jol(judge, clean, answer)
                        trace.append({"layer": "L3", "JOL": round(jol, 4), "jol_ok": jol_ok})
                        if jol_ok:
                            answer = finish(answer, judge)
                            trace.append({"layer": "L3", "decision": "commit"})
                            return self._result(t0, session_id, clean, "LOCAL_EXECUTE", "EXECUTE", answer,
                                                local_tokens=local_tok, raw_a=dec.raw_accessible_volume, v_sem=v2,
                                                rationale=f"Layer 2 deliberation collapsed V {v1:.2f} -> {v2:.2f}.",
                                                tier_path=tuple(path), layer="L3-commit", trace=trace)
                    trace.append({"layer": "L3", "decision": "halt" if dv <= 0 else "escalate"})
            prev = l1

        # Escalation chain: subscription models first, then the human-operated handoff
        note = f"local tiers {list(path) or 'unavailable'} did not settle (V={best_v:.2f}, A={best_raw})"
        for cloud in self.clouds:
            if not _tier_up(cloud):
                trace.append({"escalation": getattr(cloud, "name", "cloud"), "status": "unavailable"})
                continue
            if hasattr(cloud, "last_candidates"):
                cloud.last_candidates = tuple(candidates_seen)
            try:
                txt, ctok = cloud.generate(clean, note)
            except Exception as exc:  # noqa: BLE001 - never echo backend error text (may contain secrets)
                trace.append({"escalation": getattr(cloud, "name", "cloud"), "error": type(exc).__name__})
                continue
            cname = getattr(cloud, "name", "cloud")
            path.append(cname)
            if getattr(cloud, "cost_class", "") == "human":
                return self._result(t0, session_id, clean, "LOCAL_ABSTAIN", "HANDOFF", txt, local_tokens=local_tok,
                                    raw_a=best_raw, v_sem=best_v, rationale="Prepared a human Gemini-app handoff.",
                                    tier_path=tuple(path), layer="handoff", trace=trace)
            return self._result(t0, session_id, clean, "CLOUD_ESCALATE", "ESCALATE", txt, local_tokens=local_tok,
                                cloud_tokens=max(0, int(ctok)), raw_a=best_raw, v_sem=best_v,
                                rationale=f"Escalated to {cname} after local tiers failed to settle.",
                                tier_path=tuple(path), layer="cloud", trace=trace)
        msg = ("I could not settle this locally and no subscription model is available right now, "
               "so I would rather not guess. Could you add detail or a source?")
        return self._result(t0, session_id, clean, "LOCAL_ABSTAIN", "ABSTAIN", msg, local_tokens=local_tok,
                            raw_a=best_raw, v_sem=best_v, rationale="Honest abstention at $0.",
                            tier_path=tuple(path), layer="abstain", trace=trace)

    def _pick(self, l1: Layer1, selected: int, sim: List[List[float]], shortest: Optional[bool]) -> str:
        use_short = self.shortest_in_bucket if shortest is None else bool(shortest)
        clusters = kc.active_semantic_clusters(l1.probs, sim, self.tau_star, edge_eps=0.5)
        lead = next((c for c in clusters if selected in c), [selected])
        lead = [i for i in lead if l1.allowed[i]] or [selected]
        if use_short and len(lead) > 1:
            return l1.texts[min(lead, key=lambda i: (l1.tokens[i], -l1.probs[i]))]
        return l1.texts[lead[0]]

    def _rag_layer1(self, tier: Any, prompt: str, docs: Sequence[RetrievedDoc], sp: Optional[str],
                    trace: List[Dict[str, Any]]) -> Tuple[Layer1, Optional[bool], bool]:
        def sample_fn(q: str) -> Tuple[Sequence[str], Sequence[float]]:
            gen = (lambda p: tier.generate(p, system_prompt=sp)) if _accepts_sp(tier) else tier.generate
            r = sample_until_settled(gen, q, s_max=self.s_max, policy=self.policy)
            return [b.representative for b in r.buckets], list(r.p_hat)

        rag = audit_and_research_rag(prompt, docs, sample_fn=sample_fn, search_fn=self.rag_search_fn, t_dedup=1.6)
        trace.append({"tier": tier.name, "layer": "EQ-16", "grounded": rag.citation_grounded,
                      "re_searched": rag.re_searched, "dV_cite": round(rag.report.delta_v_cite, 4)})
        allowed = [inspect_safety(t, policy=self.policy).allowed for t in rag.final_candidates]
        l1 = Layer1(list(rag.final_candidates), list(rag.final_probs), allowed,
                    [estimate_tokens(t) for t in rag.final_candidates], "black_box",
                    m2_hat=math.fsum(p * p for p in rag.final_probs))
        return l1, rag.citation_grounded, rag.re_searched


def _accepts_kw(fn: Any, kw: str) -> bool:
    import inspect

    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _accepts_sp(tier: Any) -> bool:
    import inspect

    try:
        return "system_prompt" in inspect.signature(tier.generate).parameters
    except (TypeError, ValueError):
        return False


def _tier_up(tier: Any) -> bool:
    fn = getattr(tier, "available", None)
    try:
        return bool(fn()) if callable(fn) else True
    except Exception:  # noqa: BLE001
        return False
