"""Black-box anytime sampler (THM-13) and white-box logprob inspection (Shim 3, THM-02).

Black-box (any model, text only):
  draw drafts -> semantic buckets (EQ-15 connected clusters) -> bucket counts c_i ->
  collision U-statistic M2_hat_U = sum c_i(c_i - 1) / (S(S - 1)) -> stop as soon as
  S >= S_min(M2_hat_U, N_eff, z_alpha). Bucket frequencies p_hat feed the EQ-17 controller.

White-box (local server with logprobs):
  one low-temperature pass with top_logprobs -> worst per-step semantic volume V_step
  (EQ-15 over each step's top-K tokens) and top-K accessible-volume bounds. Optional
  multi-horizon prefix pruning A_tau^(h) through a next-token-distribution endpoint to
  expose delayed forks (A^(2) > A^(1)).

measurement != evidence != belief update != action: nothing here decides an action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import kloster_calculus as kc
from .firewall import FirewallPolicy, inspect_safety
from .similarity import build_similarity_matrix, estimate_tokens

GenFn = Callable[[str], Tuple[str, int]]  # prompt -> (text, generated_tokens)


@dataclass(frozen=True)
class Bucket:
    members: Tuple[str, ...]
    count: int
    representative: str  # shortest member (shortest-in-bucket token governor)
    allowed: bool
    blocked_rule: str = ""


@dataclass(frozen=True)
class SampleResult:
    buckets: Tuple[Bucket, ...]
    p_hat: Tuple[float, ...]
    m2_hat: float
    s_used: int
    s_min: Optional[int]
    null_z: float
    stopped_reason: str  # "settled" | "budget" | "empty"
    gen_tokens: int
    drafts: Tuple[str, ...] = field(default_factory=tuple)


def bucket_drafts(
    drafts: Sequence[str],
    prompt: str = "",
    edge_eps: float = 0.52,
    policy: Optional[FirewallPolicy] = None,
) -> List[Bucket]:
    """Groups drafts into meaning buckets via EQ-15 connected clusters (single linkage >= edge_eps)."""
    n = len(drafts)
    if n == 0:
        return []
    sim = build_similarity_matrix(list(drafts), prompt=prompt)
    uniform = [1.0 / n] * n
    clusters = kc.active_semantic_clusters(uniform, sim, tau=0.0, edge_eps=edge_eps)
    out: List[Bucket] = []
    for comp in clusters:
        members = tuple(drafts[i] for i in comp)
        allowed_members = [m for m in members if inspect_safety(m, policy=policy).allowed]
        pool = allowed_members or list(members)
        rep = min(pool, key=lambda t: (estimate_tokens(t), len(t)))
        chk = inspect_safety(rep, policy=policy)
        blocked = "" if allowed_members else (inspect_safety(members[0], policy=policy).rule_triggered or "disallowed")
        out.append(Bucket(members=members, count=len(members), representative=rep,
                          allowed=bool(allowed_members) and chk.allowed, blocked_rule=blocked))
    out.sort(key=lambda b: b.count, reverse=True)
    return out


def sample_until_settled(
    gen_fn: GenFn,
    prompt: str,
    *,
    s_init: int = 2,
    s_max: int = 6,
    z_alpha: float = 1.96,
    edge_eps: float = 0.52,
    policy: Optional[FirewallPolicy] = None,
    gen_many_fn: Optional[Callable[[str, int], List[Tuple[str, int]]]] = None,
    first_batch: int = 4,
    next_batch: int = 2,
) -> SampleResult:
    """THM-13 anytime sampler: stops at S_min instead of a fixed draft budget.

    N_eff = observed buckets + 1 (one slot for unseen mass), so a single observed bucket
    still needs S_min(1.0, 2) = 4 agreeing draws before the agreement is called settled.
    With gen_many_fn the draws come in batches: the first batch equals that unanimity S_min (4),
    so a settled answer costs one batched call instead of four sequential ones.
    """
    drafts: List[str] = []
    tokens = 0
    attempts = 0
    s_min: Optional[int] = None
    buckets: List[Bucket] = []
    m2 = 0.0
    reason = "budget"
    while attempts < s_max:
        if gen_many_fn is not None:
            k = min(first_batch if attempts == 0 else next_batch, s_max - attempts)
            batch = gen_many_fn(prompt, k)
        else:
            k = 1
            batch = [gen_fn(prompt)]
        attempts += k
        for txt, tok in batch:
            tokens += int(tok or estimate_tokens(txt or ""))
            txt = (txt or "").strip()
            if txt:
                drafts.append(txt)
        if len(drafts) < max(2, s_init):
            continue
        buckets = bucket_drafts(drafts, prompt, edge_eps=edge_eps, policy=policy)
        counts = [b.count for b in buckets]
        m2 = kc.collision_ustat(counts)
        n_eff = len(buckets) + 1
        s_min = kc.s_min_collision(m2, n_eff, z_alpha)
        if s_min is not None and len(drafts) >= s_min:
            reason = "settled"
            break
    if not drafts:
        return SampleResult((), (), 0.0, 0, None, 0.0, "empty", tokens, ())
    if not buckets:
        buckets = bucket_drafts(drafts, prompt, edge_eps=edge_eps, policy=policy)
        m2 = kc.collision_ustat([b.count for b in buckets])
    s = len(drafts)
    p_hat = tuple(b.count / float(s) for b in buckets)
    null_z = kc.collision_null_z([b.count for b in buckets], len(buckets) + 1)
    return SampleResult(tuple(buckets), p_hat, m2, s, s_min, null_z, reason, tokens, tuple(drafts))


def black_box_exec_ok(p1_hat: float, m2_hat: float, r_exec: float, c_exec: float, eu_clar: float,
                      margin: float = 0.12, m2_floor: float = 0.45) -> bool:
    """verify_c3 finite-sample rule: execute only with a 0.12 utility margin and M2_hat >= 0.45."""
    eu_exec_hat = (r_exec + c_exec) * p1_hat - c_exec - margin
    return eu_exec_hat >= max(eu_clar, 0.0) and m2_hat >= m2_floor


# ---------------------------------------------------------------------------
# White-box inspection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WhiteBoxResult:
    text: str
    worst_step_volume: float
    worst_step_bounds: Tuple[int, int]
    steps: int
    gen_tokens: int


def _token_canon(tok: str) -> str:
    """End-of-turn specials and pure punctuation/whitespace are one 'stop' meaning."""
    t = tok.strip()
    if not t or (t.startswith("<|") and t.endswith("|>")) or not any(ch.isalnum() for ch in t):
        return "@stop"
    return t.lower()


def _token_similarity(tokens: Sequence[str]) -> List[List[float]]:
    canon = [_token_canon(t) for t in tokens]
    base = build_similarity_matrix([c if c != "@stop" else "stop" for c in canon])
    n = len(tokens)
    for i in range(n):
        for j in range(n):
            if i != j and canon[i] == canon[j]:
                base[i][j] = 1.0
            elif i != j and ("@stop" in (canon[i], canon[j])):
                base[i][j] = 0.0
    return base


def min_step_m4_bounds(logprob_content: Sequence[Dict], vocab_size: int = 248_320) -> Optional[Tuple[float, float]]:
    """EQ-18 tail-safe [lower, upper] bounds on M_4^(1/4) at the least-sharp step."""
    worst: Optional[Tuple[float, float]] = None
    for entry in logprob_content:
        alts = entry.get("top_logprobs") or []
        ps = [math.exp(min(0.0, float(a.get("logprob", -30.0)))) for a in alts if float(a.get("logprob", -30.0)) > -25.0]
        if not ps:
            continue
        b = kc.topk_tail_safe_spectral_bounds(ps, vocab_size=vocab_size, order_k=4)
        if worst is None or b["mk_root_lower"] < worst[0]:
            worst = (b["mk_root_lower"], b["mk_root_upper"])
    return worst


def extract_whitebox_control_signal(
    logprob_content: Sequence[Dict],
    *,
    tau: float = 0.16,
    phi4_min: float = 0.60,
    vocab_size: int = 248_320,
) -> Optional[Dict[str, object]]:
    """Zero-cost closed-loop white-box control signal from sorted top-K logprobs.

    Evaluates per-step strict A_tau(p) bounds with Pigeonhole exactness (tau >= 1/K => exact),
    exact Schur-convex [phi4_lower, phi4_upper] bounds on Phi_4(p) = ||p||_4, and residual
    tail mass p_tail = max(0, 1 - sum(head)) without ever lumping p_tail into a fake token.
    """
    step_a_min: List[int] = []
    step_a_max: List[int] = []
    step_pg: List[bool] = []
    step_k: List[int] = []
    step_phi4_lo: List[float] = []
    step_phi4_hi: List[float] = []
    step_p_tail: List[float] = []

    for entry in logprob_content:
        alts = entry.get("top_logprobs") or []
        ps = sorted(
            (math.exp(max(-60.0, min(0.0, float(a.get("logprob", -30.0))))) for a in alts if "logprob" in a),
            reverse=True,
        )
        if not ps:
            continue
        head_sum = math.fsum(ps)
        if head_sum > 1.0 + 1e-12:
            ps = [p / head_sum for p in ps]
            head_sum = 1.0
        a_lo, a_hi = kc.top_k_accessible_volume_bounds(ps, tau)
        pb = kc.topk_tail_safe_spectral_bounds(ps, vocab_size=vocab_size, order_k=4)
        step_a_min.append(a_lo)
        step_a_max.append(a_hi)
        step_pg.append(kc.pigeonhole_top_k_exact(len(ps), tau))
        step_k.append(len(ps))
        step_phi4_lo.append(float(pb["mk_root_lower"]))
        step_phi4_hi.append(float(pb["mk_root_upper"]))
        step_p_tail.append(float(pb["residual_tail_mass"]))

    if not step_a_min:
        return None
    min_phi4_lo = min(step_phi4_lo)
    min_phi4_hi = min(step_phi4_hi)
    mean_phi4_lo = sum(step_phi4_lo) / len(step_phi4_lo)
    max_a_hi = max(step_a_max)
    min_a_lo = min(step_a_min)
    return {
        "steps": len(step_a_min),
        "tau": float(tau),
        "top_k_min": min(step_k),
        "pigeonhole_exact": all(step_pg),
        "all_steps_exact": all(lo == hi for lo, hi in zip(step_a_min, step_a_max)),
        "a_tau_bounds": [min_a_lo, max_a_hi],
        "phi4_min_step_bounds": [round(min_phi4_lo, 4), round(min_phi4_hi, 4)],
        "mean_phi4_lower": round(mean_phi4_lo, 4),
        "max_p_tail": round(max(step_p_tail), 6),
        "sharp_unique_commit": bool(min_a_lo == 1 and max_a_hi == 1 and min_phi4_lo >= float(phi4_min)),
    }


def worst_step_semantic_volume(logprob_content: Sequence[Dict], tau: float = 0.08,
                               t_dedup: float = 1.8) -> Tuple[float, Tuple[int, int], float]:
    """Max over steps of V_{tau,t} on each step's top-K tokens (whitespace/case/stop synonyms merge).

    Also returns p_min: the smallest top-cluster mass over steps, a conservative sequence-level
    execution mass for the EQ-17 controller.
    """
    worst_v = 1.0
    worst_bounds = (1, 1)
    p_min = 1.0
    for entry in logprob_content:
        alts = entry.get("top_logprobs") or []
        if not alts:
            continue
        toks: List[str] = []
        ps: List[float] = []
        for item in alts:
            lp = float(item.get("logprob", -30.0))
            if lp > -25.0:
                toks.append(str(item.get("token", "")))
                ps.append(math.exp(min(0.0, lp)))
        if not ps:
            continue
        sim = _token_similarity(toks)
        clusters = kc.active_semantic_clusters(ps, sim, tau=0.0, edge_eps=0.5)
        chosen = str(entry.get("token", ""))
        chosen_canon = _token_canon(chosen)
        top_mass = max(math.fsum(ps[i] for i in comp) for comp in clusters)
        for comp in clusters:
            if any(_token_canon(toks[i]) == chosen_canon for i in comp):
                top_mass = math.fsum(ps[i] for i in comp)
                break
        p_min = min(p_min, top_mass)
        if len(ps) <= 1:
            continue
        bounds = kc.top_k_accessible_volume_bounds(ps, tau)
        v_step = kc.semantic_deduplicated_volume(ps, sim, tau=tau, t=t_dedup)
        if v_step > worst_v:
            worst_v, worst_bounds = v_step, bounds
    return worst_v, worst_bounds, p_min


def multihorizon_fork(
    next_dist_fn: Callable[[Tuple[int, ...]], Tuple[List[int], List[float]]],
    tau: float = 0.2,
    h: int = 2,
) -> Tuple[bool, int, int, int]:
    """THM-02: compares A_tau^(1) and A_tau^(h) on real token prefixes.

    next_dist_fn(prefix_token_ids) -> (token_ids, probs) for the next step (top-K truncated).
    Returns (fork_detected, a1, ah, n_evals). Prefixes are real token-id tuples, so the
    kloster_calculus index-based search is adapted with an id map.
    """
    cache: Dict[Tuple[int, ...], Tuple[List[int], List[float]]] = {}

    def dist_by_index(idx_prefix: Tuple[int, ...]) -> Sequence[float]:
        ids: Tuple[int, ...] = ()
        for depth, idx in enumerate(idx_prefix):
            parent = cache[ids]
            ids = ids + (parent[0][idx],)
        if ids not in cache:
            cache[ids] = next_dist_fn(ids)
        return cache[ids][1]

    a1, _ev1, _ = kc.exact_multihorizon_accessible_volume(dist_by_index, tau, 1)
    ah, _evh, _ = kc.exact_multihorizon_accessible_volume(dist_by_index, tau, h)
    return ah > a1, a1, ah, len(cache)  # distinct forward passes (cached across horizons)
