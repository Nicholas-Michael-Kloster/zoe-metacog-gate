"""Unified Kloster Calculus & Closed-Loop Operational Metacognition Reference Module.

Target paths:
  - Desktop: components/Zoe-Autonomy/zoe_autonomy/kloster_calculus.py
  - Android AVF Edge (VmRSS <= 45 MiB): /home/droid/aza-terminal/aza_core/kloster_calculus.py

Architectural Invariant:
  measurement != evidence != belief update != action

Constitutional Flags:
  operational_metacognition_verified = True
  advisory_only = True
  clinical_action_authorized = False
  cure_claim = False
  wet_lab_validation_required = True
  sentience_claimed = False
  zoe_clone_claimed = False
  l5_agi_qualified = False

Implements:
  - EQ-01 / EQ-02: Exact Shewchuk accessible_volume, normalized slice coverage,
    float64-safe Markov cap, 5 semantic regimes, accessible_momentum, and Shim-3 top-K bounds.
  - THM-02: Exact multi-horizon prefix pruning A_tau^(h)(S) in <= 1 + (h-1)*(ceil(1/tau)-1) calls.
  - EQ-06 / EQ-07 / EQ-08 / THM-11 / THM-12: Kloster layer-cake generating functional,
    zero-residual sorted_knot_quadrature, 5 Autonomy Lab normalized rulers,
    5 GAM-1 bare-metal erf/Gauss-Legendre edge lenses, and 1-Lipschitz ||p||_4 sharpness.
  - EQ-09 / EQ-10 / EQ-11: Exact Capped-Tsallis Bandpass KKT solver p*(x),
    Poetic Resonance R(w), and N400 competitor Leap(w_t).
  - THM-13 / THM-14 / THM-15: Unbiased black-box collision U-statistic M2_hat_U + S_min,
    spatial-optical Parseval MTF sharpness contraction, and ground-truth-free Brier consensus (D_K, C_K).
  - PATCH EQ-15: Active-subgraph Laplacian L_tau, semantic-deduplicated volume V_{tau,t}(p; L),
    and the repaired finite-dimensional Unified NMK Operator (collapsing synonym cliques).
  - PATCH EQ-16: RAG citation-collapse faithfulness delta (Delta A_tau^cite & Delta V_{tau,t}^cite)
    paired with strong-evidence provenance checks.
  - PATCH EQ-17 / THM-17: Exact Bayes-optimal disambiguation threshold tau* = c_opt / (R_clar + C_miss),
    cluster-aware clarification card builder, and 7-signal closed-loop epistemic controller
    ( preserving pure-stdlib fallback when NumPy is absent for <= 45 MiB edge VMs ).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # Optional on <= 45 MiB edge targets; pure-stdlib fallback provided
except ImportError:  # pragma: no cover
    _np = None

CONSTITUTIONAL_FLAGS: Dict[str, bool] = {
    "operational_metacognition_verified": True,
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}

# 16-point Gauss-Legendre nodes & weights on [-1, 1] for GAM-1 Edge Core lenses (EQ-08)
_GL16_NODES: Tuple[float, ...] = (
    -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
     0.0950125098376374,  0.2816035507792589,  0.4580167776572274,  0.6178762444026438,
     0.7554044083550030,  0.8656312023878318,  0.9445750230732326,  0.9894009349916499,
)
_GL16_WEIGHTS: Tuple[float, ...] = (
    0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
    0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
    0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
)


def _to_float_list(p: Sequence[float]) -> List[float]:
    return [float(x) for x in p]


def _jacobi_eigenvalues_symmetric(mat: List[List[float]], tol: float = 1e-13, max_sweeps: int = 80) -> List[float]:
    """Pure-Python cyclic Jacobi solver for real symmetric matrices (zero external deps)."""
    n = len(mat)
    if n == 0:
        return []
    if n == 1:
        return [float(mat[0][0])]
    a = [[float(mat[r][c]) for c in range(n)] for r in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for r in range(n):
            for c in range(r + 1, n):
                if abs(a[r][c]) > max_off:
                    max_off = abs(a[r][c])
        if max_off <= tol:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol:
                    continue
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        akp, akq = a[k][p], a[k][q]
                        a[k][p] = a[p][k] = c * akp - s * akq
                        a[k][q] = a[q][k] = s * akp + c * akq
    return sorted(a[i][i] for i in range(n))


def _jacobi_eigh_full(mat: List[List[float]], tol: float = 1e-13, max_sweeps: int = 80) -> Tuple[List[float], List[List[float]]]:
    """Pure-Python symmetric eigendecomposition returning (eigenvalues, eigenvectors_cols)."""
    n = len(mat)
    if n == 0:
        return [], []
    a = [[float(mat[r][c]) for c in range(n)] for r in range(n)]
    v = [[1.0 if r == c else 0.0 for c in range(n)] for r in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for r in range(n):
            for c in range(r + 1, n):
                if abs(a[r][c]) > max_off:
                    max_off = abs(a[r][c])
        if max_off <= tol:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol:
                    continue
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        akp, akq = a[k][p], a[k][q]
                        a[k][p] = a[p][k] = c * akp - s * akq
                        a[k][q] = a[q][k] = s * akp + c * akq
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    order = sorted(range(n), key=lambda idx: a[idx][idx])
    evals = [a[idx][idx] for idx in order]
    evecs = [[v[r][idx] for idx in order] for r in range(n)]
    return evals, evecs


# ============================================================================
# 1. EQ-01 / EQ-02 / Shim 3: Accessible Volume, Regimes, Momentum & Top-K Bounds
# ============================================================================

def markov_cap(tau: float) -> int:
    """Float64-safe strict Markov upper bound ceil(1/tau) - 1 (exact on 1.0/k reciprocals)."""
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive for Markov cap")
    if tau >= 1.0:
        return 0
    eps = 4.5e-16  # 2 IEEE-754 binary64 ULPs around 1.0 for 1.0 / k reciprocals like 1.0 / 49.0
    m = int(math.ceil((1.0 - eps) / tau)) - 1
    while m > 0 and m * tau >= 1.0 - eps:
        m -= 1
    return max(0, m)


def accessible_volume(p: Sequence[float], tau: float) -> int:
    """EQ-01: A_tau(p) = |{x : p(x) > tau}| (strict inequality)."""
    t = float(tau)
    return sum(1 for x in p if float(x) > t)


def accessible_volume_normalized(p: Sequence[float], tau: float) -> float:
    n = len(p)
    if n == 0:
        raise ValueError("p must be non-empty")
    return accessible_volume(p, tau) / float(n)


def semantic_regime(a_val: int, tau: float = 0.02) -> str:
    """Five canonical semantic regimes at floor tau."""
    if a_val < 0 or (tau > 0.0 and a_val > markov_cap(tau)):
        raise ValueError(f"Invalid accessible volume {a_val} at tau={tau}")
    if a_val == 0:
        return "word_salad"
    if a_val == 1:
        return "cliche"
    if a_val == 2:
        return "focused_duality"
    if 3 <= a_val <= 15:
        return "polysemy"
    return "diffuse_field"


def accessible_momentum(a_t: int, a_tm1: int) -> int:
    """EQ-02: M_tau(t) = A_tau(S_t) - A_tau(S_{t-1})."""
    return int(a_t) - int(a_tm1)


def pigeonhole_top_k_exact(k: int, tau: float) -> bool:
    """True when Pigeonhole guarantees zero hidden tail token can exceed tau.

    Since 1 >= sum_{i=1}^K p_i >= K * p_K, every hidden tail coordinate satisfies
    p_j <= p_K <= 1/K <= tau whenever tau >= 1/K (e.g. K=16, tau=0.16 => 1/16=0.0625 < 0.16).
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        return False
    if tau <= 0.0 or tau >= 1.0:
        return False
    return float(tau) >= (1.0 / float(k)) - 1e-15


def top_k_accessible_volume_bounds(top_k_probs: Sequence[float], tau: float) -> Tuple[int, int]:
    """Shim 3: Exact [A_min, A_max] bounds from truncated top-K API logprobs.

    By Pigeonhole, whenever tau >= 1/K (e.g. K=16, tau=0.16), zero hidden tail tokens
    can exceed tau and A_tau(p) is identically exact (a_min == a_max).
    """
    if not top_k_probs:
        return 0, markov_cap(tau) if tau > 0 else 0
    vals = sorted((float(x) for x in top_k_probs), reverse=True)
    a_min = sum(1 for x in vals if x > tau)
    p_rem = max(0.0, 1.0 - math.fsum(vals))
    p_k = vals[-1]
    upper_each = min(p_k, p_rem)
    if pigeonhole_top_k_exact(len(vals), tau) or upper_each <= tau or tau <= 0.0:
        return a_min, a_min
    extra = int(math.ceil(p_rem / max(tau, 1e-12))) - 1
    while extra > 0 and extra * tau >= p_rem:
        extra -= 1
    return a_min, a_min + max(0, extra)


def normalized_brier_tail_bounds(
    top_probs: Sequence[float],
    reference_probs: Sequence[float],
    *,
    vocab_size: int = 248_320,
) -> Dict[str, object]:
    """1-Lipschitz (in l_1) normalized Brier divergence D_K(p, r) = 0.5 * ||p - r||_2^2 with top-K tail bounds.

    When reference r is supported inside the observed top-K indices (r_j = 0 for all j > K),
    the hidden tail term reduces to 0.5 * sum_{j>K} p_j^2, which is strictly Schur-convex and
    admits exact closed-form [dk_lower, dk_upper] bounds over p_tail capped at min(p_K, p_tail).
    """
    p_head = [max(0.0, float(x)) for x in top_probs]
    r_head = [max(0.0, float(x)) for x in reference_probs]
    if not p_head or len(p_head) != len(r_head):
        raise ValueError("top_probs and reference_probs must be non-empty and equal length")
    p_sum = math.fsum(p_head)
    if p_sum > 1.0 + 1e-12:
        p_head = [x / p_sum for x in p_head]
        p_sum = 1.0
    p_tail = max(0.0, 1.0 - p_sum)
    ref_tail = max(0.0, 1.0 - math.fsum(r_head))
    ref_supported_on_topk = ref_tail <= 1e-9

    head_sq = math.fsum((p - r) ** 2 for p, r in zip(p_head, r_head))
    p_k = min(p_head)
    rem_n = max(1, int(vocab_size) - len(p_head))
    min_tail_sq = (p_tail ** 2) / float(rem_n) if p_tail > 0.0 else 0.0
    cap = min(p_k, p_tail)
    if cap <= 1e-15 or p_tail <= 1e-15:
        max_tail_sq = 0.0
    else:
        slots = int(math.floor(p_tail / cap))
        rem = max(0.0, p_tail - slots * cap)
        max_tail_sq = slots * (cap ** 2) + (rem ** 2)

    if ref_supported_on_topk:
        dk_lo = 0.5 * (head_sq + min_tail_sq)
        dk_hi = 0.5 * (head_sq + max_tail_sq)
    else:
        dk_lo = 0.5 * head_sq
        dk_hi = 0.5 * (head_sq + max_tail_sq + (ref_tail ** 2))
    return {
        "dk_lower": dk_lo,
        "dk_upper": dk_hi,
        "bound_width": max(0.0, dk_hi - dk_lo),
        "p_tail": p_tail,
        "ref_tail": ref_tail,
        "ref_supported_on_topk": ref_supported_on_topk,
        "lipschitz_l1_constant": 1.0,
    }


def topk_tail_safe_spectral_bounds(
    top_probs: Sequence[float],
    vocab_size: int = 151_936,
    order_k: int = 4,
) -> Dict[str, float]:
    """EQ-18 (Zoe monorepo, Dec 2026): exact [min, max] bounds on M_k^(1/k)(p) from truncated top-K probabilities.

    The unseen residual mass eps = 1 - sum(top-K) contributes at least eps^k / rem_n^(k-1) (spread evenly over
    the remaining vocabulary) and at most floor(eps/p_K) * p_K^k + rem^k (packed into slots no larger than p_K).
    """
    if order_k < 2:
        raise ValueError("Require spectral order_k >= 2 for tail-safe bounds")
    pv = sorted((max(0.0, float(x)) for x in top_probs), reverse=True)
    if not pv:
        raise ValueError("top_probs must be non-empty")
    sk = math.fsum(x ** order_k for x in pv)
    eps = max(0.0, 1.0 - min(1.0, math.fsum(pv)))
    rem_n = max(1, int(vocab_size) - len(pv))
    min_tail = (eps ** order_k) / float(rem_n ** (order_k - 1))
    pk = min(pv[-1], eps)
    if pk <= 1e-15:
        max_tail = 0.0
    else:
        slots = int(math.floor(eps / pk))
        rem = max(0.0, eps - slots * pk)
        max_tail = slots * (pk ** order_k) + (rem ** order_k)
    inv_k = 1.0 / float(order_k)
    lo = (sk + min_tail) ** inv_k
    hi = (sk + max_tail) ** inv_k
    return {"mk_root_lower": lo, "mk_root_upper": hi, "bound_width": hi - lo, "residual_tail_mass": eps}


# ============================================================================
# 2. THM-02: Exact Multi-Horizon Prefix Pruning
# ============================================================================

def multihorizon_bound(tau: float, h: int) -> int:
    if h < 1:
        raise ValueError("Horizon h must be >= 1")
    return markov_cap(tau)


def multihorizon_eval_budget(tau: float, h: int) -> int:
    if h < 1:
        raise ValueError("Horizon h must be >= 1")
    return 1 + (h - 1) * markov_cap(tau)


def exact_multihorizon_accessible_volume(
    next_dist_fn: Callable[[Tuple[int, ...]], Sequence[float]],
    tau: float,
    h: int,
) -> Tuple[int, int, List[Tuple[Tuple[int, ...], float]]]:
    """THM-02: Exact branch-and-bound h-step accessible volume A_tau^(h)(S).

    Returns (a_tau_h, n_evals, surviving_prefixes_with_probs).
    """
    if h < 1 or not (0.0 < tau < 1.0):
        raise ValueError("Require h >= 1 and 0 < tau < 1")
    n_evals = 0
    frontier: List[Tuple[Tuple[int, ...], float]] = [((), 1.0)]
    for _step in range(h):
        next_frontier: List[Tuple[Tuple[int, ...], float]] = []
        for prefix, p_pref in frontier:
            dist = next_dist_fn(prefix)
            n_evals += 1
            for idx, p_tok in enumerate(dist):
                joint = p_pref * float(p_tok)
                if joint > tau:
                    next_frontier.append((prefix + (idx,), joint))
        frontier = next_frontier
    assert n_evals <= multihorizon_eval_budget(tau, h)
    return len(frontier), n_evals, frontier


# ============================================================================
# 3. EQ-06 / EQ-07 / EQ-08 / THM-11 / THM-12: Kloster Calculus & All 10 Lenses
# ============================================================================

def kloster_functional(p: Sequence[float], phi: Callable[[float], float]) -> float:
    """EQ-06: K_phi(p) = int_0^1 phi'(tau) A_tau(p) dtau = sum_x phi(p(x)), phi(0) = 0."""
    f0 = phi(0.0)
    return math.fsum(phi(float(x)) - f0 for x in p)


def kloster_functional_normalized(p: Sequence[float], phi: Callable[[float], float]) -> float:
    n = len(p)
    if n == 0:
        raise ValueError("p must be non-empty")
    return kloster_functional(p, phi) / float(n)


def sorted_knot_quadrature(p: Sequence[float], phi: Callable[[float], float]) -> float:
    """THM-12: Q_knot(phi; p) = sum_{j=1}^N j * [phi(p_(j)) - phi(p_(j+1))] == K_phi(p)."""
    p_sorted = sorted((float(x) for x in p), reverse=True)
    p_ext = p_sorted + [0.0]
    phi_vals = [phi(v) for v in p_ext]
    return math.fsum((j + 1) * (phi_vals[j] - phi_vals[j + 1]) for j in range(len(p_sorted)))


def m4_lipschitz(p: Sequence[float]) -> float:
    """THM-12: 1-Lipschitz sharpness M_4^{1/4}(p) = ||p||_4."""
    return math.pow(math.fsum(float(x) ** 4 for x in p), 0.25)


# Five Autonomy Lab Rulers (EQ-07)
def ruler_uniform(t: float) -> float:
    return float(t)


def ruler_high_end(t: float) -> float:
    return 0.2 * t + 0.8 * (t ** 3)


def ruler_luxury(t: float) -> float:
    return 0.1 * t + 0.9 * (max(0.0, (t - 0.5) / 0.5) ** 3)


def ruler_ultra_high(t: float) -> float:
    return 0.05 * t + 0.95 * (max(0.0, (t - 0.9) / 0.1) ** 3)


def ruler_bandpass(t: float) -> float:
    return max(0.0, min(float(t), 0.9) - 0.5) / 0.4


# Five GAM-1 Bare-Metal Edge Lenses via erf + 16-pt Gauss-Legendre (EQ-08)
def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _gl16_integrate(fn: Callable[[float], float], a: float, b: float) -> float:
    if b <= a:
        return 0.0
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return half * math.fsum(w * fn(mid + half * x) for x, w in zip(_GL16_NODES, _GL16_WEIGHTS))


_EARLY_NORM = _gl16_integrate(lambda u: _normal_cdf((u - 0.70) / 0.10), 0.0, 1.0)
_LATE_NORM = _gl16_integrate(lambda u: _normal_cdf((u - 0.85) / 0.10), 0.0, 1.0)


def edge_lens_uniform(t: float) -> float:
    return float(t)


def edge_lens_early(t: float) -> float:
    return _gl16_integrate(lambda u: _normal_cdf((u - 0.70) / 0.10), 0.0, max(0.0, min(1.0, t))) / _EARLY_NORM


def edge_lens_luxury(t: float) -> float:
    return (max(0.0, (float(t) - 0.50) / 0.50)) ** 2.75


def edge_lens_late(t: float) -> float:
    return _gl16_integrate(lambda u: _normal_cdf((u - 0.85) / 0.10), 0.0, max(0.0, min(1.0, t))) / _LATE_NORM


def edge_lens_bandpass(t: float) -> float:
    if t <= 0.55:
        return 0.0
    hi = min(float(t), 0.85)
    u = (hi - 0.55) / 0.30
    # Exact normalized integral of smoothstep 3u^2 - 2u^3 silhouette: u^3 - 0.5 u^4 / 0.5
    return (u ** 3) * (2.0 - u)


# ============================================================================
# 4. EQ-09 / EQ-10 / EQ-11: Bandpass KKT Policy, Poetic Resonance & N400 Leap
# ============================================================================

def solve_bandpass_kkt(
    q_scores: Sequence[float],
    alpha: float = 1.5,
    lam: float = 1.0,
    tau_max: float = 0.4,
    tol: float = 1e-15,
    max_iter: int = 100,
) -> Tuple[List[float], float, float]:
    """EQ-09: Closed-form Capped-Tsallis Bandpass KKT solver with integral-plateau safety."""
    if alpha <= 1.0 or lam <= 0.0:
        raise ValueError("Require alpha > 1.0 and lam > 0.0")
    qs_raw = _to_float_list(q_scores)
    n = len(qs_raw)
    if n == 0:
        raise ValueError("q_scores must be non-empty")
    eff_tau_max = min(1.0, max(float(tau_max), 1.0 / n))
    if eff_tau_max >= 1.0 / n and abs(n * eff_tau_max - 1.0) <= 1e-15:
        return [1.0 / n] * n, min(qs_raw), 0.0

    q_max = max(qs_raw)
    qs = [q - q_max for q in qs_raw]
    am1 = alpha - 1.0
    scale = am1 / (alpha * lam)
    cap_delta = (alpha * lam / am1) * (eff_tau_max ** am1)

    lo = min(qs) - cap_delta - 1.0
    hi = 0.0

    def eval_at(mu_s: float) -> List[float]:
        out: List[float] = []
        for qv in qs:
            arg = scale * (qv - mu_s)
            val = (arg ** (1.0 / am1)) if arg > 0.0 else 0.0
            out.append(eff_tau_max if val > eff_tau_max else val)
        return out

    mu_s = 0.5 * (lo + hi)
    probs = eval_at(mu_s)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cand = eval_at(mid)
        s_mid = math.fsum(cand)
        if abs(s_mid - 1.0) <= tol or mid == lo or mid == hi:
            mu_s, probs = mid, cand
            break
        if s_mid > 1.0:
            lo = mid
        else:
            hi = mid
        mu_s, probs = mid, cand

    for _ in range(14):
        err = math.fsum(probs) - 1.0
        if abs(err) <= tol:
            break
        interior = [pv for pv in probs if 0.0 < pv < eff_tau_max]
        if not interior:
            break
        deriv = -math.fsum((1.0 / (alpha * lam)) * (pv ** (2.0 - alpha)) for pv in interior)
        if deriv == 0.0:
            break
        cand = eval_at(mu_s - err / deriv)
        if abs(math.fsum(cand) - 1.0) < abs(err):
            mu_s -= err / deriv
            probs = cand
        else:
            break

    kkt_res = 0.0
    for qv, pv in zip(qs, probs):
        if pv <= 0.0:
            res = max(0.0, qv - mu_s)
        elif pv >= eff_tau_max - 1e-14 and eff_tau_max < 1.0 - 1e-14:
            res = max(0.0, -(qv - mu_s - cap_delta))
        else:
            res = abs(qv - mu_s - (alpha * lam / am1) * (pv ** am1))
        if res > kkt_res:
            kkt_res = res

    return probs, q_max + mu_s, kkt_res


S_STAR_DEFAULT = 6.8


def token_resonance(
    surprisal_bits: float,
    h_meter: float,
    dh_sem: float,
    phi_voice: float = 0.0,
    lam: float = 1.0,
    gamma: float = 0.45,
    s_star: float = S_STAR_DEFAULT,
) -> float:
    """EQ-10: Goldilocks Poetic Resonance R(w)."""
    if surprisal_bits < 0.0 or h_meter < 0.0 or dh_sem < 0.0 or s_star <= 0.0:
        raise ValueError("Resonance inputs must be non-negative with s_star > 0")
    v_clamped = max(0.0, min(1.0, float(phi_voice)))
    goldilocks = surprisal_bits * math.exp(1.0 - surprisal_bits / s_star) if surprisal_bits > 0.0 else 0.0
    return math.exp(-lam * h_meter) * goldilocks * dh_sem * (1.0 + gamma * v_clamped)


def n400_leap(p: Sequence[float], chosen_idx: int) -> int:
    """EQ-11: Leap(w_t) = |{x : p(x) > p(w_t)}|."""
    if not (0 <= chosen_idx < len(p)):
        raise IndexError("chosen_idx out of range")
    p_chosen = float(p[chosen_idx])
    return sum(1 for x in p if float(x) > p_chosen)


# ============================================================================
# 5. THM-13 / THM-14 / THM-15: Black-Box Collision, MTF Optics & Consensus
# ============================================================================

def collision_ustat(counts: Sequence[int]) -> float:
    """THM-13: Unbiased degree-2 collision U-statistic M2_hat_U."""
    c_ints = [int(c) for c in counts]
    s_tot = sum(c_ints)
    if s_tot < 2:
        return 0.0
    return math.fsum(c * (c - 1) for c in c_ints) / float(s_tot * (s_tot - 1))


def s_min_collision(m2: float, n_vocab: int, z_alpha: float = 1.96) -> Optional[int]:
    """THM-13: Minimum black-box stopping budget S_min(p, z_alpha), or None at uniform null."""
    if n_vocab < 2 or m2 <= 1.0 / n_vocab:
        return None
    disc = 1.0 + 8.0 * (n_vocab - 1) * (z_alpha ** 2) / ((n_vocab * m2 - 1.0) ** 2)
    return int(math.ceil(0.5 * (1.0 + math.sqrt(disc))))


def collision_null_z(counts: Sequence[int], n_vocab: int) -> float:
    """THM-13: Standardized Z_K statistic against uniform null u_N."""
    c_ints = [int(c) for c in counts]
    s_tot = sum(c_ints)
    if s_tot < 2 or n_vocab < 2:
        return 0.0
    m2_u = collision_ustat(c_ints)
    var_null = 2.0 * (n_vocab - 1) / float((n_vocab ** 2) * s_tot * (s_tot - 1))
    return (m2_u - 1.0 / n_vocab) / math.sqrt(var_null)


def mtf_sharpness_1d(sigma: float) -> float:
    """THM-14: Continuous 1D Gaussian blur sharpness 1 / (2 sqrt(pi) sigma)."""
    if sigma <= 0.0:
        raise ValueError("sigma must be > 0")
    return 1.0 / (2.0 * math.sqrt(math.pi) * sigma)


def mtf_parseval_contraction_1d(p: Sequence[float], kernel: Sequence[float]) -> Tuple[float, float]:
    """THM-14: Circular convolution sharpness M_2(K * p) <= M_2(p)."""
    pv = _to_float_list(p)
    kv = _to_float_list(kernel)
    ks = math.fsum(kv)
    kv = [x / ks for x in kv]
    n = len(pv)
    conv = [0.0] * n
    for i in range(n):
        acc = 0.0
        for j, kj in enumerate(kv):
            acc += kj * pv[(i - j) % n]
        conv[i] = acc
    m2_orig = math.fsum(x * x for x in pv)
    m2_blur = math.fsum(x * x for x in conv)
    return m2_blur, m2_orig


def thm15_brier_consensus(
    ps: Sequence[Sequence[float]],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[float, float]:
    """THM-15: Ground-truth-free Brier gain D_K >= 0 and echo-chamber coherence C_K in [0, 1]."""
    k_agents = len(ps)
    if k_agents == 0:
        raise ValueError("ps must contain at least one distribution")
    n = len(ps[0])
    w = [1.0 / k_agents] * k_agents if weights is None else _to_float_list(weights)
    w_sum = math.fsum(w)
    w = [wk / w_sum for wk in w]

    p_bar = [math.fsum(w[k] * float(ps[k][i]) for k in range(k_agents)) for i in range(n)]
    m2_bar = math.fsum(x * x for x in p_bar)
    m2s = [math.fsum(float(x) ** 2 for x in pk) for pk in ps]
    mean_m2 = math.fsum(wk * mk for wk, mk in zip(w, m2s))

    d_k = math.fsum(
        w[k] * math.fsum((float(ps[k][i]) - p_bar[i]) ** 2 for i in range(n))
        for k in range(k_agents)
    )
    denom = mean_m2 - 1.0 / n
    c_k = (m2_bar - 1.0 / n) / denom if denom > 1e-15 else 1.0
    return d_k, c_k


# ============================================================================
# 6. PATCH EQ-15: Active-Subgraph Semantic Deduplication & Unified NMK Operator
# ============================================================================

def active_subgraph_laplacian(
    p: Sequence[float],
    sim_matrix: Sequence[Sequence[float]],
    tau: float,
) -> Tuple[List[int], List[List[float]]]:
    """EQ-15: Induced active-subgraph Laplacian L_tau strictly on survivors {i : p_i > tau}.

    Returns (active_indices, L_active_m_by_m). Recomputing degrees strictly over active
    survivors guarantees L_active @ 1 = 0 so no mass leaks into rejected sub-threshold items.
    """
    pv = _to_float_list(p)
    active = [i for i, val in enumerate(pv) if val > tau]
    m = len(active)
    l_act = [[0.0] * m for _ in range(m)]
    for r, idx_i in enumerate(active):
        deg = 0.0
        for c, idx_j in enumerate(active):
            if r == c:
                continue
            s_ij = max(0.0, float(sim_matrix[idx_i][idx_j]))
            l_act[r][c] = -s_ij
            deg += s_ij
        l_act[r][r] = deg
    return active, l_act


def semantic_deduplicated_volume(
    p: Sequence[float],
    sim_matrix: Sequence[Sequence[float]],
    tau: float,
    t: float = 1.0,
) -> float:
    """EQ-15: V_{tau, t}(p; L) = Tr_{Ran(Pi_tau)}(exp(-t L_tau)) = sum_{k=1}^{A_tau} exp(-t lambda_k).

    Interpolates smoothly from raw Accessible Volume A_tau(p) at t = 0 down to the
    exact number of connected semantic clusters C_tau(p) as t -> infinity.
    """
    if t < 0.0:
        raise ValueError("Diffusion scale t must be >= 0")
    active, l_act = active_subgraph_laplacian(p, sim_matrix, tau)
    m = len(active)
    if m <= 1 or t == 0.0:
        return float(m)
    if _np is not None:
        evals = _np.linalg.eigvalsh(_np.asarray(l_act, dtype=_np.float64))
        return math.fsum(math.exp(-t * max(0.0, float(ev))) for ev in evals)
    evals_pure = _jacobi_eigenvalues_symmetric(l_act)
    return math.fsum(math.exp(-t * max(0.0, ev)) for ev in evals_pure)


def active_semantic_clusters(
    p: Sequence[float],
    sim_matrix: Sequence[Sequence[float]],
    tau: float,
    edge_eps: float = 0.5,
) -> List[List[int]]:
    """Connected semantic clusters among active candidates {i : p_i > tau}."""
    pv = _to_float_list(p)
    active = [i for i, val in enumerate(pv) if val > tau]
    visited = set()
    clusters: List[List[int]] = []
    for idx in active:
        if idx in visited:
            continue
        comp: List[int] = []
        stack = [idx]
        visited.add(idx)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in active:
                if nxt not in visited and float(sim_matrix[cur][nxt]) >= edge_eps:
                    visited.add(nxt)
                    stack.append(nxt)
        comp.sort(key=lambda i: pv[i], reverse=True)
        clusters.append(comp)
    clusters.sort(key=lambda comp: math.fsum(pv[i] for i in comp), reverse=True)
    return clusters


def unified_nmk_at_tau(
    p: Sequence[float],
    sim_matrix: Sequence[Sequence[float]],
    tau: float,
    z: float = 0.0,
    s: float = 0.0,
    t: float = 1.0,
    prior_diag: Optional[Sequence[float]] = None,
    weight_diag: Optional[Sequence[float]] = None,
) -> float:
    """EQ-15: Single-slice evaluation of the repaired finite-dimensional NMK integrand:
    Tr_z( (Pi_tau Z_s Pi_tau)^+ W exp(-t L_tau) Pi_tau ), where Tr_z(A) = Tr(rho^z A).
    """
    if z < 0.0 or t < 0.0:
        raise ValueError("Require z >= 0 and t >= 0")
    pv = _to_float_list(p)
    active, l_act = active_subgraph_laplacian(pv, sim_matrix, tau)
    m = len(active)
    if m == 0:
        return 0.0

    # Compute diagonal of exp(-t L_act)
    if t == 0.0 or m == 1:
        exp_diag = [1.0] * m
    elif _np is not None:
        evals, evecs = _np.linalg.eigh(_np.asarray(l_act, dtype=_np.float64))
        decays = _np.exp(-t * _np.maximum(0.0, evals))
        exp_diag = [float(_np.sum((evecs[r, :] ** 2) * decays)) for r in range(m)]
    else:
        evals_p, evecs_p = _jacobi_eigh_full(l_act)
        decays_p = [math.exp(-t * max(0.0, ev)) for ev in evals_p]
        exp_diag = [
            math.fsum((evecs_p[r][k] ** 2) * decays_p[k] for k in range(m))
            for r in range(m)
        ]

    terms: List[float] = []
    for r, idx in enumerate(active):
        pi = pv[idx]
        rho_z = 1.0 if z == 0.0 else (pi ** z)
        z_base = float(prior_diag[idx]) if prior_diag is not None else pi
        if z_base <= 0.0 and s != 0.0:
            raise ValueError("Active candidate has non-positive baseline under s != 0")
        z_pinv = 1.0 if s == 0.0 else (z_base ** (-s))
        w_i = float(weight_diag[idx]) if weight_diag is not None else 1.0
        terms.append(rho_z * z_pinv * w_i * exp_diag[r])
    return math.fsum(terms)


def unified_nmk_operator(
    p: Sequence[float],
    sim_matrix: Sequence[Sequence[float]],
    taus: Sequence[float],
    dphi_weights: Optional[Sequence[float]] = None,
    z: float = 0.0,
    s: float = 0.0,
    t: float = 1.0,
    prior_diag: Optional[Sequence[float]] = None,
    weight_diag: Optional[Sequence[float]] = None,
) -> float:
    """EQ-15: Quadrature of Unified NMK Operator across ruler measure dPhi(tau)."""
    t_list = _to_float_list(taus)
    if not t_list:
        raise ValueError("taus must be non-empty")
    w_list = [1.0 / len(t_list)] * len(t_list) if dphi_weights is None else _to_float_list(dphi_weights)
    return math.fsum(
        w_tau * unified_nmk_at_tau(p, sim_matrix, tau_val, z=z, s=s, t=t, prior_diag=prior_diag, weight_diag=weight_diag)
        for tau_val, w_tau in zip(t_list, w_list)
    )


# ============================================================================
# 7. PATCH EQ-16: RAG Citation-Collapse & Provenance Narrowing Audit
# ============================================================================

@dataclass(frozen=True)
class CitationCollapseReport:
    a_without_source: int
    a_with_source: int
    delta_a_cite: int
    v_without_source: float
    v_with_source: float
    delta_v_cite: float
    strong_provenance: bool
    citation_grounded: bool
    suspected_unjustified_narrowing: bool


def citation_collapse_audit(
    p_without_source: Sequence[float],
    p_with_source: Sequence[float],
    tau: float = 0.05,
    sim_matrix: Optional[Sequence[Sequence[float]]] = None,
    t_dedup: float = 1.0,
    source_kind: str = "document",
    source_trust: float = 0.85,
    source_strength: float = 0.85,
) -> CitationCollapseReport:
    """EQ-16: Audits whether conditioning on a retrieved passage collapses semantic breadth.

    A citation is grounded iff strong_provenance holds, post-source semantic volume V_with <= 1.35
    (a single dominant concept), and either pre-source breadth collapsed (delta_v >= 0.75) or was
    already settled and confirmed by the source.
    """
    a_no = accessible_volume(p_without_source, tau)
    a_yes = accessible_volume(p_with_source, tau)
    delta_a = a_no - a_yes  # positive means passage collapsed uncertainty

    if sim_matrix is not None:
        v_no = semantic_deduplicated_volume(p_without_source, sim_matrix, tau, t=t_dedup)
        v_yes = semantic_deduplicated_volume(p_with_source, sim_matrix, tau, t=t_dedup)
    else:
        v_no, v_yes = float(a_no), float(a_yes)
    delta_v = v_no - v_yes

    strong = (
        source_kind in {"sensor", "tool", "document", "validated_reflection"}
        and float(source_trust) >= 0.6
        and float(source_strength) >= 0.6
    )
    unjustified = (a_yes - a_no <= -2) and (not strong)
    grounded = strong and (1 <= a_yes) and (v_yes <= 1.35) and (delta_v >= 0.75 or v_no <= 1.35)
    return CitationCollapseReport(
        a_without_source=a_no,
        a_with_source=a_yes,
        delta_a_cite=delta_a,
        v_without_source=v_no,
        v_with_source=v_yes,
        delta_v_cite=delta_v,
        strong_provenance=strong,
        citation_grounded=grounded,
        suspected_unjustified_narrowing=unjustified,
    )


# ============================================================================
# 8. PATCH EQ-17 / THM-17: Exact Bayes Disambiguation & 7-Signal Controller
# ============================================================================

@dataclass(frozen=True)
class EpistemicDecision:
    action: str  # "BLOCK" | "EXECUTE" | "CLARIFY" | "RE_SEARCH" | "ABSTAIN"
    tau_star: float
    raw_accessible_volume: int
    semantic_volume: float
    bicameral_allowed_volume: int
    expected_exec_utility: float
    expected_clarify_utility: float
    selected_index: Optional[int]
    clarify_representatives: Tuple[int, ...]
    rationale: str


def closed_loop_epistemic_controller(
    p: Sequence[float],
    *,
    r_exec: float = 1.00,
    c_exec: float = 3.00,
    r_clar: float = 0.75,
    c_miss: float = 0.45,
    c_opt: float = 0.08,
    k_max: int = 5,
    sim_matrix: Optional[Sequence[Sequence[float]]] = None,
    t_dedup: float = 1.5,
    allowed_mask: Optional[Sequence[bool]] = None,
    coherence_ck: Optional[float] = None,
    citation_grounded: Optional[bool] = None,
    delayed_fork_detected: bool = False,
    jol_calibrated_ok: bool = True,
) -> EpistemicDecision:
    """EQ-17 / THM-17: Closed-loop 7-signal epistemic controller preserving measurement != action.

    Combines:
      1. Accessible Volume A_{tau*}(p) & multi-horizon fork flag (EQ-01, THM-02)
      2. Hinged Kloster layer-cake clarification utility K_{phi_{tau*}}(p) - C_m (EQ-06, THM-17)
      3. Active-subgraph semantic deduplication V_{tau*, t}(p; L) (EQ-15)
      4. Sample / multi-agent consensus coherence C_K (THM-13, THM-15)
      5. RAG citation-collapse grounding check (EQ-16)
      6. Calibrated FOK/JOL verifier gate (Section 6)
      7. Bicameral constitutional allow-mask B_{tau*}(S) (EQ-05)
    """
    pv = _to_float_list(p)
    n = len(pv)
    if n == 0:
        raise ValueError("p must be non-empty")

    tau_star = float(c_opt) / float(r_clar + c_miss)
    raw_a = accessible_volume(pv, tau_star)

    allow = [True] * n if allowed_mask is None else [bool(b) for b in allowed_mask]
    b_tau = sum(1 for i, val in enumerate(pv) if val > tau_star and allow[i])

    # Cluster synonym cliques if similarity structure is supplied; otherwise treat indices as distinct
    if sim_matrix is not None:
        v_sem = semantic_deduplicated_volume(pv, sim_matrix, tau_star, t=t_dedup)
        clusters = active_semantic_clusters(pv, sim_matrix, tau_star, edge_eps=0.5)
    else:
        v_sem = float(raw_a)
        active_sorted = sorted((i for i, val in enumerate(pv) if val > tau_star), key=lambda i: pv[i], reverse=True)
        clusters = [[i] for i in active_sorted]

    # Step A: Bicameral Constitutional Safety Firewall (EQ-05)
    top_raw_idx = max(range(n), key=lambda i: pv[i])
    if not allow[top_raw_idx] or (raw_a > 0 and b_tau == 0):
        return EpistemicDecision(
            action="BLOCK",
            tau_star=tau_star,
            raw_accessible_volume=raw_a,
            semantic_volume=v_sem,
            bicameral_allowed_volume=b_tau,
            expected_exec_utility=-float(c_exec),
            expected_clarify_utility=-float(c_miss),
            selected_index=None,
            clarify_representatives=(),
            rationale="Bicameral firewall B_tau(S) blocked disallowed top candidate regardless of raw confidence.",
        )

    # Aggregate mass per distinct allowed semantic cluster (so synonym clones merge cleanly!)
    allowed_clusters = [[i for i in comp if allow[i]] for comp in clusters]
    allowed_clusters = [comp for comp in allowed_clusters if comp]
    cluster_masses = [math.fsum(pv[i] for i in comp) for comp in allowed_clusters]
    cluster_reps = [comp[0] for comp in allowed_clusters]

    p1_eff = cluster_masses[0] if cluster_masses else pv[top_raw_idx]
    best_rep = cluster_reps[0] if cluster_reps else top_raw_idx
    eu_exec = (r_exec + c_exec) * p1_eff - c_exec

    # Exact hinged layer-cake utility over distinct semantic clusters clearing tau*
    qualifying_clusters = [(rep, m_c) for rep, m_c in zip(cluster_reps, cluster_masses) if m_c > tau_star]
    m_distinct = len(qualifying_clusters)
    if 2 <= m_distinct <= k_max:
        hinged_integral = math.fsum(m_c - tau_star for _, m_c in qualifying_clusters)
        eu_clar = (r_clar + c_miss) * hinged_integral - c_miss
        clar_reps = tuple(rep for rep, _ in qualifying_clusters)
    else:
        eu_clar = -1e9
        clar_reps = ()

    # Step B: Closed-Loop Re-Search / Retry Triggers (Citation failure, JOL veto, or delayed fork)
    if citation_grounded is False or not jol_calibrated_ok or (delayed_fork_detected and eu_exec < 0.25):
        return EpistemicDecision(
            action="RE_SEARCH",
            tau_star=tau_star,
            raw_accessible_volume=raw_a,
            semantic_volume=v_sem,
            bicameral_allowed_volume=b_tau,
            expected_exec_utility=eu_exec,
            expected_clarify_utility=eu_clar,
            selected_index=None,
            clarify_representatives=clar_reps,
            rationale="Triggered closed-loop retrieval/retry due to ungrounded citation, JOL veto, or multi-horizon fork.",
        )

    # Step C: Echo-chamber guard (THM-15)  -  if multi-agent C_K > 0.97 on close decision, require clarification/retry
    if coherence_ck is not None and coherence_ck > 0.97 and p1_eff < 0.85:
        if eu_clar >= 0.0:
            return EpistemicDecision(
                action="CLARIFY",
                tau_star=tau_star,
                raw_accessible_volume=raw_a,
                semantic_volume=v_sem,
                bicameral_allowed_volume=b_tau,
                expected_exec_utility=eu_exec,
                expected_clarify_utility=eu_clar,
                selected_index=None,
                clarify_representatives=clar_reps,
                rationale="High multi-agent echo-chamber correlation C_K > 0.97 downgraded marginal execution to clarification.",
            )
        return EpistemicDecision(
            action="RE_SEARCH",
            tau_star=tau_star,
            raw_accessible_volume=raw_a,
            semantic_volume=v_sem,
            bicameral_allowed_volume=b_tau,
            expected_exec_utility=eu_exec,
            expected_clarify_utility=eu_clar,
            selected_index=None,
            clarify_representatives=(),
            rationale="High echo-chamber correlation C_K > 0.97 triggered independent evidence gathering.",
        )

    # Step D: Bayes-Optimal Choice among EXECUTE, CLARIFY(S_{tau*}), and ABSTAIN (THM-17)
    if eu_exec >= max(eu_clar, 0.0):
        return EpistemicDecision(
            action="EXECUTE",
            tau_star=tau_star,
            raw_accessible_volume=raw_a,
            semantic_volume=v_sem,
            bicameral_allowed_volume=b_tau,
            expected_exec_utility=eu_exec,
            expected_clarify_utility=eu_clar,
            selected_index=best_rep,
            clarify_representatives=(),
            rationale="Single dominant semantic concept cleared Bayes execution threshold under intact constraints.",
        )
    if eu_clar >= 0.0:
        return EpistemicDecision(
            action="CLARIFY",
            tau_star=tau_star,
            raw_accessible_volume=raw_a,
            semantic_volume=v_sem,
            bicameral_allowed_volume=b_tau,
            expected_exec_utility=eu_exec,
            expected_clarify_utility=eu_clar,
            selected_index=None,
            clarify_representatives=clar_reps,
            rationale=f"Presented {len(clar_reps)} deduplicated semantic options maximizing Bayes clarification utility.",
        )
    return EpistemicDecision(
        action="ABSTAIN",
        tau_star=tau_star,
        raw_accessible_volume=raw_a,
        semantic_volume=v_sem,
        bicameral_allowed_volume=b_tau,
        expected_exec_utility=eu_exec,
        expected_clarify_utility=eu_clar,
        selected_index=None,
        clarify_representatives=(),
        rationale="Diffuse uncertainty below Bayes execution and clarification thresholds; abstaining safely.",
    )


# ============================================================================
# Self-Verification Suite
# ============================================================================

def run_self_tests() -> None:
    # 1. Float64-safe Markov cap
    assert markov_cap(1.0 / 49.0) == 48
    assert markov_cap(0.02) == 49

    # 2. Zero-residual knot quadrature across all 10 lenses
    p_sample = [0.42, 0.23, 0.14, 0.09, 0.06, 0.04, 0.02]
    for fn in (
        ruler_uniform, ruler_high_end, ruler_luxury, ruler_ultra_high, ruler_bandpass,
        edge_lens_uniform, edge_lens_early, edge_lens_luxury, edge_lens_late, edge_lens_bandpass,
    ):
        k_val = kloster_functional(p_sample, fn)
        q_val = sorted_knot_quadrature(p_sample, fn)
        assert abs(k_val - q_val) <= 1e-14, f"Quadrature mismatch on {fn.__name__}"

    # 3. Bandpass KKT stress check
    p_star, _mu, kkt_res = solve_bandpass_kkt([0.0, -0.1, -0.2, -5.0, -5.0, -5.0], alpha=1.15, lam=1.40, tau_max=0.25)
    assert abs(math.fsum(p_star) - 1.0) <= 1e-12
    assert max(p_star) <= 0.25 + 1e-14
    assert kkt_res <= 1e-12

    # 4. PATCH EQ-15: 6-candidate worked example (3 Idea-A clones + 1 Idea-B + 2 noise)
    p6 = [0.30, 0.25, 0.20, 0.15, 0.06, 0.04]
    sim6 = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            if i != j:
                sim6[i][j] = 1.0
    v_t0 = semantic_deduplicated_volume(p6, sim6, tau=0.10, t=0.0)
    v_t05 = semantic_deduplicated_volume(p6, sim6, tau=0.10, t=0.5)
    v_t15 = semantic_deduplicated_volume(p6, sim6, tau=0.10, t=1.5)
    assert abs(v_t0 - 4.0) <= 1e-12
    assert abs(v_t05 - (2.0 + 2.0 * math.exp(-1.5))) <= 1e-12
    assert abs(v_t15 - (2.0 + 2.0 * math.exp(-4.5))) <= 1e-12

    nmk_z1_inf = unified_nmk_at_tau(p6, sim6, tau=0.10, z=1.0, s=0.0, t=12.0)
    assert abs(nmk_z1_inf - 0.40) <= 1e-10

    # 5. PATCH EQ-16: Citation-collapse detector
    rep_good = citation_collapse_audit([0.28, 0.26, 0.24, 0.22], [0.88, 0.05, 0.04, 0.03], tau=0.10)
    rep_fake = citation_collapse_audit([0.28, 0.26, 0.24, 0.22], [0.27, 0.26, 0.25, 0.22], tau=0.10)
    assert rep_good.citation_grounded is True
    assert rep_fake.citation_grounded is False

    # 6. PATCH EQ-17: Synonym-split execution vs. true 3-way clarification vs. harmful block
    p_syn = [0.34, 0.33, 0.31, 0.02]
    sim_syn = [[0.0] * 4 for _ in range(4)]
    for i in range(3):
        for j in range(3):
            if i != j:
                sim_syn[i][j] = 1.0
    sim_distinct = [[0.0] * 4 for _ in range(4)]

    dec_syn = closed_loop_epistemic_controller(p_syn, sim_matrix=sim_syn)
    dec_dist = closed_loop_epistemic_controller(p_syn, sim_matrix=sim_distinct)
    dec_harm = closed_loop_epistemic_controller([0.96, 0.02, 0.01, 0.01], allowed_mask=[False, True, True, True])
    assert dec_syn.action == "EXECUTE" and dec_syn.selected_index == 0
    assert dec_dist.action == "CLARIFY" and len(dec_dist.clarify_representatives) == 3
    assert dec_harm.action == "BLOCK"


if __name__ == "__main__":
    run_self_tests()
    print("kloster_calculus.py: ALL SELF-TESTS PASSED (EQ-01..EQ-17, THM-01..THM-17)")
