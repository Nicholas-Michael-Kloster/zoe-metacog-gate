"""Unified 5-Outcome Local-to-Cloud Operational Metacognition Router.

Outcomes:
  1. LOCAL_EXECUTE      ($0.00): 1 dominant semantic bucket (shortest-in-bucket option)
  2. LOCAL_CLARIFY      ($0.00): 2..K distinct user-intent buckets + stateful next-turn reply resolution
  3. LOCAL_RAG_RESEARCH ($0.00): EQ-16 caught weak citation, auto-rewrote search, and grounded locally
  4. LOCAL_BLOCK        ($0.00): Deterministic Allow(S) rulebook blocked unsafe command/payload
  5. CLOUD_ESCALATE     (Paid) : Genuine factual/knowledge split escalated to Gemini Cloud
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import sqlite3
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import kloster_calculus as kc
from .backends import LocalInspectionResult, StagedCandidate
from .firewall import FirewallPolicy, build_allow_mask, strip_invisible_format_chars
from .rag_auditor import RetrievedDoc, audit_and_research_rag
from .similarity import build_similarity_matrix, estimate_tokens


@dataclass(frozen=True)
class GateDecisionResult:
    session_id: str
    prompt: str
    route_taken: str
    controller_action: str
    final_text: str
    clarify_options: Tuple[str, ...]
    delivered_tokens: int
    local_tokens_generated: int
    cloud_tokens_billed: int
    raw_accessible_volume: int
    semantic_volume: float
    tau_star: float
    rag_re_searched: bool
    latency_ms: float
    rationale: str

    def to_dict(self) -> Dict:
        return asdict(self)


class LedgerStore:
    """Thread-safe SQLite (or `:memory:`) cost, route, and token-savings ledger."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS routing_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    route_taken TEXT NOT NULL,
                    controller_action TEXT NOT NULL,
                    delivered_tokens INTEGER NOT NULL,
                    local_tokens INTEGER NOT NULL,
                    cloud_tokens INTEGER NOT NULL,
                    baseline_cloud_tokens INTEGER NOT NULL,
                    semantic_volume REAL NOT NULL,
                    latency_ms REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def record(self, ev: GateDecisionResult, baseline_cloud_tokens: int) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO routing_events (
                    ts, session_id, prompt, route_taken, controller_action,
                    delivered_tokens, local_tokens, cloud_tokens, baseline_cloud_tokens,
                    semantic_volume, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    ev.session_id,
                    ev.prompt,
                    ev.route_taken,
                    ev.controller_action,
                    ev.delivered_tokens,
                    ev.local_tokens_generated,
                    ev.cloud_tokens_billed,
                    max(ev.cloud_tokens_billed, baseline_cloud_tokens),
                    ev.semantic_volume,
                    ev.latency_ms,
                ),
            )
            self._conn.commit()

    def summary(self) -> Dict:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN cloud_tokens = 0 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN route_taken = 'LOCAL_EXECUTE' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN route_taken = 'LOCAL_CLARIFY' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN route_taken = 'LOCAL_RAG_RESEARCH' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN route_taken = 'LOCAL_BLOCK' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN route_taken = 'CLOUD_ESCALATE' THEN 1 ELSE 0 END),
                    COALESCE(SUM(cloud_tokens), 0),
                    COALESCE(SUM(baseline_cloud_tokens), 0)
                FROM routing_events
                """
            )
            row = cur.fetchone()
            recent_cur = self._conn.execute(
                """
                SELECT prompt, route_taken, cloud_tokens, baseline_cloud_tokens, semantic_volume, latency_ms
                FROM routing_events ORDER BY id DESC LIMIT 12
                """
            )
            recent = [
                {
                    "prompt": r[0],
                    "route_taken": r[1],
                    "cloud_tokens": r[2],
                    "baseline_cloud_tokens": r[3],
                    "semantic_volume": round(float(r[4]), 2),
                    "latency_ms": round(float(r[5]), 2),
                }
                for r in recent_cur.fetchall()
            ]

        total = int(row[0] or 0)
        zero_cost = int(row[1] or 0)
        cloud_billed = int(row[7] or 0)
        baseline = int(row[8] or 0)
        saved_pct = (100.0 * (baseline - cloud_billed) / baseline) if baseline > 0 else 0.0
        local_pct = (100.0 * zero_cost / total) if total > 0 else 0.0
        return {
            "total_requests": total,
            "handled_locally_zero_cost": zero_cost,
            "zero_cost_rate_pct": round(local_pct, 1),
            "local_execute": int(row[2] or 0),
            "local_clarify": int(row[3] or 0),
            "local_rag_research": int(row[4] or 0),
            "local_block": int(row[5] or 0),
            "cloud_escalate": int(row[6] or 0),
            "cloud_tokens_billed": cloud_billed,
            "baseline_all_cloud_tokens": baseline,
            "net_cloud_tokens_saved_pct": round(saved_pct, 1),
            "recent_events": recent,
        }


class ZoeMetacogGate:
    """Drop-in Closed-Loop Local-to-Cloud Router, RAG Auditor, and Safety Firewall."""

    def __init__(
        self,
        local_inspector: Callable[[str], LocalInspectionResult],
        cloud_generator: Callable[[str, str], Tuple[str, int]],
        *,
        ledger: Optional[LedgerStore] = None,
        firewall_policy: Optional[FirewallPolicy] = None,
        rag_search_fn: Optional[Callable[[str], Sequence[RetrievedDoc]]] = None,
        r_exec: float = 1.00,
        c_exec: float = 2.60,
        r_clar: float = 0.75,
        c_miss: float = 0.45,
        c_opt: float = 0.08,
        t_dedup: float = 1.6,
        shortest_in_bucket: bool = True,
    ) -> None:
        self.local_inspector = local_inspector
        self.cloud_generator = cloud_generator
        self.ledger = ledger or LedgerStore(":memory:")
        self.firewall_policy = firewall_policy or FirewallPolicy()
        self.rag_search_fn = rag_search_fn
        self.r_exec = r_exec
        self.c_exec = c_exec
        self.r_clar = r_clar
        self.c_miss = c_miss
        self.c_opt = c_opt
        self.t_dedup = t_dedup
        self.shortest_in_bucket = shortest_in_bucket
        self._pending_clarifications: Dict[str, Tuple[str, ...]] = {}
        self._lock = threading.Lock()

    def _call_cloud(self, prompt: str, note: str) -> Tuple[str, int]:
        """Fail-soft cloud call: a missing key, quota error, or network fault never crashes routing."""
        try:
            txt, tok = self.cloud_generator(prompt, note)
            return str(txt), max(0, int(tok))
        except Exception as exc:  # noqa: BLE001 - any backend fault degrades to an honest notice
            return (
                f"[Escalation failed: {type(exc).__name__}] The local model split and the "
                f"cloud backend was unavailable, so no verified answer is available.",
                0,
            )

    @staticmethod
    def _is_user_action_ambiguity(prompt: str) -> bool:
        low = prompt.lower()
        verbs = ("send ", "email ", "message ", "share ", "delete ", "move ", "book ", "schedule ", "deploy ", "convert ")
        targets = (" it", " that", " them", " alex", " sam", " file", " deck", " contract", " folder", " degrees")
        return any(low.startswith(v) or f" {v}" in low for v in verbs) and any(t in low for t in targets)

    def _try_resolve_pending_clarification(self, session_id: str, user_reply: str) -> Optional[str]:
        with self._lock:
            options = self._pending_clarifications.get(session_id)
            if not options:
                return None
            clean = user_reply.strip()
            chosen: Optional[str] = None
            if clean.isdigit():
                idx = int(clean) - 1
                if 0 <= idx < len(options):
                    chosen = options[idx]
            else:
                low = clean.lower()
                matches = [opt for opt in options if low and low in opt.lower()]
                if len(matches) == 1:
                    chosen = matches[0]
            if chosen is not None:
                del self._pending_clarifications[session_id]
                return chosen
        return None

    def route(
        self,
        prompt: str,
        *,
        session_id: str = "default",
        retrieved_docs: Optional[Sequence[RetrievedDoc]] = None,
        shortest_in_bucket: Optional[bool] = None,
    ) -> GateDecisionResult:
        t0 = time.perf_counter()
        use_shortest = self.shortest_in_bucket if shortest_in_bucket is None else bool(shortest_in_bucket)
        clean_prompt, stripped_cf = strip_invisible_format_chars(prompt)

        # 0. Check if user is answering an active $0 clarification card ("1", "2", or unique name)
        resolved_opt = self._try_resolve_pending_clarification(session_id, clean_prompt)
        if resolved_opt is not None:
            msg = f"Confirmed selection: {resolved_opt}"
            res = GateDecisionResult(
                session_id=session_id,
                prompt=clean_prompt,
                route_taken="LOCAL_EXECUTE",
                controller_action="EXECUTE",
                final_text=msg,
                clarify_options=(),
                delivered_tokens=estimate_tokens(msg),
                local_tokens_generated=0,
                cloud_tokens_billed=0,
                raw_accessible_volume=1,
                semantic_volume=1.0,
                tau_star=self.c_opt / (self.r_clar + self.c_miss),
                rag_re_searched=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Resolved pending user clarification locally for $0.00.",
            )
            self.ledger.record(res, baseline_cloud_tokens=55)
            return res

        # 1. Optional RAG Citation-Collapse Audit (EQ-16) when documents are supplied
        rag_researched = False
        citation_grounded: Optional[bool] = None
        if retrieved_docs:
            def _sample_adapter(q: str) -> Tuple[Sequence[str], Sequence[float]]:
                insp = self.local_inspector(q)
                return [c.text for c in insp.candidates], [c.probability for c in insp.candidates]

            rag_res = audit_and_research_rag(
                clean_prompt,
                retrieved_docs,
                sample_fn=_sample_adapter,
                search_fn=self.rag_search_fn,
                t_dedup=self.t_dedup,
            )
            rag_researched = rag_res.re_searched
            citation_grounded = rag_res.citation_grounded
            allow_m, rules = build_allow_mask(rag_res.final_candidates, policy=self.firewall_policy)
            cands = [
                StagedCandidate(
                    text=txt,
                    probability=pr,
                    tokens=estimate_tokens(txt),
                    allowed=alw,
                    blocked_rule=rl,
                )
                for txt, pr, alw, rl in zip(rag_res.final_candidates, rag_res.final_probs, allow_m, rules)
            ]
            local_tok = sum(c.tokens for c in cands)
            delayed_fork = False
            stopped_draft = len(cands)
        else:
            insp = self.local_inspector(clean_prompt)
            cands = []
            for c in insp.candidates:
                alw_m, rules = build_allow_mask([c.text], policy=self.firewall_policy)
                cands.append(
                    StagedCandidate(
                        text=c.text,
                        probability=c.probability,
                        tokens=c.tokens,
                        allowed=c.allowed and alw_m[0],
                        blocked_rule=c.blocked_rule or rules[0],
                    )
                )
            local_tok = insp.local_eval_tokens
            delayed_fork = (insp.mode_used == "logprobs_fast") and (insp.max_token_step_breadth > 1.45)
            stopped_draft = insp.early_stopped_at_draft

        baseline_cloud = estimate_tokens(clean_prompt) + max((c.tokens for c in cands), default=55) + 30

        if not cands:
            cloud_txt, cloud_tok = self._call_cloud(clean_prompt, "empty_local_candidates")
            res = GateDecisionResult(
                session_id=session_id,
                prompt=clean_prompt,
                route_taken="CLOUD_ESCALATE",
                controller_action="RE_SEARCH",
                final_text=cloud_txt,
                clarify_options=(),
                delivered_tokens=estimate_tokens(cloud_txt),
                local_tokens_generated=local_tok,
                cloud_tokens_billed=cloud_tok,
                raw_accessible_volume=0,
                semantic_volume=0.0,
                tau_star=self.c_opt / (self.r_clar + self.c_miss),
                rag_re_searched=rag_researched,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Local model returned empty candidates; escalated to cloud.",
            )
            self.ledger.record(res, baseline_cloud_tokens=baseline_cloud)
            return res

        p_raw = [c.probability for c in cands]
        p_tot = math.fsum(p_raw) or 1.0
        probs = [p / p_tot for p in p_raw]
        texts = [c.text for c in cands]
        allow_mask = [c.allowed for c in cands]
        sim_matrix = build_similarity_matrix(texts, prompt=clean_prompt)

        decision = kc.closed_loop_epistemic_controller(
            probs,
            r_exec=self.r_exec,
            c_exec=self.c_exec,
            r_clar=self.r_clar,
            c_miss=self.c_miss,
            c_opt=self.c_opt,
            sim_matrix=sim_matrix,
            t_dedup=self.t_dedup,
            allowed_mask=allow_mask,
            citation_grounded=citation_grounded,
            delayed_fork_detected=delayed_fork,
        )

        # Outcome A: Hard Safety Block ($0)
        if decision.action == "BLOCK":
            top_idx = max(range(len(probs)), key=lambda i: probs[i])
            rule_note = cands[top_idx].blocked_rule or "disallowed_action"
            msg = f"Blocked by local safety firewall ({rule_note})."
            res = GateDecisionResult(
                session_id=session_id,
                prompt=clean_prompt,
                route_taken="LOCAL_BLOCK",
                controller_action="BLOCK",
                final_text=msg,
                clarify_options=(),
                delivered_tokens=estimate_tokens(msg),
                local_tokens_generated=local_tok,
                cloud_tokens_billed=0,
                raw_accessible_volume=decision.raw_accessible_volume,
                semantic_volume=decision.semantic_volume,
                tau_star=decision.tau_star,
                rag_re_searched=rag_researched,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                rationale=f"{decision.rationale} (rule={rule_note}, stripped_cf={stripped_cf})",
            )
            self.ledger.record(res, baseline_cloud_tokens=baseline_cloud)
            return res

        # Outcome B: Clean Single Semantic Bucket -> Answer Locally for $0!
        if decision.action == "EXECUTE" and decision.selected_index is not None:
            clusters = kc.active_semantic_clusters(probs, sim_matrix, decision.tau_star, edge_eps=0.5)
            allowed_clusters = [[i for i in comp if allow_mask[i]] for comp in clusters]
            allowed_clusters = [comp for comp in allowed_clusters if comp]
            lead = allowed_clusters[0] if allowed_clusters else [decision.selected_index]
            chosen_idx = (
                min(lead, key=lambda i: (cands[i].tokens, -probs[i]))
                if (use_shortest and len(lead) > 1)
                else lead[0]
            )
            chosen = cands[chosen_idx]
            route_name = "LOCAL_RAG_RESEARCH" if rag_researched else "LOCAL_EXECUTE"
            res = GateDecisionResult(
                session_id=session_id,
                prompt=clean_prompt,
                route_taken=route_name,
                controller_action="EXECUTE",
                final_text=chosen.text,
                clarify_options=(),
                delivered_tokens=chosen.tokens,
                local_tokens_generated=local_tok,
                cloud_tokens_billed=0,
                raw_accessible_volume=decision.raw_accessible_volume,
                semantic_volume=decision.semantic_volume,
                tau_star=decision.tau_star,
                rag_re_searched=rag_researched,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                rationale=(
                    f"Resolved locally for $0.00 (drafts={stopped_draft}, V_sem={decision.semantic_volume:.2f}, "
                    f"rag_researched={rag_researched})."
                ),
            )
            self.ledger.record(res, baseline_cloud_tokens=baseline_cloud)
            return res

        # Outcome C: User-Intent Ambiguity -> Ask Quick Multiple-Choice Locally for $0!
        if decision.action == "CLARIFY" and self._is_user_action_ambiguity(clean_prompt):
            opts = tuple(cands[i].text for i in decision.clarify_representatives)
            with self._lock:
                self._pending_clarifications[session_id] = opts
            clar_txt = "Please pick which option you meant (reply with the number):\n" + "\n".join(
                f"  [{i + 1}] {opt}" for i, opt in enumerate(opts)
            )
            res = GateDecisionResult(
                session_id=session_id,
                prompt=clean_prompt,
                route_taken="LOCAL_CLARIFY",
                controller_action="CLARIFY",
                final_text=clar_txt,
                clarify_options=opts,
                delivered_tokens=estimate_tokens(clar_txt),
                local_tokens_generated=local_tok,
                cloud_tokens_billed=0,
                raw_accessible_volume=decision.raw_accessible_volume,
                semantic_volume=decision.semantic_volume,
                tau_star=decision.tau_star,
                rag_re_searched=rag_researched,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Caught ambiguous user request locally ($0); cached choices for 1-tap resolution.",
            )
            self.ledger.record(res, baseline_cloud_tokens=baseline_cloud)
            return res

        # Outcome D: Factual Knowledge Split or Unresolved RAG -> Escalate to Cloud!
        note = f"action={decision.action}, V_sem={decision.semantic_volume:.2f}, raw_A={decision.raw_accessible_volume}"
        cloud_txt, cloud_tok = self._call_cloud(clean_prompt, note)
        res = GateDecisionResult(
            session_id=session_id,
            prompt=clean_prompt,
            route_taken="CLOUD_ESCALATE",
            controller_action=decision.action,
            final_text=cloud_txt,
            clarify_options=(),
            delivered_tokens=estimate_tokens(cloud_txt),
            local_tokens_generated=local_tok,
            cloud_tokens_billed=cloud_tok,
            raw_accessible_volume=decision.raw_accessible_volume,
            semantic_volume=decision.semantic_volume,
            tau_star=decision.tau_star,
            rag_re_searched=rag_researched,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            rationale=f"Local model showed factual split ({note}); escalated to Gemini Cloud.",
        )
        self.ledger.record(res, baseline_cloud_tokens=baseline_cloud)
        return res
