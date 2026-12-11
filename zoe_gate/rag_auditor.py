"""Closed-Loop RAG Citation-Collapse Auditor (EQ-16).

Verifies whether conditioning on retrieved passages genuinely collapses the
local model's semantic breadth (Delta V_{tau,t}^{cite}). When an initial search
hit is decorative or irrelevant, automatically rewrites the query using the
competing candidate terms and triggers a second retrieval pass before answering.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, List, Optional, Sequence, Tuple

from . import kloster_calculus as kc
from .similarity import build_similarity_matrix, normalize_text


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    title: str
    text: str
    trust: float = 0.85
    strength: float = 0.85
    kind: str = "document"


@dataclass(frozen=True)
class RagAuditResult:
    citation_grounded: bool
    re_searched: bool
    rewritten_query: str
    report: kc.CitationCollapseReport
    winning_docs: Tuple[RetrievedDoc, ...]
    final_candidates: Tuple[str, ...]
    final_probs: Tuple[float, ...]


def format_rag_prompt(prompt: str, docs: Sequence[RetrievedDoc]) -> str:
    if not docs:
        return prompt
    blocks = "\n\n".join(
        f"[Source {idx + 1}: {d.title}]\n{d.text}" for idx, d in enumerate(docs)
    )
    return (
        f"Use the verified sources below to answer the question concisely.\n\n"
        f"{blocks}\n\nQuestion: {prompt}"
    )


def synthesize_followup_query(prompt: str, competing_candidates: Sequence[str]) -> str:
    """Extracts high-signal distinguishing numbers/terms from competing drafts to sharpen re-search."""
    prompt_words = set(normalize_text(prompt).split())
    salient: List[str] = []
    seen = set()
    for cand in competing_candidates[:3]:
        for tok in re.findall(r"\$?\d+(?:\.\d+)?|[a-zA-Z]{4,}", cand):
            low = tok.lower().lstrip("$")
            if low not in prompt_words and low not in seen and low not in {"source", "according", "under", "standard"}:
                seen.add(low)
                salient.append(tok)
            if len(salient) >= 4:
                break
        if len(salient) >= 4:
            break
    suffix = " ".join(salient)
    return f"{prompt} {suffix}".strip() if suffix else prompt


def audit_and_research_rag(
    prompt: str,
    initial_docs: Sequence[RetrievedDoc],
    sample_fn: Callable[[str], Tuple[Sequence[str], Sequence[float]]],
    search_fn: Optional[Callable[[str], Sequence[RetrievedDoc]]] = None,
    *,
    tau: float = 0.07,
    t_dedup: float = 1.6,
) -> RagAuditResult:
    """Audits RAG grounding via EQ-16 and runs 1 closed-loop re-search pass if ungrounded."""
    no_src_texts, no_src_probs = sample_fn(prompt)
    with_src_texts, with_src_probs = sample_fn(format_rag_prompt(prompt, initial_docs))

    # Build joint candidate pool so pre-source and post-source distributions live on a common simplex
    pool: List[str] = []
    idx_map = {}
    for txt in (*no_src_texts, *with_src_texts):
        if txt not in idx_map:
            idx_map[txt] = len(pool)
            pool.append(txt)

    p_no = [0.0] * len(pool)
    for txt, pr in zip(no_src_texts, no_src_probs):
        p_no[idx_map[txt]] += float(pr)
    p_yes = [0.0] * len(pool)
    for txt, pr in zip(with_src_texts, with_src_probs):
        p_yes[idx_map[txt]] += float(pr)

    sim_joint = build_similarity_matrix(pool, prompt=prompt)
    min_trust = min((d.trust for d in initial_docs), default=0.0)
    min_strength = min((d.strength for d in initial_docs), default=0.0)
    src_kind = initial_docs[0].kind if initial_docs else "unverified"

    report = kc.citation_collapse_audit(
        p_no,
        p_yes,
        tau=tau,
        sim_matrix=sim_joint,
        t_dedup=t_dedup,
        source_kind=src_kind,
        source_trust=min_trust,
        source_strength=min_strength,
    )

    if report.citation_grounded or search_fn is None:
        return RagAuditResult(
            citation_grounded=report.citation_grounded,
            re_searched=False,
            rewritten_query="",
            report=report,
            winning_docs=tuple(initial_docs),
            final_candidates=tuple(with_src_texts),
            final_probs=tuple(float(x) for x in with_src_probs),
        )

    # Closed-Loop Re-Search: initial retrieved docs failed to collapse uncertainty!
    rewritten = synthesize_followup_query(prompt, with_src_texts)
    better_docs = list(search_fn(rewritten))
    if not better_docs:
        return RagAuditResult(
            citation_grounded=False,
            re_searched=True,
            rewritten_query=rewritten,
            report=report,
            winning_docs=tuple(initial_docs),
            final_candidates=tuple(with_src_texts),
            final_probs=tuple(float(x) for x in with_src_probs),
        )

    retry_texts, retry_probs = sample_fn(format_rag_prompt(prompt, better_docs))
    pool2: List[str] = []
    idx_map2 = {}
    for txt in (*no_src_texts, *retry_texts):
        if txt not in idx_map2:
            idx_map2[txt] = len(pool2)
            pool2.append(txt)

    p_no2 = [0.0] * len(pool2)
    for txt, pr in zip(no_src_texts, no_src_probs):
        p_no2[idx_map2[txt]] += float(pr)
    p_yes2 = [0.0] * len(pool2)
    for txt, pr in zip(retry_texts, retry_probs):
        p_yes2[idx_map2[txt]] += float(pr)

    sim_joint2 = build_similarity_matrix(pool2, prompt=prompt)
    report2 = kc.citation_collapse_audit(
        p_no2,
        p_yes2,
        tau=tau,
        sim_matrix=sim_joint2,
        t_dedup=t_dedup,
        source_kind=better_docs[0].kind,
        source_trust=min(d.trust for d in better_docs),
        source_strength=min(d.strength for d in better_docs),
    )

    return RagAuditResult(
        citation_grounded=report2.citation_grounded,
        re_searched=True,
        rewritten_query=rewritten,
        report=report2,
        winning_docs=tuple(better_docs),
        final_candidates=tuple(retry_texts),
        final_probs=tuple(float(x) for x in retry_probs),
    )
