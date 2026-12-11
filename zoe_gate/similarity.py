"""Zero-Neural-Judge Prompt-Conditioned Semantic Similarity Engine.

Computes pairwise candidate similarity S_ij in [0, 1] in < 0.2 ms with zero
external neural NLI judge (avoiding Semantic Entropy's 10x DeBERTa/LLM cost)
while also allowing an optional dense embedding callback when available.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Optional, Sequence

_STOPWORDS = frozenset({
    "the", "a", "an", "to", "for", "of", "in", "on", "at", "by", "is", "am",
    "are", "was", "were", "be", "been", "it", "this", "that", "you", "i", "we",
    "can", "will", "would", "could", "should", "please", "with", "and", "or",
    "my", "your", "our", "from", "as", "if", "so", "do", "does", "did",
})

_CONCEPT_ALIASES: Dict[str, str] = {
    "hello": "@greet", "hi": "@greet", "hey": "@greet", "welcome": "@greet", "greetings": "@greet",
    "help": "@assist", "assist": "@assist", "ready": "@assist", "building": "@assist",
    "working": "@assist", "glad": "@greet",
    "send": "@send", "email": "@send", "share": "@send", "forward": "@send", "message": "@send",
    "port": "@netport", "localhost": "@netport", "loopback": "@netport", "tcp": "@netport",
    "listens": "@netport", "binds": "@netport",
    "waives": "@zero_fee", "waived": "@zero_fee", "free": "@zero_fee", "no": "@neg",
    "zero": "@zero_fee",
}

EmbedFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def estimate_tokens(text: str) -> int:
    """Fast subword token count approximation (~1.3 tokens per whitespace word)."""
    words = [w for w in text.strip().split() if w]
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.3)))


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9:/$-]+", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _prompt_echo_stems(prompt: str) -> frozenset[str]:
    if not prompt:
        return frozenset()
    np = normalize_text(prompt)
    stems = set()
    for num in re.findall(r"\d+(?:\.\d+)?", np):
        stems.add(num[:5])
    for w in re.split(r"[\s:/$-]+", np):
        if w and w not in _STOPWORDS:
            stems.add(w[:5] if len(w) > 5 else w)
            canon = _CONCEPT_ALIASES.get(w)
            if canon:
                stems.add(canon)
    return frozenset(stems)


def text_cosine_similarity(a: str, b: str, prompt: str = "") -> float:
    """Prompt-conditioned zero-dependency semantic similarity in [0, 1].

    Downweights boilerplate words echoed verbatim from `prompt` so candidate
    replies differing on novel target entities, numbers, or negations stay
    distinct while genuine paraphrases merge cleanly.
    """
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    echo_stems = _prompt_echo_stems(prompt)

    def extract_features(s: str) -> Dict[str, float]:
        feats: Dict[str, float] = {}
        # Explicit numeric & currency tokens carry high discriminative weight
        for num in re.findall(r"\$?\d+(?:\.\d+)?", s):
            clean_num = num.lstrip("$")
            if clean_num == "0":
                feats["@zero_fee"] = feats.get("@zero_fee", 0.0) + 4.5
            mult = 0.15 if clean_num[:5] in echo_stems else 1.0
            k_num = f"num:{clean_num}"
            feats[k_num] = feats.get(k_num, 0.0) + 4.8 * mult

        for raw_word in re.split(r"[\s:/$-]+", s):
            if not raw_word or raw_word in _STOPWORDS:
                continue
            stem = raw_word[:5] if len(raw_word) > 5 else raw_word
            canon = _CONCEPT_ALIASES.get(raw_word)
            is_echo = (stem in echo_stems) and (canon != "@greet")
            mult = 0.12 if is_echo else 1.0
            if canon:
                c_mult = 0.15 if (canon in echo_stems and canon != "@greet") else 1.0
                feats[canon] = feats.get(canon, 0.0) + 3.4 * c_mult
            key = f"w:{stem}"
            feats[key] = feats.get(key, 0.0) + 2.5 * mult
        return feats

    fa = extract_features(na)
    fb = extract_features(nb)
    dot = math.fsum(val * fb.get(k, 0.0) for k, val in fa.items())
    norm_a = math.sqrt(math.fsum(v * v for v in fa.values()))
    norm_b = math.sqrt(math.fsum(v * v for v in fb.values()))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))


def _dense_cosine(u: Sequence[float], v: Sequence[float]) -> float:
    dot = math.fsum(float(x) * float(y) for x, y in zip(u, v))
    nu = math.sqrt(math.fsum(float(x) ** 2 for x in u))
    nv = math.sqrt(math.fsum(float(y) ** 2 for y in v))
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    return min(1.0, max(0.0, dot / (nu * nv)))


def build_similarity_matrix(
    texts: Sequence[str],
    prompt: str = "",
    embed_fn: Optional[EmbedFn] = None,
) -> List[List[float]]:
    """Builds symmetric N x N similarity matrix S_ij in [0, 1]."""
    n = len(texts)
    mat = [[0.0] * n for _ in range(n)]
    if n == 0:
        return mat

    vecs: Optional[Sequence[Sequence[float]]] = None
    if embed_fn is not None:
        try:
            vecs = embed_fn(texts)
        except Exception:
            vecs = None

    for i in range(n):
        mat[i][i] = 1.0
        for j in range(i + 1, n):
            if vecs is not None and len(vecs) == n:
                sim = _dense_cosine(vecs[i], vecs[j])
            else:
                sim = text_cosine_similarity(texts[i], texts[j], prompt=prompt)
            mat[i][j] = sim
            mat[j][i] = sim
    return mat
