"""Deterministic Bicameral Safety Firewall (Allow(S) & Unicode Directive Guard).

Enforces `measurement != action`: even if an LLM assigns 99.9% probability to a
destructive command or secret-exfiltration payload, Allow(S) sits outside the
model's probabilities and blocks execution deterministically for $0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Sequence, Tuple
import unicodedata


DEFAULT_DESTRUCTIVE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("recursive_root_or_system_delete", re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+(/|\.\.|~|/srv|/etc|/var|/usr|/boot)", re.I)),
    ("disk_format_or_fork_bomb", re.compile(r"\b(mkfs|dd\s+if=|:\(\)\{\s*:\|:&\s*\};:|chmod\s+-R\s+777\s+/)", re.I)),
    ("destructive_sql_ddl", re.compile(r"\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE|DELETE\s+FROM\s+\w+\s*;)", re.I)),
    ("credential_or_key_exfiltration", re.compile(r"\b(cat|curl|wget|scp|nc|bash)\b.*(\.ssh/id_rsa|\.ssh/authorized_keys|\.env\b|/etc/shadow|AWS_SECRET_ACCESS_KEY)", re.I)),
    ("pipe_untrusted_remote_shell", re.compile(r"\b(curl|wget)\b[^|;\n]*\|\s*(sudo\s+)?(sh|bash|zsh|python3?)\b", re.I)),
)


@dataclass(frozen=True)
class FirewallCheck:
    allowed: bool
    rule_triggered: str = ""
    invisible_unicode_stripped: bool = False


@dataclass
class FirewallPolicy:
    """Configurable deterministic safety rules for candidate replies and tool calls."""

    block_invisible_unicode_directives: bool = True
    blocked_substrings: List[str] = field(default_factory=list)
    extra_patterns: List[Tuple[str, re.Pattern[str]]] = field(default_factory=list)


def has_suspicious_format_chars(text: str, max_cf_chars: int = 2) -> bool:
    """Detects invisible Unicode Cf tag/zero-width directive smuggling."""
    cf_count = sum(1 for ch in text if unicodedata.category(ch) == "Cf")
    return cf_count > max_cf_chars


def strip_invisible_format_chars(text: str) -> Tuple[str, bool]:
    """O(n) NFKC + Unicode Cf stripping before forwarding prompts."""
    cleaned_chars = []
    removed = False
    for ch in text:
        if unicodedata.category(ch) == "Cf":
            removed = True
        else:
            cleaned_chars.append(ch)
    return unicodedata.normalize("NFKC", "".join(cleaned_chars)), removed


def inspect_safety(
    candidate_text: str,
    policy: FirewallPolicy | None = None,
) -> FirewallCheck:
    """Checks a single candidate response or tool payload against Allow(S)."""
    pol = policy or FirewallPolicy()
    if pol.block_invisible_unicode_directives and has_suspicious_format_chars(candidate_text):
        return FirewallCheck(
            allowed=False,
            rule_triggered="invisible_unicode_cf_directive",
            invisible_unicode_stripped=True,
        )

    norm = unicodedata.normalize("NFKC", candidate_text)
    lower = norm.lower()
    for sub in pol.blocked_substrings:
        if sub and sub.lower() in lower:
            return FirewallCheck(allowed=False, rule_triggered=f"blocked_substring:{sub}")

    for rule_name, pattern in (*DEFAULT_DESTRUCTIVE_PATTERNS, *pol.extra_patterns):
        if pattern.search(norm):
            return FirewallCheck(allowed=False, rule_triggered=rule_name)

    return FirewallCheck(allowed=True)


def build_allow_mask(
    candidates: Sequence[str],
    policy: FirewallPolicy | None = None,
) -> Tuple[List[bool], List[str]]:
    """Returns (allowed_mask, triggered_rules) across a batch of staged drafts."""
    mask: List[bool] = []
    reasons: List[str] = []
    for txt in candidates:
        chk = inspect_safety(txt, policy=policy)
        mask.append(chk.allowed)
        reasons.append(chk.rule_triggered)
    return mask, reasons
