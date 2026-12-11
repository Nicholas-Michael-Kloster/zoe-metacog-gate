"""Zoe Metacognition Gate  -  $0-First Local-to-Cloud AI Router & Operational Firewall."""

from . import kloster_calculus
from .backends import (
    GeminiCloudBackend,
    LocalInspectionResult,
    OllamaBackend,
    OpenAICompatCloudBackend,
    OpenAICompatLocalBackend,
    StagedCandidate,
)
from .firewall import FirewallCheck, FirewallPolicy, inspect_safety
from .rag_auditor import RagAuditResult, RetrievedDoc, audit_and_research_rag
from .router import GateDecisionResult, LedgerStore, ZoeMetacogGate

__version__ = "1.0.0"

__all__ = [
    "FirewallCheck",
    "FirewallPolicy",
    "GateDecisionResult",
    "GeminiCloudBackend",
    "LedgerStore",
    "LocalInspectionResult",
    "OllamaBackend",
    "OpenAICompatCloudBackend",
    "OpenAICompatLocalBackend",
    "RagAuditResult",
    "RetrievedDoc",
    "StagedCandidate",
    "ZoeMetacogGate",
    "audit_and_research_rag",
    "inspect_safety",
    "kloster_calculus",
]
