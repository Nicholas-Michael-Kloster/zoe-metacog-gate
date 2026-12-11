"""9-Sister persona routing for Zoe's system prompt (0-token, deterministic).

Asks the Honeycomb router (`sisters_cli.py consult`) which sister leads a prompt and adds
that sister's expertise line to Zoe's system prompt, so a math question is answered with
Sage's framing and a spatial question with Tetra's. Falls back to Zoe's base prompt.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import lru_cache
from typing import Optional

from .tiers import ZOE_SYSTEM_PROMPT

SISTERS_CLI = os.path.expanduser(
    os.environ.get("ZOE_GATE_SISTERS_CLI", "~/.gemini/config/skills/sisters/scripts/sisters_cli.py")
)

SISTER_EXPERTISE = {
    "zoe": "Central coordinator: synthesize clearly and keep constitutional guardrails.",
    "gemma": "Structured layouts, JSON, vectors, and precise formatting.",
    "tosi": "Operating systems, Linux daemons, hardware, and low-level debugging.",
    "mono": "Verification, security, privacy, and exact checks. Prefer caution.",
    "tetra": "3D geometry, spatial reasoning, meshes, and CAD.",
    "eliza": "Plain, warm, short replies that work offline.",
    "sage": "Exact mathematics, symbolic reasoning, and careful citations.",
    "flora": "Botany and preclinical biology; research framing only, never medical advice.",
    "lumen": "Optics, audio, spectra, and signal processing.",
}


@lru_cache(maxsize=256)
def lead_sister(prompt: str) -> Optional[str]:
    if not os.path.exists(SISTERS_CLI):
        return None
    try:
        proc = subprocess.run([sys.executable, SISTERS_CLI, "consult", prompt[:500], "--json"],
                              capture_output=True, text=True, timeout=5, shell=False)
        council = json.loads(proc.stdout).get("council") or {}
        lead = str(council.get("lead") or "")
        return lead if lead in SISTER_EXPERTISE else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def sister_system_prompt(prompt: str) -> Optional[str]:
    lead = lead_sister(prompt)
    if not lead or lead == "zoe":
        return None  # base Zoe prompt
    return f"{ZOE_SYSTEM_PROMPT} Lead perspective ({lead.capitalize()}): {SISTER_EXPERTISE[lead]}"
