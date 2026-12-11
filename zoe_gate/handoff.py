"""Human-in-the-loop Gemini handoff and Zoe's verified answer memory.

When every local tier fails to settle and no subscription model is available, the gate does
not guess. HandoffTier writes a ready-to-paste escalation packet (question, local candidate
answers, why they split) and copies it to the clipboard. The user pastes it into the Gemini
app themselves (no automation of consumer web apps), then records the answer:

    zoe-gate handoff answer <id> "the answer"

AnswerMemory stores human-verified answers (append-only JSONL, SHA-256 per entry). The gate
checks memory before any model runs, so a question escalated once costs $0 afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .similarity import normalize_text, text_cosine_similarity

BASE_DIR = Path(os.environ.get("ZOE_GATE_HOME", Path.home() / ".zoe" / "metacog-gate"))
HANDOFF_DIR = BASE_DIR / "handoff"
MEMORY_PATH = BASE_DIR / "answers.jsonl"
GEMINI_URL = "https://gemini.google.com/app"


def _qid(question: str) -> str:
    return hashlib.sha256(normalize_text(question).encode("utf-8")).hexdigest()[:12]


def _copy_to_clipboard(text: str) -> bool:
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text, text=True, timeout=5, check=True, shell=False)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


@dataclass
class AnswerMemory:
    path: Path = MEMORY_PATH
    match_threshold: float = 0.92

    def _rows(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                body = json.dumps({k: row[k] for k in ("question", "answer", "source", "ts")}, sort_keys=True)
                if hashlib.sha256(body.encode("utf-8")).hexdigest() == row.get("sha256"):
                    rows.append(row)  # tampered rows are ignored
        return rows

    def add(self, question: str, answer: str, source: str = "gemini-app (human verified)") -> Dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"question": question.strip(), "answer": answer.strip(), "source": source, "ts": int(time.time())}
        row["sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()
        row["id"] = _qid(question)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def lookup(self, question: str) -> Optional[Dict[str, Any]]:
        qn = normalize_text(question)
        best, best_sim = None, 0.0
        for row in self._rows():
            if normalize_text(row["question"]) == qn:
                return row
            sim = text_cosine_similarity(question, row["question"])
            if sim > best_sim:
                best, best_sim = row, sim
        return best if best is not None and best_sim >= self.match_threshold else None


@dataclass
class HandoffTier:
    """Final, $0, human-operated tier: prepare a Gemini-app packet instead of guessing."""

    name: str = "gemini-app-handoff"
    directory: Path = HANDOFF_DIR
    copy_clipboard: bool = True
    cost_class: str = "human"
    last_candidates: Sequence[str] = field(default_factory=tuple)

    def available(self) -> bool:
        return True

    def generate(self, prompt: str, escalation_note: str = "") -> Tuple[str, int]:
        self.directory.mkdir(parents=True, exist_ok=True)
        qid = _qid(prompt)
        cands = "\n".join(f"- {c}" for c in list(self.last_candidates)[:5]) or "- (no usable local drafts)"
        packet = (
            f"{prompt}\n\n"
            f"(Context: my local models disagreed, so I am asking you to verify. Their candidate answers were:\n"
            f"{cands}\nPlease give the correct answer concisely and say if any candidate is right.)"
        )
        (self.directory / f"{qid}.md").write_text(
            f"# Zoe handoff {qid}\n\nQuestion: {prompt}\n\nRouting note: {escalation_note}\n\n"
            f"## Paste into {GEMINI_URL}\n\n{packet}\n", encoding="utf-8")
        copied = self.copy_clipboard and _copy_to_clipboard(packet)
        msg = (
            f"I could not settle this locally, so I would rather not guess. I prepared a question for the Gemini app"
            f"{' and copied it to your clipboard' if copied else ''}: {self.directory / (qid + '.md')}\n"
            f"Paste it at {GEMINI_URL}, then save the answer so I remember it for next time:\n"
            f"  zoe-gate handoff answer {qid} \"<answer>\""
        )
        return msg, 0


def pending_handoffs(directory: Path = HANDOFF_DIR) -> List[Dict[str, Any]]:
    if not directory.exists():
        return []
    out = []
    for p in sorted(directory.glob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.name.endswith(".answered.md"):
            continue
        text = p.read_text(encoding="utf-8")
        q = next((ln[len("Question: "):] for ln in text.splitlines() if ln.startswith("Question: ")), "")
        out.append({"id": p.stem, "question": q, "path": str(p)})
    return out


def record_answer(qid: str, answer: str, directory: Path = HANDOFF_DIR,
                  memory: Optional[AnswerMemory] = None) -> Dict[str, Any]:
    match = next((h for h in pending_handoffs(directory) if h["id"] == qid), None)
    if match is None:
        raise KeyError(f"no pending handoff with id {qid}")
    row = (memory or AnswerMemory()).add(match["question"], answer)
    Path(match["path"]).rename(Path(match["path"]).with_suffix(".answered.md"))
    return row
