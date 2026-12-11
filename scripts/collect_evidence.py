#!/usr/bin/env python3
"""Collect a dated, checksummed evidence package for the Zoe Metacognition Gate.

Copies raw benchmark outputs, run logs, and failure traces, records hardware, software, model-file
SHA-256 hashes, and git commits, then writes SHA256SUMS. Nothing is summarized away: raw files are
kept byte-for-byte so every number in the README and papers can be traced to its source.

Usage: python3 scripts/collect_evidence.py --out evidence/2026-12-11 --file SRC:DEST [--file ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

MODEL_FILES = {
    "qwen2.5-0.5b-instruct (HF safetensors, :8080)": "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b-instruct (:8082)": "/media/cowboy/research/models/Qwen2.5-1.5B-Instruct",
    "granite-3.1-1b-a400m-instruct (:8084)": "/home/cowboy/models/granite-3.1-1b-a400m-instruct",
    "qwen2.5-3b-instruct-q4_k_m.gguf (:8086)": "/media/cowboy/research/GEM/zoe-local-llm/models/qwen2.5-3b-instruct-q4_k_m.gguf",
    "qwen2.5-0.5b-instruct-q8_0.gguf (draft, :8086)": "/home/cowboy/models/qwen2.5-0.5b-gguf/qwen2.5-0.5b-instruct-q8_0.gguf",
}
REPOS = {
    "zoe-metacog-gate": "/home/cowboy/zoe-metacog-gate",
    "zoe-voice": "/home/cowboy/zoe-voice",
    "nuclide-research.com": "/media/cowboy/research/nuclide-research.com",
    "Zoe": "/home/cowboy/_temp/repo-publish-audit/clones/Zoe",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def model_hashes() -> dict:
    out = {}
    for label, raw in MODEL_FILES.items():
        root = Path(raw).expanduser()
        files = [root] if root.is_file() else sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix in (".safetensors", ".gguf")
            and p.stat().st_size > 1_000_000)
        out[label] = [{"path": str(f), "bytes": f.stat().st_size, "sha256": sha256_file(f.resolve())} for f in files]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--file", action="append", default=[], help="SRC:DEST (DEST relative to --out)")
    ap.add_argument("--skip-model-hashes", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    copied = []
    for spec in args.file:
        src, dest = spec.split(":", 1)
        d = out / dest
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(src).expanduser(), d)
        copied.append(dest)
    env = {
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": {
            "cpu": run(["bash", "-c", "lscpu | grep 'Model name' | sed 's/Model name: *//'"]),
            "cores": run(["nproc"]),
            "ram_gib": run(["bash", "-c", "free -g | awk '/Mem:/{print $2}'"]),
            "gpu_vulkan": run(["/home/cowboy/bin/llama.cpp/vulkan-x64/llama-b13171/llama-server", "--list-devices"]),
            "kernel": platform.release(),
        },
        "software": {
            "python": platform.python_version(),
            "transformers_torch": run(["/home/cowboy/security-tools/bin/python3", "-c",
                                       "import transformers,torch;print(transformers.__version__, torch.__version__)"]),
            "llama_cpp": run(["bash", "-c", "/home/cowboy/bin/llama.cpp/vulkan-x64/llama-b13171/llama-server --version 2>&1 | head -2"]),
        },
        "git_commits": {name: run(["git", "-C", path, "rev-parse", "HEAD"]) for name, path in REPOS.items()},
        "models": {} if args.skip_model_hashes else model_hashes(),
        "constitutional": {"advisory_only": True, "clinical_action_authorized": False, "cure_claim": False,
                           "wet_lab_validation_required": True, "sentience_claimed": False,
                           "zoe_clone_claimed": False, "l5_agi_qualified": False},
    }
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    sums = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{sha256_file(p)}  {p.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"evidence: {len(copied)} files copied, {len(sums)} hashed -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
