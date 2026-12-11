"""Model catalog loader and local tier launcher for the Zoe cascade."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

from .tiers import AgyTier, LlamaCppTier, LocalTier

CATALOG_PATH = Path(os.environ.get("ZOE_GATE_CATALOG", Path(__file__).resolve().parent.parent / "models.json"))
LOG_DIR = Path.home() / ".zoe" / "logs"


def load_catalog(path: Optional[Path] = None) -> Dict[str, Any]:
    with open(path or CATALOG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _active_model(port: int, kind: str = "") -> Optional[str]:
    try:
        if kind == "llamacpp":
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if json.loads(r.read().decode("utf-8")).get("status") != "ok":
                    return None
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                data = json.loads(r.read().decode("utf-8")).get("data") or [{}]
                return str(data[0].get("id"))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
            return json.loads(r.read().decode("utf-8")).get("active_model")
    except Exception:  # noqa: BLE001
        return None


def tier_status(catalog: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    cat = catalog or load_catalog()
    rows = []
    for t in cat["local_tiers"]:
        active = _active_model(int(t["port"]), t.get("kind", ""))
        rows.append({"name": t["name"], "port": t["port"], "model": t["model"], "family": t.get("family"),
                     "up": active is not None, "serving_expected_model": active == t["model"],
                     "active_model": active, "optional": bool(t.get("optional"))})
    return rows


def start_missing(catalog: Optional[Dict[str, Any]] = None, include_optional: bool = False,
                  wait_s: float = 120.0) -> List[Tuple[str, str]]:
    """Starts local tier servers that are down (never restarts or switches a running server)."""
    cat = catalog or load_catalog()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out: List[Tuple[str, str]] = []
    launched: List[Dict[str, Any]] = []
    for t in cat["local_tiers"]:
        if t.get("shared") or (t.get("optional") and not include_optional):
            continue
        port = int(t["port"])
        if _active_model(port, t.get("kind", "")) is not None:
            out.append((t["name"], "already-up"))
            continue
        log = open(LOG_DIR / f"zoe-gate-tier-{t['name']}.log", "ab")
        if t.get("kind") == "llamacpp":
            cmd = [t["llama_server"], "-m", t["gguf"], "--host", "127.0.0.1", "--port", str(port),
                   "--alias", t["model"], *t.get("llama_args", [])]
        else:
            cmd = [cat["python"], cat["local_server_script"], "--host", "127.0.0.1", "--port", str(port),
                   "--model", t["model"], "--dtype", t.get("dtype", "float32")]
        subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, shell=False)
        launched.append(t)
    deadline = time.time() + wait_s
    for t in launched:
        state = "timeout"
        while time.time() < deadline:
            if _active_model(int(t["port"]), t.get("kind", "")) == t["model"]:
                state = "started"
                break
            time.sleep(2.0)
        out.append((t["name"], state))
    return out


def build_tiers(catalog: Optional[Dict[str, Any]] = None, include_optional: bool = True,
                with_subscription: bool = True) -> Tuple[List[LocalTier], Optional[AgyTier]]:
    cat = catalog or load_catalog()
    local = [
        (LlamaCppTier if t.get("kind") == "llamacpp" else LocalTier)(
            name=t["name"], base_url=f"http://127.0.0.1:{int(t['port'])}/v1", model=t["model"])
        for t in cat["local_tiers"]
        if include_optional or not t.get("optional")
    ]
    sub = None
    if with_subscription and cat.get("subscription_tier"):
        s = cat["subscription_tier"]
        sub = AgyTier(name=s.get("name", "antigravity"), models=tuple(s["models"]))
    return local, sub
