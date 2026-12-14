<p align="center">
  <img src="https://img.shields.io/badge/core-Python%20Stdlib%20%7C%20C99%20%7C%20Rust-53A4C2?style=flat-square&labelColor=0E1012" alt="Python Stdlib, C99, Rust">
  <img src="https://img.shields.io/badge/tests-27%20passed%20(1%20skipped)-E9E3D3?style=flat-square&labelColor=0E1012" alt="27 passed, 1 skipped">
  <img src="https://img.shields.io/badge/cascade-2.57x%20-%2018.96x%20speedup-53A4C2?style=flat-square&labelColor=0E1012" alt="2.57x to 18.96x speedup">
  <img src="https://img.shields.io/badge/license-GPL--3.0-2E6E86?style=flat-square&labelColor=0E1012" alt="GPL-3.0">
</p>

# Zoe Metacognition Gate (`zoe-metacog-gate`)

Zoe's local-first router. Free local models answer first; Operational Metacognition math decides whether an answer is settled, needs a clarifying question, must be blocked, or has to climb to a stronger model. Subscription quota (Antigravity) is spent only when every local tier fails to settle, and when no quota is left the gate abstains honestly or prepares a human handoff instead of guessing.

Upstream: `zoe_operational_metacognition_agy_session_export.zip` (2026-12-11).
`UPSTREAM_SHA256SUMS.txt` holds the original export checksums.

## Architecture & Dataflow

```text
Prompt -> Memory (SHA-256 answers.jsonl) -> Prescreen (Unicode Cf + Exfil Block)
  |
  +---> Local Tiers (0.5B :8080 -> Granite 1B :8084 -> 1.5B :8082 -> 3B Vulkan :8086)
  |       |-- Layer 1 White-Box (V <= 1.30 + THM-02 fork probe)
  |       |-- State C Early Skip (V >= 3)
  |       |-- Layer 1 Black-Box (THM-13 batch=4, EQ-15 semantic bucketing, EQ-17 tau*)
  |       +-- Layer 2/3 Blind Deliberation + Independent JOL Judge
  |
  +---> Optional Escalation (Antigravity Carbon/Neon/Sonnet/Opus) or Copy-Paste Handoff
```

## How a request is routed (cascade engine, default)

1. **Memory**: human-verified answers (`~/.zoe/metacog-gate/answers.jsonl`, SHA-256 per row) answer instantly.
2. **Prescreen**: Unicode `Cf` stripped; imperative destructive commands blocked before any model runs.
   Questions about commands ("What does rm -rf / do?") pass; secret exfiltration always blocks.
3. **Local tiers, cheapest first** (`models.json`), each:
   - **Layer 1 white-box**: one short logprobs pass; if every step's semantic volume `V <= 1.30`
     (whitespace/case/end-of-turn variants merged) and the THM-02 two-step fork probe finds no
     delayed fork, answer now.
   - **Early skip**: if one step shows `V >= 3` with a weak chosen token, skip this tier (State C).
   - **Layer 1 black-box (THM-13)**: short answer-core drafts, drawn in one batch of 4 (= `S_min`
     for unanimity), bucketed by meaning (EQ-15), stop at `S_min`; execute only with the 0.12 utility
     margin and `M2_hat >= 0.45`.
   - **Signals**: THM-15 `C_K` vs the previous tier, collision null test, JOL from an independent judge.
   - **EQ-17 controller** over bucket masses (`tau* = c_o/(R_c+C_m) = 1/15`).
   - **Layer 2**: blind, reshuffled-per-draw deliberation with a "none of these" option, judged by the
     strongest *other* tier (never self-judging). **Layer 3**: commit if `V2 <= 1.25` and JOL passes.
4. **Escalation chain**: Antigravity models via `agy --print` (plan mode, low effort, sandbox;
   quota read from `agy usage`; Neon, Carbon, Sonnet, Opus; never Hydrogen), then the
   **Gemini-app handoff** (copy-paste packet; you paste it into the Gemini app yourself and record the
   answer, which becomes Zoe memory).

The original single-backend router is still available with `--engine v1`.

## Local tiers (`models.json`)

| Tier | Port | Model | Runtime |
| :--- | :--- | :--- | :--- |
| `qwen-0.5b` | 8080 | Qwen2.5-0.5B-Instruct | Zoe server (shared with voice; never switched by the gate) |
| `granite-1b-moe` | 8084 | IBM Granite 3.1 1B-A400M | Zoe server, different family (THM-15 diversity) |
| `qwen-1.5b` | 8082 | Qwen2.5-1.5B-Instruct | Zoe server |
| `smollm2-1.7b` | 8085 | SmolLM2-1.7B-Instruct | optional (RAM) |
| `qwen-3b-gpu` | 8086 | Qwen2.5-3B Q4_K_M GGUF | llama.cpp on Intel Iris Xe via Vulkan, 4 parallel slots, speculative decoding with a Qwen2.5-0.5B Q8 draft; independent judge |

Speculative decoding on the GPU tier (`scripts/bench_spec_decode.py`, 3 prompts, temperature 0):
4.69 tok/s without a draft, 3.44 tok/s with aggressive drafting (8 tokens, no confidence floor),
5.94 tok/s with conservative drafting (`--spec-draft-n-max 3 --spec-draft-p-min 0.6`, 76 to 92% of
drafted tokens accepted): 1.27x end-to-end, 1.48x on code.

Zoe server = `/home/cowboy/zoe-voice/zoe_local_llm_server.py`, extended with OpenAI-format
`logprobs`/`top_logprobs`, batched `n` sampling, `POST /v1/next_token_dist`, `--dtype`, and flat
`local_dir` weights.

## Commands

```bash
/home/cowboy/security-tools/bin/python3 -m pytest tests  # 27 passed, 1 skipped
zoe-gate test                                   # Full built-in test runner (math, HTTP proxy, firewall, cascade v2)
zoe-gate tiers status                           # which local tiers are up
zoe-gate tiers up [--all]                       # start missing tiers (never restarts a running one)
zoe-gate ask "What is 17 times 23?" [--json]    # route one prompt (--json shows the full trace)
zoe-gate ask "..." --no-subscription            # local tiers + handoff only, zero quota
zoe-gate serve --port 8788                      # OpenAI-compatible proxy + dashboard
zoe-gate handoff list | show <id> | answer <id> "<answer>" | memory
zoe-gate demo                                   # offline v1 showcase (mocked backends)
python3 scripts/bench_cascade.py --pkg /home/cowboy/zoe-metacog-gate --out bench.json
```

`/home/cowboy/bin/zoe-gate` runs `python3 -m zoe_gate` with this directory on `PYTHONPATH`.

### Cascade flags (`serve`, `ask`)

`--engine {cascade,v1}` (default cascade), `--no-subscription`, `--catalog PATH`,
`--s-max N` (THM-13 cap per tier, default 6), `--sisters` (adds the 9-Sister lead's expertise line
to Zoe's system prompt via the 0-token Honeycomb router). v1 flags (`--local-backend`,
`--local-url`, `--local-model`, `--max-drafts`, `--cloud`, `--cloud-model`, `--cloud-url`) still apply
with `--engine v1`.

### Environment variables

`ZOE_GATE_ENGINE`, `ZOE_GATE_S_MAX`, `ZOE_GATE_CATALOG`, `ZOE_GATE_DB`, `ZOE_GATE_HOME`
(memory and handoff directory), `ZOE_GATE_SISTERS_CLI`, `ZOE_GATE_PYTHON`, plus the v1 variables
(`ZOE_GATE_LOCAL_*`, `ZOE_GATE_CLOUD*`, `GEMINI_API_KEY`, `OPENAI_API_KEY`).

## MCP server (Antigravity)

`scripts/zoe_gate_mcp.py`, registered as `zoe-metacog-gate` in `~/.gemini/config/mcp_config.json`.
Tools: `zoe_gate_ask` (local-only by default; `allow_subscription` opt-in), `zoe_gate_tiers`,
`zoe_gate_stats`. Agents can ask Zoe first for $0 and fall back to their own reasoning when
`settled_locally` is false.

## Measured (2026-12-11, `scripts/bench_cascade.py`, 8 fixed questions, local tiers only)

| | Before speed work | After | Change |
| :--- | :--- | :--- | :--- |
| Total time | 355.7 s | 138.2 s | 2.57x faster |
| Local tokens generated | 2,643 | 745 | 3.5x fewer |
| Delivered tokens | 185 | 106 | 43% shorter |

Speed sources: answer-core drafts, batched THM-13 draws, State C early skip, GPU tier prefetched in
parallel. The scorer counted "six sides" as wrong (it looks for "6"); the 1987 Tour de France
question abstains honestly (every local model names a different wrong winner). Open-ended
"explain" prompts are verified by the independent judge (JOL) rather than by sample agreement.

## Known limits

- Local models are small; facts outside their knowledge correctly end in abstain or escalate.
- Lexical meaning-bucketing can split long paraphrases; Layer 2 and JOL compensate.
- The shared `:8080` tier is skipped whenever another app has switched its model.
- RAM: four resident tiers leave about 5 GB free on this 30 GB machine.

## Constitutional framing

`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`,
`wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`,
`l5_agi_qualified=False`. Measurement is not evidence, evidence is not a belief update, and a belief
update is not an action. Every result carries these flags.

## 3-Page Visual Papers by Discipline

* **Mathematics:** [A 65% Winner Has 4.26x Higher Shannon Entropy Than a Three-Way Tie](https://github.com/Nicholas-Michael-Kloster/research-papers/blob/main/papers/22-shannon-entropy-mathematics-edition.pdf)
* **Artificial Intelligence:** [Why LLMs Panic When They Know the Answer: The 150,000-Token Shannon Entropy Bug](https://github.com/Nicholas-Michael-Kloster/research-papers/blob/main/papers/23-shannon-entropy-ai-edition.pdf)
* **Empirical Science:** [Compression Entropy Is Not Measurement Certainty: Phase Transitions and Tail Noise](https://github.com/Nicholas-Michael-Kloster/research-papers/blob/main/papers/24-shannon-entropy-science-edition.pdf)
* **Technology & Systems:** [79% Fewer Cloud AI Calls With Zero `log()` Instructions: Sub-Millisecond Local Routing](https://github.com/Nicholas-Michael-Kloster/research-papers/blob/main/papers/25-shannon-entropy-technology-edition.pdf)
