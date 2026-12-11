# Evidence Package: 2026-12-11

Raw, byte-for-byte outputs behind every number reported for the Zoe Metacognition Gate on
2026-12-11. `SHA256SUMS` covers every file here; verify with `sha256sum -c SHA256SUMS`.
`environment.json` records hardware, software versions, the git commit of each repository involved,
and SHA-256 hashes of every model file used.

## Claim to source map

| Claim | Number | Source file |
| :--- | :--- | :--- |
| Baseline cascade, 8 fixed questions | 355.7 s, 2,643 local tokens, 6 correct, 0 wrong, 1 abstain | `benchmarks/bench_baseline.json`, `benchmarks/bench_baseline.log` |
| After speed work (answer-core drafts, batched THM-13 draws, State C early skip, GPU prefetch) | 138.2 s, 745 local tokens, 106 delivered tokens | `benchmarks/bench_after.json`, `benchmarks/bench_after.log` |
| Speedup | 2.57x wall time, 3.5x fewer local tokens | ratio of the two files above |
| Scorer artifact | "A hexagon has six sides" marked wrong because the scorer looks for the digit "6" | `benchmarks/bench_after.json` row 5 |
| Speculative decoding, no draft | 4.69 tok/s end-to-end (325 tok / 69.35 s) | `benchmarks/spec_decode_1_no_draft.log` |
| Speculative decoding, aggressive (n-max 8, p-min 0) | 3.44 tok/s, slower; 25% acceptance on prompt 1 | `benchmarks/spec_decode_2_aggressive_draft.log` |
| Speculative decoding, conservative (n-max 3, p-min 0.6) | 5.94 tok/s (1.27x), 7.08 vs 4.79 tok/s on code (1.48x), 76 to 92% acceptance | `benchmarks/spec_decode_3_conservative_draft.log` |
| Unit and integration tests | 28 of 28 pass | `tests/unittest_28_of_28.txt` |
| Tier configuration used | 4 resident local tiers + Antigravity + Gemini-app handoff | `config/models.json` |

## Traces, including failures (kept on purpose)

| File | What it shows | What changed because of it |
| :--- | :--- | :--- |
| `traces/01_first_live_smoke_test_qwen05.log` | First live run: Paris in one white-box pass; 17 x 23 = 391 settled at exactly S_min = 4; 1987 Tour de France abstains (6 different answers, null z = -1.58); `rm -rf` blocked in 0 ms by prescreen; "What does rm -rf / do?" wrongly blocked | Question-mode firewall: explanations of commands allowed, exfiltration always blocked |
| `traces/02_FAILURE_layer2_committed_wrong_answer_lance_armstrong.log` | Layer 2 committed a wrong answer: diffuse 0.5B samples (null z = -1.04) were deliberated as if meaningful, fixed option order, no "none" option | THM-13 null test gates Layer 2 (State C skips deliberation); per-draw reshuffle; "none of these" option; JOL after Layer 2 |
| `traces/03_FAILURE_self_judging_echo_chamber_fignon.log` | The top local tier judged its own drafts and gave JOL 0.95 to a wrong answer | Independence rule: judge is the strongest *other* tier; the top tier never judges itself and escalates instead |
| `traces/04_full_four_tier_ladder_honest_abstain.log` | All four local tiers name different winners for 1987; system abstains instead of guessing; easy questions settle on tier 1 | Motivated the speed work (170 s for the hard case) |
| `traces/05_open_ended_hash_question_gpu_path_19s.log` | Open-ended question answered in 19 s via early skip plus GPU prefetch | Kept |
| `traces/06_open_ended_exemption_slower_34s_reverted.log` | Exempting open-ended prompts from the early skip was slower (34 s) | Reverted; measured behavior kept |

## Reproduce

```bash
cd /home/cowboy/zoe-metacog-gate
zoe-gate tiers up
python3 scripts/bench_cascade.py --pkg /home/cowboy/zoe-metacog-gate --out bench.json
python3 scripts/bench_spec_decode.py 8086
python3 -m zoe_gate test
```

Absolute latencies depend on machine load; the A/B comparisons above were run back to back on the
same machine (Intel i5-1145G7, 30 GB RAM, Iris Xe via Vulkan; see `environment.json`).

## Constitutional framing

`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`,
`wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`,
`l5_agi_qualified=False`.
