# Multi-seed guide-bridge measurement — 2026-08-18

Roadmap §5's measurement, re-run after this session's three navigation fixes
(`70837c2` ping-pong, `88bffb4` LLM parsing, `4966589` far-target oscillation)
and on the new natural fixture (`data/firered_start_natural.state`). Same
methodology as the original baseline (`firered-e2e-guide-bridge-regression`,
commit `38dc207`): seeds 42/7/1000/2024, `scripts/guide_bridge_run.py`,
`hierarchical_llm`, live Ollama + mGBA, not mocked. This run: 2000 steps,
600-step task budget (vs. the original's 600 steps / 100-step budget — sized
up since navigation is no longer the bottleneck it was). Raw logs
`seed_{42,7,1000,2024}.log`, driver `run_multiseed.sh` (deletes the planner
graph cache between seeds — see the methodology note below for why).

## Headline result
No seed reaches Pewter City within 2000 steps. Every seed reliably reaches
**6 of 7 tracked checkpoints** (starter → build a party → Viridian City →
Route 2 → Viridian Forest → Brock's badge — the badge checkpoint fires from
the save state's own progress, not something earned live) with **zero
deaths** and steadily accumulating reward. This is a real, large improvement
over the `38dc207` baseline (which deterministically stalled at Viridian
City, 4/4 seeds, reward 57.40) — but Pewter itself remains unreached.

| seed | reward | maps visited | LLM calls | final location |
|---|---|---|---|---|
| 42 | 513.00 | 12 | 15 | VIRIDIAN CITY |
| 7 | 591.70 | 12 | 15 | ROUTE 22 |
| 1000 | 591.70 | 12 | 15 | ROUTE 22 |
| 2024 | 591.70 | 12 | 15 | ROUTE 22 |

Reward/step accelerates within every run (e.g. seed 42: 0.29 → 0.44 across
the first vs. last quarter) — the agent is not stalling, it's making steady,
compounding progress, just not toward Pewter specifically.

## The real, consistent bottleneck: `navigate: Pewter City` never succeeds
Every seed attempts it 1-2 times (each costing up to the full 600-step
budget); it fails **100% of the time, 0/7 attempts across all 4 seeds**.
This matches (and confirms at scale) what this session's smaller diagnostic
probes already found: the far-target oscillation bug is fixed (no more
infinite Pallet↔Route1-style loops), but the planner still doesn't reliably
find the *efficient* route to a target 2+ hops beyond its learned graph —
it tours real, unrelated territory (Viridian City's buildings, Route 22)
rather than getting stuck, which is real progress, but it still doesn't
arrive. This is the concrete next problem, not a vague "needs more work."

## An honest methodology caveat, found while writing this up
Diffing `seed_7.log` against `seed_1000.log` and `seed_2024.log`: **their
outcomes are identical** (same reward, same final map, same task sequence)
and even most of the LLM's phrasing is near-identical — only genuinely
different in a handful of places. This is NOT a measurement bug exactly, but
worth being precise about: `cfg.seed` (newly plumbed into
`guide_bridge_run.py` this session via a 4th CLI arg) seeds Python's
`random`/`np.random`, which affects RL-policy epsilon-greedy exploration —
but this run is almost entirely `navigate` tasks, which route through the
deterministic RAM-grounded planner, not the policy. It does **not** reach
Ollama's own sampling (no seed is passed to the LLM backend). So the actual
source of run-to-run variance here is Ollama's own unseeded temperature=0.3
sampling on each call, not the `--seed` argument controlling it in the way
the name implies.

Practically: this was closer to **3 repeat samples of natural LLM variance +
1 sample (seed 42) that happened to diverge** (the LLM chose "Viridian City"
instead of "Pewter City" right after first reaching the forest) than 4
independently-controlled trials. The finding that matters most — Pewter is
never reached, and the bottleneck is the same "navigate: Pewter City" task
every time — is robust regardless, since it shows up whether or not the
seed argument is doing anything. But don't cite "4/4 seeds agree" as
strong statistical evidence without this caveat; effectively n≈2 distinct
behaviors were observed, not 4 independent ones. To get real independent
LLM sampling, `guide_bridge_run.py` would need to pass a `seed` (or vary
`temperature`) through to the Ollama backend itself — not built here, noted
for whoever runs this measurement again.

## Why runs were sequenced, not parallelized
`FrontierPlanner`'s persistent graph cache (`data/planner_graph_cache.json`,
Phase 5) is a single shared file. Running seeds in parallel would race on it
(concurrent writes, or one seed silently inheriting another's still-forming
graph). The driver deletes the cache before each seed, so every seed starts
from a genuinely cold planner, comparable to the others and to the
`38dc207` baseline's own cache-free measurement.

## Comparison to the `38dc207` baseline
| | `38dc207` (2026-08-17) | This run (2026-08-18) |
|---|---|---|
| Deepest checkpoint | Reach Viridian City (stall) | Reach Viridian Forest + Brock's badge flag |
| Reward | 57.40 (4/4 identical) | 513-592 |
| Pewter reached | 0/4 | 0/4 |
| Failure mode | Deterministic backward stall, 3 known planner bugs | `navigate: Pewter City` specifically, an efficiency gap not a stall |

Three planner bugs and one parsing bug fixed between these two measurements
account for the jump. The remaining gap is narrower and better-characterized
than it was a day ago.

## What would move this further
1. **Guide/prompt richness**: the guide's `VIRIDIAN FOREST` entry says
   `"next": "PEWTER CITY"` directly, with no intermediate hop through Route
   2's north half. Steering the LLM to ask for a nearer, reachable hop
   instead of the final destination would sidestep the underlying planner
   limitation entirely.
2. **Planner exploration bias for far targets**: give `_choose_goals` some
   notion of "closer to the target's general direction" for targets beyond
   the learned graph, rather than treating all untried exits as equally
   worth trying. Higher-risk, needs the same careful validation this
   session's other planner fixes got.
3. Re-run with a real per-call LLM seed/temperature control if a genuinely
   independent multi-seed sample is needed for a future decision.
