# Multi-seed guide-bridge measurement (POST stale-grid fix) — 2026-08-18

Re-run of `runs/e2e_20260818/measurement_report.md` after `41515d1` fixed the
stale-walkable-grid root cause. Identical methodology: seeds 42/7/1000/2024,
`scripts/guide_bridge_run.py`, `hierarchical_llm`, live Ollama + mGBA, 2000
steps, 600-step task budget, planner graph cache cleared between seeds.

## Headline: Pewter City and Route 3 reached, on every seed

| | pre-fix (`aefbd9e`) | post-fix (`41515d1`) |
|---|---|---|
| Story progress | Viridian Forest / Route 22 | **PEWTER CITY → ROUTE 3** |
| Checkpoints | 6 | **8** |
| Pewter reached | **0/4** | **4/4** |
| `navigate: Pewter City` | failed 0/7 attempts | **succeeds** |
| Final map | Viridian City / Route 22 | **Route 3** (working Route 4) |
| Maps visited | 12 | 11 |
| Reward | 513-592 | **146.70** |

All four seeds produced **byte-identical** summaries: 8 checkpoints, reward
146.70, ending on Route 3 attempting Route 4 toward Mt. Moon.

## Reward went DOWN while progress went UP — read this before using reward
This is the single most important thing in this report. Reward fell from
513-592 to 146.70 *because* the agent got further, and it is not a
regression. Composition:

|  | pre-fix | post-fix |
|---|---|---|
| tier 1 (114 tests — pure movement) | 437.5 | 91.2 |
| tier 2 (474 tests — mostly `location_changed_to`) | 66.0 | 46.0 |
| tier 3 (44 tests — badges/battles/catches) | 30.0 | **30.0** |

Tier 1 is ~85% of the reward and is entirely `coord_delta` /
`coords_changed` — maximised by wandering a small area. Tier 2's dominant
test, `location_changed_to`, counts *any* location change, so walking into a
Poké Mart scores like advancing the story. Tier 3 — the only tier holding
real milestones — is **identical in both**, because reaching a new story city
is not a tier-3 event at all.

So the earlier runs scored high by touring Viridian City's buildings, Route 1
and Route 22; this one scored low by walking purposefully to Pewter and
Route 3. **Reward has no notion of forward progress.** `272d24f` therefore
made story depth the headline metric for guide-bridge runs (`STORY PROGRESS:
ROUTE 3 (7/10 of the route)`), with reward demoted to a diagnostic. The
reward *function* is deliberately unchanged — see that commit for why.

## Determinism caveat, restated and now stronger
All four seeds are identical, not merely similar. As flagged in the pre-fix
report, `cfg.seed` seeds Python's `random`/`np.random` — which drive RL-policy
exploration — but this stack routes `navigate` through the deterministic
RAM-grounded planner and never reaches Ollama's own sampling. With navigation
now succeeding, even the LLM's phrasing variance stops mattering: the task
sequence converges.

**Treat this as n=1 with four confirmations of determinism, not as n=4.** It
is strong evidence the result is reproducible and not a lucky seed; it is
NOT four independent samples. Genuine independence needs a seed or
temperature plumbed into the Ollama backend call itself (not built).

## The remaining wall: Route 4 / Mt. Moon
Every seed ends the same way — repeated `navigate: Route 4` attempts, each
burning the full 600-step budget. Same *shape* as the old Pewter failure, so
it is worth checking whether it shares a cause before assuming it is new.
The stale-grid fix removed one whole class of that failure; whether Route 4
is another instance, a genuine topology gap, or an LLM target problem is
unmeasured.

## What changed between the two measurements
Only `41515d1`: the walkable grid read on a warp-arrival frame still
described the map just LEFT (measured: 702 tiles at 30x26 — the gate —
against the forest's real 3602 at 69x83 thirty frames later), and the planner
caches each map's grid once for the whole run. Its "Viridian Forest" was the
gate's layout, so the forest exposed exactly ONE exit and the north gate at
(5,9) — the only route to Pewter — was invisible all run. Fixed by settling
before the first read of a new map, plus demoting the door just walked
through.
