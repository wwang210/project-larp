# Backward-streak guard A/B, and the planner-cache poisoning it uncovered

**Date:** 2026-09-02
**Commits measured:** `fefa6b0` (guard A/B arms), then the `_blocked`-persistence fix in this same commit
**Harness:** `scripts/guide_bridge_run.py` (agent_mode `hierarchical_llm`, live Ollama + live mGBA), config `configs/firered_llm.json`
**LLM:** `hf.co/empero-ai/Qwythos-9B-v2-GGUF:Q4_K_M` @ `host.docker.internal:11434`, temperature 0.3
**Run parameters:** `steps=800`, `task_budget=600`, seeds 42/7/1000/2024 (matching this project's historical e2e seed set)
**Docker image:** `tesserack-lab:gba`
**Save-state:** `data/firered_start_natural.state` (the real production save — true Pallet Town start)
**Raw logs:** `guard_on/`, `guard_off/`, `cold_cache/`, `postfix/` in this directory (gitignored, kept locally)

---

## Why this ran

[[SESSION HANDOFF]] named a full 4-seed post-guard re-measurement as the next
session's first task: `fefa6b0`'s backward-streak guard had a synthetic test
reproducing the measured failure, but had only been spot-verified live twice,
neither time with the guard actually firing.

Rather than compare against the pre-guard numbers directly, this ran a **paired
A/B**: the pre-guard batch used a different (colder) planner-graph cache than
exists now, which would confound the guard with cache warmth. Both arms here
restore an identical cache snapshot before starting, so the only variable is the
guard.

## Part 1 — the guard is inert (not wrong)

`BACKWARD_STREAK_LIMIT = 2` vs the guard disabled (`10**9`), identical cache
snapshot restored before each arm:

| seed | guard ON | guard OFF | guard fires |
|------|----------|-----------|-------------|
| 42   | 6/11 PEWTER CITY | 6/11 PEWTER CITY | 0 |
| 7    | 5/11 VIRIDIAN FOREST | 5/11 VIRIDIAN FOREST | 0 |
| 1000 | 5/11 VIRIDIAN FOREST | 5/11 VIRIDIAN FOREST | 0 |
| 2024 | 5/11 VIRIDIAN FOREST | 5/11 VIRIDIAN FOREST | 0 |

The two arms are identical on every seed, down to total reward. **The guard never
fired in 8 runs.** It is not disproven — its synthetic test still shows it handles
the exact oscillation it was built for — but it carried no live weight here, and
should not be counted as a fix for depth loss.

Two structural notes:

- The wrong-world-model belief is still present verbatim in the logs
  (`"Heading toward Pewter City via Route 22"`), but it expressed as a *single*
  revisit target — a streak of 1, correctly below the limit. The guard declined
  to fire for the right reason.
- Every run's detour opens with `navigate: Route 22`, an **unvisited** map, and
  that task **completes successfully**. So it counts as neither a backward target
  nor a failure. The guard is blind to the detour's first move by construction.

## Part 2 — the real cause: `_blocked` accumulating across runs

All four seeds took byte-identical paths (map transitions at steps 23, 87, 133,
176, 235); so did the pre-guard batch. Everything diverged at exactly one task:

| cache state | step-235 `navigate: Pewter City` | depth |
|---|---|---|
| pre-guard (2026-09-01) | completed in **183 steps** | 9/11 Mt. Moon 1F |
| current, accumulated | **never completed**, burned 565 | 5/11 Viridian Forest |
| **cold** (same seed 1000, same code) | completed in **181 steps** | 7/11 Route 3 |

Only the cache differs. The cause, confirmed in code: `_blocked` was **persisted
to the graph cache and had no removal path anywhere** — added in `act()` after
just two consecutive failed presses, saved by `save_cache`, loaded by
`load_cache`, consumed as a hard BFS exclusion, never expired or invalidated.

A transient stall (an NPC on the tile, a text box eating presses, the ~16-frame
lag before a move appears in RAM) therefore became a permanent, cross-run "this
tile is impassable in this direction", and the set only ever grew:

```
blocked tiles per map            accumulated   fresh
PEWTER CITY HOUSE 1                       18       0
PEWTER CITY HOUSE 2                       14       0
PEWTER CITY MART                          13       0
PEWTER CITY POKEMON CENTER 2F             11       0
VIRIDIAN FOREST                            9       2
PEWTER CITY MUSEUM 2F                      5       0
ROUTE 3                                    4       4
...
TOTAL                                     85      12
```

65 of the 85 are inside Pewter City buildings the agent had wandered into and
stalled in. Note `_graph_cache_version()` does **not** catch this: the poison
accrues *within* a single code version, so the content hash never changes.

This is the inverse of the bug the 2026-08-23 work fixed. Making give-up
permanent killed a real oscillation; the unbudgeted cost was an unbounded
denial list.

## Part 3 — the fix, live-verified

`save_cache` no longer writes `blocked`; `load_cache` explicitly ignores the key
even when a legacy file has one, so caches already poisoned on disk heal
themselves rather than needing migration. Within-run blocking — what it was
actually built for — is untouched.

Post-fix 4-seed batch, **cold start with the cache shared across seeds** (the
exact accumulation scenario that produced the regression):

| seed | pre-fix (accumulated cache) | post-fix | pre-guard baseline |
|------|------------------------------|----------|--------------------|
| 42   | 6/11 PEWTER CITY | 6/11 PEWTER CITY | 6/11 |
| 7    | 5/11 VIRIDIAN FOREST | **7/11 ROUTE 3** | 6/11 |
| 1000 | 5/11 VIRIDIAN FOREST | **9/11 MT MOON 1F** | 9/11 |
| 2024 | 5/11 VIRIDIAN FOREST | **9/11 MT MOON 1F** | 5/11 |

Three of four seeds improved; total depth 21 → 31. Seed 2024's 9/11 is better
than any figure previously recorded for it (historical best 5/11).

The mechanism is visible in the cache as the batch runs: `adj` grows 13 → 18 and
`grid_cache` 13 → 18 while `blocked` never appears. Depth now **rises** across a
batch as the cache legitimately warms, where before it decayed.

## Honest limits

- **9/11 is not new capability.** It is the pre-existing high-water mark,
  previously reached by one seed and now by two. This fix removed a regression;
  it did not extend reach.
- **One batch, not a repeated measurement.** LLM sampling is not perfectly
  reproducible per seed (already documented in this project), so treat per-seed
  figures as indicative and the direction as the result.
- **The guard fired 0 times across all 12 runs** this session. Still inert, still
  not disproven.
- **The Route 22 detour is untouched** and appears in 4/4 seeds, completing as a
  "success" so nothing currently penalises it.
- **Seed 42 is unmoved at 6/11.** Its loss is a single navigate task consuming
  the rest of the run (steps 235→800), which is a separate problem from cache
  poisoning and is now the largest remaining single loss.

## Related

[[SESSION HANDOFF]] · [[Roadmap]] · [[Battle-Depth Stress Testing Results]] ·
[[Region-Aware Planner (Phase 4)]]
