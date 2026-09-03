# End-to-end after the 2026-09-02 execution-layer fixes

**Date:** 2026-09-02
**Commits measured:** `3b122ec` … `cc6f3ba` (seven fixes; the training gate
`427245e` landed after this run and is DEFAULT OFF, so it is not in these numbers)
**Harness:** `scripts/guide_bridge_run.py`, config `configs/firered_llm.json`
**LLM:** `hf.co/empero-ai/Qwythos-9B-v2-GGUF:Q4_K_M` @ `host.docker.internal:11434`
**Run parameters:** `steps=2000`, `task_budget=600`, seeds 42/7/1000/2024
**Protocol:** **fresh cache per seed** — four independent samples, not one warm
chain. Directly comparable to the pre-fix batch run under the same protocol.
**Raw logs:** `seed_*.log` in this directory (gitignored, kept locally)

---

## Result

| seed | before (same protocol) | after | budget failures |
|------|------------------------|-------|-----------------|
| 42   | 6/11 PEWTER CITY | 6/11 PEWTER CITY | 3 |
| 7    | 7/11 ROUTE 3 | **9/11 MT MOON 1F** | 2 |
| 1000 | 7/11 ROUTE 3 | **9/11 MT MOON 1F** | 2 |
| 2024 | 7/11 ROUTE 3 | **9/11 MT MOON 1F** | 2 |

Total story depth **21 → 33**. All three improved seeds finished inside
**MT MOON B2F** — past the checkpoint they are credited for, and one map from
the Route 4 exit toward Cerulean.

## What did it

The forced-switch watchdog (`cc6f3ba`), visibly, in the logs:

```
[TASK] navigate: Route 4 (budget: 1200)
[FORCED-SWITCH] battle unchanged for 4 turns with a fainted member - sending out a healthy replacement
[ 650]   COMPLETED navigate: Route 4 (137 steps)
```

That is the exact leg that previously consumed 1451 steps across four failed
attempts and never completed. It fired **2x on each improved seed and 0x on
seed 42**, so it engages only where the freeze actually occurred rather than
firing spuriously.

Secondary effect worth recording: these runs took **~4 minutes each instead of
~40**. The old runs were not slow because of content - the agent was sitting
frozen, burning wall-clock in battles it had already won.

## The wall moved

Nobody reached Cerulean (10/11). Seed 7 reached Mt. Moon 1F at step 673, then
**failed `navigate: Cerulean City` after 1077 steps** while wandering the
basement floors. So the blocker is no longer Route 3 -> Route 4; it is
**traversing Mt. Moon**, a genuine multi-floor maze rather than a single
connection.

Seed 42 is the outlier at 6/11, still ending in `PEWTER CITY HOUSE 2` - the
Pewter-buildings problem, unrelated to the freeze and unaddressed.

## Honest limits

- **Four independent cold samples**, which is stronger than this project's
  usual warm-chained batches - but still one batch. Per-seed LLM sampling is
  not perfectly reproducible.
- **9/11 was the pre-existing high-water mark**, previously reached by one
  seed on a warm inherited cache. Three seeds reaching it from COLD is the
  real improvement; the ceiling itself has not moved.
- **No badge was earned.** The agent has still never beaten a gym leader.
- The training gate is not exercised here (default off, and its execution path
  is known broken - see `427245e`).

## Related

[[SESSION HANDOFF]] · [[Roadmap]] · [[Cascade Badge Objective]] ·
[[Current Status & Results Ladder]]
