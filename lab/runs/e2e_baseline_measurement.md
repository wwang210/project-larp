# FireRed guide-bridge + planner + battle: end-to-end baseline measurement

**Date:** 2026-08-16
**Commit measured:** `38dc207` ("Region-aware planner: cross the split map to reach Pewter and beyond"), branch `firered-gba-support`
**Harness:** `scripts/guide_bridge_run.py` (agent_mode `hierarchical_llm`, live Ollama + live mGBA), config `configs/firered_llm.json`
**LLM:** `hf.co/empero-ai/Qwythos-9B-v2-GGUF:Q4_K_M` @ `host.docker.internal:11434`
**Run parameters:** `steps=2000`, `task_budget=600`, per-seed configs `configs/_e2e_seed<S>.json` (only the `seed` field changed)
**Docker image:** `tesserack-lab:gba`
**Save-state:** `data/firered_start.state` — starts already mid-game: map `ROUTE 2`, `party=5`, `badges=1` (Brock already beaten).

---

## IMPORTANT: worktree came up at the WRONG commit (recovered)

The measurement worktree was created checked out at `36d772a` ("Add llama.cpp provider preset…"), **not** `38dc207` as the job assumed. `36d772a` is on a *divergent* branch whose history is an unrelated web app ("Add Watch tab with Twitch live stream…"); `38dc207` is **not** an ancestor of it. At `36d772a` the committed `tesserack/emulator.py` is the old **PyBoy / Pokémon Red (Game Boy)** wrapper — no mgba, no `frontier.py`, no `battle.py`, no guide bridge. The first smoke test there died with `ModuleNotFoundError: No module named 'pyboy'` (the `:gba` image ships mgba/libmgba, not pyboy).

Recovery: since this is an explicitly throwaway worktree and a checkout is non-destructive (no commit/push, no tracked-source edit), I checked out `38dc207` (detached HEAD) — the intended FireRed baseline — re-copied nothing (ROM/state are gitignored and survived), and re-ran. All results below are from `38dc207`.

---

## Per-seed results

| Seed | Final map | Party | Badges | Steps | Checkpoints reached | Terminator | Success |
|------|-----------|-------|--------|-------|---------------------|------------|---------|
| 42   | VIRIDIAN CITY POKEMON CENTER 2F | 5 | 1 | 2000 | 6 — [1,2,3,4,5,7] | step limit (2000) | False |
| 7    | VIRIDIAN CITY POKEMON CENTER 2F | 5 | 1 | 2000 | 6 — [1,2,3,4,5,7] | step limit (2000) | False |
| 1000 | VIRIDIAN CITY POKEMON CENTER 1F | 5 | 1 | 2000 | 6 — [1,2,3,4,5,7] | step limit (2000) | False |
| 2024 | VIRIDIAN CITY POKEMON CENTER 2F | 5 | 1 | 2000 | 6 — [1,2,3,4,5,7] | step limit (2000) | False |

Checkpoint IDs 1–7 = Get starter Pokemon, Reach Viridian City, Reach Route 2, Build a party of 2, Reach Viridian Forest, Defeat Brock (Boulder Badge). (Several fire in the first ~3 steps because the save-state already starts past them; the only checkpoint genuinely *earned* during the run is "Reach Viridian City" at ~step 266.)

**No run hit the 15-min wall cap.** Navigation is fast (only ~4 LLM calls per run), so all four terminated on the `steps=2000` limit well inside the window. (The job assumed the wall cap would bind first; it did not.)

## Raw final-summary lines (quoted)

```
seed 42:   final: VIRIDIAN CITY POKEMON CENTER 2F  party=5  badges=1  steps=2000
seed 7:    final: VIRIDIAN CITY POKEMON CENTER 2F  party=5  badges=1  steps=2000
seed 1000: final: VIRIDIAN CITY POKEMON CENTER 1F  party=5  badges=1  steps=2000
seed 2024: final: VIRIDIAN CITY POKEMON CENTER 2F  party=5  badges=1  steps=2000
```
All four: `checkpoints reached: ['Get starter Pokemon', 'Reach Viridian City', 'Reach Route 2', 'Build a party of 2', 'Reach Viridian Forest', 'Defeat Brock (Boulder Badge)']`, `Success: False`, `Total reward: 57.40`, `LLM calls: 4`.

## Reliability verdict

**Deepest point reached: Viridian City (never Pewter City).** This is *consistent to the point of being deterministic* across all four seeds — same checkpoints, same reward (57.40), same LLM-call count (4), same final area (Viridian City Pokémon Center; only the interior floor, 1F vs 2F, varies). The seed effectively does not change the outcome: the planner is deterministic given the fixed start-state, and the LLM's task choices are stable at `temperature=0.3`.

Crucially, this is a **regression relative to the commit's own claim.** `38dc207`'s message says the region-aware planner "cross[es] the split map to reach Pewter and beyond," and the session handoff claims the stack "reaches Pewter City → Route 3." In this measurement it does **not** reach Pewter on any seed — it starts on Route 2 (already adjacent to Pewter, already holding the Boulder Badge) and still ends up stuck back in Viridian City.

## Top recurring failure mode

**The `navigate: Pewter City` task cannot cross the Viridian→Pewter split map, and the LLM then fixates on the wrong direction.** Identical shape on every seed:

1. `navigate: Viridian Forest` → COMPLETED (~19 steps).
2. `navigate: Pewter City` → FAILED after exhausting the full 600-step budget. It reaches Viridian City (checkpoint at ~step 266) but never crosses into Pewter.
3. The LLM re-plans to `navigate: Route 22` — the **western dead-end toward Victory Road**, the opposite direction from Pewter — and fails it on the 600-step budget repeatedly (2–3 times) until the step limit ends the run.

So the stack burns ~1700 of its 2000 steps on navigation tasks that the frontier planner cannot satisfy, drifting back into Viridian City interiors rather than advancing. Two compounding problems: (a) the region-aware planner still cannot path across the Viridian→Pewter boundary from this start, and (b) once Pewter fails, the guide-reading LLM picks Route 22 as the recovery target, which is geographically wrong and unreachable-as-progress.

Secondary note: `unsupported test types seen: ['dialog_changed']` on every run — a reward/test-type the harness logs but does not score; not fatal, but worth noting.

## Artifacts

- Per-seed logs: `lab/runs/e2e_seed42.log`, `lab/runs/e2e_seed7.log`, `lab/runs/e2e_seed1000.log`, `lab/runs/e2e_seed2024.log`
- Smoke test (60 steps, proves toolchain): `lab/runs/smoke2.log`
- Per-seed configs used: `lab/configs/_e2e_seed{42,7,1000,2024}.json` (in the throwaway worktree; identical to `firered_llm.json` except `seed`)
