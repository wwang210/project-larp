# Step costs and progress reporting — 2026-09-09

## Measured baseline

The uninterrupted seed-42 win on gameplay commit `6412e62` used 9,916 harness
steps. Its 29 task records account for all 9,916 steps. A step is a harness
action, not a frame or a measure of elapsed time.

- Misty task, including training, healing and approach: **5,361 steps (54.1%)**.
- Everything before the Misty task: **4,555 steps (45.9%)**.
- Failed navigation tasks: **3,450 steps (34.8% of the whole run)**. A task
  failure does not imply every step was wasted: encounters and useful travel
  can happen before the task budget expires.
- Fossil-room tile B2F `(13,12)`: **535 pre-action visits (5.4%)**. This is an
  exact position counter, not 535 proven unnecessary button presses.
- Seven Route 4 tiles around `(75,12)`: **976 pre-action visits (9.8%)** across
  the seven positions in the saved top-eight list. These include training;
  they do not measure travel to the Pokémon Center.

The old log has only 50 location snapshots, 200 steps apart. It shows repeated
Route 4/Cerulean movement and a Center visit, but cannot recover exact healing
trip counts, trip costs, or every region transition. No percentage of wasted
steps is asserted. The fossil-room position is a clear diagnostic hotspot;
gym preparation is the largest task cost and needs a finer breakdown before
changing training or healing policy.

Reproduce the baseline from the preserved local evidence:

```powershell
python lab/scripts/profile_run.py lab/runs/uninterrupted_badge2_20260908_verified/42 lab/runs/uninterrupted_badge2_20260908_verified/42.log docs/step-profile-seed42-2026-09-09.json
```

## New reporting

The production `Harness.run()` now observes existing game state and cached
navigation regions. It neither sends emulator inputs nor changes planner
decisions. Live server metrics, run summaries and the cold/guide bridge tools
report current progress instead of using story depth as the headline:

- Current map identifiers, coordinates and cached connected region. Unknown
  regions remain null; learning a region identity does not count as movement.
- Ordered map/region transitions, including returns to previously visited
  places. Route 4 west and east are distinct when their components are cached.
- Confirmed badge bitmask/count from `StateReader`, initial badges, and the
  badges newly gained this run. The initial Boulder Badge is not a new success.
- Misty readiness: selected counter, current/target level, move and PP checks,
  health, lead position, disabled training, pending healing and gym loss cap.
  Readiness describes the current preparation gate, not a promise of victory.
- Per-location/region and per-activity step totals, plus top tile costs and
  unchanged-position steps. Activities describe observed execution intent:
  navigation, training, healing trip, gym approach, or battle. Flags can change
  within an action; these are boundary observations, not frame-level timing.

The action interval is charged to its starting location/activity. Finalization
accounts for the last action. The totals reconcile with observed harness steps.
Progress JSONL persists movement/readiness changes and periodic stationary
samples, while transition JSONL preserves every observed return. Summaries hold
aggregates; interrupted runs retain the events already written.

Outputs live beside the existing metrics as `*_progress.jsonl` and
`*_transitions.jsonl`; `*_summary.json` and cold bridge `summary.json` include
`progress`. Historical `config.story_depth` and frozen pure-RL report formats
remain available for reading old comparisons. They no longer headline the
active cold/guide LLM bridge reports. Consumers of the old cold/guide
`story_depth` fields should migrate to `progress`.

## Validation and next measurement

All 182 existing regression tests pass. Four new focused tests cover round-trip
accounting, final-action costs, unknown versus changed regions, inherited versus
new badges, and Misty level/move/PP/health/party blockers.

A real 40-step cold-start LLM smoke run completed at Route 1 `(8,29)`, reporting
40 accounted steps, two map transitions, one inherited badge and zero gained
badges. Pikachu Lv10 was correctly reported as unready for the Lv26 plan.
The first smoke attempt failed to connect to Ollama; after restarting the local
service, the retry completed. This is an instrumentation test, not another
Badge-2 acceptance result.

Planner and battle behavior are unchanged. Next, collect one full instrumented
run and use the transition stream to count complete Center excursions and the
location/activity totals to separate training from travel. Diagnose the fossil
room using its tile costs and readiness/battle context before changing recovery
logic. Seeds 7 and 1000 from the prior batch remain incomplete; no new claim of
multi-seed reliability is made here.
