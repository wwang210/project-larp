# Pokémon FireRed (GBA) Support

Reference for the FireRed target in `lab/`. Written because most of what
follows was discovered by measurement against a running game and contradicts
either the published documentation or the obvious reading of the code.

> **Scope.** FireRed runs **only** in the Python lab. The browser app (`app/`)
> uses binjgb, which is Game Boy / Game Boy Color only, and cannot run a GBA
> ROM. The app views FireRed solely through "Remote" mode over the WebSocket
> bridge. Its "Drop a Pokémon Red ROM" prompt is correct for the local Play and
> Train paths - do not "fix" it.

---

## 1. Running it

`mgba` PyPI wheels are Linux/macOS only, and the wheel is a thin cffi binding
that does **not** bundle the native library - `libmgba.so.0.10` has to come
from the distro. Hence Docker, on any host.

```bash
docker build -t tesserack-lab:gba lab/

docker run --rm -v "<LAB>:/app" -w /app tesserack-lab:gba \
  python scripts/run_experiment.py configs/firered_pure_rl.json
```

On Git Bash for Windows, prefix `docker run` with `MSYS_NO_PATHCONV=1` and use
Windows-style `-v` paths, or the paths get mangled.

Start states are gitignored (`*.state`). Regenerate:

```bash
# Mid-game: Route 2, party 5, badges 1
python tools/make_start_state.py "lab/roms/Pokemon - FireRed.gba"

# New game: Pallet Town, party 0, badges 0
python tools/make_new_game_state.py "lab/roms/Pokemon - FireRed.gba"
```

| Env var | Default | Purpose |
|---|---|---|
| `TESSERACK_WS_HOST` | `0.0.0.0` | Bind host. `localhost` inside a container is its own loopback, so the browser cannot reach it. |
| `TESSERACK_WS_PORT` | `8765` | WebSocket port |

---

## 2. Memory map

Every address below was verified against a live save. Several published
addresses are wrong; do not "correct" them back.

```python
class Addresses:
    """Pokemon FireRed (USA) v1.0 - AGB-BPRE."""
    SAVEBLOCK1_PTR = 0x03005008   # RELOCATES EVERY FRAME (Gen 3 DMA
    SAVEBLOCK2_PTR = 0x0300500C   # anti-tamper). Re-read per access.

    SB1_PLAYER_X   = 0x0000
    SB1_PLAYER_Y   = 0x0002
    SB1_MAP_BANK   = 0x0004  # DataCrystal says this is map num. It is not.
    SB1_MAP_NUM    = 0x0005  # decomp: struct WarpData { s8 mapGroup; s8 mapNum; }
    SB1_MONEY      = 0x0290  # u32 XOR SB2_SECURITY_KEY. NOT +0x0218.
    SB1_FLAGS      = 0x0EE0

    SB2_PLAYER_NAME  = 0x0000
    SB2_SECURITY_KEY = 0x0F20

    PARTY_COUNT = 0x02024029   # static EWRAM, outside the DMA-shifted region
    PARTY_START = 0x02024284
    MON_SIZE    = 100
    MON_LEVEL      = 0x54  # plaintext
    MON_CURRENT_HP = 0x56  # plaintext
    MON_MAX_HP     = 0x58  # plaintext
    MON_SUBSTRUCTS = 0x20  # 4 x 12B encrypted, order = PID % 24
```

**Traps, in rough order of how much time each costs:**

- **SaveBlock pointers relocate every frame.** Cache one across a frame
  boundary and every derived read is garbage.
- **`gBattleTypeFlags` (0x02022B4C) is never cleared.** It reads `0x04` in the
  overworld, long after the battle ended. It is not an in-battle test. Use
  `BATTLE_ACTIVE_PROBES` - battle scratch RAM that is genuinely zeroed - with
  a frame-based grace window. Measured 0 / non-zero / 0 across pre-, in-, and
  post-battle.
- **Encrypted substructures tear on battle-start frames.** Charmander (species
  4) was observed decoding as **26309** on exactly the step `in_battle` flipped
  false to true. Plaintext fields in the same struct (level, HP) stayed correct
  through the same reads. `_read_species` therefore range-checks the result and
  falls back to the slot's last good value. This matters beyond species:
  `encode_state` feeds species into the policy, and a torn read injected ~103
  into a vector whose other entries are ≤1.
- **Map bank and number are the reverse of DataCrystal.** `+0x04` is bank.
- **Money is at `+0x0290`**, XOR'd with the security key.
- **Walkability lives in `VMap` at `0x03005040`** (`struct BackupMapLayout {
  s32 Xsize; s32 Ysize; u16 *map; }`, decomp `global.fieldmap.h`). Unlike the
  SaveBlock pointers this is a FIXED address that does **not** relocate per
  frame (verified stable over 30 frames), so read it directly. Each grid `u16`:
  metatile id bits 0-9, **collision bits 10-11 (`0x0C00`)**, elevation 12-15. A
  player at map `(x, y)` is at buffer index `(x+7) + (y+7)*Xsize` (the border is
  `MAP_OFFSET = 7`). Found by **scanning RAM, not trusting a published address**,
  then verified: `collision == 0` predicted real move success **60/60** on a
  random walk. This is the source for the local walkability grid fed to the
  policy (see `state.py._read_local_walkable`).
- **Map connections live in `gMapHeader` at `0x02036DFC`** (decomp `struct
  MapHeader`). Its `connections` field at **+0x0C** points into ROM to a
  `MapConnections { s32 count; MapConnection* }`, each `MapConnection { u8
  direction; u32 offset; u8 mapGroup; u8 mapNum }` naming a neighbouring map and
  the direction to it: **1=S, 2=N, 3=W, 4=E**. Another FIXED, stable EWRAM
  global. Found by scanning; verified against real geography (Route 2 -> N Pewter
  City, S Viridian City; Pallet -> N Route 1, S Route 21). These are OVERWORLD
  route/city links only, NOT building/gate warps. Source for goal-bearing
  (`state.py.read_connections`, `harness._annotate_bearing`).

Gen 3 text: `0xBB..0xD4 = A-Z`, `0xD5..0xEE = a-z`, `0x00 = space`, `0xFF`
terminates. Species indices match National Dex for #1-251.

---

## 3. Input timing

### Battle menus

The battle menu is a 2x2 grid with the cursor starting on FIGHT:

```
▶FIGHT    BAG
 POKéMON  RUN
```

Directional input in a battle moves that cursor, **not the player** - which
is why a walker that only presses B and directions stays stuck indefinitely,
and why any movement probe run on a state that happens to be mid-battle reads
as completely frozen.

**Do not count keypresses blind to reach it.** The intro ("Wild PIDGEY
appeared!", "Go! MANKEY!", plus the send-out animation) varies in length
between encounters, and any press landing during it is eaten advancing text.
Screenshotting one encounter every 5 presses showed the menu appearing at 30;
another encounter was still on "Go! MANKEY!" at the same count.
`BATTLE_MENU_PRIMING_PRESSES = 30` is the measured floor, not a guarantee -
both `escape_battle` and `attempt_catch` retry on top of it.

The in-battle bag opens on **ITEMS** (potions, antidotes). Pocket order is

```
ITEMS  ->  KEY ITEMS  ->  POKé BALLS
```

so reaching the balls takes **two** right presses. One lands on KEY ITEMS,
where A selects a Teachy TV and throws nothing.

Where a real signal exists, prefer it to a key sequence: `attempt_catch`
detects whether a throw happened by watching the bag's ball count drop, and
retries when it has not.

### Movement

**`action_hold_frames` must be 16.** This is not a tuning preference.

A FireRed walk cycle is 16 frames. A press that spans it queues a second step.
Measured tiles moved per press, 24 trials per setting, in an open room:

| hold | release | 0 tiles | 1 tile | 2 tiles |
|---|---|---|---|---|
| 8 | 12 | — | **100%** | — |
| 12 | 12 | — | **100%** | — |
| **16** | **6** | — | **100%** | — |
| 20 | 6 | 46% | 46% | 8% |
| 24 | 6 | 50% | — | 50% |
| 32 | 6 | 50% | — | 50% |

At `hold=24` a press **never** moves exactly one tile. Every FireRed experiment
before this was measured through an action channel where half of all inputs
did nothing and the rest jumped two tiles - which breaks coordinate tracking
in tooling and the action→outcome mapping the policy learns from.

Two related mechanics that survive the fix:

- A press of a **new** direction only turns the character. The step comes on
  the next press. Any code that probes "can I move this way?" must retry.
- `boot_to_game` proves control with a **round trip** - move one tile, step
  back, require both. Naive checks give false positives: SaveBlock is
  populated while still on the title screen, and the "Previously on your
  quest…" recap walks the player on its own.

**The release/skip frames are NOT load-bearing - trim them for training.**
Only the 16 hold frames matter; `action_release_frames` and `frame_skip` are
idle frames after the button is released. Measured on the encounter-free Pallet
Town corridor (`scripts/_frame_trim_check.py`), hold fixed at 16:

| hold | release | skip | frames/action | 1-tile | torn reads | coord tears |
|---|---|---|---|---|---|---|
| 16 | 6 | 4 | 26 | 100% | 0 | 0 |
| 16 | 2 | 0 | **18** | **100%** | 0 | 0 |

200 continuous presses each, plus 200 press+double-read cycles on the *party-5*
Route 2 state (species stayed `[56,10,4,14,25]`, 0 out-of-range). End-to-end
that is **1.41x** faster (59.8 → 84.1 movement steps/sec). Applied to the
training configs (`firered_pure_rl.json`, `firered_newgame.json`) only; the
watch demo and the `ab/` eval configs keep 6/4 - action *semantics* are
identical (1 tile/press either way) so eval numbers stay comparable, and the
demo keeps its smoother idle.

**Disabling video rendering is a near-null lever - do not bother.** mGBA's
software renderer is not a meaningful part of `run_frame`; the ARM core is.
`gba.video.frameskip` and `GBAVideoDummyRendererCreate` both gave only
**~1.05-1.13x** (1684 → ~1900 fps), not the 1.5-2x guessed. Measured, not
assumed - the frame trim above is the real cheap win, not the render skip.

---

## 4. Reward system

Bundles are resolved by location name. `map_name` (no coordinates) is for
resolution and `location_changed_to`; `location` (with coordinates) is display
only - keying on it makes location tests fire every step.

**`location_changed_to` is the largest group** (334 of 632 tests). Targets come
from the strategy guide, which names places as a reader would. Three
resolution layers in `unit_tests.py`:

1. Anchored prefix - `MT MOON` matches `MT MOON 1F`, but `ROUTE 2` must not
   match `ROUTE 22`.
2. `LOCATION_ALIASES` - the guide's name for one specific map
   (`OAKS LABORATORY`, `BILLS HOUSE` → the Sea Cottage, `CELADON MANSION` →
   Condominiums, `GAME CORNER B1` → the Rocket Hideout).
3. `LOCATION_CLASSES` - targets naming a *kind* of map. "Enter a Pokémon
   Center" is a real objective and FireRed has 20+; these match on substring.

`LOCATION_NOT_A_PLACE` excludes extraction artifacts (`WATER AREAS`,
`ROUTES 1718`, `BLOCKED BY THIRSTY GUARDS`) so they stop counting as gaps.
Coverage: **331 of 334 reachable, 3 excluded, 0 unreachable.**

Several `POKMON` / `POK` spellings in those tables are not typos - `normalize()`
strips the accent from "POKéMON" and the extraction lost it inconsistently.

### The recurring defect class

**A persistent condition wired to a `once: False` test.** The score then
depends on how long the condition happens to last, not on what the agent did.
This has appeared three times:

| test | symptom | fix |
|---|---|---|
| `pokemon_evolved` | compared species **by slot**, so any party reorder scored +20; the agent farmed it (Tier 3 income 40→100→220→480 per quarter while movement fell) | compare multisets |
| `whiteout` | `all_fainted` is a *state*; charged −50 **per step** while fainted, and the player cannot move during a whiteout. Two of 15 seeds lost a single window at −3452 and −2702, dragging a whole experiment's mean from +0.007 to −0.047 | edge-triggered, latched until the party recovers |
| `coords_same` | fired every step of a stall | once per stall, re-armed on movement |

`stuck` (−0.5) and `step_cost` (−0.01) are also `once: False` but intentionally
per-step and small. **Audit any new `once: False` test on this basis.**

### Checkpoints

Credited by **set membership**, not a high-water id. Checkpoints are not
ordered by difficulty from an arbitrary save: the mid-game state satisfies
1, 3, 4 and 7 at step 0, and skipping every id below the high-water mark made
2 (Viridian City), 5 (Viridian Forest) and 6 (Pewter City) permanently
unreachable. Across 27 runs all three maps were visited and none of the three
ever fired.

`checkpoints_reached` is a **count**, and `checkpoint_ids` records which.
Reading the highest id overstated progress nearly two-fold.

---

## 5. Start states

| | `firered_start.state` | `firered_newgame.state` |
|---|---|---|
| location | ROUTE 2 (5, 6) | PALLET TOWN (4, 10) |
| party / badges | 5 / 1 | **0 / 0** |
| checkpoints free at step 0 | 4 (ids 1, 3, 4, 7) | **none** |
| Tier 3 in scope | 3, none reachable | **4, incl. `got_starter_pokemon` (+50)** |

The mid-game save undermines the curriculum: four checkpoints are already met
and Pewter City's only Tier 3 objective ("defeat Brock") is already done. The
new-game state is the cleaner basis.

**From the new-game state the agent reaches Oak's lab and obtains a starter
in 5 of 5 seeds** (Bulbasaur, level 5, at steps 1750 / 4250 / 8500 - the
variation is what shows it is the agent's own exploration and not a scripted
freebie). That is the first legitimately earned checkpoint and the first
non-zero Tier 3 in the project.

Note the mid-game save carries only **2 Poké Balls**, so an agent gets two
throws before it must buy more. The new-game save has none at all, so the
catch path cannot fire there until the agent acquires some.

### Catching

`auto_escape_battles` alone made Tier 3 structurally unreachable: those tests
are almost all `party_size_increased`, and a party never grows if every
encounter is fled. `_handle_battle` now asks per encounter whether catching
would pay - a wild battle, an unfired Tier 3 catch test in scope on this map,
and a ball in the bag - and only then stays in. Otherwise it flees as before.
The gate is deliberately narrow; a broad reading would stop the agent fleeing
anything, which is what auto-escape exists to prevent.

Measured over 8 deterministic encounters: 12 balls thrown, 2 caught. A ~17%
hold rate is the game's own catch formula for a full-HP target with a plain
Poké Ball. `[CATCH] Caught a Pokemon` has also been observed firing inside a
real harness run.

**But Tier 3 still reads 0.00 in most full runs**, and it is worth being
clear why, because "reachable" and "reached" are not the same thing. Three
things multiply against it:

- the mid-game save carries **2 balls**, so an agent gets ~2 throws total;
- each throw holds ~17% of the time;
- the agent usually walks out of Route 2's grass into Pewter City within a
  few hundred steps, and Pewter City has no wild encounters.

Across 9 post-fix runs of 20k steps, none caught anything. The mechanism is
verified and the structural block is gone; the remaining barrier is supply
and exploration. Buying balls at the Pewter City Mart is the obvious next
step, and it needs a shopping action path that does not exist yet.

**A full party is excluded from the catch path deliberately.** With six in
the party the game refuses the throw *without consuming a ball*, which makes
the "did the ball count drop?" signal ambiguous, and the retry loop then
burns ~250 presses per step forever. Two of three runs hung outright on this
before it was gated.

**Never save a start state mid-battle.** The originally shipped one was
captured with `in_battle=True`, `battle_type=4`, lead Pokémon on 9 HP - every
run opened by fleeing, and any direct movement probe read as frozen because
directional input drives the battle menu. `make_start_state.py` now escapes
first and refuses to save unless the player can actually move.

**Starting indoors is not viable.** A random policy does not find doors -
measured on the Viridian Forest gatehouse: 700 steps, 200 of them moves, all
inside one room. `make_new_game_state.py` therefore searches its way out of
the player's house. That search only became reliable once `hold=16` guaranteed
single-tile movement; the decomp warp coordinates tried first were wrong
(the 2F staircase is not at (7,1), and (7,1) is not even reachable).

---

## 6. Open questions

**Does training improve the policy? Yes — robustly on exploration, more
softly on reward.**

The paired trained-vs-untrained evaluation, at 200k training steps (~2,000
`train_step` calls), across **three** independently-trained policies × 6
evaluation seeds each (18 pairs), catching disabled, ε=0, on the fixed
Route 2 start:

| metric | mean | t | p | positive |
|---|---|---|---|---|
| **movement delta (pooled)** | **+497.6** | 8.26 | **7e-7** | **17/18** |
| **reward delta (pooled)** | **+64.2** | 2.91 | **0.010** | 13/18 |

| per policy | reward Δ (p) | movement Δ (p) |
|---|---|---|
| seed 42 | +46.0 (0.27) | +513 (**2e-5**) |
| seed 43 | +135.6 (**0.017**) | +748 (**1e-4**) |
| seed 44 | +11.0 (0.63) | +232 (**0.027**) |

**Movement is the robust, replicated finding.** All three policies move
significantly more than random init — 17/18 pairs pooled, and each policy
significant on its own. Movement is what the guide's navigation rewards pay
for, and it does not depend on capture RNG or reward-window edges, so it is
the cleanest signal.

**Reward is real but policy-dependent.** Pooled p = 0.010, but carried mainly
by seed 43; seeds 42 and 44 are individually non-significant on reward. The
defensible claim is therefore narrower than "the agent learns": *training
reliably teaches exploration, and improves reward accumulation on average
though unevenly across policies.*

Sampling discipline mattered here. At two policies (12 pairs) the reward
delta read +90.8; the third policy pulled it to +64.2 — the fourth time in
this work that extending the sample moved a result toward the null. Movement
strengthened under the same scrutiny; reward got appropriately humbler.

**This overturns the earlier null.** At 20k steps the same evaluation read
−9.1, p = 0.77 — a clean null. But 20k steps is only ~200 `train_step` calls,
essentially an untrained network. 200k gives 2,000, and the sign flips to
significant. The "does not learn" verdict was measuring undertraining, exactly
as the train-call arithmetic predicted. **Do not cite any learning result
from a 20k-step run.**

Honest caveats: seed 42's reward delta alone is not significant (p = 0.27);
the pooled reward result leans on seed 43, and two trained policies is a small
base. And this measures reward accumulation and exploration, not game
*completion* — the agent collects dense shaping rewards better, it does not
finish anything.

**`normalize_advantage` is separately confirmed harmful** (−124.7, t = −3.61,
p = 0.015 at 20k, movement collapsing 889 → 35). Keep it off. The plausible
missing-baseline hypothesis was tested and falsified.

Reproduce with the shipped evaluation, which disables catching, exploration
and learning so only the weights vary:

    python scripts/eval_policy.py runs/<id>_policy.npz 2500 6 Around fifteen distinct measurement defects have been fixed, and each time
the learning question came back "no" or "unclear" for a different reason. The
recurring finding was that the *instrument* was being measured, not the
agent. By area:

| area | defects |
|---|---|
| policy | inverted REINFORCE sign; `map_id / 255` encoding; unclamped `hp_fraction` |
| reward tests | slot-indexed `pokemon_evolved`; per-step `whiteout`; `coord_in_region` with no transition guard; `level_increased` with no high-water mark; the catch-reward swallow |
| state reading | torn species reads on battle-start frames |
| input / emulator | `action_hold_frames=24`; start state saved mid-battle; catch-path hang on a full party |
| bookkeeping | high-water checkpoint ids (3 symptoms); `auto_escape_battles` never read by `from_dict`; incomplete `reset_episode` |

Two rules earned the hard way:

- **Never report a trend from fewer than ~10 seeds.** This has now bitten
  three times: a 3-seed result of +0.0143 (3/3 positive) fell to +0.0070
  (6/9) and then negative at n=15 once two seeds hit a reward bug; and a
  6-pair paired result of −25.7 (5/6 negative) became −9.1 (3/9) at n=9.
  Every one of those small samples looked convincing at the time.
- **Prefer paired evaluation to within-run trends.** The within-run metric
  cannot separate policy improvement from the agent wandering somewhere
  richer, and it disagreed with the paired test on sign.

**In-battle steps are expensive, and deterministic runs pay it hardest.**
`escape_battle` retries up to 8 times and re-primes 30 B presses on each, so
a single in-battle step can cost ~3,500 emulator frames. An exploring run
wanders out of the grass and rarely notices; an ε=0 evaluation walks back
into the same tile and grinds. One paired evaluation produced 13 progress
lines in 87 minutes at 99% CPU. Priming once per battle rather than per
attempt is the obvious fix.

**`reset_episode()` is never called.** `fired_once` is therefore permanent for
a whole run. Whether episodes exist at all in this design is undecided.

**Cross-bundle `once` id collisions — a semantics decision, not a clear bug.**
`fired_once` is keyed on the bare test id, and 58 `once` ids appear in more
than one bundle, so firing one permanently suppresses its namesakes. Two
groups, and they pull in opposite directions:

- **23 are genuine milestones** (`reached_saffron_city`, `got_*`, `battle_*`).
  Bare-id dedup is *correct* here — you reach Saffron City once, however many
  bundles reference it.
- **35 are location-scoped events** (`exited_to_pokemon_center_interior` in 5
  bundles, `exited_to_route_5` in 3). Each shares both id *and* a class-match
  target, so exiting any one Pokémon Center once suppresses the reward for
  exiting every other Center for the rest of the run. This under-fires, so it
  deflates measured Tier 2 rather than inflating it — the safe direction.

Keying on `(bundle_key, id)` fixes the second group but *breaks* the first
(a milestone would then pay once per bundle that mentions it). The real fix
is to split the id namespaces — scope the `exited_to_*`/`entered_*` events
per bundle while leaving milestones global — which is a generator change in
`tools/`, not a one-line key swap. Left undone deliberately: it changes the
reward landscape, and should not land in the middle of an experiment that is
measuring learning against the current landscape.

**Badges 2-8 unverified.** Only badge 1 (flag `0x820`) has ever been observed;
the consecutive-flag assumption is untested.

**`dialog_changed` is unsupported.** FireRed's dialog text was never located in
memory; the test returns False and is recorded in `unsupported_types`.

**`agent/` and `web/` are Red/PyBoy/binjgb legacy** and inconsistent with
`lab/`, but they are *not* dead code - `agent/` is imported by `main.py` and
`web/` is a working 25-file browser UI. Decision taken: leave them alone.
They work for the Red/PyBoy path they were built for; just do not assume they
support FireRed.

## 7. Testing

`lab/tests/test_regressions.py` covers every defect in this document. It is
pure logic over `GameState`, so it needs no emulator and no ROM:

```bash
pip install pytest && pytest lab/tests
# or, in the lab image, which has no pytest:
docker run --rm -v "<LAB>:/app" -w /app tesserack-lab:gba python tests/test_regressions.py
```

The suite was validated by **mutation**, not by passing: reintroducing four
of the bugs (inverted gradient sign, slot-indexed evolution compare, per-step
whiteout, `map_id / 255` encoding) produces six failures. A suite that passes
but does not fail on the bug it names is worse than no suite.

**In-app GBA play would need a custom mGBA WASM build.** The published
`@thenick775/mgba-wasm` exports 50 functions, none of them memory access or
frame stepping (verified by parsing its export table). It would also need
COOP/COEP headers, which risks breaking WebLLM's cross-origin model downloads.

---

## 8. Training throughput

Finishing the game plausibly needs 1e7-1e8 steps, so wall-clock per step is a
first-class concern. Emulation is the entire bottleneck (`run_frame` ~1684 fps,
everything else is noise). Two levers landed:

**Frame trim (1.41x, applied).** See section 3 - `action_release_frames` 6->2
and `frame_skip` 4->0, hold fixed at 16. In the training configs only.

**Parallel emulators (`tesserack/vectorized.py`, ~6-7x).** mGBA's `run_frame`
is single-threaded C that holds the GIL, so threads cannot parallelize it. The
trainer runs **N worker processes**, each owning its own emulator and calling
`Harness.env_step` - the *same* method the serial loop uses, so battle handling
and the reward window cannot drift between the two paths - with policy weights
broadcast from a single central learner that pools all experience and runs
every gradient update via the unchanged `PolicyNetwork.train_step`. Workers only
act; the learner alone trains. Collection is synchronous and batched (A2C-style):
each round freezes the weights, every worker runs K steps, then the learner
ingests N*K experiences and trains.

Measured steps/sec vs N on the encounter-free Pallet corridor (so the curve is
parallel scaling, not battle-length noise), i5-12600K (6 P-cores / 4 E-cores,
16 threads), `scripts/train_vectorized.py bench`:

| N | steps/sec | speedup | efficiency |
|---|---|---|---|
| 1 | 100 | 1.0x | 100% |
| 4 | 337 | 3.4x | 85% |
| 6 | 450 | 4.5x | 75% |
| 10 | 621 | 6.2x | 62% |
| 14 | 712 | 7.2x | 51% |
| 16 | 720 | 7.2x | 45% |

Near-linear to the 6 physical P-cores, then diminishing returns as E-cores and
hyperthreads add throughput at falling efficiency. **N=10 (6.2x) is the
practical pick** - it leaves headroom and sits before the plateau. Stacked with
the frame trim that is **~10x over the original serial harness** (~60 -> ~620
movement steps/sec). A full 200k-step run finishes in ~6 min (was hours).

**A synchronous barrier was the wrong design - measure the real workload.** The
first cut collected in rounds and waited for ALL N workers before training. That
bench (Pallet, uniform step cost) read a clean 6-7x, and then FELL OVER on real
Route 2: **4.7 steps/sec** (worse than one serial process), because battles cost
35-120x a step and one battle-bound worker idled the other nine every round; and
a single worker that hung (native mGBA spinning on a pathological state, one core
at 100% for 4h) froze the barrier forever. The fix is ASYNC collection - workers
stream fixed-size chunks into a shared queue, the learner trains on whatever
arrives and never waits on any worker, a watchdog restarts any worker silent
> `hang_timeout` (60s), and `faulthandler` dumps the traceback of a stall before
the kill. Same Route 2 workload, async: **198 steps/sec at the grass-heavy start,
~570 sustained** (~42x the barrier). Two shutdown gotchas fixed: pin BLAS threads
to 1 before numpy import; and `cancel_join_thread()` every queue at teardown or
the process hangs at 0% CPU with its work already done (a cmd_q feeder thread
blocks flushing weight broadcasts to a stopped worker).

**Does the async path learn as well as serial? Movement yes, reward comparable.**
Three vectorized policies x 6 eval seeds (18 pairs), same `eval_policy.py` as the
serial baseline:

| signal | vectorized (async) | serial baseline |
|---|---|---|
| movement | +477.8, t=4.51, 17/18 | +497.6, t=8.26, 17/18 |
| reward | +42.8, t=1.66, 11/18 | +64.2, t=2.91 (p=0.010), 13/18 |

Movement - the robust replicated signal - is a dead match. Reward is positive and
the same order of magnitude with the same policy-dependent scatter (per policy
-4.5 / +103.5 / +29.6, echoing serial's one-null-one-strong pattern); it lands
just short of significance at n=18 (p~0.11). The ~21-point gap is inside the
sampling noise (sd~110), so async is statistically indistinguishable from serial
on reward. Learning is validated.

**The reward gap is NOT weight staleness - measured and ruled out.** Tightening
the actor's view of the learner (weight broadcast 2s->0.5s, chunk 16->8) was
tested as a 3-policy A/B: pooled reward went +42.8 -> +55.6, a +12.8 nudge that
is well inside the noise (the difference of two 18-sample means at sd~100 has
SE~35), and the per-policy means simply RESHUFFLED (the null policy moved from
seed 42 to a different draw) because async worker scheduling is non-deterministic
- same seed, different policy. All three configs (loose, tight, serial) are one
indistinguishable "+40 to +65, huge variance" cloud. Conclusion: the async
harness learns reward as well as serial; no sync fix is warranted, and tighter
sync costs nothing on throughput (441-545 steps/sec) but buys no proven gain.

Two implementation notes worth keeping: (1) BLAS threads MUST be pinned to 1
(`OPENBLAS_NUM_THREADS=1` etc., set in the launcher *before* numpy imports) or N
processes each spin a full BLAS pool and oversubscribe the cores - the matmuls
are tiny (96x128) so BLAS parallelism only hurts. (2) The pooled buffer stores
each worker's K experiences contiguously; at the shipped `n_step=1` the n-step
return never slices across a worker seam, but a future `n_step>1` vectorized run
must add per-worker episode boundaries (see the note in `vectorized.py`).

### Algorithm & state features (measured, adopted)

All A/B'd the same way as the learning result (3 policies x 6 eval seeds = 18
pooled pairs, `eval_policy.py`). `firered_pure_rl.json` now enables both:

| config | pooled reward Δ | t | positive |
|---|---|---|---|
| plain REINFORCE | +42.8 | 1.66 | 11/18 |
| + value baseline (critic) | +76.4 | 3.18 | 13/18 |
| + sparse walkability grid | +128.2 | 3.60 | 14/18 |
| + feature memory (visited patch + novelty) | **+242.9** | **5.57** | **17/18** |

- **Value baseline** (`use_value_baseline`, `policy.py`): a learned `V(s)`
  sharing the hidden trunk; the policy trains on advantage = return − V(s), the
  state-dependent version of the batch-centring that was measured harmful. Best
  config, own-significant; its margin over plain is within noise at n=3. **`n_step>1`
  was REFUTED** (−2σ) - the reward is dense and immediate, so short-horizon
  credit is correct; lengthening it credits an action for rewards it didn't cause.
- **Walkability grid** (`use_collision_grid`): a local obstacle patch from VMap
  (§2) in the state vector's tail slots, so the policy can SEE walls instead of
  navigating blind on (x, y). Best-performing and uniquely CONSISTENT arm (no
  weak policy draw, unlike every other config). **Encode obstacles SPARSELY**
  (wall=1, open=0): the first cut used walkable=1, which in open areas is an
  all-1 patch that dominated the hidden layer (contribution 0.525 vs 0.298) and
  froze the policy at ε=0 (movement ~1000 → ~50). Inverting to a sparse
  wall-lights-up patch fixed it (movement restored, +128.2). The grid flag is
  persisted in the policy `.npz` and restored on load, or eval runs it blind.
- **Feature memory** (`use_visited_grid` + `novelty_reward`, `state_dim`=128):
  a per-run visited-set -> a local visited patch (slots 60..84) + a +0.1 bonus
  for stepping on a new tile. Biggest single jump, and the only feature to
  SIGNIFICANTLY beat its baseline (+242.9 vs the grid's +128.2, ~2 sigma). The
  visited patch goes dense in explored pockets (unlike sparse walls), so it is
  **scaled x0.3** or it dominates and freezes exactly as the walkable grid did.
  The two halves are **SYNERGISTIC, and both are required**: a 2x2 ablation
  (3 policies each) found feature-only +105 but UNSTABLE (per-policy +399 / +104
  / -189, one frozen) and novelty-only +111 (~ baseline, noisy) - neither beats
  the plain grid alone, only the combination (+243, 17/18) is strong and stable.
  The feature makes the reward actionable; the reward makes the feature worth
  using and stabilises training. novelty_reward is a deliberate exploration
  scaffold OUTSIDE the guide thesis (the guide still defines the objectives).
