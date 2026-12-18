# Project LARP: an LLM + RL agent that plays Pokémon FireRed

**Can a language model turn a written strategy guide into game commands well enough to beat the game?**

Project LARP is my attempt to find out and make it work. An autonomous agent plays Pokémon FireRed (GBA) on a real emulator core using only normal controller input: no RAM writes, no teleports, no edited party stats. A local LLM reads the guide's current objective alongside live game state and issues tasks (`navigate | Cerulean Gym`, `battle | Misty`); a RAM-grounded navigator and a learned policy carry them out, check the result against memory, and replan on failure.

> Built on [sidmohan0](https://github.com/sidmohan0)'s open-source Pokémon Red agent framework. This branch (`firered-gba-support`) ports it to the Game Boy Advance and FireRed, which is where my work lives.

<!-- TODO: GIF or 20-second clip of the Thunder Badge win (screenshots are in docs/assets) -->

## Results

| Milestone | Result |
|---|---|
| Badge 2 (Misty), uninterrupted | Won in 9,916 steps / 15 min (seed 42, 29 LLM calls) and again in 9,043 steps (seed 2024). Start: Pallet Town save with Badge 1. |
| Badge 2 → Badge 3 (Lt. Surge), uninterrupted | Won in 2,600 steps / 3.5 min with zero whiteouts: Bill, S.S. Ticket, Rocket, S.S. Anne Captain, teaching Cut, gym switches and Surge. |
| Training throughput | 200k-step run cut from hours to ~6 minutes (~10x) |
| Learning (trained vs. untrained policy) | Reward gain +243, positive in 17 of 18 paired evaluations with the best feature set |
| Test suite | 188 regression checks + 44 unit tests, validated by mutation testing |

Every win is checked by a separate script that reloads the final save, advances 120 neutral frames and confirms the badge count, so a transient memory read can't fake a result.

Each badge leg was won in its own uninterrupted run. A single run from Badge 1 straight through Badge 3 has not succeeded yet (0 of 4 seeds in a 15k-step batch; each stall has been diagnosed, and several are fixed). Badges after 3 are untested.

## How it works

```
 Strategy guide ──▶ LLM planner (Ollama) ──▶ task: "navigate | Route 25"
                                                │
       live RAM ◀── state reader ◀── mGBA ◀── navigator / battle policy / story executors
          │                                     ▲
          └──── memory-based success checks ────┘   (replan on failure)
```

- **Planner:** a local LLM (Ollama) picks the next task from the guide objective and the current game state.
- **Navigator:** a frontier planner over a RAM-derived walkability grid and the game's own map-connection table, with ledge handling and NPC-aware detours.
- **State-aware policy:** detects the current mode (exploring, battle, dialogue, menus, evolution scene) and only allows the actions that are valid there. In battle it scores moves by type effectiveness and damage, and respects in-game restrictions like Disable.
- **Rewards:** the guide is compiled into 632 deterministic "unit test" rewards (reach a map, get an item, win a fight), so progress is defined by the guide, not hand-tuned heuristics.

## Engineering highlights

### Reverse-engineered memory map
No usable GBA memory map existed for this, so I built one by scanning live RAM and checking it against the [pret/pokefirered](https://github.com/pret/pokefirered) decompilation. Several published addresses turned out to be wrong.

- SaveBlock pointers move every frame (Gen 3 anti-cheat DMA), so every read re-resolves them.
- Party data is encrypted in 4 substructures whose order depends on the Pokémon's ID; reads on battle-start frames can tear, so they are range-checked.
- Map bank and map number are the reverse of community docs; money sits at a different offset and is XOR'd with a security key.
- Found the collision grid (`VMap`) and the map-connection table by RAM scan. Collision bits predicted real movement 60/60 times.
- Full map and the traps in each field: [docs/FIRERED.md](docs/FIRERED.md).

### Input timing, measured
A FireRed step is 16 frames. Holding a button 24 frames (the inherited default) moved 0 or 2 tiles, never 1, which silently broke every earlier experiment. I measured it across 24 trials per setting, set the hold to 16 frames, and trimmed idle frames for another 1.41x.

### Async multi-process trainer
mGBA's emulator loop holds Python's GIL, so threads don't help. `lab/tesserack/vectorized.py` runs **10 emulator worker processes** that stream experience to one central learner. The first synchronous design collapsed on real routes (battles cost 35 to 120x a normal step, and one hung emulator froze everything), so collection became asynchronous and a watchdog restarts hung workers.

| Workers | Steps/sec | Speedup |
|---|---|---|
| 1 | 100 | 1.0x |
| 6 | 450 | 4.5x |
| 10 | 621 | 6.2x |

Combined with the frame trim: ~60 → ~620 movement steps/sec (~10x).

### Learning A/B tests
Paired trained-vs-untrained evaluation, 3 independently trained policies × 6 seeds:

| Configuration | Reward gain | Positive pairs |
|---|---|---|
| Plain REINFORCE | +43 | 11/18 |
| + value baseline (critic) | +76 | 13/18 |
| + walkability grid | +128 | 14/18 |
| + visited-tile memory + novelty reward | **+243** | **17/18** |

Small samples flipped the sign of the result three times, so a trustworthy comparison needs ~10+ seeds. A 20k-step run is too short to say anything about learning.

### Measurement discipline
I found and fixed about fifteen measurement bugs (an inverted gradient sign, rewards that fired every step instead of once, a start state saved mid-battle, a move table with 93 of 173 entries wrong). Each has a regression test. To check the suite, I reintroduced four of the bugs and confirmed it fails.

## Running it

FireRed runs in the Python lab inside Docker (the `mgba` wheel doesn't bundle its native library).

```bash
docker build -t tesserack-lab:gba lab/
docker run --rm -v "$PWD/lab:/app" -w /app tesserack-lab:gba \
  python scripts/run_experiment.py configs/firered_pure_rl.json

# tests (no ROM or emulator needed)
docker run --rm -v "$PWD/lab:/app" -w /app tesserack-lab:gba python tests/test_regressions.py
```

You need your own legally obtained `Pokemon - FireRed.gba` (USA v1.0) in `lab/roms/`. ROMs and save states are not included. The Svelte app in `app/` can watch a lab run live over WebSockets (`--server`, port 8765).

## Repo layout

```
lab/tesserack/   agent: emulator wrapper, state reader, planner, navigator, battle, policy, trainer
lab/scripts/     experiments, evaluation, badge verification, probes
lab/tests/       regression and unit tests
lab/evidence/    write-ups and verification JSON for each milestone
docs/            FireRed memory map, milestone reports
app/             Svelte UI (live view over WebSockets)
```

## Credits

- Original Pokémon Red agent framework: [sidmohan0](https://github.com/sidmohan0).
- Game data and memory layouts cross-checked against [pret/pokefirered](https://github.com/pret/pokefirered).
- Emulation: [mGBA](https://mgba.io/).

