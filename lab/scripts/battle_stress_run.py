"""Live stress test for the battle executor (tesserack/battle.py) driven by
the real FRONTIER PLANNER against the real ROM - long horizon, multiple
seeds, from the mid-game Route 2 save state (party of 5, Boulder Badge
already earned), so it pushes into Mt Moon and beyond and racks up real
trainer battles.

    python scripts/battle_stress_run.py [steps] [seeds] [config]

Built on scripts/frontier_run.py's harness/watchdog plumbing, with battle
instrumentation layered on top (frontier_run.py itself is left untouched):

  - Every choose_move_index call is intercepted (by wrapping the
    battle.choose_move_index attribute the harness calls through) and logged:
    attacker/defender species, level, HP, the chosen move's id/type/power/
    accuracy/PP, and whether context (KO-securing) was active. A move chosen
    with 0 PP remaining is flagged as a hard bug.
  - Trainer-battle turns are counted per episode (each turn is one call to
    Harness._handle_trainer_battle while state.in_battle stays true); a
    single trainer battle running an abnormal number of consecutive turns
    without any HP changing on either side is flagged as a possible hang,
    distinct from a legitimate multi-pokemon gym fight.
  - A whiteout (battle.active_slot(party) is None - every party member
    fainted) is logged with the state right before it, so its cause can be
    read back from the move-choice log.

Writes a full JSONL move-choice log plus a text summary to lab/runs/.
"""
import json
import sys
import time
from pathlib import Path
from multiprocessing import get_context
from queue import Empty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
CONFIG = sys.argv[3] if len(sys.argv) > 3 else "configs/firered_pure_rl.json"
# frontier_run.py's own default (auto_escape_battles=True) flees every wild
# encounter, so choose_move_index is only ever exercised by trainer battles -
# and a first pass at this config (see lab/runs/battle_stress_full.log)
# showed the frontier planner stalling at Route 3 in all 3 seeds without
# triggering a single one. FIGHT_WILD=1 (default) fights wild encounters for
# real too - Harness._handle_battle returns False when it neither catches nor
# flees, leaving state.in_battle True, and the driver loop below then routes
# that into _handle_trainer_battle exactly like a real trainer fight - so
# this is genuine battle-executor stress even confined to the early route.
# Pass 0 to restore the flee-everything behavior.
FIGHT_WILD = bool(int(sys.argv[4])) if len(sys.argv) > 4 else True
BASE_SEED = 3000

HANG_TIMEOUT = 60.0
BOOT_GRACE = 150.0
WALL_CAP = 55 * 60.0
HEARTBEAT_EVERY = 100
# A single trainer battle running this many consecutive turns with neither
# side's active HP changing is treated as a stuck loop, not a slow-but-real
# multi-pokemon fight (which always burns HP as it progresses).
STALL_TURN_LIMIT = 60

FORWARD_ROUTE = [
    "ROUTE 2", "VIRIDIAN FOREST", "PEWTER CITY", "ROUTE 3",
    "MT MOON 1F", "MT MOON B1F", "MT MOON B2F", "ROUTE 4",
    "CERULEAN CITY", "ROUTE 24", "ROUTE 25", "VERMILION CITY",
]
# Everything after the start map (ROUTE 2). Was fed to the planner one at a
# time via set_target(), on the theory that the checkpoint-ladder fallback
# needed help staying ahead of a stall in Pewter City Gym (2026-08-31, first
# live run: 0 explicit targeting, planner.act()'s own fallback wasted ~5000/
# 6000 steps circling the gym's already-explored tiles instead of reaching
# Mt Moon). That diagnosis turned out to be WRONG, and the "fix" actively
# harmful: explicitly set_target(VIRIDIAN FOREST) forces _explicit_target
# non-None, which bypasses _forward_target()'s checkpoint-ladder fallback
# entirely - reintroducing a SEPARATE, real bug the fallback alone does not
# have (see firered-choose-goals-tier-fix memory / test_forward_target_
# prefers_an_unneeded_earlier_checkpoint_over_a_closer_later_one): this old
# hand-built fixture starts in Route 2's north half, which already borders
# Pewter City directly, no forest needed - but staging VIRIDIAN FOREST as an
# explicit target forces an unnecessary detour into it anyway. Confirmed
# live: with NO targeting at all (removed below), the SAME seed reaches
# Pewter City in ~12 steps and Route 3 by ~73 instead of detouring backward
# into Viridian City. TARGET_ROUTE / set_target deliberately removed - the
# checkpoint-ladder fallback alone is correct here. The original Pewter Gym
# stall this was meant to fix is real but separate (see the memory above)
# and still open.


def _depth(maps):
    idx = -1
    for i, name in enumerate(FORWARD_ROUTE):
        if name in maps:
            idx = i
    return idx


def _episode(seed, steps, config, q, log_path, fight_wild):
    import random
    import numpy as np
    from tesserack.config import ExperimentConfig
    from tesserack.harness import Harness
    from tesserack.frontier import FrontierPlanner
    from tesserack import battle

    # ---- instrument choose_move_index without touching battle.py itself ----
    real_choose = battle.choose_move_index
    move_log = open(log_path, "w")
    call_count = [0]
    zero_pp_bugs = [0]

    def logged_choose(attacker_moves, attacker_types, defender_types,
                       attacker_level=None, defender_hp=None):
        idx = real_choose(attacker_moves, attacker_types, defender_types,
                           attacker_level=attacker_level, defender_hp=defender_hp)
        call_count[0] += 1
        mid, pp = attacker_moves[idx] if idx < len(attacker_moves) else (None, None)
        bug = pp is not None and pp <= 0 and any(p > 0 for _m, p in attacker_moves[:4])
        if bug:
            zero_pp_bugs[0] += 1
        mdata = battle.MOVE_DATA.get(mid)
        rec = {
            "n": call_count[0], "slot": idx, "move_id": mid, "pp_left": pp,
            "move_type": mdata[0] if mdata else None,
            "move_power": mdata[1] if mdata else None,
            "move_acc": mdata[2] if mdata else None,
            "attacker_types": attacker_types, "defender_types": defender_types,
            "attacker_level": attacker_level, "defender_hp": defender_hp,
            "zero_pp_bug": bug,
        }
        move_log.write(json.dumps(rec) + "\n")
        return idx

    battle.choose_move_index = logged_choose
    # harness.py calls `battle.choose_move_index(...)` (attribute lookup at
    # call time via `from . import battle`), so patching the module attribute
    # is enough to intercept every real call the harness makes.

    cfg = ExperimentConfig.from_file(config)
    cfg.max_steps = steps
    cfg.save_checkpoints = False
    cfg.seed = seed
    cfg.catch_when_rewarded = False    # never bother attempting a catch
    cfg.auto_escape_battles = not fight_wild   # fight_wild=True: fight everything

    random.seed(seed); np.random.seed(seed)
    h = Harness(cfg, enable_server=False)
    planner = FrontierPlanner()
    planner.load_cache()   # pure map topology - safe to reuse across seeds/runs
    q.put(("start", seed))

    def act_and_settle(action):
        before = (prev.player_x, prev.player_y)
        h.emulator.press(action, hold_frames=cfg.emulator.action_hold_frames,
                         release_frames=cfg.emulator.action_release_frames,
                         frame_skip=cfg.emulator.frame_skip)
        s = h.state_reader.read()
        for _ in range(6):
            if (s.player_x, s.player_y) != before:
                break
            h.emulator.step(8)
            s = h.state_reader.read()
        return s

    seen = set()
    prev = h.state_reader.read()
    stuck = 0
    wild_fled = 0
    trainer_battles = 0
    wild_battles_fought = 0
    trainer_turns_total = 0
    whiteouts = []
    hangs_in_battle = []
    in_trainer_battle = False
    battle_turn_count = 0
    battle_start_step = None
    battle_is_trainer = None
    last_hp_signature = None
    stall_run = 0

    for i in range(steps):
        if h._handle_battle(prev):          # wild: caught, or fled (fight_wild=0)
            wild_fled += 1
            prev = h.state_reader.read()
            q.put(("heartbeat", seed, i))

        if prev.in_battle:
            # Same stale-in_battle watchdog _navigate_step uses (extracted
            # to Harness._battle_watchdog 2026-08-31 specifically so this
            # script gets it too - it used to call _handle_trainer_battle
            # unconditionally here, with nothing to catch a battle whose
            # RAM flag never clears even though the screen is already back
            # in the ordinary overworld). Once latched stale, treat this
            # exactly like the battle actually ending: fall through to the
            # else branch below instead of calling _handle_trainer_battle
            # again on a battle that is already over.
            prev = h._battle_watchdog(prev)

        if prev.in_battle and not h._battle_stale:
            if not in_trainer_battle:
                in_trainer_battle = True
                battle_is_trainer = prev.is_trainer_battle
                if battle_is_trainer:
                    trainer_battles += 1
                else:
                    wild_battles_fought += 1
                battle_turn_count = 0
                battle_start_step = i
                stall_run = 0
                last_hp_signature = None
            hp_sig = (
                tuple(p.current_hp for p in prev.party),
                tuple(p.current_hp for p in prev.enemy_party) if prev.enemy_party else (),
            )
            if hp_sig == last_hp_signature:
                stall_run += 1
            else:
                stall_run = 0
            last_hp_signature = hp_sig

            prev = h._handle_trainer_battle(prev)
            battle_turn_count += 1
            trainer_turns_total += 1

            if stall_run >= STALL_TURN_LIMIT:
                hangs_in_battle.append({
                    "seed": seed, "step": i, "battle_start_step": battle_start_step,
                    "turns_so_far": battle_turn_count, "is_trainer": battle_is_trainer,
                })
                q.put(("hang_in_battle", seed, i, battle_turn_count))
                stall_run = 0  # keep going, just flag once per window

            if battle.active_slot(prev.party) is None:
                whiteouts.append({
                    "seed": seed, "step": i, "battle_start_step": battle_start_step,
                    "turns": battle_turn_count, "is_trainer": battle_is_trainer,
                    "party": [
                        {"species": p.species_name, "level": p.level,
                         "hp": p.current_hp, "max_hp": p.max_hp}
                        for p in prev.party
                    ],
                })
                q.put(("whiteout", seed, i))

            stuck = 0
            q.put(("heartbeat", seed, i))
            continue
        else:
            if in_trainer_battle:
                in_trainer_battle = False
                q.put(("battle_done", seed, i, battle_turn_count))

        if prev.map_name not in seen:
            seen.add(prev.map_name)
            q.put(("map", seed, i, prev.map_name))
        # No explicit set_target: the checkpoint-ladder fallback alone is
        # correct here (see the module-level comment above TARGET_ROUTE's
        # old definition for why explicit staging was actively harmful).
        action = planner.act(prev, h.state_reader)
        nxt = act_and_settle(action or "up")
        if (nxt.player_x, nxt.player_y) == (prev.player_x, prev.player_y):
            stuck += 1
            if stuck >= 3:
                nxt = h._clear_stuck_dialog(nxt)
                stuck = 0
                q.put(("heartbeat", seed, i))
        else:
            stuck = 0
        prev = nxt
        if i % HEARTBEAT_EVERY == 0:
            q.put(("heartbeat", seed, i))

    move_log.close()
    q.put(("done", seed, {
        "maps": len(seen), "wild_fled": wild_fled,
        "trainer_battles": trainer_battles, "wild_battles_fought": wild_battles_fought,
        "trainer_turns": trainer_turns_total,
        "whiteouts": whiteouts, "hangs": hangs_in_battle,
        "choose_move_calls": call_count[0], "zero_pp_bugs": zero_pp_bugs[0],
    }))
    planner.save_cache()
    h.emulator.close()


def _run(seed, steps, config, runs_dir, fight_wild):
    ctx = get_context("fork")
    q = ctx.Queue()
    log_path = runs_dir / f"battle_stress_moves_seed{seed}.jsonl"
    p = ctx.Process(target=_episode, args=(seed, steps, config, q, str(log_path), fight_wild), daemon=True)
    p.start()
    res = {"seed": seed, "maps": [], "last_step": 0, "hung": False,
           "booted": False, "summary": None, "log_path": str(log_path)}
    last = time.time()
    while True:
        try:
            msg = q.get(timeout=1.0)
        except Empty:
            if not p.is_alive():
                break
            grace = HANG_TIMEOUT if res["booted"] else BOOT_GRACE
            if time.time() - last > grace:
                res["hung"] = True
                p.terminate(); p.join(timeout=3)
                if p.is_alive():
                    p.kill(); p.join(timeout=3)
                break
            continue
        last = time.time()
        kind = msg[0]
        if kind == "start":
            res["booted"] = True
        elif kind == "map":
            res["maps"].append((msg[2], msg[3]))
            res["last_step"] = msg[2]
            print(f"  [s{msg[1]}] step {msg[2]:5d}: {msg[3]}", flush=True)
        elif kind == "heartbeat":
            res["last_step"] = msg[2]
        elif kind == "whiteout":
            print(f"  [s{msg[1]}] step {msg[2]:5d}: WHITEOUT", flush=True)
        elif kind == "hang_in_battle":
            print(f"  [s{msg[1]}] step {msg[2]:5d}: POSSIBLE HANG - {msg[3]} turns, "
                  f"no HP change for {STALL_TURN_LIMIT}+ turns", flush=True)
        elif kind == "battle_done":
            print(f"  [s{msg[1]}] step {msg[2]:5d}: battle ended after {msg[3]} turns", flush=True)
        elif kind == "done":
            res["summary"] = msg[2]
            break
    if p.is_alive():
        p.terminate(); p.join(timeout=3)
    return res


def main():
    runs_dir = Path(__file__).resolve().parent.parent / "runs"
    runs_dir.mkdir(exist_ok=True)
    print(f"BATTLE STRESS TEST (frontier planner)   config: {CONFIG}  fight_wild={FIGHT_WILD}")
    print(f"{SEEDS} seed(s), {STEPS} steps each, from Route 2\n", flush=True)
    results = []
    t0 = time.time()
    for s in range(BASE_SEED, BASE_SEED + SEEDS):
        if time.time() - t0 > WALL_CAP:
            print(f"\n[WALL CAP] stopping after seed {s - 1}, {time.time() - t0:.0f}s elapsed")
            break
        results.append(_run(s, STEPS, CONFIG, runs_dir, FIGHT_WILD))

    print("\n" + "=" * 78)
    print(f"{'seed':>6}  {'deepest map':<18}{'maps':>5}{'steps':>7}"
          f"{'wildFled':>9}{'wildFought':>11}{'trBattles':>10}{'battleTurns':>12}{'whiteout':>9}{'hang':>6}{'0ppBug':>8}")
    total_wild = total_wildfought = total_tbattles = total_tturns = total_whiteouts = total_hangs = total_bugs = 0
    for r in results:
        names = {m for _, m in r["maps"]}
        d = _depth(names)
        label = FORWARD_ROUTE[d] if d >= 0 else "(pre-Route 2)"
        s = r["summary"] or {}
        wf = s.get("wild_fled", 0)
        wfought = s.get("wild_battles_fought", 0)
        tb = s.get("trainer_battles", 0)
        tt = s.get("trainer_turns", 0)
        wo = len(s.get("whiteouts", []))
        hg = len(s.get("hangs", []))
        bug = s.get("zero_pp_bugs", 0)
        total_wild += wf; total_wildfought += wfought; total_tbattles += tb; total_tturns += tt
        total_whiteouts += wo; total_hangs += hg; total_bugs += bug
        flag = "  HUNG(proc)" if r["hung"] and r["summary"] is None else ""
        print(f"{r['seed']:>6}  {label:<18}{len(r['maps']):>5}{r['last_step']:>7}"
              f"{wf:>9}{wfought:>11}{tb:>10}{tt:>12}{wo:>9}{hg:>6}{bug:>8}{flag}")
        if s.get("whiteouts"):
            for w in s["whiteouts"]:
                print(f"    whiteout at step {w['step']} (battle started step {w['battle_start_step']}, "
                      f"{w['turns']} turns): party = {w['party']}")
        if s.get("hangs"):
            for hgd in s["hangs"]:
                print(f"    hang flag at step {hgd['step']}: {hgd['turns_so_far']} turns into a battle "
                      f"started step {hgd['battle_start_step']} with no HP change")
        print(f"    move-choice log: {r['log_path']}")

    print("\n" + "-" * 78)
    print(f"TOTALS across {len(results)} seed(s): {total_wild} wild battles fled, "
          f"{total_wildfought} wild + {total_tbattles} trainer battles fought "
          f"({total_tturns} total turns / choose_move_index calls), "
          f"{total_whiteouts} whiteouts, "
          f"{total_hangs} possible-hang flags, {total_bugs} 0-PP-move bugs")
    print(f"\nForward route tracked: {FORWARD_ROUTE}")


if __name__ == "__main__":
    main()
