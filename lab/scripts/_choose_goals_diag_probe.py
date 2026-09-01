"""Diagnose why the tier-fix run (2026-08-31) detoured south into Viridian
City instead of continuing to Pewter City after clearing Viridian Forest.
Drives the REAL emulator (seed 3000, same fixture as battle_stress_run.py),
dumps _explicit_target / has_known_route / _route_toward_target_map at every
map change and every 20 steps, so the exact decision that goes wrong is
visible instead of guessed at from a step log alone.

    python scripts/_choose_goals_diag_probe.py [steps]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def main():
    import random
    import numpy as np
    from tesserack.config import ExperimentConfig
    from tesserack.harness import Harness
    from tesserack.frontier import FrontierPlanner

    cfg = ExperimentConfig.from_file("configs/firered_pure_rl.json")
    cfg.max_steps = STEPS
    cfg.save_checkpoints = False
    cfg.seed = 3000
    cfg.catch_when_rewarded = False
    cfg.auto_escape_battles = False   # fight_wild=1, matches the stress run

    random.seed(3000); np.random.seed(3000)
    h = Harness(cfg, enable_server=False)
    planner = FrontierPlanner()   # fresh, no persisted cache - isolate this run
    pewter = planner._name_to_map["PEWTER CITY"]
    forest = planner._name_to_map["VIRIDIAN FOREST"]
    staged = "--staged" in sys.argv
    if staged:
        planner.set_target(*forest)   # matches battle_stress_run.py's TARGET_ROUTE
        print("STAGED MODE: target=VIRIDIAN FOREST first, PEWTER CITY once reached")
    else:
        planner.set_target(*pewter)
        print("DIRECT MODE: target=PEWTER CITY from the start")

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

    prev = h.state_reader.read()
    seen_maps = set()
    stuck = 0
    staged_switched = not staged   # already "done staging" if not in staged mode
    for i in range(STEPS):
        if h._handle_battle(prev):
            prev = h.state_reader.read()
        if prev.in_battle:
            prev = h._handle_trainer_battle(prev)
            continue

        cur_map = (prev.map_bank, prev.map_num)
        new_map = cur_map not in seen_maps
        if new_map:
            seen_maps.add(cur_map)

        if staged and not staged_switched and planner._explicit_target is None:
            planner.set_target(*pewter)
            staged_switched = True
            print(f"[step {i:4d}] >>> switched target to PEWTER CITY", flush=True)

        if new_map or i % 20 == 0:
            multi = None
            if planner._cur_node is not None:
                multi = planner._route_toward_target_map(planner._cur_node, pewter)
            print(f"[step {i:4d}] map={cur_map} name={prev.map_name!r} "
                  f"pos=({prev.player_x},{prev.player_y}) "
                  f"cur_node={planner._cur_node} "
                  f"explicit_target={planner._explicit_target} "
                  f"has_known_route(pewter)={planner.has_known_route(*pewter)} "
                  f"route_toward_target_map={multi}", flush=True)

        action = planner.act(prev, h.state_reader)
        nxt = act_and_settle(action or "up")
        if (nxt.player_x, nxt.player_y) == (prev.player_x, prev.player_y):
            stuck += 1
            if stuck >= 3:
                nxt = h._clear_stuck_dialog(nxt)
                stuck = 0
        else:
            stuck = 0
        prev = nxt

    print(f"\nFinal: map={(prev.map_bank, prev.map_num)} name={prev.map_name!r}")
    h.emulator.close()


if __name__ == "__main__":
    main()
