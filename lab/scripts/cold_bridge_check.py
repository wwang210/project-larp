"""Run the real LLM bridge with an isolated cold navigation cache.

python scripts/cold_bridge_check.py [seed] [steps] [output_directory]
"""
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.config import ExperimentConfig, story_depth
from tesserack.frontier import FrontierPlanner
from tesserack.harness import Harness
from PIL import Image

seed = int(sys.argv[1])
steps = int(sys.argv[2])
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
cfg = ExperimentConfig.from_file('configs/firered_llm.json')
cfg.seed = seed
cfg.max_steps = steps
cfg.task.default_budget = 150
cfg.save_checkpoints = False
h = Harness(cfg, enable_server=False)
h._nav_planner = FrontierPlanner()
save_cache = h._nav_planner.save_cache
h._nav_planner.save_cache = lambda: save_cache(out / 'planner_cache.json')
seen = set()
positions = Counter()
last_state = [None]
snapshots = set()
read = h.state_reader.read
def tracked_read():
    state = read()
    last_state[0] = state
    seen.add(state.map_name)
    return state
h.state_reader.read = tracked_read
execute = h._execute_task_step
def tracked_execute(state):
    last_state[0] = state
    seen.add(state.map_name)
    positions[(state.map_name, state.player_x, state.player_y)] += 1
    region = h._nav_planner._region((state.map_bank, state.map_num),
                                    state.player_x, state.player_y)
    key = (state.map_bank, state.map_num, region)
    if region is not None and key not in snapshots:
        snapshots.add(key)
        stem = out / f'entered_{state.map_bank}_{state.map_num}_{region[0]}_{region[1]}'
        h.emulator.save_state(stem.with_suffix('.state'))
        save_cache(stem.with_suffix('.json'))
        Image.fromarray(h.emulator.screenshot()).save(stem.with_suffix('.png'))
        print('REGION', h.total_steps, state.location, region, flush=True)
    if h.total_steps % 200 == 0:
        h.emulator.save_state(out / 'latest.state')
        save_cache(out / 'latest.json')
        Image.fromarray(h.emulator.screenshot()).save(out / 'latest.png')
        print('PROGRESS', h.total_steps, state.location,
              [(p.species_name, p.level, p.current_hp) for p in state.party], flush=True)
    return execute(state)
h._execute_task_step = tracked_execute
try:
    h.run()
    s = h.state_reader.read()
    if s is None:
        raise RuntimeError('the harness completed without executing a task step')
    seen.add(s.map_name)
    h.emulator.save_state(out / 'final.state')
    Image.fromarray(h.emulator.screenshot()).save(out / 'final.png')
    result = dict(seed=seed, steps=h.total_steps, cold_cache=True,
                  story_depth=story_depth(seen), final=s.location,
                  badges=s.badge_count, in_battle=s.in_battle,
                  party=[(p.species_name, p.level, p.current_hp, p.max_hp) for p in s.party],
                  moves=[p.moves for p in s.party],
                  regions=sorted(snapshots),
                  top_positions=positions.most_common(8))
    (out / 'summary.json').write_text(json.dumps(result, indent=2))
    print('RESULT', json.dumps(result), flush=True)
finally:
    h.emulator.close()
