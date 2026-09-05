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
execute = h._execute_task_step
def tracked_execute(state):
    last_state[0] = state
    seen.add(state.map_name)
    positions[(state.map_name, state.player_x, state.player_y)] += 1
    return execute(state)
h._execute_task_step = tracked_execute
try:
    h.run()
    s = last_state[0]
    if s is None:
        raise RuntimeError('the harness completed without executing a task step')
    seen.add(s.map_name)
    result = dict(seed=seed, steps=h.total_steps, cold_cache=True,
                  story_depth=story_depth(seen), final=s.location,
                  badges=s.badge_count, in_battle=s.in_battle,
                  top_positions=positions.most_common(8))
    (out / 'summary.json').write_text(json.dumps(result, indent=2))
    print('RESULT', json.dumps(result), flush=True)
finally:
    h.emulator.close()
