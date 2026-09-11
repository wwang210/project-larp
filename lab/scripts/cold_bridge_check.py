"""Run the real LLM bridge with an isolated cold navigation cache.

python scripts/cold_bridge_check.py SEED STEPS OUTPUT [TARGET_CHECKPOINT] [START_STATE]
Optional trailing --legacy-dialog-guard enables the recovery control arm.
"""
import json
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.config import ExperimentConfig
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
cfg.target_checkpoint = int(sys.argv[4]) if len(sys.argv) > 4 else 0
if len(sys.argv) > 5:
    cfg.emulator.save_state_path = sys.argv[5]
cfg.task.default_budget = 150
cfg.save_checkpoints = False
cfg.runs_dir = str(out / 'metrics')  # isolate concurrent run IDs and policy outputs
started = time.monotonic()
source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(Path('tesserack').glob('*.py'))}
fixture_hash = hashlib.sha256(Path(cfg.emulator.save_state_path).read_bytes()).hexdigest()
h = Harness(cfg, enable_server=False)
legacy_dialog_guard = '--legacy-dialog-guard' in sys.argv[6:]
if legacy_dialog_guard:
    h._legacy_dialog_guard = True
initial = h.state_reader.read()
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
        from tesserack.debug_snapshot import save_navigation
        save_navigation(h, out / 'latest_runtime.json', out / 'latest.state')
        save_cache(out / 'latest.json')
        Image.fromarray(h.emulator.screenshot()).save(out / 'latest.png')
        print('PROGRESS', h.total_steps, state.location,
              [(p.species_name, p.level, p.current_hp) for p in state.party], flush=True)
    return execute(state)
h._execute_task_step = tracked_execute
# Harness.run owns emulator teardown. Capture its terminal state inside the
# existing finalization hook, before run's finally closes the core.
finalize = h._finalize
def tracked_finalize(success):
    finalize(success)
    h.emulator.save_state(out / 'final.state')
    from tesserack.debug_snapshot import save_navigation
    save_navigation(h, out / 'final_runtime.json', out / 'final.state')
    Image.fromarray(h.emulator.screenshot()).save(out / 'final.png')
h._finalize = tracked_finalize
try:
    success = h.run()
    s = last_state[0]
    if s is None:
        raise RuntimeError('the harness completed without executing a task step')
    seen.add(s.map_name)
    result = dict(seed=seed, steps=h.total_steps, cold_cache=True,
                  legacy_dialog_guard=legacy_dialog_guard,
                  success=success, target_checkpoint=cfg.target_checkpoint,
                  step_budget=steps, elapsed_seconds=round(time.monotonic() - started, 2),
                  fixture=cfg.emulator.save_state_path, fixture_sha256=fixture_hash,
                  source_sha256=source_hashes,
                  initial=dict(location=initial.location, badges=initial.badge_count,
                               party=[(p.species_name, p.level) for p in initial.party]),
                  progress=h.metrics.progress.summary(), final=s.location,
                  badges=s.badge_count, in_battle=s.in_battle,
                  story_flags=s.story_flags,
                  party=[(p.species_name, p.level, p.current_hp, p.max_hp) for p in s.party],
                  moves=[p.moves for p in s.party],
                  regions=sorted(snapshots),
                  top_positions=positions.most_common(8))
    (out / 'summary.json').write_text(json.dumps(result, indent=2))
    print('RESULT', json.dumps(result), flush=True)
finally:
    h.emulator.close()
