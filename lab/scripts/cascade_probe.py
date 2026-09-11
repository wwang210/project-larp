"""Replay a production navigation leg, saving reusable evidence at map changes.

Usage: cascade_probe.py SAVE OUT STEPS BANK NUM [X Y] [--cache PATH]
    [--runtime PATH] [--allow-source-change] [--legacy-dialog-guard]
    [--repeat-interactions] [--fossil-story]
The source-change option explicitly permits replaying an old runtime against a
fix. repeat-interactions disables conversation suppression for an A/B control.
No separate walking, battle, or dialog implementation lives here.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner, bfs_first_step

cfg = ExperimentConfig.from_file('configs/firered_llm.json')
cfg.emulator.save_state_path = sys.argv[1]
h = Harness(cfg, enable_server=False)
h._nav_planner = FrontierPlanner()
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
budget = int(sys.argv[3])
args = sys.argv[4:]
if '--repeat-interactions' in args:
    h._nav_planner._interaction_status = lambda *_: False
    args.remove('--repeat-interactions')
allow_source_change = '--allow-source-change' in args
if allow_source_change:
    args.remove('--allow-source-change')
fossil_story = '--fossil-story' in args
if fossil_story:
    args.remove('--fossil-story')
if '--legacy-dialog-guard' in args:
    # Control arm: reproduce the former unconditional dialogue recovery.
    # This changes harness classification, never game RAM or input handling.
    h._legacy_dialog_guard = True
    args.remove('--legacy-dialog-guard')
if '--cache' in args:
    i = args.index('--cache')
    assert h._nav_planner.load_cache(args[i + 1])
    del args[i:i + 2]
if '--runtime' in args:
    from tesserack.debug_snapshot import restore_navigation
    i = args.index('--runtime')
    restore_navigation(h, args[i + 1], allow_source_change=allow_source_change, state_path=sys.argv[1])
    del args[i:i + 2]
target = tuple(map(int, args))
def record(s, name):
    h.emulator.save_state(out / (name + '.state'))
    Image.fromarray(h.emulator.screenshot()).save(out / (name + '.png'))
    h._nav_planner.save_cache(out / (name + '.json'))
    print(name, s.location, 'battle', s.in_battle,
          'main', h.emulator.read_memory(0x030030F0+0x439),
          'badges', s.badge_count,
          'party', [(p.species_name,p.level,p.current_hp,p.moves) for p in s.party], flush=True)
    print('MAP', h.state_reader.read_walkable_grid()[1:], h.state_reader.read_connections(), flush=True)
    if len(target)==4:
        grid=h.state_reader.read_walkable_grid()[0]
        npcs={(x,y) for _,x,y in h.state_reader.read_object_events()}
        print('PATH', bfs_first_step(grid,(s.player_x,s.player_y),{target[2:]}),
              bfs_first_step(set(grid)-npcs,(s.player_x,s.player_y),{target[2:]}),
              'objects', npcs, flush=True)
        print('LOCAL', sorted((x,y) for x,y in grid if abs(x-s.player_x)+abs(y-s.player_y)<4), 'warps', h.state_reader.read_warps(), flush=True)
try:
    prev = None
    for step in range(budget):
        s = h.state_reader.read()
        where = (s.map_bank,s.map_num)
        if where != prev or step % 10 == 0:
            record(s, f'step_{step}')
        prev = where
        if where == target[:2] and (len(target)==2 or (s.player_x,s.player_y)==target[2:]):
            print('REACHED', step, flush=True)
            break
        if h._handle_battle(s):
            s=h.state_reader.read()
        from tesserack.story import needs_fossil_interaction, fossil_step
        if fossil_story and needs_fossil_interaction(h, s):
            fossil_step(h, s)
        else:
            h._navigate_step(s,target)
        print('NAV', step, s.location, 'objects', h.state_reader.read_object_events(),
              'previous', h._nav_planner._prev, 'route', h._nav_planner._walking_key, flush=True)
    record(h.state_reader.read(), 'final')
finally:
    h.emulator.close()
