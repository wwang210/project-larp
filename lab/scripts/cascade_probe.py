"""Replay a production navigation leg, saving reusable evidence at map changes.

Usage: cascade_probe.py SAVE OUT STEPS BANK NUM [X Y]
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
budget = int(sys.argv[3]); target = tuple(map(int, sys.argv[4:]))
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
        h._navigate_step(s,target)
    record(h.state_reader.read(), 'final')
finally:
    h.emulator.close()
