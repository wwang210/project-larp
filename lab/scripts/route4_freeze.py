"""Trace production navigation and capture long stalls without changing settings.

Run from lab: python scripts/route4_freeze.py [seed] [cerulean_steps]
Uses an independent cold planner; writes diagnostics under runs/route4_freeze_*.
"""
import sys
import os
import pickle
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner
from tesserack.state import MAP_NAMES

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 600
out = Path(os.environ.get('PROBE_OUT', f"runs/route4_freeze_{seed}"))
out.mkdir(parents=True, exist_ok=True)
cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.seed = seed
resume = os.environ.get('PROBE_RESUME')
if resume:
    cfg.emulator.save_state_path = resume
h = Harness(cfg, enable_server=False)
h._nav_planner = FrontierPlanner()
pl = h._nav_planner
if os.environ.get('PROBE_WARM'):
    pl.load_cache()
if resume:
    with Path(resume).with_suffix('.planner').open('rb') as f:
        pl.__dict__.update(pickle.load(f))
names = {v: k for k, v in MAP_NAMES.items()}
st = h.state_reader.read()
tick = 0
last = None
streak = 0
counts = Counter()
real_act = pl.act
real_exit = pl._exit_step_dir
real_goals = pl._choose_goals

def choose_goals(*args):
    result = real_goals(*args)
    if os.environ.get('PROBE_GOALS'):
        print('GOALS', tick, args[0], args[-1], 'from', pl._arrived_from,
              [(e, len(ts)) for e, ts in result], flush=True)
    return result

def pos(s):
    return (s.map_bank, s.map_num, s.player_x, s.player_y)

def dump(s, tag):
    print('DUMP', tag, pos(s), 'battle', s.in_battle,
          'stale', h._battle_stale, 'stall', h._battle_stall,
          'party', [(p.species_name, p.level, p.current_hp) for p in s.party],
          'enemy', [(p.species_name, p.current_hp) for p in s.enemy_party],
          'node', pl._cur_node, 'blocked', sorted(pl._blocked),
          'objects', h.state_reader.read_object_events(), flush=True)
    Image.fromarray(h.emulator.screenshot()).save(out / f'{tag}.png')
    h.emulator.save_state(out / f'{tag}.state')
    context = {k: v for k, v in pl.__dict__.items()
               if k not in ('act', '_exit_step_dir', '_choose_goals')}
    with (out / f'{tag}.planner').open('wb') as f:
        pickle.dump(context, f)

def act(s, reader):
    a = real_act(s, reader)
    print('ACT', tick, pos(s), a, 'battle', s.in_battle, 'stale', h._battle_stale,
          'node', pl._cur_node, flush=True)
    return a

def exit_dir(*args, **kwargs):
    a = real_exit(*args, **kwargs)
    print('EXIT', tick, args[:3], a, flush=True)
    return a

pl.act = act
pl._exit_step_dir = exit_dir
pl._choose_goals = choose_goals
legs = [('ROUTE 1',150), ('VIRIDIAN CITY',150), ('ROUTE 22',150),
        ('ROUTE 2',150), ('VIRIDIAN FOREST',200), ('PEWTER CITY',400),
        ('ROUTE 3',300), ('ROUTE 4',400), ('MT MOON 1F',200),
        ('CERULEAN CITY',steps)]
if resume:
    legs = [(os.environ.get('PROBE_TARGET', 'CERULEAN CITY'), steps)]
try:
    for name, budget in legs:
        target = names[name]
        print('LEG', name, flush=True)
        for _ in range(budget):
            if pos(st)[:2] == target:
                print('REACHED', name, tick, pos(st), flush=True)
                break
            before = pos(st)
            if h._handle_battle(st):
                st = h.state_reader.read()
            st = h._navigate_step(st, target)
            tick += 1
            p = pos(st)
            counts[p] += 1
            streak = streak + 1 if p == last else 1
            last = p
            print('STEP', tick, MAP_NAMES.get(p[:2]), p, 'battle', st.in_battle,
                  'stale', h._battle_stale, flush=True)
            if p[:2] != before[:2] or (p[2:] == (18,37) and p != before):
                dump(st, f'transition_{tick}')
            if streak in (20,60,120):
                dump(st, f'stall_{tick}_{streak}')
            if counts[p] == 20 and streak < 20:
                dump(st, f'revisit_{tick}')
    dump(st, 'final')
    print('FINAL', pos(st), counts.most_common(12), flush=True)
finally:
    h.emulator.close()
