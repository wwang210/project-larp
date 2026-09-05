"""Inspect a saved probe state; optionally apply one bounded input experiment.

python scripts/replay_stall.py runs/probe/stall.state [observe|b|a|fight] [steps]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import Addresses

path = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else 'observe'
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
cfg = ExperimentConfig.from_file('configs/firered_llm.json')
cfg.emulator.save_state_path = str(path)
h = Harness(cfg, enable_server=False)
def dump(tag):
    s = h.state_reader.read()
    print(tag, s.location, 'battle', s.in_battle, 'type', s.battle_type,
          'probes', [h.emulator.read_memory(a) for a in Addresses.BATTLE_ACTIVE_PROBES],
          'party', [(p.species_name, p.current_hp, p.moves) for p in s.party],
          'enemy', [(p.species_name, p.current_hp) for p in s.enemy_party], flush=True)
    Image.fromarray(h.emulator.screenshot()).save(path.with_name(f'{path.stem}_{mode}_{tag}.png'))
    return s
try:
    s = dump('start')
    if mode == 'menu':
        keys = ['b'] * 12 + ['up', 'up', 'left', 'left', 'a', 'right', 'down', 'a']
        for i, key in enumerate(keys):
            h.emulator.press(key, hold_frames=8, release_frames=6)
            h.emulator.step(20)
            s = dump(f'{i}_{key}')
        sys.exit(0)
    for i in range(n):
        if mode in ('a', 'b'):
            h.emulator.press(mode, hold_frames=6, release_frames=5)
            h.emulator.step(12)
        elif mode == 'fight':
            h._handle_trainer_battle(s)
        else:
            h.emulator.step(12)
        s = dump(str(i))
finally:
    h.emulator.close()
