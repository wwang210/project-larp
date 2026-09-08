"""Read-only diagnostics on a saved run; navigation uses the production harness."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner, bfs_first_step

cfg = ExperimentConfig.from_file('configs/firered_llm.json')
cfg.emulator.save_state_path = sys.argv[1]
h = Harness(cfg, enable_server=False)
p = h._nav_planner = FrontierPlanner()
if len(sys.argv) > 2:
    assert p.load_cache(sys.argv[2])
goals = p._choose_goals
def trace(*args):
    result = goals(*args)
    print('GOALS', [(eid, sorted(ts)[:15]) for eid,ts in result], flush=True)
    wk=args[2]
    npcs={(x,y) for _,x,y in h.state_reader.read_object_events()}
    for eid,ts in result[:1]:
        print('PATH', bfs_first_step(wk,args[-1],ts), bfs_first_step(wk-npcs,args[-1],ts), 'neighbors', [(x,y) for x,y in wk if abs(x-args[-1][0])+abs(y-args[-1][1]) <= 2], flush=True)
    return result
p._choose_goals = trace
try:
    for i in range(8):
        s = h.state_reader.read()
        print('STATE', s.location, 'objects', h.state_reader.read_object_events(True), flush=True)
        h._navigate_step(s, (3,20))
    e = h.emulator
    e.core.add_keys(6)  # GBA up
    e.step(1)
    raw = e.read_memory_range(0x03000000, 0x8000)
    import struct
    for off in range(0, 0x7000, 4):
        cb = struct.unpack_from('<I', raw, off)[0]
        keys = struct.unpack_from('<H', raw, off+0x2c)[0]
        if 0x08000000 < cb < 0x0a000000 and keys == 0x40:
            print('MAIN_CANDIDATE', hex(0x03000000+off), raw[off+0x439], raw[off:off+0x38].hex(), flush=True)
finally:
    h.emulator.close()
