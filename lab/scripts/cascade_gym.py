"""Exercise a real battle task from a reusable save, through production dispatch."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from PIL import Image
from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner
from tesserack.tasks import Task, TaskType, TaskStatus
cfg=ExperimentConfig.from_file('configs/firered_llm.json')
cfg.emulator.save_state_path=sys.argv[1]
cfg.save_checkpoints=False
h=Harness(cfg,enable_server=False)
h._nav_planner=FrontierPlanner()
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
budget=int(sys.argv[3]); h.current_task=Task(TaskType.BATTLE,'Misty','Earn the Cascade Badge',budget=budget)
h.current_task.status=TaskStatus.ACTIVE
try:
    last=None
    for i in range(budget):
        s=h.state_reader.read()
        key=(s.map_bank,s.map_num,s.badge_count,tuple((p.species_id,p.level) for p in s.party))
        if i%20==0 or key!=last:
            h.emulator.save_state(out/'latest.state')
            Image.fromarray(h.emulator.screenshot()).save(out/'latest.png')
            print('STEP',i,s.location,'badges',s.badge_count,'battle',s.in_battle,
                  s.party_summary(),[(p.species_name,p.current_hp) for p in s.enemy_party],flush=True)
        if key!=last:
            h.emulator.save_state(out/f'change_{i}.state')
            Image.fromarray(h.emulator.screenshot()).save(out/f'change_{i}.png')
        last=key
        if s.badge_count>=2 and (s.map_bank,s.map_num)==(7,5):
            print('CASCADE BADGE VERIFIED',flush=True);break
        h._execute_task_step(s)
        if h.current_task is None or h.current_task.status != TaskStatus.ACTIVE:break
    h.emulator.save_state(out/'final.state')
    Image.fromarray(h.emulator.screenshot()).save(out/'final.png')
    print('FINAL',h.state_reader.read().party_summary(),h.state_reader.read().badge_count,flush=True)
finally:h.emulator.close()
