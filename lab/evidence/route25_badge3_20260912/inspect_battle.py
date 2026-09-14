import sys,json
from pathlib import Path
sys.path.insert(0,'.')
from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.debug_snapshot import restore_navigation
cfg=ExperimentConfig.from_file('configs/firered_llm.json')
cfg.emulator.save_state_path=sys.argv[1]
h=Harness(cfg,enable_server=False)
from tesserack.frontier import FrontierPlanner
h._nav_planner=FrontierPlanner()
restore_navigation(h,sys.argv[2],state_path=sys.argv[1])
try:
 s=h.state_reader.read()
 print('STATE',s.to_dict())
 print('RUNTIME',[(k,v) for k,v in vars(h).items() if k.startswith('_battle')])
 print('MENU',h.emulator.forced_switch_pending(), h.emulator.navigation_ui_active())
 print('MOVES',[(p.species_name,p.moves) for p in s.party])
 print('ENEMY',[(p.species_name,p.current_hp) for p in s.enemy_party])
 from tesserack import battle
 p=s.party[battle.active_slot(s.party)]
 e=next(e for e in s.enemy_party if e.current_hp>0)
 choice=battle.choose_move_index(p.moves,battle.species_types(p.species_id),battle.species_types(e.species_id),attacker_level=p.level,defender_hp=e.current_hp)
 print('CHOICE',choice)
 h.emulator.press('up',8,24)
 h.emulator.press('left',8,24)
 h.emulator.press('a',8,24)
 h.emulator.press('up',8,24)
 h.emulator.press('left',8,24)
 if choice in (1,3): h.emulator.press('right',8,24)
 if choice in (2,3): h.emulator.press('down',8,24)
 h.emulator.press('a',8,24)
 h.emulator.step(90)
 from PIL import Image
 Image.fromarray(h.emulator.screenshot()).save(sys.argv[3])
finally: h.emulator.close()
