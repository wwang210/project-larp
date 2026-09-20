"""Observe Disable and replacement through the production battle executor."""
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack import battle
cfg = ExperimentConfig.from_file('configs/firered_llm.json')
cfg.emulator.save_state_path = 'runs/b2f2024_captured_20260912/game.state'
h = Harness(cfg, enable_server=False)
observations = []
try:
    for turn in range(10):
        state = h.state_reader.read()
        slot = battle.active_slot(state.party)
        observations.append(dict(executor_call=turn, in_battle=state.in_battle,
            active_slot=slot, disabled_move=h.state_reader.read_disabled_move(slot),
            party_hp=[p.current_hp for p in state.party],
            enemy_hp=[p.current_hp for p in state.enemy_party]))
        if not state.in_battle:
            break
        h._handle_trainer_battle(state)
finally:
    h.emulator.close()
print(json.dumps(observations, indent=2))
assert observations[0]['disabled_move'] == 10
assert any(row['active_slot'] != 0 and row['disabled_move'] == 0 for row in observations[1:])
