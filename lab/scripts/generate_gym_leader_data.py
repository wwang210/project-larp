"""Generate Kanto gym-leader parties from one pinned FireRed source revision.

Mirrors generate_move_data.py. Written because GYM_LEADER_TEAM_LEVELS was a
hand-transcribed table whose own comment said the later six entries "have NOT
been checked against a Bulbapedia/Serebii-grade source or against the ROM".
Checked 2026-09-09: all eight were in fact correct - so the numbers never
needed fixing, the PROVENANCE did. A generated file cannot drift, and carries
species as well as levels, which a level-only table cannot express: Lt. Surge
leads with VOLTORB 21 and aces RAICHU 24, so Electric attacks are resisted.
Species and moves complement the level comparison; resistance is not immunity.
"""
import json
import re
from pathlib import Path
from urllib.request import urlopen

REVISION = 'c75f352304d529f6ba92d4f74b9cf8b5c3810788'
ROOT = f'https://raw.githubusercontent.com/pret/pokefirered/{REVISION}/'
KANTO = ['BROCK', 'MISTY', 'LT_SURGE', 'ERIKA',
         'KOGA', 'SABRINA', 'BLAINE', 'GIOVANNI']
DISPLAY = {'LT_SURGE': 'Lt. Surge'}


def fetch(path):
    return urlopen(ROOT + path, timeout=30).read().decode()


trainers = dict(re.findall(r'\[(TRAINER_\w+)\]\s*=\s*\{(.*?)\n    \},',
                           fetch('src/data/trainers.h'), re.S))
parties = dict(re.findall(r'(sParty_\w+)\[\]\s*=\s*\{(.*?)\n\};',
                          fetch('src/data/trainer_parties.h'), re.S))

rows = {}
for key in KANTO:
    block = trainers['TRAINER_LEADER_' + key]
    symbol = re.search(r'\.party\s*=\s*\w+\((sParty_\w+)\)', block)[1]
    team = [dict(species=species, level=int(level)) for level, species in
            re.findall(r'\.lvl\s*=\s*(\d+),\s*\.species\s*=\s*SPECIES_(\w+)',
                       parties[symbol])]
    assert team, f'no party parsed for {key}'
    rows[DISPLAY.get(key, key.title())] = dict(trainer=symbol, team=team)

path = Path(__file__).resolve().parent.parent / 'data/firered_gym_leaders.json'
path.write_text(json.dumps(dict(source=ROOT, leaders=rows), indent=2) + '\n')
print(f'Generated {len(rows)} gym leaders in {path}')
