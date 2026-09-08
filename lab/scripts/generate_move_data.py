"""Generate numeric move data from one pinned FireRed source revision."""
import json
import re
from pathlib import Path
from urllib.request import urlopen

REVISION = 'c75f352304d529f6ba92d4f74b9cf8b5c3810788'
ROOT = f'https://raw.githubusercontent.com/pret/pokefirered/{REVISION}/'
def fetch(path):
    return urlopen(ROOT + path, timeout=30).read().decode()

constants = dict((name, int(number)) for name, number in re.findall(
    r'^#define (MOVE_\w+) (\d+)\s*$', fetch('include/constants/moves.h'), re.M))
rows = {}
for name, body in re.findall(r'\[(MOVE_\w+)\]\s*=\s*\{(.*?)\}',
                             fetch('src/data/battle_moves.h'), re.S):
    move_id = constants[name]
    rows[str(move_id)] = dict(
        name=name.removeprefix('MOVE_'),
        type=re.search(r'\.type\s*=\s*TYPE_(\w+)', body)[1].lower(),
        **{field:int(re.search(r'\.'+field+r'\s*=\s*(\d+)',body)[1])
           for field in ('power','accuracy','pp')})
assert set(map(int,rows)) == set(range(355))
path = Path(__file__).resolve().parent.parent/'data/firered_moves.json'
path.write_text(json.dumps(dict(source=ROOT, moves=rows),indent=2)+'\n')
print(f'Generated {len(rows)} moves in {path}')
