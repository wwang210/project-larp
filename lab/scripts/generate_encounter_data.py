"""Generate FireRed wild-encounter tables from one pinned source revision.

FIRERED ONLY, and that is the whole reason this is generated rather than
hand-written. pokefirered ships FireRed and LeafGreen tables in the SAME
group, distinguished only by `base_label`. They differ in exactly the way
that matters here: Route 4's slots 3/4/10/12 are SANDSHREW (pure Ground) in
LeafGreen and EKANS (Poison) in FireRed. Reading the file without filtering
suggests a Ground type is farmable on the road to Cerulean. It is not.
"""
import json
import re
from pathlib import Path
from urllib.request import urlopen

REVISION = 'c75f352304d529f6ba92d4f74b9cf8b5c3810788'
ROOT = f'https://raw.githubusercontent.com/pret/pokefirered/{REVISION}/'
FIELDS = ('land_mons', 'water_mons', 'rock_smash_mons', 'fishing_mons')


def fetch(path):
    return urlopen(ROOT + path, timeout=60).read().decode()


species = dict((name, int(number)) for name, number in re.findall(
    r'^#define SPECIES_(\w+)\s+(\d+)', fetch('include/constants/species.h'), re.M))
groups = json.loads(fetch('src/data/wild_encounters.json'))['wild_encounter_groups']
assert len(groups) == 1, 'expected a single gWildMonHeaders group'

rows = {}
skipped = 0
for entry in groups[0]['encounters']:
    label = entry.get('base_label') or ''
    if 'FireRed' not in label:
        skipped += 1
        continue                      # LeafGreen table - see module docstring
    area = {}
    for field in FIELDS:
        block = entry.get(field)
        if not block:
            continue
        mons = [dict(species=m['species'].removeprefix('SPECIES_'),
                     species_id=species[m['species'].removeprefix('SPECIES_')],
                     min_level=m['min_level'], max_level=m['max_level'])
                for m in block['mons']]
        area[field.removesuffix('_mons')] = dict(
            encounter_rate=block['encounter_rate'], mons=mons)
    if area:
        rows[entry['map'].removeprefix('MAP_')] = area

path = Path(__file__).resolve().parent.parent / 'data/firered_encounters.json'
path.write_text(json.dumps(dict(source=ROOT, areas=rows), indent=2) + '\n')
print(f'Generated {len(rows)} FireRed areas ({skipped} LeafGreen entries skipped) in {path}')
