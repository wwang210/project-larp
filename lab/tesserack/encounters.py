"""Pick WHERE to farm a type counter for the next gym leader.

Motivation: the level-only view of a leader cannot express the thing that
decides Lt. Surge. His team is VOLTORB 21 / PIKACHU 18 / RAICHU 24 - all
ELECTRIC. Ground attacks are effective and Ground Pokemon are immune to
Electric moves, although Surge also has non-Electric attacks. These matchup
advantages complement preparation and levels; they do not guarantee a win.

Everything here is a view onto generated data (data/firered_encounters.json,
data/firered_gym_leaders.json) and the existing TYPE_CHART. Nothing is
hand-transcribed, which matters more than usual here: pokefirered ships the
FireRed and LeafGreen tables together, and they disagree exactly where it
counts - Route 4 is SANDSHREW (Ground) in LeafGreen and EKANS (Poison) in
FireRed. Reading them unfiltered suggests a Ground type is farmable on the
road to Cerulean; in FireRed it is not. The generator filters by base_label.
"""
import json
from pathlib import Path

from .battle import (GYM_LEADER_TYPES, TYPE_CHART, species_types,
                     types_effective_against)

_AREAS = json.loads((Path(__file__).resolve().parent.parent
                     / 'data' / 'firered_encounters.json').read_text())['areas']


def counter_types_for(leader: str) -> list:
    """Types worth having on the team before facing `leader`, best first.

    Scored on BOTH halves of a matchup, because either alone picks badly:
      * offence - 2x against the leader's type (types_effective_against).
      * defence - what the leader's own type does to it, where 0x (immunity)
        is worth far more than a resistance.
    Ground scores both against Electric, which is why it wins for Surge.
    """
    leader_type = GYM_LEADER_TYPES.get(leader)
    if leader_type is None:
        return []
    offensive = set(types_effective_against(leader_type))
    incoming = TYPE_CHART.get(leader_type, {})

    def score(t):
        taken = incoming.get(t, 1.0)
        defence = 3 if taken == 0 else 2 if taken < 1 else 0 if taken > 1 else 1
        return (defence + (2 if t in offensive else 0), t)

    candidates = offensive | {t for t in TYPE_CHART if incoming.get(t, 1.0) < 1}
    return [t for _s, t in sorted(((score(t)[0], t) for t in candidates),
                                  key=lambda p: (-p[0], p[1]))]


def areas_for_type(type_name: str, allowed_maps=None) -> list:
    """Every generated area where `type_name` can be caught, best first.

    Ranked by an unweighted slot-share heuristic times encounter_rate.
    This is not an encounter probability: slots have unequal weights and
    the different encounter methods are not directly comparable.

    `allowed_maps` restricts to places the agent can actually get to - the
    richest Ground area in the game is DIGLETTS_CAVE_B1F (10/12 DIGLETT), but
    it sits behind Route 11 or a Cut tree, so it is useless before Vermilion.
    """
    out = []
    for area, fields in _AREAS.items():
        if allowed_maps is not None and area not in allowed_maps:
            continue
        for field, block in fields.items():
            mons = block['mons']
            hits = [m for m in mons
                    if type_name in species_types(m['species_id'])]
            if not hits:
                continue
            levels = (min(m['min_level'] for m in hits),
                      max(m['max_level'] for m in hits))
            out.append(dict(
                area=area, field=field,
                species=sorted({m['species'] for m in hits}),
                slots=len(hits), total_slots=len(mons),
                levels=levels, encounter_rate=block['encounter_rate'],
                score=len(hits) / len(mons) * block['encounter_rate']))
    return sorted(out, key=lambda r: (-r['score'], r['area'], r['field']))


def best_area_for_type(type_name: str, allowed_maps=None):
    ranked = areas_for_type(type_name, allowed_maps)
    return ranked[0] if ranked else None


def party_has_type(party, type_name: str) -> bool:
    """True once somebody on the team already covers the matchup, so the
    caller can stop farming and move on."""
    return any(type_name in species_types(mon.species_id) for mon in party)
