"""A real battle executor: picks a move by type effectiveness + STAB instead
of mashing A. Pure decision logic here (no emulator); tesserack/emulator.py
drives the actual button presses, tesserack/harness.py composes the two.

Gen 3 (unlike Gen 4+) splits physical/special PURELY by elemental type, not
per move, so move data only needs (type, power, accuracy) - no separate
category field. Data below is hand-transcribed from the well-established
Gen 1-3 move/species tables (not read from ROM - no verified address for
FireRed's move-data table was found). Coverage is the original ~165 Gen-1-era
moves and the Kanto #1-151 species, which is the overwhelming majority of what
a Kanto playthrough actually uses; anything outside that falls back to "score
0, do not prefer" rather than crashing - see choose_move_index.

VERIFIED against a live battle (this session): a wild Route-2 Caterpie
decrypted as species 10, level 5, 20/20 HP, moves [(33, Tackle, 35pp),
(81, String Shot, 40pp)]; the player's Mankey decrypted as species 56, moves
[(10, Scratch, 35pp), (43, Leer, 30pp), (67, Low Kick, 19pp), (2, Karate Chop,
23pp)]. All six move ids, and the move-select screen's own "PP 35/35
TYPE/NORMAL" readout for Scratch, matched this table exactly.
"""

from typing import Optional

# ---------------------------------------------------------------- type chart
# attacker type -> {defender type: multiplier}. Any pair not listed is 1.0
# (neutral). No Fairy type in Gen 3 (added Gen 6); Dark/Steel exist since
# Gen 2 and this chart is unchanged Gen 2 through Gen 5.
TYPE_CHART = {
    "normal":   {"rock": 0.5, "steel": 0.5, "ghost": 0.0},
    "fire":     {"grass": 2, "ice": 2, "bug": 2, "steel": 2,
                 "fire": 0.5, "water": 0.5, "rock": 0.5, "dragon": 0.5},
    "water":    {"fire": 2, "ground": 2, "rock": 2,
                 "water": 0.5, "grass": 0.5, "dragon": 0.5},
    "electric": {"water": 2, "flying": 2,
                 "electric": 0.5, "grass": 0.5, "dragon": 0.5, "ground": 0.0},
    "grass":    {"water": 2, "ground": 2, "rock": 2,
                 "fire": 0.5, "grass": 0.5, "poison": 0.5, "flying": 0.5,
                 "bug": 0.5, "dragon": 0.5, "steel": 0.5},
    "ice":      {"grass": 2, "ground": 2, "flying": 2, "dragon": 2,
                 "fire": 0.5, "water": 0.5, "ice": 0.5, "steel": 0.5},
    "fighting": {"normal": 2, "ice": 2, "rock": 2, "dark": 2, "steel": 2,
                 "poison": 0.5, "flying": 0.5, "psychic": 0.5, "bug": 0.5,
                 "ghost": 0.0},
    "poison":   {"grass": 2,
                 "poison": 0.5, "ground": 0.5, "rock": 0.5, "ghost": 0.5,
                 "steel": 0.0},
    "ground":   {"fire": 2, "electric": 2, "poison": 2, "rock": 2, "steel": 2,
                 "grass": 0.5, "bug": 0.5, "flying": 0.0},
    "flying":   {"grass": 2, "fighting": 2, "bug": 2,
                 "electric": 0.5, "rock": 0.5, "steel": 0.5},
    "psychic":  {"fighting": 2, "poison": 2,
                 "psychic": 0.5, "steel": 0.5, "dark": 0.0},
    "bug":      {"grass": 2, "psychic": 2, "dark": 2,
                 "fire": 0.5, "fighting": 0.5, "poison": 0.5, "flying": 0.5,
                 "ghost": 0.5, "steel": 0.5},
    "rock":     {"fire": 2, "ice": 2, "flying": 2, "bug": 2,
                 "fighting": 0.5, "ground": 0.5, "steel": 0.5},
    "ghost":    {"psychic": 2, "ghost": 2,
                 "dark": 0.5, "normal": 0.0},
    "dragon":   {"dragon": 2, "steel": 0.5},
    "dark":     {"psychic": 2, "ghost": 2,
                 "fighting": 0.5, "dark": 0.5, "steel": 0.5},
    "steel":    {"ice": 2, "rock": 2,
                 "fire": 0.5, "water": 0.5, "electric": 0.5, "steel": 0.5},
}


def type_effectiveness(attack_type: str, defender_types: tuple) -> float:
    """Combined multiplier of `attack_type` against a (1 or 2)-type defender."""
    row = TYPE_CHART.get(attack_type, {})
    mult = 1.0
    for t in defender_types:
        mult *= row.get(t, 1.0)
    return mult


# ------------------------------------------------------------ gym leader typing
# Kanto's 8 Gym Leaders and their team's primary type - hand-transcribed public
# game knowledge (same category as SPECIES_TYPES/MOVE_DATA below: well-known
# Gen 1-3 facts, not read from ROM and not the guide's own walkthrough prose;
# the guide's `battles` field only ever names WHO the leader is, never their
# type). Keyed on the plain leader name as it appears in the guide after
# stripping the "Leader "/"Gym Leader " prefix - see
# llm.Planner._get_strategy_hint.
GYM_LEADER_TYPES = {
    "Brock": "rock",
    "Misty": "water",
    "Lt. Surge": "electric",
    "Erika": "grass",
    "Koga": "poison",
    "Sabrina": "psychic",
    "Blaine": "fire",
    "Giovanni": "ground",
}


# Each leader's team as (LOWEST level, ACE level). Same category as
# GYM_LEADER_TYPES above - well-known public game facts, hand-transcribed, not
# read from ROM and not the guide's prose.
#
# CONFIDENCE IS NOT UNIFORM, and callers should know it:
#   * Brock (Geodude 12, Onix 14) and Misty (Staryu 18, Starmie 21) are the
#     two this project actually uses today, and are long-established FR/LG
#     numbers.
#   * The later six are transcribed from general knowledge and have NOT been
#     checked against a Bulbapedia/Serebii-grade source or against the ROM.
#     Treat them as approximate. They only feed a "keep fighting or flee"
#     heuristic, so being a level or two out costs some grinding, not
#     correctness - but do not build anything precise on them unverified.
#
# The honest fix for the tail of this table is the one this project always
# reaches for: read it from RAM. enemy_party is fully readable once a battle
# starts (that is how the Route 3 freeze was diagnosed), so the first time the
# agent actually stands in each gym, these can be replaced with measurements.
# Tracked in the vault as the "guide richness - level table" item.
GYM_LEADER_TEAM_LEVELS = {
    "Brock": (12, 14),
    "Misty": (18, 21),
    "Lt. Surge": (18, 24),
    "Erika": (24, 29),
    "Koga": (37, 43),
    "Sabrina": (37, 43),
    "Blaine": (40, 47),
    "Giovanni": (42, 50),
}


def next_gym_leader(badge_count: int):
    """The leader standing between the player and their next badge, or None
    once all eight are earned. Kanto's gyms are strictly ordered, so the badge
    count IS the index - the same rule Planner._pending_leader uses to keep a
    badge-0 agent from being sent to Giovanni (see 80d4b72)."""
    order = list(GYM_LEADER_TYPES)
    if 0 <= badge_count < len(order):
        return order[badge_count]
    return None


def types_effective_against(defender_type: str) -> list:
    """Attacker types that hit `defender_type` for a 2x multiplier - i.e. what
    a player would want on their team BEFORE walking into a gym of that type.
    Derived straight from TYPE_CHART (the same table choose_move_index scores
    moves against turn-by-turn), so a leader's suggested counters can never
    drift out of sync with the reactive in-battle logic - this is a view onto
    the existing chart, not a second hand-maintained table."""
    return sorted(t for t, row in TYPE_CHART.items() if row.get(defender_type) == 2)


# ------------------------------------------------------------- species types
# National Dex #1-151 (= Gen 3 internal species id for Kanto). Types as of
# Gen 3 - a few species later gained a second type or Fairy in later
# generations (Clefairy/Jigglypuff/Mr. Mime were Normal/Psychic-only here;
# Magnemite/Magneton ARE Electric/Steel already, unlike Gen 1).
SPECIES_TYPES = {
    1: ("grass", "poison"), 2: ("grass", "poison"), 3: ("grass", "poison"),
    4: ("fire",), 5: ("fire",), 6: ("fire", "flying"),
    7: ("water",), 8: ("water",), 9: ("water",),
    10: ("bug",), 11: ("bug",), 12: ("bug", "flying"),
    13: ("bug", "poison"), 14: ("bug", "poison"), 15: ("bug", "poison"),
    16: ("normal", "flying"), 17: ("normal", "flying"), 18: ("normal", "flying"),
    19: ("normal",), 20: ("normal",),
    21: ("normal", "flying"), 22: ("normal", "flying"),
    23: ("poison",), 24: ("poison",),
    25: ("electric",), 26: ("electric",),
    27: ("ground",), 28: ("ground",),
    29: ("poison",), 30: ("poison",), 31: ("poison", "ground"),
    32: ("poison",), 33: ("poison",), 34: ("poison", "ground"),
    35: ("normal",), 36: ("normal",),
    37: ("fire",), 38: ("fire",),
    39: ("normal",), 40: ("normal",),
    41: ("poison", "flying"), 42: ("poison", "flying"),
    43: ("grass", "poison"), 44: ("grass", "poison"), 45: ("grass", "poison"),
    46: ("bug", "grass"), 47: ("bug", "grass"),
    48: ("bug", "poison"), 49: ("bug", "poison"),
    50: ("ground",), 51: ("ground",),
    52: ("normal",), 53: ("normal",),
    54: ("water",), 55: ("water",),
    56: ("fighting",), 57: ("fighting",),
    58: ("fire",), 59: ("fire",),
    60: ("water",), 61: ("water",), 62: ("water", "fighting"),
    63: ("psychic",), 64: ("psychic",), 65: ("psychic",),
    66: ("fighting",), 67: ("fighting",), 68: ("fighting",),
    69: ("grass", "poison"), 70: ("grass", "poison"), 71: ("grass", "poison"),
    72: ("water", "poison"), 73: ("water", "poison"),
    74: ("rock", "ground"), 75: ("rock", "ground"), 76: ("rock", "ground"),
    77: ("fire",), 78: ("fire",),
    79: ("water", "psychic"), 80: ("water", "psychic"),
    81: ("electric", "steel"), 82: ("electric", "steel"),
    83: ("normal", "flying"),
    84: ("normal", "flying"), 85: ("normal", "flying"),
    86: ("water",), 87: ("water", "ice"),
    88: ("poison",), 89: ("poison",),
    90: ("water",), 91: ("water", "ice"),
    92: ("ghost", "poison"), 93: ("ghost", "poison"), 94: ("ghost", "poison"),
    95: ("rock", "ground"),
    96: ("psychic",), 97: ("psychic",),
    98: ("water",), 99: ("water",),
    100: ("electric",), 101: ("electric",),
    102: ("grass", "psychic"), 103: ("grass", "psychic"),
    104: ("ground",), 105: ("ground",),
    106: ("fighting",), 107: ("fighting",),
    108: ("normal",),
    109: ("poison",), 110: ("poison",),
    111: ("ground", "rock"), 112: ("ground", "rock"),
    113: ("normal",), 114: ("grass",), 115: ("normal",),
    116: ("water",), 117: ("water",),
    118: ("water",), 119: ("water",),
    120: ("water",), 121: ("water", "psychic"),
    122: ("psychic",),
    123: ("bug", "flying"), 124: ("ice", "psychic"),
    125: ("electric",), 126: ("fire",),
    127: ("bug",), 128: ("normal",),
    129: ("water",), 130: ("water", "flying"),
    131: ("water", "ice"), 132: ("normal",), 133: ("normal",),
    134: ("water",), 135: ("electric",), 136: ("fire",),
    137: ("normal",),
    138: ("rock", "water"), 139: ("rock", "water"),
    140: ("rock", "water"), 141: ("rock", "water"),
    142: ("rock", "flying"), 143: ("normal",),
    144: ("ice", "flying"), 145: ("electric", "flying"), 146: ("fire", "flying"),
    147: ("dragon",), 148: ("dragon",), 149: ("dragon", "flying"),
    150: ("psychic",), 151: ("psychic",),
}


def species_types(species_id: int) -> tuple:
    """Types for a species id, or () if outside the covered #1-151 range (an
    unknown defender is treated as neutral to every attack - see
    type_effectiveness's default - and an unknown attacker gets no STAB)."""
    return SPECIES_TYPES.get(species_id, ())


# --------------------------------------------------------------- move data
# move_id -> (type, power, accuracy). Status moves (no direct damage) carry
# power 0 and are never chosen by choose_move_index. Covers the original
# Gen-1-era move list (ids 1-165), which is the large majority of what a
# Kanto FireRed playthrough actually uses. A move id outside this table
# scores as unusable (see choose_move_index) rather than crashing.
MOVE_DATA = {
    1: ("normal", 40, 100), 2: ("fighting", 50, 100), 3: ("normal", 15, 85),
    4: ("normal", 18, 85), 5: ("normal", 80, 85), 6: ("normal", 40, 100),
    7: ("fire", 75, 100), 8: ("ice", 75, 100), 9: ("electric", 75, 100),
    10: ("normal", 40, 100), 11: ("normal", 55, 100), 12: ("normal", 0, 30),
    13: ("normal", 80, 75), 14: ("normal", 0, 100), 15: ("normal", 50, 95),
    16: ("normal", 40, 100), 17: ("flying", 60, 100), 18: ("normal", 0, 100),
    19: ("flying", 70, 95), 20: ("normal", 15, 85), 21: ("normal", 80, 75),
    22: ("grass", 35, 100), 23: ("normal", 65, 100), 24: ("normal", 100, 85),
    25: ("fighting", 70, 95), 26: ("normal", 60, 100), 27: ("fighting", 60, 85),
    28: ("ground", 0, 100), 29: ("normal", 70, 100), 30: ("normal", 65, 100),
    31: ("normal", 15, 85), 32: ("normal", 0, 30), 33: ("normal", 35, 95),
    34: ("normal", 85, 100), 35: ("normal", 15, 90), 36: ("normal", 90, 85),
    37: ("normal", 90, 100), 38: ("normal", 120, 100), 39: ("normal", 0, 100),
    40: ("poison", 15, 100), 41: ("bug", 25, 100), 42: ("bug", 14, 85),
    43: ("normal", 0, 100), 44: ("dark", 60, 100), 45: ("normal", 0, 100),
    46: ("normal", 0, 100), 47: ("normal", 0, 55), 48: ("normal", 0, 55),
    49: ("normal", 20, 90), 50: ("normal", 0, 55), 51: ("poison", 40, 100),
    52: ("fire", 40, 100), 53: ("fire", 95, 100), 54: ("ice", 0, 100),
    55: ("water", 40, 100), 56: ("water", 120, 80), 57: ("water", 95, 100),
    58: ("ice", 95, 100), 59: ("ice", 120, 70), 60: ("psychic", 65, 100),
    61: ("water", 65, 100), 62: ("ice", 65, 100), 63: ("normal", 150, 90),
    64: ("flying", 35, 100), 65: ("flying", 80, 100), 66: ("fighting", 80, 80),
    67: ("fighting", 50, 100), 68: ("fighting", 0, 100), 69: ("fighting", 0, 100),
    70: ("normal", 80, 100), 71: ("grass", 20, 100), 72: ("grass", 40, 100),
    73: ("grass", 0, 90), 74: ("grass", 0, 100), 75: ("grass", 55, 95),
    76: ("grass", 120, 100), 77: ("poison", 0, 75), 78: ("grass", 0, 75),
    79: ("grass", 0, 75), 80: ("grass", 70, 100), 81: ("bug", 0, 95),
    82: ("normal", 0, 100), 83: ("flying", 60, 100), 84: ("psychic", 0, 100),
    85: ("psychic", 0, 100), 86: ("psychic", 0, 100), 87: ("normal", 20, 100),
    88: ("psychic", 0, 100), 89: ("ground", 100, 100), 90: ("ground", 0, 30),
    91: ("ground", 60, 100), 92: ("poison", 20, 85), 93: ("normal", 0, 100),
    94: ("psychic", 90, 100), 95: ("normal", 0, 75), 96: ("normal", 0, 75),
    97: ("normal", 0, 100), 98: ("normal", 0, 100), 99: ("water", 15, 100),
    100: ("electric", 0, 100), 101: ("electric", 0, 100), 102: ("normal", 40, 100),
    103: ("water", 20, 100), 104: ("normal", 0, 100), 105: ("normal", 0, 100),
    106: ("normal", 0, 100), 107: ("normal", 0, 100), 108: ("normal", 0, 100),
    109: ("normal", 0, 100), 110: ("normal", 0, 100), 111: ("rock", 100, 80),
    112: ("normal", 0, 100), 113: ("normal", 0, 100), 114: ("bug", 20, 95),
    115: ("bug", 0, 100), 116: ("water", 0, 30), 117: ("normal", 0, 100),
    118: ("normal", 20, 100), 119: ("normal", 0, 100), 120: ("normal", 200, 100),
    121: ("water", 15, 100), 122: ("normal", 0, 100), 123: ("bug", 15, 85),
    124: ("normal", 60, 100), 125: ("normal", 0, 90), 126: ("fire", 100, 90),
    127: ("water", 40, 100), 128: ("normal", 0, 100), 129: ("normal", 60, 100),
    130: ("water", 15, 100), 131: ("water", 40, 70), 132: ("normal", 0, 100),
    133: ("psychic", 0, 100), 134: ("normal", 0, 100), 135: ("normal", 0, 100),
    136: ("normal", 0, 75), 137: ("normal", 20, 100), 138: ("rock", 50, 100),
    139: ("normal", 0, 100), 140: ("water", 40, 100), 141: ("normal", 60, 100),
    142: ("normal", 0, 100), 143: ("normal", 0, 100), 144: ("ice", 30, 70),
    145: ("normal", 0, 100), 146: ("psychic", 40, 100), 147: ("normal", 40, 100),
    148: ("normal", 0, 100), 149: ("fire", 60, 100), 150: ("psychic", 100, 90),
    151: ("normal", 0, 100), 152: ("normal", 0, 90), 153: ("normal", 200, 100),
    154: ("water", 0, 70), 155: ("normal", 0, 100), 156: ("psychic", 0, 100),
    157: ("rock", 75, 90), 158: ("fighting", 50, 100), 159: ("fire", 15, 85),
    160: ("dragon", 40, 100), 161: ("dragon", 90, 100), 162: ("normal", 0, 75),
    163: ("normal", 0, 100), 164: ("normal", 0, 100), 165: ("normal", 50, 100),
    # A handful of common Gen 2/3 additions that show up on FR/LG TM-taught or
    # gym-leader teams even though they fall outside the original 165.
    # IDs below are the MOVE_* constants in pret/pokefirered
    # src/data/battle_moves.h, the same source the Metal Claw entry cites.
    # They were wrong here until 2026-09-05: five moves sat on ID slots
    # belonging to OTHER moves, so a Pokemon that knew the move actually
    # occupying the slot was scored with a stranger's type and power. The
    # worst shape is a STATUS move carrying nonzero power - _score only
    # rejects a move at power <= 0, so Protect at "grass 55" would be picked
    # as an attack and waste the turn, exactly like the empty-PP Ember the
    # (5,10) freeze selected. Latent when found (nothing in the party knew
    # any of them), corrected before it stopped being latent.
    182: ("normal", 0, 100),   # Protect - status. WAS Giga Drain's data.
    202: ("grass", 60, 100),   # Giga Drain - its real ID.
    225: ("dragon", 60, 100),  # Dragon Breath - its real ID.
    231: ("steel", 100, 75),   # Iron Tail - its real ID.
    # Metal Claw is present on the natural fixture's Charmander. Omitting it
    # made the Mt. Moon Onix fight fall back to resisted Scratch at empty Ember
    # PP. FireRed data: pret/pokefirered src/data/battle_moves.h, MOVE_METAL_CLAW.
    232: ("steel", 50, 95),    # Metal Claw
    242: ("dark", 80, 100),    # Crunch - its real ID.
    247: ("ghost", 80, 100),   # Shadow Ball. WAS holding Iron Tail's data.
    331: ("grass", 10, 100),   # Bullet Seed. WAS labelled Dragon Breath.
}

# 165 = Struggle (used automatically by the game when no move has PP; the
# executor never needs to choose it, but it is not a crash if it is seen).
STRUGGLE_ID = 165


def estimate_damage(move_id: int, attacker_level: int,
                    attacker_types: tuple, defender_types: tuple) -> float:
    """A COARSE Gen-3 damage estimate, in raw HP points, for one hit.

    The real formula is ((2*L/5 + 2) * Power * A/D) / 50 + 2, then multiplied
    by STAB and type effectiveness. We do not read Attack/Defense stats (no
    verified address, and reading both sides' full stat blocks every turn is
    not worth it), so this assumes A/D == 1 - i.e. attacker and defender of
    comparable bulk. That biases the estimate LOW when the agent is
    over-levelled (its Attack exceeds the foe's Defense), which is the common
    case after any grinding, so the KO check it feeds errs toward NOT claiming
    a KO it cannot back up rather than the reverse. Status/unknown moves and
    immunities return 0.0 (no damage). Used only to RANK options and spot a
    likely KO; never presented as an exact number.
    """
    if move_id not in MOVE_DATA:
        return 0.0
    mtype, power, _accuracy = MOVE_DATA[move_id]
    if power <= 0:
        return 0.0
    eff = type_effectiveness(mtype, defender_types)
    if eff <= 0.0:
        return 0.0
    stab = 1.5 if mtype in attacker_types else 1.0
    base = ((2.0 * attacker_level / 5.0 + 2.0) * power / 50.0) + 2.0
    return base * stab * eff


def _score(move_id: int, pp: int, attacker_types: tuple, defender_types: tuple) -> float:
    """A relative "how good is this move" heuristic, NOT exact battle damage:
    power * type effectiveness * STAB * (accuracy / 100). Skips exact damage
    (needs Attack/Defense stats, which are not read - see the harness note)
    but ranks the 4 known moves sensibly, and correctly avoids resisted STAB
    moves in favour of a neutral non-STAB one when that scores higher (e.g. a
    pure Fighting-type's Fighting move against a Bug-type target, which
    resists Fighting, loses to its own Normal-type move in this scoring - the
    "obvious" choice a player would also make).
    """
    if pp <= 0 or move_id not in MOVE_DATA:
        return -1.0
    mtype, power, accuracy = MOVE_DATA[move_id]
    if power <= 0:
        return -1.0  # status move: no damage-based score in this version
    eff = type_effectiveness(mtype, defender_types)
    if eff <= 0.0:
        return -1.0  # never pick a move the target is immune to
    stab = 1.5 if mtype in attacker_types else 1.0
    return power * eff * stab * (accuracy / 100.0)


# A move at or below this PP is "running out": if a comparably strong option
# has healthier PP, use that instead so a long unbroken battle chain (a cave
# crawl, a gym's back-to-back trainers) doesn't drain the one move to zero.
# Empty PP forces Struggle, whose recoil can faint the mon - an avoidable
# whiteout. Kept conservative: we only deviate from the strongest move when it
# is actually about to run dry.
LOW_PP = 5
# How close in score a move must be to the best to count as an acceptable
# substitute for PP conservation. 0.85 = give up at most ~15% of the ranking
# score to preserve a scarce move; a small, bounded sacrifice.
COMPARABLE_SCORE_RATIO = 0.85


def choose_move_index(attacker_moves: tuple, attacker_types: tuple,
                      defender_types: tuple, attacker_level: Optional[int] = None,
                      defender_hp: Optional[int] = None) -> int:
    """Index (0-3) of the move to use from `attacker_moves` (a tuple of
    (move_id, pp) as Pokemon.moves stores it) against `defender_types`.

    Two depth layers sit on top of the baseline "strongest scoring move"
    selection:

    1. KO securing (needs `attacker_level` and the defender's `defender_hp` -
       skipped entirely when either is missing, so a bare 3-arg call never
       claims a KO): if any move's coarse damage estimate can knock the
       target out this turn, take the most RELIABLE such move (highest
       accuracy, then most PP). Ending the battle a turn sooner is damage the
       party never takes back - the most direct lever on the whiteout risk
       the naive "strongest move" heuristic ignores. Prefers e.g. a reliable
       85-power finisher over a 90%-accurate Hyper Beam that also KOs but can
       miss (and recharges).

    2. PP conservation: among moves within COMPARABLE_SCORE_RATIO of the best,
       if the best is down to LOW_PP, hand off to a comparably strong move
       with healthier PP (see LOW_PP). Unlike Layer 1 this is NOT gated on
       `attacker_level`/`defender_hp` - it only needs the PP counts the 3-arg
       signature always carried, so a bare 3-arg call gets this safety too.
       That means a contextless call CAN differ from the pre-this-session
       baseline, but only in that one documented way (see
       test_choose_move_index_fuzz, which pins exactly this contract).

    Falls back gracefully rather than raising when nothing scores: any move with
    PP remaining, else slot 0 (the game handles an empty-PP press as Struggle on
    its own - this executor does not need to special-case it).
    """
    scored = []  # (slot, move_id, pp, score)
    for i, (move_id, pp) in enumerate(attacker_moves[:4]):
        scored.append((i, move_id, pp, _score(move_id, pp, attacker_types, defender_types)))
    usable = [t for t in scored if t[3] > 0.0]

    if not usable:
        for i, (move_id, pp) in enumerate(attacker_moves[:4]):
            if pp > 0:
                return i
        return 0

    # Layer 1: secure a likely KO with the most reliable move that gets it.
    if attacker_level is not None and defender_hp is not None and defender_hp > 0:
        ko = [(MOVE_DATA[mid][2], pp, i) for i, mid, pp, _s in usable
              if estimate_damage(mid, attacker_level, attacker_types,
                                 defender_types) >= defender_hp]
        if ko:
            ko.sort(reverse=True)  # highest accuracy, then most PP, then last slot
            return ko[0][2]

    # Baseline: the strongest scoring move (first one wins ties -> lowest slot).
    best = max(usable, key=lambda t: t[3])

    # Layer 2: conserve the best move if it is running out of PP.
    if best[2] <= LOW_PP:
        alts = [t for t in usable
                if t[3] >= best[3] * COMPARABLE_SCORE_RATIO and t[2] > best[2]]
        if alts:
            return max(alts, key=lambda t: (t[2], t[3]))[0]
    return best[0]


def active_slot(party) -> int:
    """Index of the first party member with current_hp > 0 - the active
    battler under this executor's own control flow (it always sends out the
    first available on a forced switch, so this stays in sync with the game;
    see harness._navigate_step / the module docstring). None if the whole
    party has fainted (a whiteout)."""
    for i, mon in enumerate(party):
        if mon.current_hp > 0:
            return i
    return None
