"""Ask the LLM planner one decision, directly - no emulator, no save state.

    python scripts/llm_decision_probe.py                      # default scenarios
    python scripts/llm_decision_probe.py "CERULEAN CITY" 1 "Defeat Misty (Cascade Badge)"
    python scripts/llm_decision_probe.py --prompt "CERULEAN CITY" 1   # dump the prompt

Why this exists. Every question about what the planner will DECIDE used to
cost a full run - boot the emulator, walk the agent there, hope it arrives.
That made decision bugs almost untestable, and one hid for the whole project:
across every end-to-end run ever recorded, 828/828 objectives handed to the
model were "Reach <somewhere>" and 808/808 tasks it issued were `navigate`.
The model had never once been asked a non-navigation question, so nobody had
seen what it would answer.

This asks directly, by calling Planner.get_next_task() with a synthetic
GameState. A decision takes ~3 seconds instead of ~40 minutes.

It immediately earned itself: probing "Defeat Misty (Cascade Badge)" from
Cerulean City returned `navigate | Route 24` in 10 of 10 samples - the model
walking PAST the gym it was told to win. The cause was not the guide data
(which the strategy hint already compensates for) but the NEXT TARGET line,
which is imperative and deliberately last, and named the guide's `next` for
Cerulean: ROUTE 24. Pointing it at the gym instead flipped the same probe to
`battle | Misty`, 10 of 10.

Sample several times: temperature is 0.3, so one draw is not an answer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tesserack.config import ExperimentConfig
from tesserack.llm import Planner, OllamaBackend, LLMConfig
from tesserack.state import GameState, MAP_NAMES, Pokemon
from tesserack.tasks import parse_task

CONFIG = "configs/firered_llm.json"
SAMPLES = 5

# The party as it actually boots from data/firered_start_natural.state, so a
# probe reflects the real matchup the agent would face rather than an
# idealised team.
NATURAL_PARTY = [
    (56, 12, 31, "MANKEY"), (10, 4, 17, "CATERPIE"), (4, 13, 33, "CHARMANDER"),
    (14, 4, 18, "KAKUNA"), (25, 10, 30, "PIKACHU"),
]

# (map, badge bitmask, objective). Defaults double as the regression set for
# the badge-order gate - Viridian at badge 0 must NOT be sent to Giovanni's
# gym (see 80d4b72), and must be sent there at badge 7.
DEFAULT_SCENARIOS = [
    ("CERULEAN CITY", 0b1, "Defeat Misty (Cascade Badge)"),
    ("CERULEAN CITY GYM", 0b1, "Defeat Misty (Cascade Badge)"),
    ("VIRIDIAN CITY", 0b0, "Reach Pewter City"),
    ("PEWTER CITY", 0b0, "Defeat Brock (Boulder Badge)"),
    ("ROUTE 3", 0b1, "Reach Mt. Moon"),
]

_N2M = {n: bn for bn, n in MAP_NAMES.items()}


def make_state(map_name: str, badges: int) -> GameState:
    bank, num = _N2M[map_name]
    party = [Pokemon(species_id=s, level=l, current_hp=h, max_hp=h,
                     nickname=nm, moves=[]) for s, l, h, nm in NATURAL_PARTY]
    return GameState(map_id=(bank << 8) | num, map_bank=bank, map_num=num,
                     player_x=10, player_y=10, party=party, badges=badges,
                     money=3000, items={}, in_battle=False)


def build_planner() -> Planner:
    cfg = ExperimentConfig.from_file(CONFIG)
    return Planner(OllamaBackend(LLMConfig(**{
        k: getattr(cfg.llm, k) for k in
        ("model", "base_url", "temperature", "max_tokens", "timeout")})))


def main() -> int:
    args = sys.argv[1:]
    dump_prompt = "--prompt" in args
    args = [a for a in args if a != "--prompt"]

    if args:
        map_name = args[0]
        badges = int(args[1]) if len(args) > 1 else 0
        objective = args[2] if len(args) > 2 else "Progress through the game"
        scenarios = [(map_name, badges, objective)]
    else:
        scenarios = DEFAULT_SCENARIOS

    planner = build_planner()
    for map_name, badges, objective in scenarios:
        if map_name not in _N2M:
            print(f"\n!!! {map_name!r} is not a known map name - skipping")
            continue
        state = make_state(map_name, badges)
        print(f"\n{'=' * 72}\nAT: {map_name}  (badges={state.badge_count})"
              f"\nOBJECTIVE: {objective}\n{'=' * 72}")
        if dump_prompt:
            print(planner._build_prompt(state, objective))
            continue
        for i in range(SAMPLES):
            try:
                resp = planner.get_next_task(state, objective)
            except Exception as e:                      # a dead Ollama, mostly
                print(f"  [{i}] ERROR: {e}")
                continue
            task = parse_task(resp)
            if task:
                print(f"  [{i}] type={task.type.value:<9} target={task.target!r}")
            else:
                print(f"  [{i}] UNPARSEABLE -> {' '.join(resp.split())[:140]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
