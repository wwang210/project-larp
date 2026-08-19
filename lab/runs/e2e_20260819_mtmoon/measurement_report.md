# Multi-seed measurement — 2026-08-19, after the map-name normalization fix

Run after `eb461ea` (LLM punctuation broke map lookup). Same methodology:
seeds 42/7/1000/2024, 2000 steps, 600-step task budget, cache cleared
between seeds.

## Result — WORSE than the previous run, and NOT because of the fix

| seed | this run | previous run |
|---|---|---|
| 42 | VIRIDIAN FOREST (5/11) | ROUTE 4 (8/11) |
| 7 | PEWTER CITY (6/11) | PEWTER CITY (6/11) |
| 1000 | PEWTER CITY (6/11) | ROUTE 4 (8/11) |
| 2024 | PEWTER CITY (6/11) | ROUTE 4 (8/11) |

## The regression is LLM sampling variance, not the change

Established rather than assumed. Seed 1000's trajectory is **byte-identical**
up to the point it diverges:

```
BEFORE: Route 1 (26) Viridian City (65) Route 22 (46) Route 2 (89) Forest (59)
AFTER:  Route 1 (26) Viridian City (65) Route 22 (46) Route 2 (89) Forest (59)
```

Same steps, same game state, therefore the same prompt. The LLM then chose
differently on identical input - it runs at temperature 0.3 and its sampling
is NOT seeded (`cfg.seed` reaches Python's RNG, never Ollama). So this run
and the previous one are two samples of the same distribution, not a
before/after comparison of the fix.

The normalization fix itself is sound and separately verified: two unit tests
(resolution and arrival-detection) fail against the pre-fix code with the
exact live message, all 425 map names normalize to distinct keys, and a
direct probe walks Route 4 -> MT MOON 1F in 23 steps. It simply was not
exercised here, because every seed died earlier for an unrelated reason.

## The real bottleneck is now the LLM's target choice

At exactly one decision - "what next, having just reached Viridian Forest" -
the model either says PEWTER CITY (forward, correct) or VIRIDIAN CITY
(backward, run effectively over). Across both runs that is **4 of 8 seeds
going backward: a coin flip**, on an identical prompt.

Its own output shows the intent was right and only the TARGET was wrong:

```
TASK: navigate | Viridian City [Continue toward Pewter City via Route 2]
```

It knows it wants Pewter City "via Route 2" - which is even geographically
sound, since Route 2's north half borders Pewter - but it names the backward
waypoint as the target. The bracketed half, stripped as commentary by
`88bffb4`, contained the better destination.

Cost when it happens: `navigate: Viridian City` succeeds (it IS reachable),
then the next tasks thrash - Route 3 fails its 600-step budget, then Route 2 -
and the run ends around Pewter having spent ~1400 steps going nowhere.

This is now a larger source of lost runs than any bug fixed today. Every
navigation and battle wall found this session has been fixed; what remains is
decision quality.

## Deliberately NOT fixed here - it needs a judgment call

The obvious guard is to reject a navigate target that sits BEHIND the
furthest point already reached on `STORY_ROUTE`. That is a real behavioural
change with a real cost: backtracking is sometimes correct (healing at a
Pokemon Center, buying Poke Balls - and note the save carries only 2 balls,
so shopping may genuinely matter). A blanket ban would forbid all of it.

Options, roughly in increasing risk:
1. **Strengthen the strategy hint** to name the next hop explicitly and warn
   against backtracking. Prompt-only, no behavioural guard - but this
   project's notes warn the backend was measured with a specific prompt
   shape, so it needs re-measuring for well-formed output rate.
2. **Reject backward targets only for `navigate` tasks whose objective is a
   forward checkpoint**, leaving other task types free to backtrack.
3. **Seed Ollama's sampling** so runs become reproducible again. Does not fix
   the coin flip, but makes it measurable instead of noise - arguably a
   prerequisite for evaluating options 1 and 2 at all.

Option 3 is worth doing regardless: right now two runs of the "same" seed are
not comparable, which makes any A/B on the other two options unreadable.

## Tier 3 remains flat at 30.00
Unchanged across all four seeds again, party = 6 everywhere. Consistent with
the earlier conclusion that reward carries no forward-progress signal.
