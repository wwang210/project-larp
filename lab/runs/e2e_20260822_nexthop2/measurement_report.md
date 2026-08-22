# A/B: explicit next-hop target + itinerary parsing — 2026-08-22

First properly controlled A/B in this project, made possible by seeding
Ollama (`0251711`). Measured against the seeded baseline `8b50b45`; same
seeds, same steps, same everything else.

## Result — 3 of 4 seeds now reach Mt. Moon, zero regressions

| seed | baseline | + next-hop (`cfe7079`) | + itinerary parsing (`f05f66a`) |
|---|---|---|---|
| 42 | PEWTER CITY (6/11) | PEWTER CITY (6/11) | PEWTER CITY (6/11) |
| **7** | ROUTE 4 (8/11) | MT MOON 1F (9/11) | **MT MOON 1F (9/11)** |
| **1000** | PEWTER CITY (6/11) | MT MOON 1F (9/11) | **MT MOON 1F (9/11)** |
| **2024** | PEWTER CITY (6/11) | PEWTER CITY (6/11) | **MT MOON 1F (9/11)** |

Three seeds finish on **MT MOON B 2F** — two floors inside the cave — with
**9 checkpoints and 15 maps visited**, the deepest this agent has reached.

Baseline was 1/4 at Route 4 and 3/4 lost at Pewter. Now 3/4 at Mt. Moon.
The falsifiable target set out in the baseline report - *move some of
42/1000/2024 forward without breaking seed 7* - is met: two of those three
moved, and seed 7 improved as well.

## The two changes did different jobs, and the second was found BY the A/B

**Next-hop target (`cfe7079`)** converted seeds 7 and 1000. Note the guide
hint already said "Continue to PEWTER CITY" - information was never the gap.
The model had to INFER that the target field should be the next hop; handing
it the exact string removed that inference. Well-formed output was
re-measured (the backend was tuned to a specific prompt shape): **4/4**, with
all four probe targets forward.

**Itinerary parsing (`f05f66a`)** converted seed 2024, and only existed
because investigating why that seed *didn't* improve turned up a second
failure shape rather than a decision problem:

```
navigate: Viridian Forest [OK, 59 steps] -> Route 24 [OK, 19 steps] -> Pewter City
```

The model echoed this project's own RECENT TASKS log format into the target
field. Interior brackets meant the trailing-only strip from `88bffb4` left
the whole string as the target, so it resolved to nothing and fell back to
the RL policy for the full budget. Its intent - "Pewter City" - was at the
end of the chain.

## The one remaining failure is a WRONG BELIEF, not a format problem
Seed 42 is unmoved, and its output is perfectly well-formed:

```
TASK: navigate | Viridian City | Heading toward Pewter City via Route 22,
                                 which connects back to V...
```

It parses, and the model is reasoning coherently - from a false premise.
Route 22 runs WEST from Viridian City toward Victory Road; it is nowhere near
Pewter. No prompt phrasing reliably fixes a wrong world-model, which is what
distinguishes this residue from everything fixed above.

This is precisely the case a behavioural guard would catch: the target is
behind the furthest point reached on `STORY_ROUTE`, so it can be rejected
regardless of how convincing the reasoning looks. That remains the open
option (see [[firered-llm-target-choice-bottleneck]]) and still carries its
trade-off - legitimate backtracking for healing or buying balls.

Minor open question, not chased: `navigate: Viridian City` *failed its
600-step budget* here. From the forest, Viridian City is genuinely
reachable, so something impeded it - plausibly the backward-travel demotion
added in `70837c2`. Worth a look only if backward navigation is ever wanted
deliberately.

## Unchanged
Tier 3 flat at 30.00 on every seed; party = 6 everywhere. Reward still
carries no forward-progress signal, so story depth remains the measure.
