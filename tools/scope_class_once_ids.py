"""Make class-target `once` test ids bundle-unique, so they fire per town.

The problem: `fired_once` is keyed on the bare test id. Most cross-bundle
id collisions are fine - `reached_saffron_city` naming one specific city
should pay once however many bundles reference it. But a handful of `once`
tests target a CLASS of map (`exited_to_pokemon_center_interior` matches every
Pokemon Center via the LOCATION_CLASSES substring rule), and those share a
single id across many town bundles. Exiting the Cerulean Center then puts the
bare id in `fired_once` and permanently suppresses the reward for exiting the
Pewter Center, the Celadon Center, and so on. It under-fires - the safe
direction - but it means "visit each town's facilities" is only ever rewarded
once in the whole run, which is exactly the progression signal the guide is
meant to provide.

Fix: suffix the id of those class-target tests with their bundle key, so the
Cerulean and Pewter copies are distinct and each fires once in its own town.
Specific-destination ids are left untouched.

Idempotent: ids already carrying a `@bundle` suffix are skipped. Runs on the
shipped bundle file directly, since these ids come from the guide extraction,
not the warp generator.

    python tools/scope_class_once_ids.py            # dry run
    python tools/scope_class_once_ids.py --write
"""

import argparse
import json
import re
from pathlib import Path

# Targets that match a CLASS of map rather than one map. Kept in sync with
# LOCATION_CLASSES in lab/tesserack/unit_tests.py - a test whose target
# normalises into this set matches many maps, so its id must be scoped.
CLASS_TARGETS = {
    "POKEMON CENTER", "POKEMON CENTER INTERIOR", "POKMON CENTER INTERIOR",
    "POKE MART", "POKE MART INTERIOR", "POK MART INTERIOR",
    "HOUSE INTERIOR", "GYM INTERIOR", "MUSEUM INTERIOR",
    "POKEMON TOWER INTERIOR", "INDIVIDUAL CABIN ROOMS",
    "SILPH CO INTERIOR", "VARIOUS SILPH CO FLOORS",
    "AREA TWO", "AREA THREE", "AREA TWO UPPER",
}


def normalize(name: str) -> str:
    return re.sub(r"[^A-Z0-9 ]", "", str(name).upper()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--path", default="lab/data/test-bundles.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    path = repo / args.path
    doc = json.loads(path.read_text(encoding="utf-8"))
    bundles = doc.get("bundles", doc)

    changed = []
    for bkey, bundle in bundles.items():
        for t in bundle.get("tests", []):
            if not t.get("once"):
                continue
            tid = t.get("id", "")
            if "@" in tid:
                continue  # already scoped
            target = normalize(t.get("target") or t.get("map_name") or "")
            if target not in CLASS_TARGETS:
                continue
            new_id = f"{tid}@{bkey}"
            changed.append((bkey, tid, new_id))
            if args.write:
                t["id"] = new_id

    if not changed:
        print("nothing to scope (already done, or no class-target once tests).")
        return

    print(f"{'WROTE' if args.write else 'would scope'} {len(changed)} test ids:")
    for bkey, old, new in changed:
        print(f"  [{bkey}] {old}  ->  {new}")

    if args.write:
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"\nsaved {path}")
    else:
        print("\n(dry run - pass --write to apply)")


if __name__ == "__main__":
    main()
