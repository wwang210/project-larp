"""Rebuild the browser app's walkthrough graph from the FireRed guide.

The shipped graph was derived from a Pokemon Red guide, so the Lab's "Current
Guide Context" panel and Kanto map describe the wrong game. This regenerates
it from lab/data/firered_guide.json, keeping the node/edge schema the app
already reads (see graph-loader.js and lab.js).

    python tools/gen_firered_guide.py --write     # produces the guide first
    python tools/gen_walkthrough_graph.py --write
"""

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GUIDE = REPO / "lab/data/firered_guide.json"
TARGETS = [
    REPO / "app/static/data/walkthrough-graph.json",
    REPO / "app/src/data/walkthrough-graph.json",
]


def title_case(name: str) -> str:
    """'PEWTER CITY' -> 'Pewter City'; keeps floor markers like 1F upper."""
    out = []
    for w in name.split():
        if re.fullmatch(r"B?\d+F|\d+", w):
            out.append(w)
        elif w in ("SS", "MT"):
            out.append(w.title() + ".")
        else:
            out.append(w.capitalize())
    return " ".join(out)


def location_type(name: str) -> str:
    if "CITY" in name or "TOWN" in name:
        return "city"
    if name.startswith("ROUTE"):
        return "route"
    if any(k in name for k in ("FOREST", "CAVE", "TUNNEL", "MT ", "MOUNT",
                               "ISLANDS", "TOWER", "MANSION", "HIDEOUT",
                               "VICTORY ROAD", "SILPH")):
        return "dungeon"
    return "area"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    guide = json.loads(GUIDE.read_text(encoding="utf-8"))
    order, locations = guide["order"], guide["locations"]

    nodes, edges = [], []
    loc_id = {}

    for i, key in enumerate(order):
        entry = locations[key]
        nid = f"location_{i}"
        loc_id[key] = nid
        nodes.append({
            "id": nid,
            "type": "location",
            "name": title_case(key),
            "locationType": location_type(key),
            # Position in the route is a fact we have; the walkthrough's own
            # descriptive prose is not reproduced.
            "description": f"Step {i + 1} of {len(order)} on the FireRed route.",
        })

    for i, key in enumerate(order):
        entry = locations[key]
        for j, obj in enumerate(entry.get("objectives", [])):
            oid = f"objective_{i}_{j}"
            nodes.append({
                "id": oid,
                "type": "objective",
                "name": obj,
                "description": obj,
                "location": title_case(key),
            })
            edges.append({"from": loc_id[key], "to": oid, "type": "contains"})

        # Gym leaders and rival fights from the first visit.
        first = entry["visits"][0]["battles"] if entry.get("visits") else []
        for j, who in enumerate(first):
            low = who.lower()
            if "leader" not in low and "rival" not in low:
                continue
            tid = f"trainer_{i}_{j}"
            nodes.append({
                "id": tid,
                "type": "trainer",
                "name": who.replace("Gym Leader", "Leader").strip(),
                "isGymLeader": "leader" in low,
            })
            edges.append({"from": loc_id[key], "to": tid, "type": "has_trainer"})

        nxt = entry.get("next")
        if nxt and nxt in loc_id:
            edges.append({"from": loc_id[key], "to": loc_id[nxt], "type": "leads_to"})

    doc = {"nodes": nodes, "edges": edges}
    print(f"nodes={len(nodes)} edges={len(edges)} locations={len(order)}")
    if args.write:
        for t in TARGETS:
            if t.parent.exists():
                t.write_text(json.dumps(doc, indent=1), encoding="utf-8")
                print(f"  wrote {t.relative_to(REPO)}")
    else:
        print(json.dumps(nodes[:3], indent=1))


if __name__ == "__main__":
    main()
