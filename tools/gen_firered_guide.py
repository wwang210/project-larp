"""Build a FireRed progression guide for the LLM planner.

Source: the FR/LG walkthrough at dragonflycave.com, whose section headings lay
out the intended route through Kanto in order, with the battles in each place.

Only structure is extracted - the ordered list of locations and the names of
battles under each heading. The walkthrough's prose is the author's
copyrighted work and is deliberately not copied; the objectives written here
are derived from that structure (defeat the named leader, move on to the next
location), which is the same approach the project already used for the Prima
guide.

    python tools/gen_firered_guide.py --html frlg.html --write
    python tools/gen_firered_guide.py --write        # fetches the page once
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

URL = "https://www.dragonflycave.com/kanto/frlg-walkthrough"
UA = "Mozilla/5.0 (compatible; tesserack-guide-extract/1.0)"

# Heading text -> the map name StateReader reports. Only for cases the
# generic normalisation cannot reach.
NAME_FIXUPS = {
    "MOUNT MOON": "MT MOON 1F",
    "ROCK TUNNEL": "ROCK TUNNEL 1F",
    "POKEMON TOWER": "POKEMON TOWER 1F",
    "SILPH CO": "SILPH CO 1F",
    "VICTORY ROAD": "VICTORY ROAD 1F",
    "SEAFOAM ISLANDS": "SEAFOAM ISLANDS 1F",
    "TEAM ROCKETS HIDEOUT": "ROCKET HIDEOUT B 1F",
    "POKEMON MANSION": "POKEMON MANSION 1F",
    "INDIGO PLATEAU": "INDIGO PLATEAU EXTERIOR",
    "SS ANNE": "SSANNE EXTERIOR",
    "S S ANNE": "SSANNE EXTERIOR",  # "S.S. Anne" - the periods become spaces
    "DIGLETTS CAVE": "DIGLETTS CAVE NORTH ENTRANCE",
    "SAFARI ZONE": "SAFARI ZONE CENTER",
    "CYCLING ROAD": "ROUTE 17",
    "SEA ROUTE 19": "ROUTE 19",
    "SEA ROUTE 20": "ROUTE 20",
    "SEA ROUTE 21": "ROUTE 21 NORTH",
    "KINDLE ROAD": "ONE ISLAND KINDLE ROAD",
    "MT EMBER": "MT EMBER EXTERIOR",
    "CAPE BRINK": "TWO ISLAND CAPE BRINK",
    "BOND BRIDGE": "THREE ISLAND BOND BRIDGE",
    "BERRY FOREST": "THREE ISLAND BERRY FOREST",
}

# h2s that are page furniture rather than walkthrough sections.
NOT_LOCATIONS = {"YOU MAY ALSO ENJOY", "POST COMMENT", "COMMENTS",
                 "INTRO", "FR LG WALKTHROUGH", "THE CAVE OF DRAGONFLIES"}

TAG = re.compile(r"<[^>]+>")
# "(take two)", "(part 2)" - revisits of the same place
REVISIT = re.compile(r"\s*\((?:take|part)\s+\w+\)\s*$", re.I)


def strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", TAG.sub("", s)).replace("&amp;", "&").strip()


def heading_to_map(text: str) -> str:
    """'Pewter City: A Stone Gray City (take two)' -> 'PEWTER CITY'."""
    name = text.split(":")[0]
    name = REVISIT.sub("", name)
    # Fold accents and drop apostrophes rather than turning them into spaces,
    # or "Diglett's Cave" becomes "DIGLETT S CAVE" and "Pokemon" loses its E.
    name = (name.replace("é", "e").replace("é", "e")
                .replace("’", "").replace("'", ""))
    name = re.sub(r"[^A-Za-z0-9 ]", " ", name).upper()
    name = re.sub(r"\s+", " ", name).strip()
    return NAME_FIXUPS.get(name, name)


def parse(html: str) -> list[dict]:
    """Ordered sections: [{'map': ..., 'battles': [...]}, ...]."""
    # Walk headings in document order so h4 battles attach to their h2.
    pattern = re.compile(r"<h([24])\b[^>]*>(.*?)</h\1>", re.S | re.I)
    sections: list[dict] = []
    for m in pattern.finditer(html):
        level, raw = m.group(1), strip_tags(m.group(2))
        if not raw:
            continue
        if level == "2":
            mapped = heading_to_map(raw)
            if mapped in NOT_LOCATIONS or not mapped:
                continue
            sections.append({"heading": raw, "map": mapped, "battles": []})
        elif level == "4" and sections:
            if raw.lower().startswith("battle"):
                who = raw.split("-", 1)[-1].strip()
                if who and who not in sections[-1]["battles"]:
                    sections[-1]["battles"].append(who)
    return sections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", help="local copy instead of fetching")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default="lab/data/firered_guide.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    if args.html:
        html = Path(args.html).read_text(encoding="utf-8", errors="replace")
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": UA})
        html = urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "replace")

    sections = parse(html)
    print(f"sections parsed: {len(sections)}")

    known = set()
    maps_file = repo / "lab/data/firered_maps.json"
    if maps_file.exists():
        known = set(json.loads(maps_file.read_text(encoding="utf-8"))["maps"].values())

    # Collapse revisits: keep first appearance for ordering, merge battles.
    guide: dict[str, dict] = {}
    order: list[str] = []
    for i, sec in enumerate(sections):
        key = sec["map"]
        if key not in guide:
            guide[key] = {
                "order": len(order),
                "visits": [],
                "battles": [],
                "next": None,
                "known_map": key in known if known else None,
            }
            order.append(key)
        # Visits are kept separate as well as merged. The walkthrough returns
        # to places later - Viridian City's gym is Giovanni's, fought last -
        # so a flat merge would tell the planner to fight the eighth leader
        # while it is still looking for its first badge.
        guide[key]["visits"].append({"seq": i, "battles": list(sec["battles"])})
        for b in sec["battles"]:
            if b not in guide[key]["battles"]:
                guide[key]["battles"].append(b)

    for i, key in enumerate(order):
        guide[key]["next"] = order[i + 1] if i + 1 < len(order) else None
        # Objectives derived from structure, not from the walkthrough's prose.
        # Objectives describe the FIRST visit only, which is what a planner
        # working through the game for the first time needs.
        first = guide[key]["visits"][0]["battles"] if guide[key]["visits"] else []
        objs = []
        for b in first:
            low = b.lower()
            if "leader" in low:
                objs.append(f"Defeat {b.split()[-1]} and earn the badge")
            elif "rival" in low:
                objs.append("Defeat your rival")
        if guide[key]["next"]:
            objs.append(f"Continue to {guide[key]['next']}")
        guide[key]["objectives"] = objs

    unknown = [k for k, v in guide.items() if v.get("known_map") is False]
    print(f"distinct locations: {len(guide)}")
    print(f"unmatched against the map table ({len(unknown)}): {unknown}")

    doc = {
        "_meta": {
            "source": URL,
            "note": "Structure only (section order and battle names). "
                    "Objectives are derived; no walkthrough prose is reproduced.",
        },
        "order": order,
        "locations": guide,
    }
    if args.write:
        out = repo / args.out
        out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"wrote {out}")
    else:
        for k in order[:12]:
            print(f"  {guide[k]['order']:>2} {k:<32} battles={guide[k]['battles']}")


if __name__ == "__main__":
    main()
