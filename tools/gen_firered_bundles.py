"""Regenerate coordinate-based reward tests from FireRed's own map data.

The shipped bundles were extracted from a Pokemon *Red* strategy guide, so
their coord_in_region boxes and coord_delta directions describe Red's map
geometry. FireRed's maps are redesigned - Pewter's Pokemon Center door is at
(17, 25) there, while the Red-derived bundle looks for x 1..3, y 8..12 - so
those 267 region tests either never fire or fire in the wrong place.

pret/pokefirered publishes each map's real geometry:
  warp_events  - every door, with x/y and destination map
  connections  - adjacent maps, with the direction they lie in

which is enough to rebuild both test families against the game we are
actually playing. Guide-derived prose (objectives, next_locations) and the
non-coordinate tests are preserved untouched.

Run inside the lab container (needs tesserack + network):
    python tools/gen_firered_bundles.py --dry-run
    python tools/gen_firered_bundles.py --write
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lab"))

from tesserack.bundles import build_index, resolve, normalize  # noqa: E402
from tesserack.state import MAP_NAMES  # noqa: E402

RAW = "https://raw.githubusercontent.com/pret/pokefirered/master"
GROUPS_URL = f"{RAW}/data/maps/map_groups.json"
MAP_URL = f"{RAW}/data/maps/{{}}/map.json"

# Half-width of the box drawn around a door. A door is one tile, but the
# player is rewarded for arriving in its vicinity, matching the "reached the
# Pokemon Center" granularity of the original tests.
DOOR_RADIUS = 2

# Groups worth generating for: dungeons, special areas, towns and routes.
# Building interiors (groups 4+) have little navigational structure to reward.
OUTDOOR_GROUPS = {1, 2, 3}


def fetch_json(url: str, retries: int = 3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == retries - 1:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
        time.sleep(1 + attempt)
    return None


def map_const_to_name(const: str) -> str:
    """MAP_PEWTER_CITY_GYM -> 'PEWTER CITY GYM' (matching our map table).

    The digit split matters. Map constants write MAP_ROUTE2_..., while the map
    table is generated from directory names ("Route2_...") whose CamelCase
    humaniser inserts a space before digits. Without matching that here the
    targets read "ROUTE2 VIRIDIAN FOREST NORTH ENTRANCE" against a game that
    reports "ROUTE 2 VIRIDIAN FOREST NORTH ENTRANCE" - a mismatch no amount of
    whitespace normalisation can bridge, so those tests can never fire.
    """
    name = const.removeprefix("MAP_").replace("_", " ").strip()
    name = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", name)
    return re.sub(r"\s+", " ", name).strip()


# GBA screen space: +y is south, +x is east.
DIRECTION_AXIS = {
    "down": ("y", "positive"),
    "up": ("y", "negative"),
    "right": ("x", "positive"),
    "left": ("x", "negative"),
}


def build_tests(map_json: dict, resolved_names: dict, map_name: str) -> tuple[list, list]:
    """Return (tier1_tests, tier2_tests) derived from real map geometry.

    Coordinate tests carry the map they were measured on. Bundles are shared
    by every map that resolves to them - a building inside a town resolves to
    the town's bundle - so without this guard, standing at (17, 25) inside
    somebody's house would satisfy "reached Pewter City Pokemon Center".
    """
    tier1, tier2 = [], []

    for conn in map_json.get("connections") or []:
        axis_dir = DIRECTION_AXIS.get(conn.get("direction"))
        if not axis_dir:
            continue  # dive/emerge connections have no 2D direction
        axis, direction = axis_dir
        dest = map_const_to_name(conn["map"])
        tier1.append({
            "id": f"moved_toward_{normalize(dest).lower().replace(' ', '_')}",
            "type": "coord_delta",
            "axis": axis,
            "direction": direction,
            "reward": 0.2,
            "tier": 1,
            "map_name": map_name,
        })

    for warp in map_json.get("warp_events") or []:
        dest = map_const_to_name(warp["dest_map"])
        slug = normalize(dest).lower().replace(" ", "_")
        x, y = int(warp["x"]), int(warp["y"])
        tier2.append({
            "id": f"reached_{slug}",
            "type": "coord_in_region",
            "minX": x - DOOR_RADIUS,
            "maxX": x + DOOR_RADIUS,
            "minY": y - DOOR_RADIUS,
            "maxY": y + DOOR_RADIUS,
            "reward": 2.0,
            "tier": 2,
            "once": True,
            "map_name": map_name,
        })
        tier2.append({
            "id": f"entered_{slug}",
            "type": "location_changed_to",
            "target": resolved_names.get(dest, dest),
            "reward": 5.0,
            "tier": 2,
            "once": True,
        })

    # Deduplicate by id, keeping the first (maps can have several doors into
    # the same building, e.g. Pewter's museum front and back entrances).
    def dedupe(tests):
        seen, out = set(), []
        for t in tests:
            if t["id"] in seen:
                continue
            seen.add(t["id"])
            out.append(t)
        return out

    return dedupe(tier1), dedupe(tier2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the regenerated bundles")
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    ap.add_argument("--out", default="lab/data/test-bundles.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    bundles_path = repo / args.out
    doc = json.loads(bundles_path.read_text(encoding="utf-8"))
    bundles = doc.get("bundles", doc)
    index = build_index(bundles.keys())

    groups = fetch_json(GROUPS_URL)
    order = groups["group_order"]

    # (bank, num) -> decomp directory name, e.g. (3, 2) -> "PewterCity"
    dir_by_id = {}
    for gi, gname in enumerate(order):
        for mi, dirname in enumerate(groups[gname]):
            dir_by_id[(gi, mi)] = dirname

    # Every map name we can resolve, so location_changed_to targets match
    # what StateReader will actually report.
    resolved_names = {name: name for name in MAP_NAMES.values()}

    # Pick one representative outdoor map per bundle: the shortest resolving
    # name, which is the town/route itself rather than a building inside it.
    targets = {}
    for (bank, num), name in MAP_NAMES.items():
        if bank not in OUTDOOR_GROUPS:
            continue
        key = resolve(name, index)
        if not key:
            continue
        cur = targets.get(key)
        if cur is None or len(name) < len(cur[0]):
            targets[key] = (name, bank, num)

    print(f"bundles: {len(bundles)}   maps to fetch: {len(targets)}")
    if args.dry_run:
        for key, (name, bank, num) in sorted(targets.items()):
            print(f"  {key:<34} <- {name}  ({dir_by_id.get((bank, num))})")
        return

    updated = skipped = 0
    for key, (name, bank, num) in sorted(targets.items()):
        dirname = dir_by_id.get((bank, num))
        if not dirname:
            skipped += 1
            continue
        mj = fetch_json(MAP_URL.format(dirname))
        if not mj:
            print(f"  !! no map.json for {dirname}")
            skipped += 1
            continue

        tier1, tier2 = build_tests(mj, resolved_names, name)
        bundle = bundles.get(key, {})
        old = bundle.get("tests", [])

        # Keep everything that is not coordinate-derived: badge/party/level
        # milestones and the generic movement test carry over unchanged.
        kept = [t for t in old if t.get("type") not in ("coord_in_region", "coord_delta")]

        bundle["tests"] = kept + tier1 + tier2
        bundle["geometry_source"] = f"pret/pokefirered data/maps/{dirname}/map.json"
        bundles[key] = bundle
        updated += 1
        print(f"  {key:<34} {dirname:<24} +{len(tier1)} tier1  +{len(tier2)} tier2")
        time.sleep(0.2)  # be polite

    if args.write:
        doc["bundles"] = bundles
        doc.setdefault("_meta", {})["geometry_regenerated_from"] = "pret/pokefirered"
        bundles_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"\nwrote {bundles_path}")
    print(f"updated={updated} skipped={skipped}")


if __name__ == "__main__":
    main()
