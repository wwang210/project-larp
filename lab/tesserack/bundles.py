"""Resolve a game location name to a guide-derived reward bundle.

The bundles in data/test-bundles.json are keyed by names taken from the Prima
strategy guide's section headings. Those do not line up with the map names the
game reports, in three ways:

  1. Compound sections cover several places: "MT MOON AND ROUTE 4",
     "ROUTES 24 25", "ROUTE 13 ROUTE 14 ROUTE 15".
  2. The game is more specific than the guide: "MT MOON 1F" vs "MT MOON".
  3. The guide extraction has spelling damage: "VERMILLION CITY",
     "POKMON TOWER".

Matching must also avoid a trap the browser implementation falls into: a plain
substring test makes "ROUTE 22" match the "ROUTE 2" bundle, so the agent gets
rewarded for Route 2's objectives while standing somewhere else entirely.
Prefix matching here is anchored to word boundaries for that reason.
"""

import re
from typing import Iterable, Optional

# Location name (as the game reports it) -> bundle key. Only for cases no rule
# can derive, i.e. misspellings in the extracted guide text.
ALIASES = {
    # Guide-side spelling damage from the vision extraction.
    "VERMILION CITY": "VERMILLION CITY",
    "POKEMON TOWER": "POKMON TOWER",
    # FireRed writes this without a space, so no prefix rule can bridge it.
    "SSANNE": "SS ANNE",
    # Compound guide sections with no " AND " to split on.
    "ROCKET HIDEOUT": "TEAM ROCKETS HIDEOUT POKEMON TOWER",
    # The guide's short name is a suffix of the game's, not a prefix.
    "LAVENDER TOWN VOLUNTEER POKEMON HOUSE": "POKEMON HOUSE",
}

_ROUTE_RE = re.compile(r"ROUTE\s+(\d+)")


def _components(bundle_key: str) -> list[str]:
    """Location names a compound bundle key should also serve.

    "MT MOON AND ROUTE 4"        -> ["MT MOON", "ROUTE 4"]
    "ROUTES 24 25"               -> ["ROUTE 24", "ROUTE 25"]
    "ROUTE 13 ROUTE 14 ROUTE 15" -> ["ROUTE 13", "ROUTE 14", "ROUTE 15"]
    """
    out: list[str] = []

    if bundle_key.startswith("ROUTES "):
        for num in re.findall(r"\d+", bundle_key):
            out.append(f"ROUTE {num}")
        return out

    # "X AND Y" / "X AND Y AND Z"
    parts = [p.strip() for p in bundle_key.split(" AND ")] if " AND " in bundle_key else [bundle_key]

    for part in parts:
        routes = _ROUTE_RE.findall(part)
        if len(routes) > 1:
            # "ROUTE 13 ROUTE 14 ROUTE 15" packed into one part
            out.extend(f"ROUTE {n}" for n in routes)
            continue
        out.append(part)

    return [p for p in out if p]


def build_index(bundle_keys: Iterable[str]) -> dict[str, str]:
    """Map every location name a bundle can serve -> that bundle's key."""
    keys = [k for k in bundle_keys if not k.startswith("_") and k != "default"]

    # Two passes, and the order matters. A compound bundle contributes a
    # component that may also be a bundle in its own right - "VIRIDIAN FOREST
    # AND PEWTER CITY" yields "PEWTER CITY", which must not shadow the real
    # PEWTER CITY bundle. Claiming all self-mappings first makes the result
    # independent of iteration order.
    index: dict[str, str] = {}
    for key in keys:
        index[normalize(key)] = key
    for key in keys:
        for comp in _components(key):
            index.setdefault(normalize(comp), key)
    known = set(keys)
    for location, key in ALIASES.items():
        if key in known:
            index.setdefault(normalize(location), key)
    return index


def resolve(location: str, index: dict[str, str]) -> Optional[str]:
    """Return the bundle key serving `location`, or None.

    Order: exact match, then the longest word-boundary prefix. Longest-first
    keeps "ROUTE 2" from shadowing a more specific entry.
    """
    if not location:
        return None
    loc = normalize(location)
    if not loc:
        return None

    if loc in index:
        return index[loc]

    # Word-boundary prefix: "MT MOON 1F" -> "MT MOON", but never
    # "ROUTE 22" -> "ROUTE 2".
    for candidate in sorted(index, key=len, reverse=True):
        if loc.startswith(candidate + " "):
            return index[candidate]

    return None


def normalize(name: str) -> str:
    """Uppercase, strip punctuation, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", name.upper())).strip()
